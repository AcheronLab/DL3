"""Application-owned processing history, kept separate from dataset catalogs."""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from drone3d.contracts.reconstruction import (
    ReconstructionRunResult,
    ReconstructionStatus,
    validate_reconstruction_transition,
)
from drone3d.datasets.media import MediaProcessingResult
from drone3d.datasets.quality import DatasetQualityReport
from drone3d.contracts.evaluation import EvaluationReport, EvaluationReportStatus

_STATE_SCHEMA_VERSION = 4


class ApplicationStateError(RuntimeError):
    """Application state storage is invalid or incompatible."""


class ApplicationResultStore:
    """Persist quality and processing results separately from source datasets."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_symlink():
            raise ApplicationStateError("application state database cannot be a symlink")
        connection = self._connect()
        try:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                tables = connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' "
                    "AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
                if tables:
                    raise ApplicationStateError(
                        "unversioned application state database contains tables"
                    )
                self._create_tables(connection)
                connection.execute(f"PRAGMA user_version = {_STATE_SCHEMA_VERSION}")
                connection.commit()
            elif version == 1:
                self._validate_table(
                    connection,
                    "media_runs",
                    {
                        "run_id",
                        "dataset_id",
                        "observation_id",
                        "source_payload_sha256",
                        "created_at",
                        "result_json",
                    },
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS quality_reports ("
                    "report_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
                    "profile TEXT NOT NULL, created_at TEXT NOT NULL, report_json TEXT NOT NULL)"
                )
                self._validate_table(
                    connection,
                    "quality_reports",
                    {"report_id", "dataset_id", "profile", "created_at", "report_json"},
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS reconstruction_runs ("
                    "run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
                    "created_at TEXT NOT NULL, status TEXT NOT NULL, "
                    "algorithm_id TEXT NOT NULL, result_json TEXT NOT NULL)"
                )
                self._validate_table(
                    connection,
                    "reconstruction_runs",
                    {"run_id", "dataset_id", "created_at", "status", "algorithm_id", "result_json"},
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS evaluation_runs ("
                    "evaluation_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
                    "created_at TEXT NOT NULL, status TEXT NOT NULL, report_json TEXT NOT NULL)"
                )
                self._validate_table(
                    connection,
                    "evaluation_runs",
                    {"evaluation_id", "dataset_id", "created_at", "status", "report_json"},
                )
                connection.execute(f"PRAGMA user_version = {_STATE_SCHEMA_VERSION}")
                connection.commit()
            elif version == 2:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS reconstruction_runs ("
                    "run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
                    "created_at TEXT NOT NULL, status TEXT NOT NULL, "
                    "algorithm_id TEXT NOT NULL, result_json TEXT NOT NULL)"
                )
                self._validate_table(
                    connection,
                    "reconstruction_runs",
                    {"run_id", "dataset_id", "created_at", "status", "algorithm_id", "result_json"},
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS evaluation_runs ("
                    "evaluation_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
                    "created_at TEXT NOT NULL, status TEXT NOT NULL, report_json TEXT NOT NULL)"
                )
                self._validate_table(
                    connection,
                    "evaluation_runs",
                    {"evaluation_id", "dataset_id", "created_at", "status", "report_json"},
                )
                connection.execute(f"PRAGMA user_version = {_STATE_SCHEMA_VERSION}")
                connection.commit()
            elif version == 3:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS evaluation_runs ("
                    "evaluation_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
                    "created_at TEXT NOT NULL, status TEXT NOT NULL, report_json TEXT NOT NULL)"
                )
                self._validate_table(
                    connection,
                    "evaluation_runs",
                    {"evaluation_id", "dataset_id", "created_at", "status", "report_json"},
                )
                connection.execute(f"PRAGMA user_version = {_STATE_SCHEMA_VERSION}")
                connection.commit()
            elif version != _STATE_SCHEMA_VERSION:
                raise ApplicationStateError(
                    f"unsupported application state schema version: {version}"
                )
            else:
                self._validate_table(
                    connection,
                    "media_runs",
                    {
                        "run_id",
                        "dataset_id",
                        "observation_id",
                        "source_payload_sha256",
                        "created_at",
                        "result_json",
                    },
                )
                self._validate_table(
                    connection,
                    "quality_reports",
                    {"report_id", "dataset_id", "profile", "created_at", "report_json"},
                )
                self._validate_table(
                    connection,
                    "reconstruction_runs",
                    {"run_id", "dataset_id", "created_at", "status", "algorithm_id", "result_json"},
                )
                self._validate_table(
                    connection,
                    "evaluation_runs",
                    {"evaluation_id", "dataset_id", "created_at", "status", "report_json"},
                )
        except sqlite3.Error:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _create_tables(connection: sqlite3.Connection) -> None:
        connection.execute(
            "CREATE TABLE media_runs ("
            "run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
            "observation_id TEXT NOT NULL, source_payload_sha256 TEXT NOT NULL, "
            "created_at TEXT NOT NULL, result_json TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE quality_reports ("
            "report_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
            "profile TEXT NOT NULL, created_at TEXT NOT NULL, report_json TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE reconstruction_runs ("
            "run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
            "created_at TEXT NOT NULL, status TEXT NOT NULL, "
            "algorithm_id TEXT NOT NULL, result_json TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE evaluation_runs ("
            "evaluation_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
            "created_at TEXT NOT NULL, status TEXT NOT NULL, report_json TEXT NOT NULL)"
        )

    @staticmethod
    def _validate_table(
        connection: sqlite3.Connection,
        table: str,
        required_columns: set[str],
    ) -> None:
        columns = {
            row["name"] for row in connection.execute(f"PRAGMA table_info({table})")
        }
        if not required_columns.issubset(columns):
            raise ApplicationStateError(
                f"application state table {table!r} is missing required columns"
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
        finally:
            connection.close()

    def record(self, result: MediaProcessingResult) -> str:
        run_id = uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO media_runs "
                "(run_id, dataset_id, observation_id, source_payload_sha256, created_at, result_json) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    result.source.dataset_id,
                    result.source.observation_id,
                    result.source.source_payload_sha256,
                    created_at,
                    result.model_dump_json(),
                ),
            )
        return run_id

    def list_for_dataset(self, dataset_id: str) -> list[dict[str, object]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT run_id, observation_id, source_payload_sha256, created_at, result_json "
                "FROM media_runs WHERE dataset_id=? ORDER BY created_at, run_id",
                (dataset_id,),
            ).fetchall()
        return [
            {
                "run_id": row["run_id"],
                "observation_id": row["observation_id"],
                "source_payload_sha256": row["source_payload_sha256"],
                "created_at": row["created_at"],
                "result": json.loads(row["result_json"]),
            }
            for row in rows
        ]

    def record_quality(self, report: DatasetQualityReport) -> str:
        report_id = uuid4().hex
        created_at = report.created_at.isoformat()
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO quality_reports "
                "(report_id, dataset_id, profile, created_at, report_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    report_id,
                    report.dataset_id,
                    report.profile.value,
                    created_at,
                    report.model_dump_json(),
                ),
            )
        return report_id

    def record_reconstruction(self, result: ReconstructionRunResult) -> str:
        run_id = uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()
        result = result.model_copy(update={"created_at": created_at})
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO reconstruction_runs "
                "(run_id, dataset_id, created_at, status, algorithm_id, result_json) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    result.dataset_id,
                    created_at,
                    result.status.value,
                    result.algorithm_id,
                    result.model_dump_json(),
                ),
            )
        return run_id

    def update_reconstruction(self, run_id: str, result: ReconstructionRunResult) -> None:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT result_json FROM reconstruction_runs WHERE run_id=?",
                (run_id,),
            ).fetchone()
            if row is None:
                raise ApplicationStateError("reconstruction run to update was not found")
            current = ReconstructionRunResult.model_validate_json(row["result_json"])
            validate_reconstruction_transition(current.status, result.status)
            cursor = connection.execute(
                "UPDATE reconstruction_runs SET status=?, algorithm_id=?, result_json=? WHERE run_id=?",
                (result.status.value, result.algorithm_id, result.model_dump_json(), run_id),
            )
            if cursor.rowcount != 1:
                raise ApplicationStateError("reconstruction run to update was not found")

    def list_reconstruction_for_dataset(self, dataset_id: str) -> list[dict[str, object]]:
        self.recover_interrupted_reconstruction_runs()
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT run_id, created_at, status, algorithm_id, result_json "
                "FROM reconstruction_runs WHERE dataset_id=? ORDER BY created_at, run_id",
                (dataset_id,),
            ).fetchall()
        return [
            {
                "run_id": row["run_id"],
                "created_at": row["created_at"],
                "status": row["status"],
                "algorithm_id": row["algorithm_id"],
                "result": json.loads(row["result_json"]),
            }
            for row in rows
        ]

    def recover_interrupted_reconstruction_runs(self, *, max_age_seconds: int = 900) -> int:
        """Turn abandoned PENDING/RUNNING rows into explicit failures after a grace period."""
        cutoff = datetime.now(timezone.utc).timestamp() - max_age_seconds
        recovered = 0
        with self._transaction() as connection:
            rows = connection.execute(
                "SELECT run_id, created_at, result_json FROM reconstruction_runs "
                "WHERE status IN ('pending', 'running')"
            ).fetchall()
            for row in rows:
                try:
                    created_at = datetime.fromisoformat(row["created_at"]).timestamp()
                except (TypeError, ValueError):
                    created_at = 0.0
                if created_at > cutoff:
                    continue
                result = json.loads(row["result_json"])
                result["status"] = "failed"
                result["completed_at"] = datetime.now(timezone.utc).isoformat()
                result["issues"] = [{
                    "reason": "interrupted_run",
                    "message": "Reconstruction run was interrupted before a terminal result was saved.",
                    "observation_id": None,
                }]
                connection.execute(
                    "UPDATE reconstruction_runs SET status='failed', result_json=? "
                    "WHERE run_id=? AND status IN ('pending', 'running')",
                    (json.dumps(result, sort_keys=True, separators=(",", ":")), row["run_id"]),
                )
                recovered += 1
        return recovered

    def record_evaluation(self, report: EvaluationReport) -> str:
        with self._transaction() as connection:
            try:
                connection.execute(
                    "INSERT INTO evaluation_runs "
                    "(evaluation_id, dataset_id, created_at, status, report_json) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        report.evaluation_id,
                        report.request.dataset_id,
                        report.created_at,
                        report.status.value,
                        report.model_dump_json(),
                    ),
                )
            except sqlite3.IntegrityError as error:
                raise ApplicationStateError("evaluation record already exists") from error
        return report.evaluation_id

    def get_evaluation(self, evaluation_id: str) -> dict[str, object] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT evaluation_id, dataset_id, created_at, status, report_json "
                "FROM evaluation_runs WHERE evaluation_id=?",
                (evaluation_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "evaluation_id": row["evaluation_id"],
            "dataset_id": row["dataset_id"],
            "created_at": row["created_at"],
            "status": row["status"],
            "report": json.loads(row["report_json"]),
        }

    def list_evaluations_for_dataset(self, dataset_id: str) -> list[dict[str, object]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT evaluation_id, dataset_id, created_at, status, report_json "
                "FROM evaluation_runs WHERE dataset_id=? ORDER BY created_at, evaluation_id",
                (dataset_id,),
            ).fetchall()
        return [
            {
                "evaluation_id": row["evaluation_id"],
                "dataset_id": row["dataset_id"],
                "created_at": row["created_at"],
                "status": row["status"],
                "report": json.loads(row["report_json"]),
            }
            for row in rows
        ]

    def list_quality_for_dataset(self, dataset_id: str) -> list[dict[str, object]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT report_id, profile, created_at, report_json "
                "FROM quality_reports WHERE dataset_id=? ORDER BY created_at, report_id",
                (dataset_id,),
            ).fetchall()
        return [
            {
                "report_id": row["report_id"],
                "profile": row["profile"],
                "created_at": row["created_at"],
                "report": json.loads(row["report_json"]),
            }
            for row in rows
        ]
