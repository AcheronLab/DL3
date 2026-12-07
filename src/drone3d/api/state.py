"""Application-owned processing history, kept separate from dataset catalogs."""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from uuid import uuid4
from pydantic import ValidationError

from drone3d.contracts.reconstruction import (
    ReconstructionRunResult,
    ReconstructionStatus,
    validate_reconstruction_transition,
)
from drone3d.datasets.media import MediaProcessingResult
from drone3d.datasets.quality import DatasetQualityReport
from drone3d.contracts.evaluation import EvaluationReport, EvaluationReportStatus, MetricStatus
from drone3d.contracts.benchmark import (
    BenchmarkDiagnostic,
    BenchmarkDiagnosticSeverity,
    BenchmarkDefinition,
    BenchmarkDefinitionReference,
    BenchmarkDatasetReference,
    BenchmarkEvaluationReference,
    BenchmarkTrial,
    BenchmarkTrialRecoveryReport,
    BenchmarkTrialStatus,
    RequiredSuccessfulMetricsCriterion,
    TERMINAL_BENCHMARK_TRIAL_STATUSES,
    benchmark_definition_sha256,
    canonical_benchmark_json,
    validate_benchmark_trial_transition,
)
from drone3d.contracts.benchmark_planning import (
    BenchmarkExperimentPlan,
    BenchmarkPlanningStatus,
    benchmark_experiment_plan_sha256,
    canonical_benchmark_plan_json,
)
from drone3d.contracts.benchmark_aggregation import (
    BenchmarkAggregationRequest,
    BenchmarkAggregationResult,
    BenchmarkAggregationScope,
    benchmark_aggregation_identity,
    benchmark_aggregation_input_snapshot,
    benchmark_aggregation_inputs_sha256,
    benchmark_aggregation_result_sha256,
)

_STATE_SCHEMA_VERSION = 8


class ApplicationStateError(RuntimeError):
    """Application state storage is invalid or incompatible."""


class BenchmarkDefinitionConflictError(ApplicationStateError):
    """A benchmark ID/version is already registered with different content."""


class BenchmarkDefinitionIntegrityError(ApplicationStateError):
    """A stored benchmark definition or plan failed integrity validation."""


class BenchmarkAggregationIntegrityError(ApplicationStateError):
    """A stored aggregate or one of its referenced records failed validation."""


class BenchmarkAggregationConflictError(ApplicationStateError):
    """An aggregate identity is already stored with different content."""


class ApplicationResultStore:
    """Persist quality and processing results separately from source datasets."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_symlink():
            raise ApplicationStateError("application state database cannot be a symlink")
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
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
            elif version in (1, 2, 3, 4, 5, 6):
                if version == 1:
                    connection.execute(
                        "CREATE TABLE IF NOT EXISTS quality_reports ("
                        "report_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
                        "profile TEXT NOT NULL, created_at TEXT NOT NULL, report_json TEXT NOT NULL)"
                    )
                if version <= 2:
                    connection.execute(
                        "CREATE TABLE IF NOT EXISTS reconstruction_runs ("
                        "run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
                        "created_at TEXT NOT NULL, status TEXT NOT NULL, "
                        "algorithm_id TEXT NOT NULL, result_json TEXT NOT NULL)"
                    )
                if version <= 3:
                    connection.execute(
                        "CREATE TABLE IF NOT EXISTS evaluation_runs ("
                        "evaluation_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
                        "created_at TEXT NOT NULL, status TEXT NOT NULL, report_json TEXT NOT NULL)"
                    )
                if version <= 4:
                    self._create_benchmark_tables(connection)
                self._create_benchmark_trial_table(connection)
                self._create_benchmark_aggregate_table(connection)
            elif version == 7:
                if connection.execute(
                    "SELECT COUNT(*) FROM pragma_table_info('benchmark_aggregates') "
                    "WHERE name='snapshot_json'"
                ).fetchone()[0] == 0:
                    connection.execute("ALTER TABLE benchmark_aggregates ADD COLUMN snapshot_json TEXT")
                    connection.execute("ALTER TABLE benchmark_aggregates ADD COLUMN snapshot_sha256 TEXT")
            elif version != _STATE_SCHEMA_VERSION:
                raise ApplicationStateError(
                    f"unsupported application state schema version: {version}"
                )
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
            self._validate_table(
                connection,
                "benchmark_definitions",
                {"benchmark_id", "version", "definition_sha256", "created_at", "definition_json"},
            )
            self._validate_table(
                connection,
                "benchmark_plans",
                {
                    "plan_sha256",
                    "benchmark_id",
                    "benchmark_version",
                    "definition_sha256",
                    "experiment_id",
                    "created_at",
                    "status",
                    "plan_json",
                },
            )
            self._validate_table(
                connection,
                "benchmark_trials",
                {
                    "trial_id",
                    "plan_sha256",
                    "benchmark_id",
                    "benchmark_version",
                    "definition_sha256",
                    "experiment_id",
                    "variant_id",
                    "attempt_id",
                    "status",
                    "created_at",
                    "started_at",
                    "completed_at",
                    "trial_json",
                },
            )
            self._validate_table(
                connection,
                "benchmark_aggregates",
                {
                    "aggregation_id",
                    "plan_sha256",
                    "benchmark_id",
                    "benchmark_version",
                    "definition_sha256",
                    "experiment_id",
                    "schema_version",
                    "created_at",
                    "result_sha256",
                    "payload_sha256",
                    "aggregate_json",
                    "snapshot_json",
                    "snapshot_sha256",
                },
            )
            if version != _STATE_SCHEMA_VERSION:
                connection.execute(f"PRAGMA user_version = {_STATE_SCHEMA_VERSION}")
            connection.commit()
        except BaseException:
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
        ApplicationResultStore._create_benchmark_tables(connection)
        ApplicationResultStore._create_benchmark_trial_table(connection)
        ApplicationResultStore._create_benchmark_aggregate_table(connection)

    @staticmethod
    def _create_benchmark_tables(connection: sqlite3.Connection) -> None:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS benchmark_definitions ("
            "benchmark_id TEXT NOT NULL, version TEXT NOT NULL, "
            "definition_sha256 TEXT NOT NULL, created_at TEXT NOT NULL, "
            "definition_json TEXT NOT NULL, PRIMARY KEY(benchmark_id, version))"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS benchmark_plans ("
            "plan_sha256 TEXT PRIMARY KEY, benchmark_id TEXT NOT NULL, "
            "benchmark_version TEXT NOT NULL, definition_sha256 TEXT NOT NULL, "
            "experiment_id TEXT NOT NULL, created_at TEXT NOT NULL, "
            "status TEXT NOT NULL, plan_json TEXT NOT NULL, "
            "FOREIGN KEY(benchmark_id, benchmark_version) "
            "REFERENCES benchmark_definitions(benchmark_id, version))"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS benchmark_plans_history_idx "
            "ON benchmark_plans(created_at, experiment_id, plan_sha256)"
        )

    @staticmethod
    def _create_benchmark_trial_table(connection: sqlite3.Connection) -> None:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS benchmark_trials ("
            "trial_id TEXT PRIMARY KEY, plan_sha256 TEXT NOT NULL, "
            "benchmark_id TEXT NOT NULL, benchmark_version TEXT NOT NULL, "
            "definition_sha256 TEXT NOT NULL, experiment_id TEXT NOT NULL, "
            "variant_id TEXT NOT NULL, attempt_id TEXT NOT NULL, "
            "status TEXT NOT NULL, created_at TEXT NOT NULL, started_at TEXT, "
            "completed_at TEXT, trial_json TEXT NOT NULL, "
            "UNIQUE(plan_sha256, variant_id, attempt_id), "
            "FOREIGN KEY(plan_sha256) REFERENCES benchmark_plans(plan_sha256))"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS benchmark_trials_history_idx "
            "ON benchmark_trials(experiment_id, created_at, trial_id)"
        )

    @staticmethod
    def _create_benchmark_aggregate_table(connection: sqlite3.Connection) -> None:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS benchmark_aggregates ("
            "aggregation_id TEXT PRIMARY KEY, plan_sha256 TEXT NOT NULL, "
            "benchmark_id TEXT NOT NULL, benchmark_version TEXT NOT NULL, "
            "definition_sha256 TEXT NOT NULL, experiment_id TEXT NOT NULL, "
            "schema_version TEXT NOT NULL, created_at TEXT NOT NULL, "
            "result_sha256 TEXT NOT NULL, payload_sha256 TEXT NOT NULL, "
            "aggregate_json TEXT NOT NULL, snapshot_json TEXT, snapshot_sha256 TEXT, "
            "FOREIGN KEY(plan_sha256) REFERENCES benchmark_plans(plan_sha256))"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS benchmark_aggregates_history_idx "
            "ON benchmark_aggregates(experiment_id, created_at, aggregation_id)"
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
        connection.execute("PRAGMA foreign_keys = ON")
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
    def _immediate_transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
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

    def register_benchmark_definition(
        self,
        definition: BenchmarkDefinition,
    ) -> BenchmarkDefinitionReference:
        """Store a new immutable definition version with its canonical digest."""

        serialized = canonical_benchmark_json(definition)
        digest = benchmark_definition_sha256(definition)
        created_at = datetime.now(timezone.utc).isoformat()
        with self._transaction() as connection:
            try:
                connection.execute(
                    "INSERT INTO benchmark_definitions "
                    "(benchmark_id, version, definition_sha256, created_at, definition_json) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (definition.benchmark_id, definition.version, digest, created_at, serialized),
                )
            except sqlite3.IntegrityError as error:
                row = connection.execute(
                    "SELECT benchmark_id, version, definition_sha256, definition_json "
                    "FROM benchmark_definitions WHERE benchmark_id=? AND version=?",
                    (definition.benchmark_id, definition.version),
                ).fetchone()
                if row is None:
                    raise ApplicationStateError("benchmark definition registration failed") from error
                existing = self._decode_benchmark_definition(row)
                if benchmark_definition_sha256(existing) != digest:
                    raise BenchmarkDefinitionConflictError(
                        "benchmark definition identity is already registered with different content"
                    ) from error
                raise ApplicationStateError("benchmark definition version is already registered") from error
        return definition.reference()

    @staticmethod
    def _decode_benchmark_definition(row: sqlite3.Row) -> BenchmarkDefinition:
        try:
            definition = BenchmarkDefinition.model_validate_json(row["definition_json"])
        except (ValidationError, ValueError, TypeError) as error:
            raise BenchmarkDefinitionIntegrityError(
                "stored benchmark definition payload is malformed"
            ) from error
        if (
            definition.benchmark_id != row["benchmark_id"]
            or definition.version != row["version"]
        ):
            raise BenchmarkDefinitionIntegrityError(
                "stored benchmark definition identity does not match its registry key"
            )
        canonical = canonical_benchmark_json(definition)
        if canonical != row["definition_json"]:
            raise BenchmarkDefinitionIntegrityError(
                "stored benchmark definition payload is not canonical"
            )
        if benchmark_definition_sha256(definition) != row["definition_sha256"]:
            raise BenchmarkDefinitionIntegrityError(
                "stored benchmark definition digest does not match its payload"
            )
        return definition

    def get_benchmark_definition(
        self,
        benchmark_id: str,
        version: str,
    ) -> BenchmarkDefinition | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT benchmark_id, version, definition_sha256, definition_json "
                "FROM benchmark_definitions WHERE benchmark_id=? AND version=?",
                (benchmark_id, version),
            ).fetchone()
        return None if row is None else self._decode_benchmark_definition(row)

    def resolve_benchmark_definition(
        self,
        reference: BenchmarkDefinitionReference,
    ) -> BenchmarkDefinition | None:
        definition = self.get_benchmark_definition(reference.benchmark_id, reference.version)
        if definition is None:
            return None
        if benchmark_definition_sha256(definition) != reference.definition_sha256:
            raise BenchmarkDefinitionIntegrityError(
                "benchmark definition reference digest does not match the registered version"
            )
        return definition

    def list_benchmark_definitions(self) -> tuple[BenchmarkDefinition, ...]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT benchmark_id, version, definition_sha256, definition_json "
                "FROM benchmark_definitions ORDER BY benchmark_id, version"
            ).fetchall()
        return tuple(self._decode_benchmark_definition(row) for row in rows)

    def record_benchmark_plan(self, plan: BenchmarkExperimentPlan) -> str:
        plan_digest = benchmark_experiment_plan_sha256(plan)
        if plan.plan_sha256 != plan_digest:
            raise BenchmarkDefinitionIntegrityError("benchmark plan digest does not match its content")
        serialized = canonical_benchmark_json(plan)
        created_at = datetime.now(timezone.utc).isoformat()
        with self._transaction() as connection:
            definition_row = connection.execute(
                "SELECT benchmark_id, version, definition_sha256, definition_json "
                "FROM benchmark_definitions WHERE benchmark_id=? AND version=?",
                (plan.definition_reference.benchmark_id, plan.definition_reference.version),
            ).fetchone()
            if definition_row is None:
                raise ApplicationStateError("benchmark plan definition is not registered")
            definition = self._decode_benchmark_definition(definition_row)
            if definition.reference() != plan.definition_reference:
                raise BenchmarkDefinitionIntegrityError(
                    "benchmark plan does not reference the exact registered definition digest"
                )
            try:
                connection.execute(
                    "INSERT INTO benchmark_plans "
                    "(plan_sha256, benchmark_id, benchmark_version, definition_sha256, "
                    "experiment_id, created_at, status, plan_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        plan_digest,
                        plan.definition_reference.benchmark_id,
                        plan.definition_reference.version,
                        plan.definition_reference.definition_sha256,
                        plan.experiment_id,
                        created_at,
                        plan.status.value,
                        serialized,
                    ),
                )
            except sqlite3.IntegrityError as error:
                raise ApplicationStateError("benchmark plan is already persisted") from error
        return plan_digest

    def _decode_benchmark_plan(
        self,
        connection: sqlite3.Connection,
        row: sqlite3.Row,
    ) -> BenchmarkExperimentPlan:
        try:
            plan = BenchmarkExperimentPlan.model_validate_json(row["plan_json"])
        except (ValidationError, ValueError, TypeError) as error:
            raise BenchmarkDefinitionIntegrityError("stored benchmark plan is malformed") from error
        if canonical_benchmark_json(plan) != row["plan_json"]:
            raise BenchmarkDefinitionIntegrityError("stored benchmark plan payload is not canonical")
        if benchmark_experiment_plan_sha256(plan) != row["plan_sha256"]:
            raise BenchmarkDefinitionIntegrityError("stored benchmark plan digest does not match its payload")
        reference = plan.definition_reference
        if (
            reference.benchmark_id != row["benchmark_id"]
            or reference.version != row["benchmark_version"]
            or reference.definition_sha256 != row["definition_sha256"]
            or plan.experiment_id != row["experiment_id"]
            or plan.status.value != row["status"]
        ):
            raise BenchmarkDefinitionIntegrityError("stored plan index columns disagree with payload")
        definition_row = connection.execute(
            "SELECT benchmark_id, version, definition_sha256, definition_json "
            "FROM benchmark_definitions WHERE benchmark_id=? AND version=?",
            (reference.benchmark_id, reference.version),
        ).fetchone()
        if definition_row is None:
            raise BenchmarkDefinitionIntegrityError("stored plan references a missing definition")
        definition = self._decode_benchmark_definition(definition_row)
        if definition.reference() != reference:
            raise BenchmarkDefinitionIntegrityError("stored plan definition reference is not exact")
        return plan

    def get_benchmark_plan(self, plan_sha256: str) -> BenchmarkExperimentPlan | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT plan_sha256, benchmark_id, benchmark_version, definition_sha256, "
                "experiment_id, status, plan_json FROM benchmark_plans WHERE plan_sha256=?",
                (plan_sha256,),
            ).fetchone()
            return None if row is None else self._decode_benchmark_plan(connection, row)

    def list_benchmark_plans_for_experiment(
        self,
        experiment_id: str,
    ) -> tuple[BenchmarkExperimentPlan, ...]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT plan_sha256, benchmark_id, benchmark_version, definition_sha256, "
                "experiment_id, status, plan_json FROM benchmark_plans "
                "WHERE experiment_id=? ORDER BY created_at, plan_sha256",
                (experiment_id,),
            ).fetchall()
            return tuple(self._decode_benchmark_plan(connection, row) for row in rows)

    def list_benchmark_plans(self) -> tuple[BenchmarkExperimentPlan, ...]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT plan_sha256, benchmark_id, benchmark_version, definition_sha256, "
                "experiment_id, status, plan_json FROM benchmark_plans "
                "ORDER BY created_at, experiment_id, plan_sha256"
            ).fetchall()
            return tuple(self._decode_benchmark_plan(connection, row) for row in rows)

    def _trial_plan_variant(
        self,
        connection: sqlite3.Connection,
        trial: BenchmarkTrial,
    ) -> tuple[BenchmarkExperimentPlan, object]:
        if trial.plan_sha256 is None:
            raise BenchmarkDefinitionIntegrityError("trial does not reference a persisted plan")
        row = connection.execute(
            "SELECT plan_sha256, benchmark_id, benchmark_version, definition_sha256, "
            "experiment_id, status, plan_json FROM benchmark_plans WHERE plan_sha256=?",
            (trial.plan_sha256,),
        ).fetchone()
        if row is None:
            raise BenchmarkDefinitionIntegrityError("trial references a missing plan")
        plan = self._decode_benchmark_plan(connection, row)
        if (
            trial.experiment_id != plan.experiment_id
            or trial.definition_reference != plan.definition_reference
        ):
            raise BenchmarkDefinitionIntegrityError("trial identity differs from its referenced plan")
        planned_variant = next(
            (item for item in plan.variants if item.variant_id == trial.variant_id),
            None,
        )
        if planned_variant is None:
            raise BenchmarkDefinitionIntegrityError("trial references a variant absent from its plan")
        expected_dataset = BenchmarkDatasetReference(
            dataset_id=planned_variant.resolved_dataset.dataset_id,
            schema_version=planned_variant.resolved_dataset.schema_version,
            import_id=planned_variant.resolved_dataset.import_id,
        )
        if (
            trial.dataset != expected_dataset
            or trial.effective_model_identity != planned_variant.effective_model_identity
            or trial.input_selection is None
            or trial.input_selection.dataset_id != expected_dataset.dataset_id
            or trial.input_selection.import_id != expected_dataset.import_id
        ):
            raise BenchmarkDefinitionIntegrityError("trial inputs or model identity differ from its plan")
        required_evaluation = any(item.specification.required for item in plan.metrics) or any(
            isinstance(criterion, RequiredSuccessfulMetricsCriterion)
            for criterion in plan.acceptance_criteria
        )
        if trial.evaluation_required is not required_evaluation:
            raise BenchmarkDefinitionIntegrityError("trial evaluation intent differs from the plan")
        return plan, planned_variant

    def _validate_trial_run_references(
        self,
        connection: sqlite3.Connection,
        trial: BenchmarkTrial,
    ) -> None:
        reconstruction_result = None
        if trial.reconstruction_run_id is not None:
            row = connection.execute(
                "SELECT dataset_id, result_json FROM reconstruction_runs WHERE run_id=?",
                (trial.reconstruction_run_id,),
            ).fetchone()
            if row is None:
                raise BenchmarkDefinitionIntegrityError("trial references a missing reconstruction run")
            try:
                reconstruction_result = ReconstructionRunResult.model_validate_json(row["result_json"])
            except (ValidationError, ValueError, TypeError) as error:
                raise BenchmarkDefinitionIntegrityError("referenced reconstruction run is malformed") from error
            if (
                row["dataset_id"] != trial.dataset.dataset_id
                or reconstruction_result.dataset_id != trial.dataset.dataset_id
                or reconstruction_result.selection != trial.input_selection
                or reconstruction_result.sources != trial.source_references
            ):
                raise BenchmarkDefinitionIntegrityError("reconstruction run identity differs from trial")
        if trial.evaluation_run_id is not None:
            row = connection.execute(
                "SELECT dataset_id, report_json FROM evaluation_runs WHERE evaluation_id=?",
                (trial.evaluation_run_id,),
            ).fetchone()
            if row is None:
                raise BenchmarkDefinitionIntegrityError("trial references a missing evaluation report")
            try:
                report = EvaluationReport.model_validate_json(row["report_json"])
            except (ValidationError, ValueError, TypeError) as error:
                raise BenchmarkDefinitionIntegrityError("referenced evaluation report is malformed") from error
            if (
                row["dataset_id"] != trial.dataset.dataset_id
                or report.evaluation_id != trial.evaluation_run_id
                or report.request.dataset_id != trial.dataset.dataset_id
                or report.request.reconstruction_run_id != trial.reconstruction_run_id
                or report.request.dataset_import_id != trial.dataset.import_id
                or report.request.prediction.dataset_import_id != trial.dataset.import_id
                or report.request.ground_truth.dataset_import_id != trial.dataset.import_id
            ):
                raise BenchmarkDefinitionIntegrityError("evaluation report identity differs from trial")
            if trial.evaluation_report_sha256 is not None:
                report_digest = sha256(canonical_benchmark_json(report).encode("utf-8")).hexdigest()
                if report_digest != trial.evaluation_report_sha256:
                    raise BenchmarkDefinitionIntegrityError("evaluation report digest differs from trial")
        if trial.artifact_references:
            if reconstruction_result is None:
                raise BenchmarkDefinitionIntegrityError("trial artifacts require a reconstruction run")
            artifact_index = {
                (artifact.kind, artifact.sha256, artifact.storage_reference, artifact.filename)
                for artifact in reconstruction_result.artifacts
            }
            for artifact in trial.artifact_references:
                if (
                    artifact.run_id != trial.reconstruction_run_id
                    or (artifact.kind, artifact.sha256, artifact.storage_reference, artifact.filename)
                    not in artifact_index
                ):
                    raise BenchmarkDefinitionIntegrityError("trial artifact reference differs from reconstruction run")

    @staticmethod
    def _trial_row_values(trial: BenchmarkTrial) -> tuple[object, ...]:
        return (
            trial.status.value,
            trial.started_at.isoformat() if trial.started_at is not None else None,
            trial.completed_at.isoformat() if trial.completed_at is not None else None,
            canonical_benchmark_json(trial),
            trial.trial_id,
        )

    def record_benchmark_trial(self, trial: BenchmarkTrial) -> str:
        """Persist one deterministic materialization; this method never executes it."""

        self.record_benchmark_trials((trial,))
        return trial.trial_id

    def record_benchmark_trials(self, trials: tuple[BenchmarkTrial, ...]) -> tuple[str, ...]:
        if not trials:
            raise ApplicationStateError("trial materialization requires at least one trial")
        trial_ids = tuple(trial.trial_id for trial in trials)
        if len(set(trial_ids)) != len(trial_ids):
            raise ApplicationStateError("trial materialization contains duplicate trial IDs")
        with self._immediate_transaction() as connection:
            for trial in trials:
                if trial.status is not BenchmarkTrialStatus.PENDING:
                    raise ApplicationStateError("newly materialized benchmark trials must be PENDING")
                self._trial_plan_variant(connection, trial)
                self._validate_trial_run_references(connection, trial)
                try:
                    connection.execute(
                        "INSERT INTO benchmark_trials "
                        "(trial_id, plan_sha256, benchmark_id, benchmark_version, definition_sha256, "
                        "experiment_id, variant_id, attempt_id, status, created_at, started_at, "
                        "completed_at, trial_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            trial.trial_id,
                            trial.plan_sha256,
                            trial.definition_reference.benchmark_id,
                            trial.definition_reference.version,
                            trial.definition_reference.definition_sha256,
                            trial.experiment_id,
                            trial.variant_id,
                            trial.attempt_id,
                            trial.status.value,
                            trial.created_at.isoformat(),
                            None,
                            None,
                            canonical_benchmark_json(trial),
                        ),
                    )
                except sqlite3.IntegrityError as error:
                    raise ApplicationStateError(
                        f"benchmark trial materialization already exists: {trial.trial_id}"
                    ) from error
        return trial_ids

    def _decode_benchmark_trial(
        self,
        connection: sqlite3.Connection,
        row: sqlite3.Row,
    ) -> BenchmarkTrial:
        try:
            trial = BenchmarkTrial.model_validate_json(row["trial_json"])
        except (ValidationError, ValueError, TypeError) as error:
            raise BenchmarkDefinitionIntegrityError("stored benchmark trial is malformed") from error
        if canonical_benchmark_json(trial) != row["trial_json"]:
            raise BenchmarkDefinitionIntegrityError("stored benchmark trial payload is not canonical")
        if (
            trial.trial_id != row["trial_id"]
            or trial.plan_sha256 != row["plan_sha256"]
            or trial.experiment_id != row["experiment_id"]
            or trial.variant_id != row["variant_id"]
            or trial.attempt_id != row["attempt_id"]
            or trial.status.value != row["status"]
            or trial.definition_reference.benchmark_id != row["benchmark_id"]
            or trial.definition_reference.version != row["benchmark_version"]
            or trial.definition_reference.definition_sha256 != row["definition_sha256"]
            or trial.created_at.isoformat() != row["created_at"]
            or (trial.started_at.isoformat() if trial.started_at else None) != row["started_at"]
            or (trial.completed_at.isoformat() if trial.completed_at else None) != row["completed_at"]
        ):
            raise BenchmarkDefinitionIntegrityError("trial index columns disagree with its payload")
        self._trial_plan_variant(connection, trial)
        self._validate_trial_run_references(connection, trial)
        return trial

    def get_benchmark_trial(self, trial_id: str) -> BenchmarkTrial | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM benchmark_trials WHERE trial_id=?",
                (trial_id,),
            ).fetchone()
            return None if row is None else self._decode_benchmark_trial(connection, row)

    def list_benchmark_trials_for_experiment(
        self,
        experiment_id: str,
    ) -> tuple[BenchmarkTrial, ...]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM benchmark_trials WHERE experiment_id=? "
                "ORDER BY created_at, trial_id",
                (experiment_id,),
            ).fetchall()
            return tuple(self._decode_benchmark_trial(connection, row) for row in rows)

    def update_benchmark_trial(
        self,
        trial_id: str,
        updated: BenchmarkTrial,
        *,
        expected_status: BenchmarkTrialStatus | None = None,
    ) -> None:
        with self._immediate_transaction() as connection:
            row = connection.execute(
                "SELECT * FROM benchmark_trials WHERE trial_id=?",
                (trial_id,),
            ).fetchone()
            if row is None:
                raise ApplicationStateError("benchmark trial to update was not found")
            current = self._decode_benchmark_trial(connection, row)
            if expected_status is not None and current.status is not expected_status:
                raise ApplicationStateError(
                    f"benchmark trial is {current.status.value}, expected {expected_status.value}"
                )
            if current.status in TERMINAL_BENCHMARK_TRIAL_STATUSES:
                raise ApplicationStateError("terminal benchmark trials are immutable")
            if updated.trial_id != current.trial_id:
                raise ApplicationStateError("benchmark trial identity cannot change")
            validate_benchmark_trial_transition(current.status, updated.status)
            immutable_fields = (
                "experiment_id",
                "variant_id",
                "definition_reference",
                "plan_sha256",
                "attempt_id",
                "created_at",
                "dataset",
                "input_selection",
                "source_references",
                "effective_model_identity",
                "evaluation_required",
                "provenance",
            )
            if any(getattr(current, field) != getattr(updated, field) for field in immutable_fields):
                raise ApplicationStateError("benchmark trial materialization identity cannot change")
            if current.reconstruction_run_id is not None and current.reconstruction_run_id != updated.reconstruction_run_id:
                raise ApplicationStateError("reconstruction run reference cannot be replaced")
            if current.evaluation_run_id is not None and current.evaluation_run_id != updated.evaluation_run_id:
                raise ApplicationStateError("evaluation run reference cannot be replaced")
            if updated.warnings[:len(current.warnings)] != current.warnings:
                raise ApplicationStateError("existing trial warnings cannot be removed or rewritten")
            if updated.failures[:len(current.failures)] != current.failures:
                raise ApplicationStateError("existing trial failures cannot be removed or rewritten")
            if updated.artifact_references[:len(current.artifact_references)] != current.artifact_references:
                raise ApplicationStateError("existing artifact references cannot be removed or rewritten")
            for provenance_field in ("execution_provenance", "evaluation_provenance"):
                previous = getattr(current, provenance_field)
                if previous is None:
                    continue
                next_provenance = getattr(updated, provenance_field)
                next_facts = {
                    fact.field: fact for fact in next_provenance.facts
                } if next_provenance is not None else {}
                if any(next_facts.get(fact.field) != fact for fact in previous.facts):
                    raise ApplicationStateError(
                        f"captured {provenance_field.replace('_', ' ')} cannot be removed or rewritten"
                    )
            self._validate_trial_run_references(connection, updated)
            cursor = connection.execute(
                "UPDATE benchmark_trials SET status=?, started_at=?, completed_at=?, trial_json=? "
                "WHERE trial_id=? AND status=?",
                self._trial_row_values(updated)[:4] + (trial_id, current.status.value),
            )
            if cursor.rowcount != 1:
                raise ApplicationStateError("benchmark trial state changed concurrently")

    def recover_interrupted_benchmark_trials(self) -> BenchmarkTrialRecoveryReport:
        """Leave PENDING trials recoverable; mark RUNNING outcomes unknown without rerunning."""

        pending_ids: list[str] = []
        unknown_ids: list[str] = []
        with self._immediate_transaction() as connection:
            rows = connection.execute(
                "SELECT * FROM benchmark_trials WHERE status IN (?, ?) ORDER BY created_at, trial_id",
                (BenchmarkTrialStatus.PENDING.value, BenchmarkTrialStatus.RUNNING.value),
            ).fetchall()
            for row in rows:
                trial = self._decode_benchmark_trial(connection, row)
                if trial.status is BenchmarkTrialStatus.PENDING:
                    pending_ids.append(trial.trial_id)
                    continue
                validate_benchmark_trial_transition(
                    BenchmarkTrialStatus.RUNNING,
                    BenchmarkTrialStatus.OUTCOME_UNKNOWN,
                )
                updated = trial.model_copy(update={
                    "status": BenchmarkTrialStatus.OUTCOME_UNKNOWN,
                    "completed_at": datetime.now(timezone.utc),
                    "failures": trial.failures + (BenchmarkDiagnostic(
                        code="execution_interrupted_outcome_unknown",
                        message="The process stopped while the trial was RUNNING; execution outcome is unknown and was not retried.",
                        severity=BenchmarkDiagnosticSeverity.ERROR,
                    ),),
                })
                validated = BenchmarkTrial.model_validate_json(updated.model_dump_json())
                cursor = connection.execute(
                    "UPDATE benchmark_trials SET status=?, completed_at=?, trial_json=? "
                    "WHERE trial_id=? AND status=?",
                    (
                        validated.status.value,
                        validated.completed_at.isoformat(),
                        canonical_benchmark_json(validated),
                        validated.trial_id,
                        BenchmarkTrialStatus.RUNNING.value,
                    ),
                )
                if cursor.rowcount != 1:
                    raise ApplicationStateError("interrupted trial changed concurrently")
                unknown_ids.append(validated.trial_id)
        return BenchmarkTrialRecoveryReport(
            recoverable_pending_trial_ids=tuple(pending_ids),
            outcome_unknown_trial_ids=tuple(unknown_ids),
        )

    def _validate_aggregate_references(
        self,
        connection: sqlite3.Connection,
        result: BenchmarkAggregationResult,
        *,
        verify_input_snapshot: bool = False,
    ) -> None:
        if tuple(sorted(result.selected_trial_ids)) != result.selected_trial_ids:
            raise BenchmarkAggregationIntegrityError("aggregate trial references are not deterministically ordered")
        plan_row = connection.execute(
            "SELECT plan_sha256, benchmark_id, benchmark_version, definition_sha256, "
            "experiment_id, status, plan_json FROM benchmark_plans WHERE plan_sha256=?",
            (result.plan_sha256,),
        ).fetchone()
        if plan_row is None:
            raise BenchmarkAggregationIntegrityError("aggregate references a missing plan")
        plan = self._decode_benchmark_plan(connection, plan_row)
        if (
            result.definition_reference != plan.definition_reference
            or result.experiment_id != plan.experiment_id
        ):
            raise BenchmarkAggregationIntegrityError("aggregate identity differs from its exact plan")
        request = BenchmarkAggregationRequest(
            plan_sha256=result.plan_sha256,
            scope=result.scope,
            trial_ids=(
                result.selected_trial_ids
                if result.scope is BenchmarkAggregationScope.EXPLICIT_TRIALS
                else ()
            ),
            configuration=result.configuration,
        )
        trials: dict[str, BenchmarkTrial] = {}
        for trial_id in result.selected_trial_ids:
            row = connection.execute(
                "SELECT * FROM benchmark_trials WHERE trial_id=?",
                (trial_id,),
            ).fetchone()
            if row is None:
                raise BenchmarkAggregationIntegrityError("aggregate references a missing trial")
            trial = self._decode_benchmark_trial(connection, row)
            if trial.plan_sha256 != result.plan_sha256 or trial.experiment_id != result.experiment_id:
                raise BenchmarkAggregationIntegrityError("aggregate trial belongs to a different plan")
            trials[trial_id] = trial
        if verify_input_snapshot:
            reports_by_trial: dict[str, EvaluationReport | None] = {}
            reconstructions_by_trial: dict[str, ReconstructionRunResult | None] = {}
            for trial_id, trial in trials.items():
                if trial.evaluation_run_id is not None:
                    row = connection.execute(
                        "SELECT report_json FROM evaluation_runs WHERE evaluation_id=?",
                        (trial.evaluation_run_id,),
                    ).fetchone()
                    if row is None:
                        raise BenchmarkAggregationIntegrityError("aggregate trial references a missing evaluation report")
                    try:
                        reports_by_trial[trial_id] = EvaluationReport.model_validate_json(row["report_json"])
                    except (ValidationError, ValueError, TypeError) as error:
                        raise BenchmarkAggregationIntegrityError("aggregate trial evaluation report is malformed") from error
                else:
                    reports_by_trial[trial_id] = None
                if trial.reconstruction_run_id is not None:
                    row = connection.execute(
                        "SELECT result_json FROM reconstruction_runs WHERE run_id=?",
                        (trial.reconstruction_run_id,),
                    ).fetchone()
                    if row is None:
                        raise BenchmarkAggregationIntegrityError("aggregate trial references a missing reconstruction result")
                    try:
                        reconstructions_by_trial[trial_id] = ReconstructionRunResult.model_validate_json(row["result_json"])
                    except (ValidationError, ValueError, TypeError) as error:
                        raise BenchmarkAggregationIntegrityError("aggregate trial reconstruction result is malformed") from error
                else:
                    reconstructions_by_trial[trial_id] = None
            inputs_sha256 = benchmark_aggregation_inputs_sha256(
                result.plan_sha256,
                tuple(trials.values()),
                reports_by_trial,
                reconstructions_by_trial,
            )
            if inputs_sha256 != result.inputs_sha256:
                raise BenchmarkAggregationIntegrityError("aggregate input digest differs from its persisted trial/run/report snapshot")
        if benchmark_aggregation_identity(
            request,
            result.selected_trial_ids,
            result.aggregation_version,
            result.inputs_sha256,
        ) != result.aggregation_id:
            raise BenchmarkAggregationIntegrityError("aggregate ID does not match its plan, scope, trials, and configuration")
        if tuple(item.trial_id for item in result.trial_eligibility) != result.selected_trial_ids:
            raise BenchmarkAggregationIntegrityError("aggregate eligibility omits or reorders selected trials")
        trial_eligibility = {item.trial_id: item for item in result.trial_eligibility}
        for trial_id, trial in trials.items():
            recorded = trial_eligibility[trial_id]
            variant = next((item for item in plan.variants if item.variant_id == trial.variant_id), None)
            if (
                (
                    verify_input_snapshot
                    and (
                        recorded.trial_status is not trial.status
                        or recorded.reconstruction_run_id != trial.reconstruction_run_id
                        or recorded.evaluation_run_id != trial.evaluation_run_id
                        or recorded.evaluation_report_sha256 != trial.evaluation_report_sha256
                        or recorded.artifact_references != trial.artifact_references
                        or recorded.diagnostics != trial.warnings + trial.failures
                        or recorded.provenance != tuple(
                            item for item in (
                                trial.provenance,
                                trial.execution_provenance,
                                trial.evaluation_provenance,
                            ) if item is not None
                        )
                    )
                )
                or
                recorded.dataset != trial.dataset
                or recorded.variant_id != trial.variant_id
                or recorded.model_identity != trial.effective_model_identity
                or variant is None
                or recorded.adapter_id != variant.adapter.adapter_id
                or recorded.adapter_version != variant.adapter.version
            ):
                raise BenchmarkAggregationIntegrityError("aggregate trial eligibility differs from its persisted trial")
        if any(item.trial_id not in trials for item in result.metric_eligibility):
            raise BenchmarkAggregationIntegrityError("metric eligibility references an unselected trial")
        metric_keys = tuple((item.trial_id, item.metric_id) for item in result.metric_eligibility)
        if len(set(metric_keys)) != len(metric_keys):
            raise BenchmarkAggregationIntegrityError("aggregate contains duplicate per-metric eligibility records")
        expected_metric_keys = {
            (trial_id, metric.specification.metric_id)
            for trial_id in result.selected_trial_ids
            for metric in plan.metrics
        }
        if set(metric_keys) != expected_metric_keys:
            raise BenchmarkAggregationIntegrityError("aggregate must classify every selected trial/metric pair")

        planned_variants = {item.variant_id: item for item in plan.variants}
        planned_metrics = {item.specification.metric_id: item for item in plan.metrics}
        for group in result.metric_groups:
            planned_metric = planned_metrics.get(group.metric_id)
            if planned_metric is None or group.metric_version != planned_metric.specification.definition_version:
                raise BenchmarkAggregationIntegrityError("aggregate group references an unplanned metric identity")
            if group.configuration != planned_metric.effective_configuration:
                raise BenchmarkAggregationIntegrityError("aggregate metric configuration differs from its plan")
            for source in group.sources:
                trial = trials.get(source.trial_id)
                if trial is None:
                    raise BenchmarkAggregationIntegrityError("aggregate source references an unselected trial")
                variant = planned_variants.get(trial.variant_id)
                if (
                    source.evaluation_id != trial_eligibility[source.trial_id].evaluation_run_id
                    or source.reconstruction_run_id != trial_eligibility[source.trial_id].reconstruction_run_id
                    or source.dataset != trial.dataset
                    or source.variant_id != trial.variant_id
                    or source.model_identity != trial.effective_model_identity
                    or source.evaluation_report_sha256 != trial_eligibility[source.trial_id].evaluation_report_sha256
                    or source.artifact_references != trial_eligibility[source.trial_id].artifact_references
                    or source.provenance != trial_eligibility[source.trial_id].provenance
                    or variant is None
                    or source.adapter_id != variant.adapter.adapter_id
                    or source.adapter_version != variant.adapter.version
                ):
                    raise BenchmarkAggregationIntegrityError("aggregate metric source differs from its persisted trial")
                eligibility = next(
                    (
                        item
                        for item in result.metric_eligibility
                        if item.trial_id == source.trial_id and item.metric_id == group.metric_id
                    ),
                    None,
                )
                if eligibility is None or eligibility.status is not MetricTrialEligibilityStatus.ELIGIBLE:
                    raise BenchmarkAggregationIntegrityError("aggregate includes an ineligible metric source")
                evaluation_row = connection.execute(
                    "SELECT evaluation_id, dataset_id, report_json FROM evaluation_runs WHERE evaluation_id=?",
                    (source.evaluation_id,),
                ).fetchone()
                if evaluation_row is None:
                    raise BenchmarkAggregationIntegrityError("aggregate source references a missing evaluation report")
                try:
                    report = EvaluationReport.model_validate_json(evaluation_row["report_json"])
                except (ValidationError, ValueError, TypeError) as error:
                    raise BenchmarkAggregationIntegrityError("aggregate source evaluation report is malformed") from error
                report_digest = sha256(canonical_benchmark_json(report).encode("utf-8")).hexdigest()
                metric_result = next(
                    (item for item in report.metric_report.results if item.metric_id == group.metric_id),
                    None,
                )
                if (
                    evaluation_row["dataset_id"] != source.dataset.dataset_id
                    or report.evaluation_id != source.evaluation_id
                    or report.request.reconstruction_run_id != source.reconstruction_run_id
                    or report_digest != source.evaluation_report_sha256
                    or metric_result is None
                    or metric_result.status is not MetricStatus.SUCCESS
                    or metric_result.metric_version != group.metric_version
                ):
                    raise BenchmarkAggregationIntegrityError("aggregate metric source differs from its persisted evaluation report")
            basis = group.comparability_basis
            if basis is not None and (
                basis.metric_id != group.metric_id
                or basis.metric_definition_version != group.metric_version
                or basis.configuration != group.configuration
            ):
                raise BenchmarkAggregationIntegrityError("aggregate comparability basis differs from its metric group")

    def record_benchmark_aggregate(self, result: BenchmarkAggregationResult) -> str:
        if benchmark_aggregation_result_sha256(result) != result.result_sha256:
            raise BenchmarkAggregationIntegrityError("aggregate result digest does not match its content")
        serialized = canonical_benchmark_json(result)
        payload_digest = sha256(serialized.encode("utf-8")).hexdigest()
        with self._immediate_transaction() as connection:
            self._validate_aggregate_references(
                connection,
                result,
                verify_input_snapshot=True,
            )
            trials: dict[str, BenchmarkTrial] = {}
            reports_by_trial: dict[str, EvaluationReport | None] = {}
            reconstructions_by_trial: dict[str, ReconstructionRunResult | None] = {}
            for trial_id in result.selected_trial_ids:
                trial_row = connection.execute(
                    "SELECT * FROM benchmark_trials WHERE trial_id=?", (trial_id,)
                ).fetchone()
                trial = self._decode_benchmark_trial(connection, trial_row)
                trials[trial_id] = trial
                if trial.evaluation_run_id is not None:
                    report_row = connection.execute(
                        "SELECT report_json FROM evaluation_runs WHERE evaluation_id=?",
                        (trial.evaluation_run_id,),
                    ).fetchone()
                    reports_by_trial[trial_id] = EvaluationReport.model_validate_json(report_row["report_json"])
                else:
                    reports_by_trial[trial_id] = None
                if trial.reconstruction_run_id is not None:
                    reconstruction_row = connection.execute(
                        "SELECT result_json FROM reconstruction_runs WHERE run_id=?",
                        (trial.reconstruction_run_id,),
                    ).fetchone()
                    reconstructions_by_trial[trial_id] = ReconstructionRunResult.model_validate_json(
                        reconstruction_row["result_json"]
                    )
                else:
                    reconstructions_by_trial[trial_id] = None
            snapshot_json = benchmark_aggregation_input_snapshot(
                result.plan_sha256,
                tuple(trials.values()),
                reports_by_trial,
                reconstructions_by_trial,
            )
            snapshot_digest = sha256(snapshot_json.encode("utf-8")).hexdigest()
            existing = connection.execute(
                "SELECT * FROM benchmark_aggregates WHERE aggregation_id=?",
                (result.aggregation_id,),
            ).fetchone()
            if existing is not None:
                stored = self._decode_benchmark_aggregate(connection, existing)
                if stored.result_sha256 == result.result_sha256:
                    return stored.aggregation_id
                raise BenchmarkAggregationConflictError(
                    "aggregate identity already exists with different content"
                )
            try:
                connection.execute(
                    "INSERT INTO benchmark_aggregates "
                    "(aggregation_id, plan_sha256, benchmark_id, benchmark_version, definition_sha256, "
                    "experiment_id, schema_version, created_at, result_sha256, payload_sha256, aggregate_json, "
                    "snapshot_json, snapshot_sha256) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        result.aggregation_id,
                        result.plan_sha256,
                        result.definition_reference.benchmark_id,
                        result.definition_reference.version,
                        result.definition_reference.definition_sha256,
                        result.experiment_id,
                        result.schema_version,
                        result.created_at.isoformat(),
                        result.result_sha256,
                        payload_digest,
                        serialized,
                        snapshot_json,
                        snapshot_digest,
                    ),
                )
            except sqlite3.IntegrityError as error:
                raise BenchmarkAggregationConflictError("aggregate identity already exists") from error
        return result.aggregation_id

    def _decode_benchmark_aggregate(
        self,
        connection: sqlite3.Connection,
        row: sqlite3.Row,
    ) -> BenchmarkAggregationResult:
        serialized = row["aggregate_json"]
        if sha256(serialized.encode("utf-8")).hexdigest() != row["payload_sha256"]:
            raise BenchmarkAggregationIntegrityError("stored aggregate payload digest does not match")
        try:
            result = BenchmarkAggregationResult.model_validate_json(serialized)
        except (ValidationError, ValueError, TypeError) as error:
            raise BenchmarkAggregationIntegrityError("stored aggregate payload is malformed") from error
        if canonical_benchmark_json(result) != serialized:
            raise BenchmarkAggregationIntegrityError("stored aggregate payload is not canonical")
        snapshot_json = row["snapshot_json"] if "snapshot_json" in row.keys() else None
        snapshot_digest = row["snapshot_sha256"] if "snapshot_sha256" in row.keys() else None
        if snapshot_json is not None or snapshot_digest is not None:
            if snapshot_json is None or snapshot_digest is None:
                raise BenchmarkAggregationIntegrityError("aggregate snapshot is incomplete")
            if sha256(snapshot_json.encode("utf-8")).hexdigest() != snapshot_digest:
                raise BenchmarkAggregationIntegrityError("aggregate snapshot digest does not match its payload")
            try:
                snapshot = json.loads(snapshot_json)
            except (json.JSONDecodeError, TypeError) as error:
                raise BenchmarkAggregationIntegrityError("aggregate snapshot is malformed") from error
            if not isinstance(snapshot, dict) or snapshot.get("snapshot_version") != "1.0":
                raise BenchmarkAggregationIntegrityError("aggregate snapshot is malformed or unsupported")
            canonical_snapshot = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
            if canonical_snapshot != snapshot_json:
                raise BenchmarkAggregationIntegrityError("aggregate snapshot is not canonical")
        if (
            result.aggregation_id != row["aggregation_id"]
            or result.plan_sha256 != row["plan_sha256"]
            or result.definition_reference.benchmark_id != row["benchmark_id"]
            or result.definition_reference.version != row["benchmark_version"]
            or result.definition_reference.definition_sha256 != row["definition_sha256"]
            or result.experiment_id != row["experiment_id"]
            or result.schema_version != row["schema_version"]
            or result.created_at.isoformat() != row["created_at"]
            or result.result_sha256 != row["result_sha256"]
        ):
            raise BenchmarkAggregationIntegrityError("aggregate index columns disagree with its payload")
        self._validate_aggregate_references(connection, result)
        return result

    def get_benchmark_aggregate(self, aggregation_id: str) -> BenchmarkAggregationResult | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM benchmark_aggregates WHERE aggregation_id=?",
                (aggregation_id,),
            ).fetchone()
            return None if row is None else self._decode_benchmark_aggregate(connection, row)

    def list_benchmark_aggregates_for_experiment(
        self,
        experiment_id: str,
    ) -> tuple[BenchmarkAggregationResult, ...]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM benchmark_aggregates WHERE experiment_id=? "
                "ORDER BY created_at, aggregation_id",
                (experiment_id,),
            ).fetchall()
            return tuple(self._decode_benchmark_aggregate(connection, row) for row in rows)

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

    @staticmethod
    def _decode_evaluation_report(serialized: str) -> dict[str, object]:
        report = EvaluationReport.model_validate_json(serialized)
        return report.model_dump(mode="json")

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
            "report": self._decode_evaluation_report(row["report_json"]),
        }

    def get_evaluation_report(self, evaluation_id: str) -> EvaluationReport | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT evaluation_id, dataset_id, report_json FROM evaluation_runs WHERE evaluation_id=?",
                (evaluation_id,),
            ).fetchone()
        if row is None:
            return None
        try:
            report = EvaluationReport.model_validate_json(row["report_json"])
        except (ValidationError, ValueError, TypeError) as error:
            raise ApplicationStateError("stored evaluation report is malformed") from error
        if (
            report.evaluation_id != row["evaluation_id"]
            or report.request.dataset_id != row["dataset_id"]
        ):
            raise ApplicationStateError("evaluation report identity differs from its stored index")
        return report

    def get_reconstruction_result(self, run_id: str) -> ReconstructionRunResult | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT run_id, dataset_id, result_json FROM reconstruction_runs WHERE run_id=?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        try:
            result = ReconstructionRunResult.model_validate_json(row["result_json"])
        except (ValidationError, ValueError, TypeError) as error:
            raise ApplicationStateError("stored reconstruction result is malformed") from error
        if result.dataset_id != row["dataset_id"]:
            raise ApplicationStateError("reconstruction result identity differs from its stored index")
        return result

    def list_evaluations(
        self,
        *,
        dataset_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, object]]:
        if limit < 1 or offset < 0:
            raise ValueError("evaluation pagination values are invalid")
        where = " WHERE dataset_id=?" if dataset_id is not None else ""
        parameters: tuple[object, ...] = (dataset_id, limit, offset) if dataset_id is not None else (limit, offset)
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT evaluation_id, dataset_id, created_at, status, report_json "
                "FROM evaluation_runs" + where + " ORDER BY created_at, evaluation_id LIMIT ? OFFSET ?",
                parameters,
            ).fetchall()
        return [
            {
                "evaluation_id": row["evaluation_id"],
                "dataset_id": row["dataset_id"],
                "created_at": row["created_at"],
                "status": row["status"],
                "report": self._decode_evaluation_report(row["report_json"]),
            }
            for row in rows
        ]

    def count_evaluations(self, *, dataset_id: str | None = None) -> int:
        with self._connection() as connection:
            if dataset_id is None:
                return connection.execute("SELECT COUNT(*) FROM evaluation_runs").fetchone()[0]
            return connection.execute(
                "SELECT COUNT(*) FROM evaluation_runs WHERE dataset_id=?", (dataset_id,)
            ).fetchone()[0]

    def list_evaluations_for_dataset(self, dataset_id: str) -> list[dict[str, object]]:
        total = self.count_evaluations(dataset_id=dataset_id)
        return self.list_evaluations(dataset_id=dataset_id, limit=max(total, 1), offset=0)

    def list_benchmark_trials(self, *, limit: int = 100, offset: int = 0) -> tuple[BenchmarkTrial, ...]:
        if limit < 1 or offset < 0:
            raise ValueError("trial pagination values are invalid")
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM benchmark_trials ORDER BY created_at, trial_id LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            return tuple(self._decode_benchmark_trial(connection, row) for row in rows)

    def count_benchmark_trials(self) -> int:
        with self._connection() as connection:
            return connection.execute("SELECT COUNT(*) FROM benchmark_trials").fetchone()[0]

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
