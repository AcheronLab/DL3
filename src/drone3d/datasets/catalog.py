"""Transactional SQLite dataset catalog and metadata observation store."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
from typing import Iterator, Protocol
from uuid import uuid4
import hashlib

from .models import (
    CATALOG_SCHEMA_VERSION,
    DATASET_SCHEMA_VERSION,
    CatalogStatistics,
    DatasetImportMetadata,
    DatasetMetadata,
    DatasetSource,
    DatasetStatistics,
    DatasetStatus,
    DatasetSummary,
    DatasetUpdate,
    ObservationKind,
    StoredObservation,
    ValidationStatus,
)
from .payloads import LocalPayloadStore, UnsafePayloadPathError


class DatasetError(Exception):
    """Base exception for dataset catalog operations."""


class DatasetNotFoundError(DatasetError):
    """The requested dataset is not present or is soft-deleted."""


class DatasetConflictError(DatasetError):
    """An identifier or operation conflicts with existing dataset state."""


class DatasetSchemaError(DatasetError):
    """The catalog schema is unknown or requires an explicit migration."""


class DatasetStorageError(DatasetError):
    """A transactional SQLite operation failed."""


class DatasetImportRevisionError(DatasetError):
    """An exact import revision is missing or cannot be proven consistent."""


class DatasetImportNotFoundError(DatasetImportRevisionError):
    """The requested dataset import identity is not registered."""


class DatasetImportMembershipUnavailableError(DatasetImportRevisionError):
    """Historical observations have no provable import membership."""


class DatasetImportIntegrityError(DatasetImportRevisionError):
    """Import membership or content fingerprint is inconsistent."""


class ObservationStore(Protocol):
    """Read interface for observation backends, including future columnar stores."""

    def list_observations(
        self, dataset_id: str, kind: ObservationKind | None = None
    ) -> tuple[StoredObservation, ...]: ...

    def get_dataset_statistics(self, dataset_id: str) -> DatasetStatistics: ...


class DatasetStore:
    """SQLite catalog with immutable local payload storage.

    The database owns dataset metadata, import records, observation metadata,
    and payload references. Original bytes are stored separately on disk.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.datasets_root = self.root / "datasets"
        self.staging_root = self.root / ".staging"
        for directory in (self.datasets_root, self.staging_root):
            if directory.is_symlink():
                raise UnsafePayloadPathError(f"storage directory cannot be a symlink: {directory}")
            directory.mkdir(exist_ok=True)
        self._validate_storage_roots()
        self.database_path = self.root / "catalog.sqlite3"
        if self.database_path.is_symlink():
            raise UnsafePayloadPathError("catalog database cannot be a symlink")
        self.payload_store = LocalPayloadStore(self.root)
        self._initialize_catalog()
        self.recover()

    @staticmethod
    def _utc_now() -> datetime:
        return datetime.now(timezone.utc)

    @staticmethod
    def _encode_datetime(value: datetime) -> str:
        return value.astimezone(timezone.utc).isoformat(timespec="microseconds")

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def _validate_storage_roots(self) -> None:
        if self.root.is_symlink() or self.root.resolve(strict=True) != self.root:
            raise UnsafePayloadPathError("storage root cannot be a symlink")
        for directory in (self.datasets_root, self.staging_root):
            if directory.is_symlink():
                raise UnsafePayloadPathError(f"storage directory cannot be a symlink: {directory}")
            try:
                directory.resolve(strict=True).relative_to(self.root)
            except ValueError as error:
                raise UnsafePayloadPathError(
                    f"storage directory escapes the storage root: {directory}"
                ) from error

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except sqlite3.Error as error:
            connection.rollback()
            raise DatasetStorageError(f"catalog transaction failed: {error}") from error
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @contextmanager
    def _reader(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
        finally:
            connection.close()

    def _initialize_catalog(self) -> None:
        connection = self._connect()
        try:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version > CATALOG_SCHEMA_VERSION:
                raise DatasetSchemaError(
                    f"catalog schema {version} is newer than supported schema "
                    f"{CATALOG_SCHEMA_VERSION}"
                )
            if version == 0:
                existing_tables = connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' "
                    "AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
                if existing_tables:
                    raise DatasetSchemaError(
                        "unversioned catalog contains tables; refusing implicit migration"
                    )
                connection.execute("PRAGMA journal_mode = WAL")
                connection.execute("BEGIN EXCLUSIVE")
                for statement in _SCHEMA_STATEMENTS:
                    connection.execute(statement)
                connection.execute(f"PRAGMA user_version = {CATALOG_SCHEMA_VERSION}")
                connection.commit()
            elif version == 1:
                connection.execute("BEGIN EXCLUSIVE")
                self._create_import_membership_table(connection)
                connection.execute(f"PRAGMA user_version = {CATALOG_SCHEMA_VERSION}")
                connection.commit()
                self._validate_schema(connection)
            elif version != CATALOG_SCHEMA_VERSION:
                raise DatasetSchemaError(
                    f"no migration is available from catalog schema {version}"
                )
            else:
                self._validate_schema(connection)
                connection.execute("PRAGMA journal_mode = WAL")
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _validate_schema(connection: sqlite3.Connection) -> None:
        existing = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        required_columns = {
            "datasets": {
                "dataset_id", "name", "description", "schema_version", "created_at",
                "modified_at", "source_json", "status", "validation_status", "metadata_json",
            },
            "payloads": {
                "dataset_id", "sha256", "storage_path", "size_bytes", "media_type", "file_format",
            },
            "observations": {
                "dataset_id", "kind", "observation_id", "record_json", "payload_sha256",
                "source_path", "created_at",
            },
            "imports": {
                "dataset_id", "import_id", "format_version", "observation_count",
                "payload_count", "source_json", "created_at",
            },
            "import_observations": {
                "dataset_id", "import_id", "kind", "observation_id",
            },
        }
        if not set(required_columns).issubset(existing):
            raise DatasetSchemaError("catalog is missing tables required by its schema version")
        for table, columns in required_columns.items():
            actual_columns = {
                row["name"] for row in connection.execute(f"PRAGMA table_info({table})")
            }
            if not columns.issubset(actual_columns):
                raise DatasetSchemaError(
                    f"catalog table {table} is incompatible with its schema version"
                )

    def create_dataset(
        self,
        name: str,
        *,
        description: str | None = None,
        dataset_id: str | None = None,
        source: DatasetSource | None = None,
        metadata: dict[str, str | int | float | bool | None] | None = None,
    ) -> DatasetMetadata:
        identifier = dataset_id or uuid4().hex
        now = self._utc_now()
        record = DatasetMetadata(
            dataset_id=identifier,
            name=name,
            description=description,
            schema_version=DATASET_SCHEMA_VERSION,
            created_at=now,
            modified_at=now,
            source=source,
            metadata=metadata or {},
        )
        self._validate_storage_roots()
        dataset_directory = self.datasets_root / record.dataset_id
        if dataset_directory.exists() or dataset_directory.is_symlink():
            raise DatasetConflictError(f"dataset storage already exists: {record.dataset_id}")
        try:
            dataset_directory.mkdir()
            (dataset_directory / "payloads").mkdir()
            with self._transaction() as connection:
                connection.execute(
                    "INSERT INTO datasets (dataset_id, name, description, schema_version, "
                    "created_at, modified_at, source_json, status, validation_status, metadata_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    self._dataset_parameters(record),
                )
        except Exception:
            if dataset_directory.is_dir() and not dataset_directory.is_symlink():
                shutil.rmtree(dataset_directory)
            raise
        return record

    @staticmethod
    def _dataset_parameters(record: DatasetMetadata) -> tuple[object, ...]:
        return (
            record.dataset_id,
            record.name,
            record.description,
            record.schema_version,
            DatasetStore._encode_datetime(record.created_at),
            DatasetStore._encode_datetime(record.modified_at),
            record.source.model_dump_json() if record.source is not None else None,
            record.status.value,
            record.validation_status.value,
            json.dumps(record.metadata, sort_keys=True, separators=(",", ":"), allow_nan=False),
        )

    @staticmethod
    def _row_to_dataset(row: sqlite3.Row) -> DatasetMetadata:
        source_json = row["source_json"]
        return DatasetMetadata(
            dataset_id=row["dataset_id"],
            name=row["name"],
            description=row["description"],
            schema_version=row["schema_version"],
            created_at=datetime.fromisoformat(row["created_at"]),
            modified_at=datetime.fromisoformat(row["modified_at"]),
            source=DatasetSource.model_validate_json(source_json) if source_json else None,
            status=DatasetStatus(row["status"]),
            validation_status=ValidationStatus(row["validation_status"]),
            metadata=json.loads(row["metadata_json"]),
        )

    @staticmethod
    def _select_dataset(connection: sqlite3.Connection, dataset_id: str) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,)
        ).fetchone()
        if row is None:
            raise DatasetNotFoundError(f"dataset not found: {dataset_id}")
        return row

    def get_dataset(
        self, dataset_id: str, *, include_deleted: bool = False
    ) -> DatasetMetadata:
        with self._reader() as connection:
            row = self._select_dataset(connection, dataset_id)
        if row["status"] == DatasetStatus.DELETED.value and not include_deleted:
            raise DatasetNotFoundError(f"dataset is deleted: {dataset_id}")
        return self._row_to_dataset(row)

    def update_dataset(self, dataset_id: str, update: DatasetUpdate) -> DatasetMetadata:
        with self._transaction() as connection:
            current = self._row_to_dataset(self._select_dataset(connection, dataset_id))
            if current.status is DatasetStatus.DELETED:
                raise DatasetNotFoundError(f"dataset is deleted: {dataset_id}")
            values = {
                "dataset_id": current.dataset_id,
                "name": current.name,
                "description": current.description,
                "schema_version": current.schema_version,
                "created_at": current.created_at,
                "modified_at": self._utc_now(),
                "source": current.source,
                "status": current.status,
                "validation_status": current.validation_status,
                "metadata": current.metadata,
            }
            for field_name in update.model_fields_set:
                value = getattr(update, field_name)
                if field_name == "metadata" and value is None:
                    value = {}
                values[field_name] = value
            updated = DatasetMetadata(**values)
            parameters = self._dataset_parameters(updated)
            connection.execute(
                "UPDATE datasets SET name=?, description=?, schema_version=?, modified_at=?, "
                "source_json=?, status=?, validation_status=?, metadata_json=? WHERE dataset_id=?",
                (
                    parameters[1],
                    parameters[2],
                    parameters[3],
                    parameters[5],
                    parameters[6],
                    parameters[7],
                    parameters[8],
                    parameters[9],
                    dataset_id,
                ),
            )
        return updated

    def set_dataset_status(self, dataset_id: str, status: DatasetStatus) -> DatasetMetadata:
        if status is DatasetStatus.DELETED:
            raise ValueError("use delete_dataset(confirm=True) for soft deletion")
        with self._transaction() as connection:
            current = self._row_to_dataset(self._select_dataset(connection, dataset_id))
            if current.status is DatasetStatus.DELETED:
                raise DatasetNotFoundError(f"dataset is deleted: {dataset_id}")
            updated = current.model_copy(update={"status": status, "modified_at": self._utc_now()})
            self._write_dataset(connection, updated)
        return updated

    def delete_dataset(self, dataset_id: str, *, confirm: bool) -> DatasetMetadata:
        """Soft-delete catalog visibility; preserve all observations and payload bytes."""
        if confirm is not True:
            raise ValueError("dataset deletion requires confirm=True")
        with self._transaction() as connection:
            current = self._row_to_dataset(self._select_dataset(connection, dataset_id))
            if current.status is DatasetStatus.DELETED:
                return current
            updated = current.model_copy(
                update={
                    "status": DatasetStatus.DELETED,
                    "modified_at": self._utc_now(),
                }
            )
            self._write_dataset(connection, updated)
        return updated

    def restore_dataset(self, dataset_id: str) -> DatasetMetadata:
        with self._transaction() as connection:
            current = self._row_to_dataset(self._select_dataset(connection, dataset_id))
            if current.status is not DatasetStatus.DELETED:
                return current
            updated = current.model_copy(
                update={"status": DatasetStatus.ACTIVE, "modified_at": self._utc_now()}
            )
            self._write_dataset(connection, updated)
        return updated

    @staticmethod
    def _write_dataset(connection: sqlite3.Connection, record: DatasetMetadata) -> None:
        parameters = DatasetStore._dataset_parameters(record)
        connection.execute(
            "UPDATE datasets SET name=?, description=?, schema_version=?, created_at=?, modified_at=?, "
            "source_json=?, status=?, validation_status=?, metadata_json=? WHERE dataset_id=?",
            (
                parameters[1],
                parameters[2],
                parameters[3],
                parameters[4],
                parameters[5],
                parameters[6],
                parameters[7],
                parameters[8],
                parameters[9],
                record.dataset_id,
            ),
        )

    def list_datasets(self, *, include_deleted: bool = False) -> tuple[DatasetMetadata, ...]:
        query = "SELECT * FROM datasets"
        if not include_deleted:
            query += " WHERE status != ?"
            parameters: tuple[object, ...] = (DatasetStatus.DELETED.value,)
        else:
            parameters = ()
        query += " ORDER BY created_at, dataset_id"
        with self._reader() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return tuple(self._row_to_dataset(row) for row in rows)

    def get_dataset_statistics(self, dataset_id: str) -> DatasetStatistics:
        self.get_dataset(dataset_id, include_deleted=True)
        with self._reader() as connection:
            counts = {
                row["kind"]: row["count"]
                for row in connection.execute(
                    "SELECT kind, COUNT(*) AS count FROM observations "
                    "WHERE dataset_id=? GROUP BY kind",
                    (dataset_id,),
                ).fetchall()
            }
            payload_row = connection.execute(
                "SELECT COUNT(*) AS count, COALESCE(SUM(size_bytes), 0) AS bytes "
                "FROM payloads WHERE dataset_id=?",
                (dataset_id,),
            ).fetchone()
        return DatasetStatistics(
            dataset_id=dataset_id,
            observation_counts=counts,
            payload_count=payload_row["count"],
            payload_bytes=payload_row["bytes"],
        )

    def get_dataset_summary(self, dataset_id: str) -> DatasetSummary:
        return DatasetSummary(
            dataset=self.get_dataset(dataset_id),
            statistics=self.get_dataset_statistics(dataset_id),
        )

    def list_imports_for_dataset(self, dataset_id: str) -> tuple[DatasetImportMetadata, ...]:
        self.get_dataset(dataset_id, include_deleted=True)
        with self._reader() as connection:
            rows = connection.execute(
                "SELECT dataset_id, import_id, format_version, observation_count, "
                "payload_count, created_at FROM imports WHERE dataset_id=? "
                "ORDER BY created_at, import_id",
                (dataset_id,),
            ).fetchall()
        return tuple(
            DatasetImportMetadata(
                dataset_id=row["dataset_id"],
                import_id=row["import_id"],
                format_version=row["format_version"],
                observation_count=row["observation_count"],
                payload_count=row["payload_count"],
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in rows
        )

    def get_import(
        self,
        dataset_id: str,
        import_id: str,
    ) -> DatasetImportMetadata | None:
        return next(
            (
                record
                for record in self.list_imports_for_dataset(dataset_id)
                if record.import_id == import_id
            ),
            None,
        )

    def validate_import_revision(
        self,
        dataset_id: str,
        import_id: str,
        *,
        verify_payloads: bool = False,
    ) -> DatasetImportMetadata:
        """Verify exact membership and recompute the immutable import fingerprint."""
        with self._reader() as connection:
            import_row = connection.execute(
                "SELECT dataset_id, import_id, format_version, observation_count, "
                "payload_count, source_json, created_at FROM imports "
                "WHERE dataset_id=? AND import_id=?",
                (dataset_id, import_id),
            ).fetchone()
            if import_row is None:
                raise DatasetImportNotFoundError(
                    f"dataset import revision was not found: {dataset_id}:{import_id}"
                )
            rows = connection.execute(
                "SELECT o.kind, o.observation_id, o.record_json, o.payload_sha256, o.source_path "
                "FROM import_observations AS m JOIN observations AS o "
                "ON o.dataset_id=m.dataset_id AND o.kind=m.kind "
                "AND o.observation_id=m.observation_id "
                "WHERE m.dataset_id=? AND m.import_id=? ORDER BY o.kind, o.observation_id",
                (dataset_id, import_id),
            ).fetchall()
        if not rows:
            raise DatasetImportMembershipUnavailableError(
                f"dataset import revision has no provable observation membership: {dataset_id}:{import_id}"
            )
        if len(rows) != import_row["observation_count"]:
            raise DatasetImportIntegrityError(
                f"dataset import membership count differs from its manifest: {dataset_id}:{import_id}"
            )
        material = {
            "format": "drone3d.dataset",
            "format_version": import_row["format_version"],
            "source": json.loads(import_row["source_json"]) if import_row["source_json"] else None,
            "observations": [
                {
                    "kind": row["kind"],
                    "observation_id": row["observation_id"],
                    "record": json.loads(row["record_json"]),
                    "source_path": row["source_path"],
                    "payload_sha256": row["payload_sha256"],
                }
                for row in rows
            ],
        }
        serialized = json.dumps(
            material,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        if hashlib.sha256(serialized.encode("utf-8")).hexdigest() != import_id:
            raise DatasetImportIntegrityError(
                f"dataset import fingerprint differs from its persisted membership: {dataset_id}:{import_id}"
            )
        if verify_payloads:
            for row in rows:
                if row["payload_sha256"] is None:
                    continue
                payload = self.get_payload_metadata(dataset_id, row["payload_sha256"])
                if payload is None or not self.payload_store.verify(
                    dataset_id,
                    payload["storage_path"],
                    row["payload_sha256"],
                    payload["size_bytes"],
                ):
                    raise DatasetImportIntegrityError(
                        f"dataset import payload is missing or corrupt: {row['payload_sha256']}"
                    )
        return DatasetImportMetadata(
            dataset_id=dataset_id,
            import_id=import_id,
            format_version=import_row["format_version"],
            observation_count=import_row["observation_count"],
            payload_count=import_row["payload_count"],
            created_at=datetime.fromisoformat(import_row["created_at"]),
        )

    def get_payload_metadata(self, dataset_id: str, sha256: str) -> sqlite3.Row | None:
        with self._reader() as connection:
            return connection.execute(
                "SELECT storage_path, size_bytes FROM payloads WHERE dataset_id=? AND sha256=?",
                (dataset_id, sha256),
            ).fetchone()

    @staticmethod
    def _create_import_membership_table(connection: sqlite3.Connection) -> None:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS import_observations ("
            "dataset_id TEXT NOT NULL, import_id TEXT NOT NULL, kind TEXT NOT NULL, "
            "observation_id TEXT NOT NULL, "
            "PRIMARY KEY(dataset_id, import_id, kind, observation_id), "
            "FOREIGN KEY(dataset_id, import_id) REFERENCES imports(dataset_id, import_id), "
            "FOREIGN KEY(dataset_id, kind, observation_id) "
            "REFERENCES observations(dataset_id, kind, observation_id) ON UPDATE CASCADE)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS import_observations_by_observation_idx "
            "ON import_observations(dataset_id, kind, observation_id, import_id)"
        )

    def get_catalog_statistics(self) -> CatalogStatistics:
        with self._reader() as connection:
            dataset_counts = {
                row["status"]: row["count"]
                for row in connection.execute(
                    "SELECT status, COUNT(*) AS count FROM datasets GROUP BY status"
                ).fetchall()
            }
            totals = connection.execute(
                "SELECT (SELECT COUNT(*) FROM datasets) AS datasets, "
                "(SELECT COUNT(*) FROM observations) AS observations, "
                "(SELECT COUNT(*) FROM payloads) AS payloads, "
                "(SELECT COALESCE(SUM(size_bytes), 0) FROM payloads) AS bytes"
            ).fetchone()
        return CatalogStatistics(
            dataset_count=totals["datasets"],
            active_dataset_count=dataset_counts.get(DatasetStatus.ACTIVE.value, 0),
            archived_dataset_count=dataset_counts.get(DatasetStatus.ARCHIVED.value, 0),
            deleted_dataset_count=dataset_counts.get(DatasetStatus.DELETED.value, 0),
            observation_count=totals["observations"],
            payload_count=totals["payloads"],
            payload_bytes=totals["bytes"],
        )

    def list_observations(
        self, dataset_id: str, kind: ObservationKind | None = None
    ) -> tuple[StoredObservation, ...]:
        self.get_dataset(dataset_id)
        query = "SELECT * FROM observations WHERE dataset_id=?"
        parameters: tuple[object, ...] = (dataset_id,)
        if kind is not None:
            query += " AND kind=?"
            parameters += (kind.value,)
        query += " ORDER BY kind, observation_id"
        with self._reader() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return tuple(
            StoredObservation(
                dataset_id=row["dataset_id"],
                kind=ObservationKind(row["kind"]),
                observation_id=row["observation_id"],
                record=json.loads(row["record_json"]),
                payload_sha256=row["payload_sha256"],
                source_path=row["source_path"],
            )
            for row in rows
        )

    def _set_validation_status(
        self, connection: sqlite3.Connection, dataset_id: str, status: ValidationStatus
    ) -> None:
        current = self._row_to_dataset(self._select_dataset(connection, dataset_id))
        updated = current.model_copy(
            update={"validation_status": status, "modified_at": self._utc_now()}
        )
        self._write_dataset(connection, updated)

    def import_package(self, dataset_id: str, package_root: str | Path):
        """Validate and import a local versioned interchange package."""
        from .ingestion import import_package

        return import_package(self, dataset_id, Path(package_root))

    def verify_integrity(self, dataset_id: str):
        from .integrity import verify_integrity

        return verify_integrity(self, dataset_id)

    def check_consistency(self, dataset_id: str):
        from .integrity import check_consistency

        return check_consistency(self, dataset_id)

    def recover(self) -> None:
        """Remove interrupted staging data and unregistered content-addressed blobs."""
        self._validate_storage_roots()
        with self._transaction() as connection:
            for child in self.staging_root.iterdir():
                if child.is_dir() and not child.is_symlink():
                    self.payload_store.remove_stage(child)
                else:
                    child.unlink(missing_ok=True)

            dataset_rows = connection.execute(
                "SELECT dataset_id, sha256, storage_path FROM payloads"
            ).fetchall()
            known_payloads = {
                (row["dataset_id"], row["storage_path"]) for row in dataset_rows
            }
            known_datasets = {
                row["dataset_id"]
                for row in connection.execute("SELECT dataset_id FROM datasets").fetchall()
            }
            for dataset_directory in self.datasets_root.iterdir():
                if dataset_directory.is_symlink():
                    raise UnsafePayloadPathError("dataset storage contains an unexpected symlink")
                if not dataset_directory.is_dir():
                    continue
                if dataset_directory.name not in known_datasets:
                    try:
                        dataset_directory.rmdir()
                    except OSError:
                        continue
                    continue
                payload_root = dataset_directory / "payloads"
                if payload_root.is_symlink():
                    raise UnsafePayloadPathError("payload storage contains an unexpected symlink")
                if not payload_root.exists():
                    continue
                if not payload_root.is_dir():
                    raise UnsafePayloadPathError("payload storage path must be a directory")
                payload_directories: list[Path] = []
                pending_directories = [payload_root]
                while pending_directories:
                    current_directory = pending_directories.pop()
                    with os.scandir(current_directory) as entries:
                        for entry in entries:
                            candidate = Path(entry.path)
                            if entry.is_symlink():
                                raise UnsafePayloadPathError(
                                    "payload storage contains an unexpected symlink"
                                )
                            if entry.is_dir(follow_symlinks=False):
                                payload_directories.append(candidate)
                                pending_directories.append(candidate)
                            elif entry.is_file(follow_symlinks=False):
                                relative = candidate.relative_to(self.root).as_posix()
                                parts = candidate.relative_to(payload_root).parts
                                is_content_addressed_blob = (
                                    len(parts) == 3
                                    and parts[0] == "sha256"
                                    and len(parts[1]) == 2
                                    and all(character in "0123456789abcdef" for character in parts[1])
                                    and len(parts[2]) == 64
                                    and all(character in "0123456789abcdef" for character in parts[2])
                                    and parts[1] == parts[2][:2]
                                )
                                if (
                                    is_content_addressed_blob
                                    and (dataset_directory.name, relative) not in known_payloads
                                ):
                                    candidate.unlink()
                for directory in sorted(
                    payload_directories,
                    key=lambda path: len(path.parts),
                    reverse=True,
                ):
                    parts = directory.relative_to(payload_root).parts
                    is_managed_directory = parts == ("sha256",) or (
                        len(parts) == 2
                        and parts[0] == "sha256"
                        and len(parts[1]) == 2
                        and all(character in "0123456789abcdef" for character in parts[1])
                    )
                    if is_managed_directory:
                        try:
                            directory.rmdir()
                        except OSError:
                            continue


_SCHEMA_STATEMENTS = (
    "CREATE TABLE datasets ("
    "dataset_id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT, "
    "schema_version TEXT NOT NULL, created_at TEXT NOT NULL, modified_at TEXT NOT NULL, "
    "source_json TEXT, status TEXT NOT NULL CHECK(status IN ('active','archived','deleted')), "
    "validation_status TEXT NOT NULL CHECK(validation_status IN ('not_validated','valid','invalid')), "
    "metadata_json TEXT NOT NULL)",
    "CREATE TABLE payloads ("
    "dataset_id TEXT NOT NULL, sha256 TEXT NOT NULL, storage_path TEXT NOT NULL, "
    "size_bytes INTEGER NOT NULL CHECK(size_bytes >= 0), media_type TEXT NOT NULL, "
    "file_format TEXT NOT NULL, PRIMARY KEY(dataset_id, sha256), "
    "UNIQUE(storage_path), FOREIGN KEY(dataset_id) REFERENCES datasets(dataset_id))",
    "CREATE TABLE observations ("
    "dataset_id TEXT NOT NULL, kind TEXT NOT NULL, observation_id TEXT NOT NULL, "
    "record_json TEXT NOT NULL, payload_sha256 TEXT, source_path TEXT, created_at TEXT NOT NULL, "
    "PRIMARY KEY(dataset_id, kind, observation_id), "
    "FOREIGN KEY(dataset_id) REFERENCES datasets(dataset_id), "
    "FOREIGN KEY(dataset_id, payload_sha256) REFERENCES payloads(dataset_id, sha256))",
    "CREATE TABLE imports ("
    "dataset_id TEXT NOT NULL, import_id TEXT NOT NULL, format_version TEXT NOT NULL, "
    "observation_count INTEGER NOT NULL, payload_count INTEGER NOT NULL, source_json TEXT, "
    "created_at TEXT NOT NULL, "
    "PRIMARY KEY(dataset_id, import_id), "
    "FOREIGN KEY(dataset_id) REFERENCES datasets(dataset_id))",
    "CREATE TABLE import_observations ("
    "dataset_id TEXT NOT NULL, import_id TEXT NOT NULL, kind TEXT NOT NULL, "
    "observation_id TEXT NOT NULL, "
    "PRIMARY KEY(dataset_id, import_id, kind, observation_id), "
    "FOREIGN KEY(dataset_id, import_id) REFERENCES imports(dataset_id, import_id), "
    "FOREIGN KEY(dataset_id, kind, observation_id) "
    "REFERENCES observations(dataset_id, kind, observation_id) ON UPDATE CASCADE)",
    "CREATE INDEX observations_by_dataset_kind ON observations(dataset_id, kind)",
    "CREATE INDEX import_observations_by_observation_idx "
    "ON import_observations(dataset_id, kind, observation_id, import_id)",
)
