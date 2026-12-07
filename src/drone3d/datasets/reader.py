"""Read-only, streaming access to cataloged dataset observations."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import TYPE_CHECKING, Iterator, Sequence

from pydantic import ValidationError

from drone3d.contracts import (
    CameraCalibration,
    CameraPose,
    DronePose,
    ImageFrameMetadata,
    IMUSample,
    IMUSampleBatch,
    TelemetrySample,
)
from drone3d.contracts.base import ContractModel

from .catalog import DatasetStore
from .interchange import TransformImport
from .models import (
    CATALOG_SCHEMA_VERSION,
    DatasetMetadata,
    DatasetStatistics,
    DatasetStatus,
    ObservationKind,
)
from .payloads import UnsafePayloadPathError

if TYPE_CHECKING:
    from .temporal import TemporalQuery, TimedObservation


class DatasetReadError(Exception):
    """Base error for dataset reader operations."""


class DatasetNotFound(DatasetReadError):
    """The requested dataset is absent from the catalog."""


class InvalidDatasetStateError(DatasetReadError):
    """The dataset exists but cannot be read in its current state."""


class MissingPayloadError(DatasetReadError):
    """An observation refers to a payload that is absent from the catalog or disk."""


class IntegrityFailureError(DatasetReadError):
    """Payload bytes failed catalog size or SHA-256 verification."""


class UnsupportedObservationTypeError(DatasetReadError):
    """A catalog observation type has no supported processing contract."""


class InvalidObservationError(DatasetReadError):
    """Catalog metadata is malformed or fails its Phase 2.2 contract."""


class InvalidReaderQueryError(DatasetReadError):
    """A reader filter or observation reference is invalid."""


@dataclass(frozen=True)
class PayloadReference:
    dataset_id: str
    sha256: str
    source_path: str


@dataclass(frozen=True)
class DatasetObservation:
    """Typed observation metadata with its original catalog identity."""

    dataset_id: str
    kind: ObservationKind
    observation_id: str
    record: ContractModel
    payload: PayloadReference | None
    import_id: str | None = None


_RECORD_MODELS: dict[ObservationKind, type[ContractModel]] = {
    ObservationKind.IMAGE_FRAME: ImageFrameMetadata,
    ObservationKind.IMU_SAMPLE: IMUSample,
    ObservationKind.IMU_BATCH: IMUSampleBatch,
    ObservationKind.CAMERA_CALIBRATION: CameraCalibration,
    ObservationKind.CAMERA_POSE: CameraPose,
    ObservationKind.DRONE_POSE: DronePose,
    ObservationKind.TELEMETRY: TelemetrySample,
}


class DatasetReader:
    """Read-only reader over an existing :class:`DatasetStore`.

    Metadata is decoded one row at a time. Payload bytes are loaded only by an
    explicit ``read_payload`` call and are verified before being returned.
    """

    def __init__(
        self,
        store: DatasetStore,
        dataset_id: str,
        import_id: str | None = None,
    ):
        self._store = store
        self.dataset_id = dataset_id
        self.import_id = import_id
        if import_id is not None:
            store.validate_import_revision(dataset_id, import_id)
        connection = self._connect_readonly()
        try:
            row = connection.execute(
                "SELECT * FROM datasets WHERE dataset_id=?", (dataset_id,)
            ).fetchone()
            if row is None:
                raise DatasetNotFound(f"dataset not found: {dataset_id}")
            dataset = store._row_to_dataset(row)
            if import_id is None:
                counts_query = (
                    "SELECT kind, COUNT(*) AS count FROM observations "
                    "WHERE dataset_id=? GROUP BY kind"
                )
                counts_parameters = (dataset_id,)
                payload_query = (
                    "SELECT COUNT(*) AS count, COALESCE(SUM(size_bytes), 0) AS bytes "
                    "FROM payloads WHERE dataset_id=?"
                )
                payload_parameters = (dataset_id,)
            else:
                counts_query = (
                    "SELECT o.kind, COUNT(*) AS count FROM import_observations AS m "
                    "JOIN observations AS o ON o.dataset_id=m.dataset_id AND o.kind=m.kind "
                    "AND o.observation_id=m.observation_id "
                    "WHERE m.dataset_id=? AND m.import_id=? GROUP BY o.kind"
                )
                counts_parameters = (dataset_id, import_id)
                payload_query = (
                    "SELECT COUNT(*) AS count, COALESCE(SUM(size_bytes), 0) AS bytes "
                    "FROM (SELECT DISTINCT p.sha256, p.size_bytes FROM import_observations AS m "
                    "JOIN observations AS o ON o.dataset_id=m.dataset_id AND o.kind=m.kind "
                    "AND o.observation_id=m.observation_id "
                    "JOIN payloads AS p ON p.dataset_id=o.dataset_id AND p.sha256=o.payload_sha256 "
                    "WHERE m.dataset_id=? AND m.import_id=?)"
                )
                payload_parameters = (dataset_id, import_id)
            counts = {
                item["kind"]: item["count"]
                for item in connection.execute(counts_query, counts_parameters)
            }
            payload = connection.execute(
                payload_query,
                payload_parameters,
            ).fetchone()
        except sqlite3.Error as error:
            raise InvalidDatasetStateError(f"could not read dataset catalog: {error}") from error
        except (ValidationError, TypeError, ValueError) as error:
            raise InvalidDatasetStateError(
                f"dataset catalog metadata is invalid: {error}"
            ) from error
        finally:
            connection.close()
        if dataset.status is DatasetStatus.DELETED:
            raise InvalidDatasetStateError(f"dataset is deleted: {dataset_id}")
        try:
            self.dataset: DatasetMetadata = dataset
            self.inventory: DatasetStatistics = DatasetStatistics(
                dataset_id=dataset_id,
                observation_counts=counts,
                payload_count=payload["count"],
                payload_bytes=payload["bytes"],
            )
        except (ValidationError, TypeError, ValueError) as error:
            raise InvalidDatasetStateError(
                f"dataset catalog metadata is invalid: {error}"
            ) from error

    def _connect_readonly(self) -> sqlite3.Connection:
        database_uri = f"{self._store.database_path.as_uri()}?mode=ro"
        try:
            connection = sqlite3.connect(database_uri, uri=True)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only = ON")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version != CATALOG_SCHEMA_VERSION:
                connection.close()
                raise InvalidDatasetStateError(
                    f"catalog schema version {version} is not supported"
                )
            return connection
        except sqlite3.Error as error:
            raise InvalidDatasetStateError(f"could not open catalog read-only: {error}") from error

    @staticmethod
    def _normalize_kinds(
        kinds: ObservationKind | Sequence[ObservationKind] | None,
    ) -> tuple[ObservationKind, ...] | None:
        if kinds is None:
            return None
        normalized = (kinds,) if isinstance(kinds, ObservationKind) else tuple(kinds)
        if not normalized or any(not isinstance(kind, ObservationKind) for kind in normalized):
            raise InvalidReaderQueryError("observation kinds must be a nonempty set of known kinds")
        if len(set(normalized)) != len(normalized):
            raise InvalidReaderQueryError("observation kinds cannot contain duplicates")
        return normalized

    def iter_observations(
        self,
        kinds: ObservationKind | Sequence[ObservationKind] | None = None,
    ) -> Iterator[DatasetObservation]:
        """Yield validated metadata in stable ``(kind, observation_id)`` order."""
        selected = self._normalize_kinds(kinds)
        connection = self._connect_readonly()
        try:
            if self.import_id is None:
                query = (
                    "SELECT o.kind, o.observation_id, o.record_json, o.payload_sha256, o.source_path "
                    "FROM observations AS o WHERE o.dataset_id=?"
                )
                parameters: tuple[object, ...] = (self.dataset_id,)
            else:
                query = (
                    "SELECT o.kind, o.observation_id, o.record_json, o.payload_sha256, o.source_path "
                    "FROM import_observations AS m JOIN observations AS o "
                    "ON o.dataset_id=m.dataset_id AND o.kind=m.kind "
                    "AND o.observation_id=m.observation_id "
                    "WHERE m.dataset_id=? AND m.import_id=?"
                )
                parameters = (self.dataset_id, self.import_id)
            if selected is not None:
                placeholders = ",".join("?" for _ in selected)
                query += f" AND o.kind IN ({placeholders})"
                parameters += tuple(kind.value for kind in selected)
            query += " ORDER BY o.kind, o.observation_id"
            cursor = connection.execute(query, parameters)
            while row := cursor.fetchone():
                yield self._decode_row(row)
        finally:
            connection.close()

    def get_observation(
        self, kind: ObservationKind, observation_id: str
    ) -> DatasetObservation:
        if not isinstance(kind, ObservationKind) or not observation_id.strip():
            raise InvalidReaderQueryError("a known observation kind and nonblank ID are required")
        connection = self._connect_readonly()
        try:
            if self.import_id is None:
                query = (
                    "SELECT o.kind, o.observation_id, o.record_json, o.payload_sha256, o.source_path "
                    "FROM observations AS o WHERE o.dataset_id=? AND o.kind=? AND o.observation_id=?"
                )
                parameters = (self.dataset_id, kind.value, observation_id)
            else:
                query = (
                    "SELECT o.kind, o.observation_id, o.record_json, o.payload_sha256, o.source_path "
                    "FROM import_observations AS m JOIN observations AS o "
                    "ON o.dataset_id=m.dataset_id AND o.kind=m.kind "
                    "AND o.observation_id=m.observation_id "
                    "WHERE m.dataset_id=? AND m.import_id=? AND o.kind=? AND o.observation_id=?"
                )
                parameters = (self.dataset_id, self.import_id, kind.value, observation_id)
            row = connection.execute(query, parameters).fetchone()
        finally:
            connection.close()
        if row is None:
            raise InvalidReaderQueryError(f"observation not found: {kind.value}:{observation_id}")
        return self._decode_row(row)

    def _decode_row(self, row: sqlite3.Row) -> DatasetObservation:
        try:
            kind = ObservationKind(row["kind"])
        except ValueError as error:
            raise UnsupportedObservationTypeError(
                f"unsupported catalog observation type: {row['kind']}"
            ) from error
        try:
            record_data = json.loads(row["record_json"])
            if kind is ObservationKind.TRANSFORM:
                record_data = {"observation_id": row["observation_id"], **record_data}
                record: ContractModel = TransformImport.model_validate_json(
                    json.dumps(record_data, separators=(",", ":"), allow_nan=False)
                )
            else:
                record_model = _RECORD_MODELS.get(kind)
                if record_model is None:
                    raise UnsupportedObservationTypeError(
                        f"unsupported catalog observation type: {kind.value}"
                    )
                record = record_model.model_validate_json(row["record_json"])
        except UnsupportedObservationTypeError:
            raise
        except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as error:
            raise InvalidObservationError(
                f"invalid {kind.value} observation {row['observation_id']}: {error}"
            ) from error

        payload = None
        if row["payload_sha256"] is not None:
            if not row["source_path"]:
                raise InvalidObservationError(
                    f"{kind.value} observation {row['observation_id']} has no source path"
                )
            payload = PayloadReference(
                dataset_id=self.dataset_id,
                sha256=row["payload_sha256"],
                source_path=row["source_path"],
            )
        elif row["source_path"] is not None:
            raise InvalidObservationError(
                f"{kind.value} observation {row['observation_id']} has a source path without a payload"
            )
        return DatasetObservation(
            dataset_id=self.dataset_id,
            kind=kind,
            observation_id=row["observation_id"],
            record=record,
            payload=payload,
            import_id=self.import_id,
        )

    def read_payload(self, observation: DatasetObservation) -> bytes:
        """Load a referenced payload only after validating its size and digest."""
        if (
            observation.dataset_id != self.dataset_id
            or observation.import_id != self.import_id
            or observation.payload is None
        ):
            raise InvalidReaderQueryError("observation has no payload in this dataset")
        reference = observation.payload
        connection = self._connect_readonly()
        try:
            row = connection.execute(
                "SELECT p.storage_path, p.size_bytes FROM observations AS o "
                "JOIN payloads AS p ON p.dataset_id=o.dataset_id "
                "AND p.sha256=o.payload_sha256 "
                "WHERE o.dataset_id=? AND o.kind=? AND o.observation_id=? "
                "AND o.payload_sha256=? AND o.source_path=? "
                + (
                    "AND EXISTS (SELECT 1 FROM import_observations AS m "
                    "WHERE m.dataset_id=o.dataset_id AND m.kind=o.kind "
                    "AND m.observation_id=o.observation_id AND m.import_id=?)"
                    if self.import_id is not None else ""
                ),
                (
                    self.dataset_id,
                    observation.kind.value,
                    observation.observation_id,
                    reference.sha256,
                    reference.source_path,
                ) + ((self.import_id,) if self.import_id is not None else ()),
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            raise MissingPayloadError(f"payload is not cataloged: {reference.sha256}")
        try:
            path = self._store.payload_store.blob_path(self.dataset_id, reference.sha256)
            expected_path = self._store.payload_store.relative_blob_path(
                self.dataset_id, reference.sha256
            )
            if row["storage_path"] != expected_path:
                raise IntegrityFailureError("catalog payload path is not content-addressed")
            with path.open("rb") as payload_file:
                data = payload_file.read()
        except FileNotFoundError as error:
            raise MissingPayloadError(f"payload file is missing: {reference.sha256}") from error
        except (OSError, UnsafePayloadPathError) as error:
            raise IntegrityFailureError(f"payload path is invalid: {error}") from error

        if len(data) != row["size_bytes"] or hashlib.sha256(data).hexdigest() != reference.sha256:
            raise IntegrityFailureError(f"payload failed SHA-256 verification: {reference.sha256}")
        return data

    def query(self, query: TemporalQuery) -> Iterator[TimedObservation]:
        """Yield a timestamp-filtered stream; implemented by the temporal layer."""
        from .temporal import query_observations

        yield from query_observations(self, query)
