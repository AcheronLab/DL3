"""Explicit-clock temporal queries over dataset observations."""

from dataclasses import dataclass
from enum import Enum
import sqlite3
from tempfile import TemporaryDirectory
from typing import Iterator

from pydantic import ValidationError, model_validator

from drone3d.contracts import (
    CameraCalibration,
    CameraPose,
    ClockDomain,
    ClockSynchronization,
    DronePose,
    ImageFrameMetadata,
    IMUSample,
    IMUSampleBatch,
    Timestamp,
    TimestampAssociation,
    TelemetrySample,
)
from drone3d.contracts.base import ContractModel

from .interchange import TransformImport
from .models import ObservationKind
from .reader import (
    DatasetObservation,
    DatasetReader,
    InvalidObservationError,
    InvalidReaderQueryError,
)


class IncompatibleClockDomainError(InvalidReaderQueryError):
    """A selected timestamp cannot be placed on the query's explicit timeline."""


class TemporalOrder(str, Enum):
    ASCENDING = "ascending"
    DESCENDING = "descending"


class TimestampAlignment(str, Enum):
    SOURCE = "source"
    CONTRACT_MAPPING = "contract_mapping"
    EXPLICIT_MAPPING = "explicit_mapping"


class ClockTimeline(ContractModel):
    """Identity of the only clock timeline compared by a temporal query."""

    clock_domain: ClockDomain
    clock_id: str

    @classmethod
    def from_timestamp(cls, timestamp: Timestamp) -> "ClockTimeline":
        return cls(clock_domain=timestamp.clock_domain, clock_id=timestamp.clock_id)

    @model_validator(mode="after")
    def validate_clock_id(self) -> "ClockTimeline":
        if not self.clock_id.strip():
            raise ValueError("timeline clock_id cannot be blank")
        return self


class TemporalQuery(ContractModel):
    """Range and ordering request tied to one explicit clock identity."""

    timeline: ClockTimeline
    start: Timestamp | None = None
    end: Timestamp | None = None
    start_inclusive: bool = True
    end_inclusive: bool = True
    kinds: tuple[ObservationKind, ...] | None = None
    order: TemporalOrder = TemporalOrder.ASCENDING
    mappings: tuple[ClockSynchronization, ...] = ()

    @model_validator(mode="after")
    def validate_query(self) -> "TemporalQuery":
        for bound in (self.start, self.end):
            if bound is not None and ClockTimeline.from_timestamp(bound) != self.timeline:
                raise ValueError("query bounds must use the selected timeline clock")
        if self.start is not None and self.end is not None:
            if self.start.value_ns > self.end.value_ns:
                raise ValueError("query start cannot be after its end")
        if self.kinds is not None:
            if not self.kinds or len(set(self.kinds)) != len(self.kinds):
                raise ValueError("query kinds must be nonempty and unique")
        mapping_sources: set[tuple[ClockDomain, str]] = set()
        for mapping in self.mappings:
            if (
                mapping.target_clock_domain is not self.timeline.clock_domain
                or mapping.target_clock_id != self.timeline.clock_id
            ):
                raise ValueError("every explicit clock mapping must target the query timeline")
            source = (mapping.source_clock_domain, mapping.source_clock_id)
            if source in mapping_sources:
                raise ValueError("query cannot contain multiple mappings for one source clock")
            if source == (self.timeline.clock_domain, self.timeline.clock_id):
                raise ValueError("mapping source cannot be the query timeline itself")
            mapping_sources.add(source)
        return self


@dataclass(frozen=True)
class TimedObservation:
    """A source observation located on a query timeline without rewriting it."""

    observation: DatasetObservation
    original_timestamp: Timestamp
    timeline_timestamp: Timestamp
    alignment: TimestampAlignment
    uncertainty_ns: int
    record: ContractModel
    mapping: ClockSynchronization | None = None
    sample_id: str | None = None

    def __post_init__(self) -> None:
        if self.uncertainty_ns < 0:
            raise ValueError("timestamp uncertainty cannot be negative")
        if self.original_timestamp.semantics is not self.timeline_timestamp.semantics:
            raise ValueError("timeline timestamp must preserve source event semantics")
        if (
            self.alignment is TimestampAlignment.SOURCE
            and self.original_timestamp != self.timeline_timestamp
        ):
            raise ValueError("source-aligned timestamps must be identical")
        if self.alignment is not TimestampAlignment.SOURCE and self.mapping is None:
            raise ValueError("derived timeline timestamps require an explicit clock mapping")
        if self.mapping is not None:
            if (
                self.mapping.source_clock_domain is not self.original_timestamp.clock_domain
                or self.mapping.source_clock_id != self.original_timestamp.clock_id
                or self.mapping.target_clock_domain is not self.timeline_timestamp.clock_domain
                or self.mapping.target_clock_id != self.timeline_timestamp.clock_id
                or self.mapping.uncertainty_ns != self.uncertainty_ns
            ):
                raise ValueError("timestamp mapping does not describe the selected timeline")


def _association(record: ContractModel) -> TimestampAssociation | Timestamp | None:
    if isinstance(record, (IMUSample, CameraPose, DronePose, TelemetrySample, TransformImport)):
        return record.timestamp
    if isinstance(record, IMUSampleBatch):
        return record.samples[0].timestamp
    if isinstance(record, CameraCalibration):
        return record.calibrated_at
    if isinstance(record, ImageFrameMetadata):
        return record.capture_timestamp
    return None


def _resolve_timestamp(
    timestamp: Timestamp,
    association: TimestampAssociation | None,
    query: TemporalQuery,
) -> tuple[Timestamp, TimestampAlignment, int, ClockSynchronization | None]:
    timeline = query.timeline
    if ClockTimeline.from_timestamp(timestamp) == timeline:
        return timestamp, TimestampAlignment.SOURCE, 0, None

    if association is not None and association.aligned_timestamp is not None:
        aligned = association.aligned_timestamp
        if ClockTimeline.from_timestamp(aligned) == timeline:
            synchronization = association.synchronization
            assert synchronization is not None
            return (
                aligned,
                TimestampAlignment.CONTRACT_MAPPING,
                synchronization.uncertainty_ns,
                synchronization,
            )

    for synchronization in query.mappings:
        if (
            synchronization.source_clock_domain is timestamp.clock_domain
            and synchronization.source_clock_id == timestamp.clock_id
        ):
            try:
                aligned = Timestamp(
                    value_ns=timestamp.value_ns + synchronization.offset_ns,
                    clock_domain=timeline.clock_domain,
                    clock_id=timeline.clock_id,
                    semantics=timestamp.semantics,
                )
            except ValidationError as error:
                raise InvalidReaderQueryError(
                    "clock mapping overflows the signed 64-bit timestamp range"
                ) from error
            return (
                aligned,
                TimestampAlignment.EXPLICIT_MAPPING,
                synchronization.uncertainty_ns,
                synchronization,
            )

    raise IncompatibleClockDomainError(
        f"timestamp clock {timestamp.clock_domain.value}:{timestamp.clock_id} "
        f"has no mapping to {timeline.clock_domain.value}:{timeline.clock_id}"
    )


def _inside_range(value: int, query: TemporalQuery) -> bool:
    if query.start is not None:
        if value < query.start.value_ns or (
            value == query.start.value_ns and not query.start_inclusive
        ):
            return False
    if query.end is not None:
        if value > query.end.value_ns or (
            value == query.end.value_ns and not query.end_inclusive
        ):
            return False
    return True


def query_observations(
    reader: DatasetReader, query: TemporalQuery
) -> Iterator[TimedObservation]:
    """Yield in deterministic temporal order using a disk-backed temporary index.

    The main catalog is opened read-only. Timestamp keys and observation
    metadata are copied to a temporary SQLite index on disk; payload bytes are
    never read by enumeration or temporal filtering.
    """
    if not isinstance(query, TemporalQuery):
        raise InvalidReaderQueryError("query must be a TemporalQuery")

    catalog_connection = reader._connect_readonly()
    temporary_directory = TemporaryDirectory(prefix="drone3d-query-")
    ordering_connection = sqlite3.connect(
        f"{temporary_directory.name}/ordered-observations.sqlite3"
    )
    ordering_connection.row_factory = sqlite3.Row
    try:
        ordering_connection.execute(
            "CREATE TABLE processing_order ("
            "kind TEXT NOT NULL, observation_id TEXT NOT NULL, record_json TEXT NOT NULL, "
            "payload_sha256 TEXT, source_path TEXT, timestamp_ns INTEGER NOT NULL, "
            "PRIMARY KEY(kind, observation_id))"
        )
        if reader.import_id is None:
            select = (
                "SELECT o.kind, o.observation_id, o.record_json, o.payload_sha256, o.source_path "
                "FROM observations AS o WHERE o.dataset_id=?"
            )
            parameters: tuple[object, ...] = (reader.dataset_id,)
        else:
            select = (
                "SELECT o.kind, o.observation_id, o.record_json, o.payload_sha256, o.source_path "
                "FROM import_observations AS m JOIN observations AS o "
                "ON o.dataset_id=m.dataset_id AND o.kind=m.kind "
                "AND o.observation_id=m.observation_id "
                "WHERE m.dataset_id=? AND m.import_id=?"
            )
            parameters = (reader.dataset_id, reader.import_id)
        if query.kinds is not None:
            placeholders = ",".join("?" for _ in query.kinds)
            select += f" AND o.kind IN ({placeholders})"
            parameters += tuple(kind.value for kind in query.kinds)
        select += " ORDER BY o.kind, o.observation_id"

        for row in catalog_connection.execute(select, parameters):
            observation = reader._decode_row(row)
            timestamp_value = _association(observation.record)
            if timestamp_value is None:
                continue
            if isinstance(timestamp_value, TimestampAssociation):
                source_timestamp = timestamp_value.source_timestamp
                timeline_timestamp, _, _, _ = _resolve_timestamp(
                    source_timestamp, timestamp_value, query
                )
            else:
                source_timestamp = timestamp_value
                timeline_timestamp, _, _, _ = _resolve_timestamp(
                    source_timestamp, None, query
                )
            if not _inside_range(timeline_timestamp.value_ns, query):
                continue
            ordering_connection.execute(
                "INSERT INTO processing_order VALUES (?, ?, ?, ?, ?, ?)",
                (
                    row["kind"],
                    row["observation_id"],
                    row["record_json"],
                    row["payload_sha256"],
                    row["source_path"],
                    timeline_timestamp.value_ns,
                ),
            )

        direction = "ASC" if query.order is TemporalOrder.ASCENDING else "DESC"
        ordering_connection.commit()
        cursor = ordering_connection.execute(
            "SELECT kind, observation_id, record_json, payload_sha256, source_path "
            f"FROM processing_order ORDER BY timestamp_ns {direction}, kind ASC, observation_id ASC"
        )
        while row := cursor.fetchone():
            observation = reader._decode_row(row)
            timestamp_value = _association(observation.record)
            if timestamp_value is None:
                raise InvalidObservationError(
                    f"observation lost its timestamp: {row['kind']}:{row['observation_id']}"
                )
            if isinstance(timestamp_value, TimestampAssociation):
                original_timestamp = timestamp_value.source_timestamp
                timeline_timestamp, alignment, uncertainty, mapping = _resolve_timestamp(
                    original_timestamp, timestamp_value, query
                )
            else:
                original_timestamp = timestamp_value
                timeline_timestamp, alignment, uncertainty, mapping = _resolve_timestamp(
                    original_timestamp, None, query
                )
            yield TimedObservation(
                observation=observation,
                original_timestamp=original_timestamp,
                timeline_timestamp=timeline_timestamp,
                alignment=alignment,
                uncertainty_ns=uncertainty,
                record=observation.record,
                mapping=mapping,
            )
    except sqlite3.Error as error:
        raise InvalidReaderQueryError(f"temporal query failed: {error}") from error
    finally:
        ordering_connection.close()
        catalog_connection.close()
        temporary_directory.cleanup()
