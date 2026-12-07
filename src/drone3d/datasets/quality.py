"""Deterministic offline dataset quality checks and processing preflight."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import json
import sqlite3
from tempfile import TemporaryDirectory
from typing import Iterable

from pydantic import Field, ValidationError, field_validator, model_validator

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

from .catalog import DatasetImportRevisionError, DatasetStore
from .models import CATALOG_SCHEMA_VERSION, DatasetStatus, ObservationKind
from .reader import (
    DatasetReader,
    InvalidDatasetStateError,
    InvalidObservationError,
    UnsupportedObservationTypeError,
)
from .synchronization import MatchKind, iter_synchronized_groups
from .temporal import (
    ClockTimeline,
    IncompatibleClockDomainError,
    TemporalOrder,
    TemporalQuery,
    TimedObservation,
)

_MAX_EVIDENCE_ITEMS = 100


class QualityError(Exception):
    """Base error for quality-report generation."""


class QualityDatasetNotFoundError(QualityError):
    """No catalog dataset exists for the requested ID."""


class QualityProfile(str, Enum):
    GENERAL = "general_inspection"
    IMAGE_SEQUENCE = "image_sequence"
    IMAGE_IMU = "image_imu_synchronization"
    POSE_ANALYSIS = "pose_trajectory_analysis"


class AssessmentStatus(str, Enum):
    PASS = "PASS"
    WARNING = "WARNING"
    FAIL = "FAIL"
    NOT_EVALUATED = "NOT_EVALUATED"


class CheckSeverity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


class QualityConfig(ContractModel):
    """Thresholds and explicit mappings used for one assessment."""

    maximum_temporal_gap_ns: int = Field(default=1_000_000_000, ge=0)
    maximum_interval_deviation_ns: int = Field(default=0, ge=0)
    synchronization_tolerance_ns: int = Field(default=50_000_000, ge=0)
    timeline: ClockTimeline | None = None
    clock_mappings: tuple[ClockSynchronization, ...] = ()


class QualityCheck(ContractModel):
    code: str
    category: str
    status: AssessmentStatus
    severity: CheckSeverity
    description: str
    observation_ids: tuple[str, ...] = ()
    payload_references: tuple[str, ...] = ()
    metrics: dict[str, str | int | float | bool | None] = Field(default_factory=dict)
    expected_limits: dict[str, str | int | float | bool | None] = Field(default_factory=dict)

    @field_validator("metrics", "expected_limits")
    @classmethod
    def finite_metrics(
        cls, value: dict[str, str | int | float | bool | None]
    ) -> dict[str, str | int | float | bool | None]:
        from math import isfinite

        if any(isinstance(item, float) and not isfinite(item) for item in value.values()):
            raise ValueError("quality report metrics must be finite")
        return value


class ReadinessRequirement(ContractModel):
    code: str
    required: bool
    status: AssessmentStatus
    description: str


class ProfileReadiness(ContractModel):
    profile: QualityProfile
    status: AssessmentStatus
    requirements: tuple[ReadinessRequirement, ...]


class DatasetQualityReport(ContractModel):
    dataset_id: str
    import_id: str | None = None
    created_at: datetime
    dataset_schema_version: str
    catalog_schema_version: int
    profile: QualityProfile
    overall_status: AssessmentStatus
    observation_counts: dict[str, int] = Field(default_factory=dict)
    checks: tuple[QualityCheck, ...]
    readiness: ProfileReadiness

    @field_validator("created_at")
    @classmethod
    def require_utc_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("report creation timestamp must be timezone-aware")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def require_deterministic_check_order(self) -> "DatasetQualityReport":
        order = tuple((item.category, item.code) for item in self.checks)
        if order != tuple(sorted(order)):
            raise ValueError("quality checks must be sorted by category and code")
        return self


@dataclass(frozen=True)
class _Counts:
    observations: Counter[str]
    imu_sample_count: int
    invalid_observations: list[tuple[str, str, str]]
    invalid_observation_count: int
    clock_ids: dict[str, set[tuple[str, str]]]
    clock_mapping_count: int
    missing_timestamps: list[tuple[str, str]]
    missing_timestamp_count: int
    optional_untimed_calibrations: int
    pose_scale_states: Counter[str]
    image_ids: list[str]
    image_payload_missing_ids: list[str]
    image_payload_missing_count: int
    payload_refs: list[str]


def _record_timestamps(record) -> tuple[tuple[str, Timestamp], ...]:
    if isinstance(record, ImageFrameMetadata):
        return (("image_frame", record.capture_timestamp.source_timestamp),)
    if isinstance(record, IMUSample):
        return (("imu_sample", record.timestamp.source_timestamp),)
    if isinstance(record, IMUSampleBatch):
        return tuple(
            ("imu_sample", sample.timestamp.source_timestamp) for sample in record.samples
        )
    if isinstance(record, CameraCalibration):
        return (("camera_calibration", record.calibrated_at),) if record.calibrated_at else ()
    if isinstance(record, CameraPose):
        return (("camera_pose", record.timestamp.source_timestamp),)
    if isinstance(record, DronePose):
        return (("drone_pose", record.timestamp.source_timestamp),)
    if isinstance(record, TelemetrySample):
        return (("telemetry", record.timestamp.source_timestamp),)
    from .interchange import TransformImport

    if isinstance(record, TransformImport):
        return (("transform", record.timestamp.source_timestamp),)
    return ()


def _record_associations(
    record,
) -> tuple[tuple[str, TimestampAssociation], ...]:
    if isinstance(record, ImageFrameMetadata):
        return (("image_frame", record.capture_timestamp),)
    if isinstance(record, IMUSample):
        return (("imu_sample", record.timestamp),)
    if isinstance(record, IMUSampleBatch):
        return tuple(("imu_sample", sample.timestamp) for sample in record.samples)
    if isinstance(record, CameraPose):
        return (("camera_pose", record.timestamp),)
    if isinstance(record, DronePose):
        return (("drone_pose", record.timestamp),)
    if isinstance(record, TelemetrySample):
        return (("telemetry", record.timestamp),)
    from .interchange import TransformImport

    if isinstance(record, TransformImport):
        return (("transform", record.timestamp),)
    return ()


def _stream_key(record, kind: ObservationKind) -> str:
    if isinstance(record, ImageFrameMetadata):
        return record.camera_id
    if isinstance(record, (IMUSample, IMUSampleBatch)):
        return record.sensor_id
    if isinstance(record, TelemetrySample):
        return record.device_id
    if isinstance(record, CameraCalibration):
        return record.camera_id
    if kind is ObservationKind.CAMERA_POSE:
        return "camera_poses"
    if kind is ObservationKind.DRONE_POSE:
        return "drone_poses"
    if kind is ObservationKind.TRANSFORM:
        return "transforms"
    return kind.value


def _overall_status(statuses: Iterable[AssessmentStatus]) -> AssessmentStatus:
    values = tuple(statuses)
    if AssessmentStatus.FAIL in values:
        return AssessmentStatus.FAIL
    if AssessmentStatus.WARNING in values:
        return AssessmentStatus.WARNING
    if AssessmentStatus.NOT_EVALUATED in values:
        return AssessmentStatus.NOT_EVALUATED
    return AssessmentStatus.PASS


def _severity(status: AssessmentStatus) -> CheckSeverity:
    return {
        AssessmentStatus.PASS: CheckSeverity.INFO,
        AssessmentStatus.WARNING: CheckSeverity.WARNING,
        AssessmentStatus.FAIL: CheckSeverity.ERROR,
        AssessmentStatus.NOT_EVALUATED: CheckSeverity.INFO,
    }[status]


def _check(
    code: str,
    category: str,
    status: AssessmentStatus,
    description: str,
    *,
    observation_ids: Iterable[str] = (),
    payload_references: Iterable[str] = (),
    metrics: dict[str, str | int | float | bool | None] | None = None,
    expected_limits: dict[str, str | int | float | bool | None] | None = None,
) -> QualityCheck:
    return QualityCheck(
        code=code,
        category=category,
        status=status,
        severity=_severity(status),
        description=description,
        observation_ids=tuple(sorted(set(observation_ids))),
        payload_references=tuple(sorted(set(payload_references))),
        metrics=metrics or {},
        expected_limits=expected_limits or {},
    )


def _check_status(checks: list[QualityCheck], code: str) -> AssessmentStatus:
    check = next((item for item in checks if item.code == code), None)
    return check.status if check is not None else AssessmentStatus.NOT_EVALUATED


def _scan_observations(
    reader: DatasetReader, temporal_database: sqlite3.Connection
) -> _Counts:
    counts: Counter[str] = Counter()
    imu_sample_count = 0
    invalid: list[tuple[str, str, str]] = []
    invalid_count = 0
    clocks: dict[str, set[tuple[str, str]]] = defaultdict(set)
    clock_mapping_count = 0
    missing: list[tuple[str, str]] = []
    missing_count = 0
    untimed_calibrations = 0
    pose_scales: Counter[str] = Counter()
    image_ids: list[str] = []
    image_payload_missing: list[str] = []
    image_payload_missing_count = 0
    payload_refs: list[str] = []

    connection = reader._connect_readonly()
    try:
        cursor = connection.execute(
            "SELECT kind, observation_id, record_json, payload_sha256, source_path "
            "FROM observations WHERE dataset_id=? ORDER BY kind, observation_id",
            (reader.dataset_id,),
        )
        for row in cursor:
            kind_value = row["kind"]
            observation_id = row["observation_id"]
            try:
                observation = reader._decode_row(row)
            except (InvalidObservationError, UnsupportedObservationTypeError) as error:
                invalid_count += 1
                if len(invalid) < _MAX_EVIDENCE_ITEMS:
                    invalid.append((kind_value, observation_id, str(error)))
                counts[kind_value] += 1
                continue
            kind = observation.kind
            counts[kind.value] += 1
            record = observation.record
            if isinstance(record, IMUSample):
                imu_sample_count += 1
            elif isinstance(record, IMUSampleBatch):
                imu_sample_count += len(record.samples)
            if observation.payload is not None:
                if len(payload_refs) < _MAX_EVIDENCE_ITEMS:
                    payload_refs.append(observation.payload.sha256)
            if isinstance(record, ImageFrameMetadata):
                if len(image_ids) < _MAX_EVIDENCE_ITEMS:
                    image_ids.append(observation_id)
                if observation.payload is None:
                    image_payload_missing_count += 1
                    if len(image_payload_missing) < _MAX_EVIDENCE_ITEMS:
                        image_payload_missing.append(observation_id)
            if isinstance(record, (CameraPose, DronePose)):
                pose_scales[record.scale_status.value] += 1

            timestamps = _record_timestamps(record)
            if not timestamps and kind is not ObservationKind.CAMERA_CALIBRATION:
                missing_count += 1
                if len(missing) < _MAX_EVIDENCE_ITEMS:
                    missing.append((kind.value, observation_id))
            elif kind is ObservationKind.CAMERA_CALIBRATION and not timestamps:
                untimed_calibrations += 1

            for event_index, (stream_kind, timestamp) in enumerate(timestamps):
                if timestamp is None:
                    continue
                stream_id = _stream_key(record, kind)
                clock = (timestamp.clock_domain.value, timestamp.clock_id)
                clocks[stream_kind].add(clock)
                sequence_number = (
                    record.sequence_number if isinstance(record, ImageFrameMetadata) else None
                )
                temporal_database.execute(
                    "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        stream_kind,
                        stream_id,
                        timestamp.clock_domain.value,
                        timestamp.clock_id,
                        timestamp.value_ns,
                        sequence_number,
                        observation_id,
                        event_index,
                    ),
                )
            for stream_kind, association in _record_associations(record):
                if association.aligned_timestamp is not None:
                    aligned = association.aligned_timestamp
                    clocks[stream_kind].add(
                        (aligned.clock_domain.value, aligned.clock_id)
                    )
                if association.synchronization is not None:
                    clock_mapping_count += 1
    finally:
        connection.close()
    temporal_database.commit()
    return _Counts(
        observations=counts,
        imu_sample_count=imu_sample_count,
        invalid_observations=invalid,
        invalid_observation_count=invalid_count,
        clock_ids=clocks,
        clock_mapping_count=clock_mapping_count,
        missing_timestamps=missing,
        missing_timestamp_count=missing_count,
        optional_untimed_calibrations=untimed_calibrations,
        pose_scale_states=pose_scales,
        image_ids=image_ids,
        image_payload_missing_ids=image_payload_missing,
        image_payload_missing_count=image_payload_missing_count,
        payload_refs=payload_refs,
    )


def _temporal_checks(
    database: sqlite3.Connection,
    counts: _Counts,
    config: QualityConfig,
) -> list[QualityCheck]:
    checks: list[QualityCheck] = []
    clocks = {identity for values in counts.clock_ids.values() for identity in values}
    checks.append(
        _check(
            "temporal.clock_identities",
            "temporal",
            AssessmentStatus.NOT_EVALUATED
            if not clocks
            else AssessmentStatus.WARNING
            if len(clocks) > 1
            else AssessmentStatus.PASS,
            "No clock identities were available."
            if not clocks
            else "One clock identity is present."
            if len(clocks) == 1
            else "Multiple clock identities are present; timestamps are analyzed only within each clock.",
            metrics={"clock_identity_count": len(clocks)},
        )
    )
    observation_count = sum(counts.observations.values())
    timestamp_coverage_status = (
        AssessmentStatus.NOT_EVALUATED
        if not observation_count
        or (counts.invalid_observation_count and not counts.missing_timestamp_count)
        else AssessmentStatus.WARNING
        if counts.missing_timestamp_count
        else AssessmentStatus.PASS
    )
    checks.append(
        _check(
            "temporal.timestamp_coverage",
            "temporal",
            timestamp_coverage_status,
            "No timestamp coverage could be evaluated."
            if timestamp_coverage_status is AssessmentStatus.NOT_EVALUATED
            else "Some timestamp-bearing observation records have no timestamp."
            if counts.missing_timestamp_count
            else "No missing timestamps were found among decoded timestamp-bearing records.",
            observation_ids=(item[1] for item in counts.missing_timestamps),
            metrics={"missing_timestamp_count": counts.missing_timestamp_count},
        )
    )
    if counts.optional_untimed_calibrations:
        checks.append(
            _check(
                "temporal.untimed_calibrations",
                "temporal",
                AssessmentStatus.WARNING,
                "Calibration timestamps are optional; untimed calibrations are excluded from temporal analysis.",
                metrics={"untimed_calibration_count": counts.optional_untimed_calibrations},
            )
        )

    rows = database.execute(
        "SELECT stream_kind, stream_id, clock_domain, clock_id, COUNT(*) AS count, "
        "COUNT(DISTINCT timestamp_ns) AS distinct_count, "
        "MIN(timestamp_ns) AS start_ns, MAX(timestamp_ns) AS end_ns "
        "FROM events GROUP BY stream_kind, stream_id, clock_domain, clock_id "
        "ORDER BY stream_kind, stream_id, clock_domain, clock_id"
    )
    duplicate_count = 0
    non_monotonic_count = 0
    image_timestamp_count = database.execute(
        "SELECT COUNT(*) FROM events WHERE stream_kind='image_frame'"
    ).fetchone()[0]
    irregular_stream_count = 0
    largest_gap = 0
    largest_image_gap = 0
    gap_count = 0
    smallest_gap: int | None = None
    greatest_gap: int | None = None
    evaluated_streams = 0
    for row in rows:
        evaluated_streams += 1
        identity = (
            row["stream_kind"], row["stream_id"], row["clock_domain"], row["clock_id"]
        )
        duplicate_count += row["count"] - row["distinct_count"]
        if row["stream_kind"] == "image_frame":
            monotonic_rows = database.execute(
                "SELECT timestamp_ns FROM events "
                "WHERE stream_kind=? AND stream_id=? AND clock_domain=? AND clock_id=? "
                "ORDER BY sequence_number, observation_id",
                identity,
            )
            previous_image_timestamp: int | None = None
            for item in monotonic_rows:
                current = item["timestamp_ns"]
                if (
                    previous_image_timestamp is not None
                    and current < previous_image_timestamp
                ):
                    non_monotonic_count += 1
                previous_image_timestamp = current

        temporal_rows = database.execute(
            "SELECT timestamp_ns FROM events "
            "WHERE stream_kind=? AND stream_id=? AND clock_domain=? AND clock_id=? "
            "ORDER BY timestamp_ns, observation_id, event_index",
            identity,
        )
        previous_timestamp: int | None = None
        stream_min_gap: int | None = None
        stream_max_gap: int | None = None
        for item in temporal_rows:
            current = item["timestamp_ns"]
            if previous_timestamp is not None:
                gap = current - previous_timestamp
                if gap == 0:
                    # Duplicate accounting above reports identical time values.
                    previous_timestamp = current
                    continue
                gap_count += 1
                smallest_gap = gap if smallest_gap is None else min(smallest_gap, gap)
                greatest_gap = gap if greatest_gap is None else max(greatest_gap, gap)
                stream_min_gap = gap if stream_min_gap is None else min(stream_min_gap, gap)
                stream_max_gap = gap if stream_max_gap is None else max(stream_max_gap, gap)
                largest_gap = max(largest_gap, gap)
                if row["stream_kind"] == "image_frame":
                    largest_image_gap = max(largest_image_gap, gap)
            previous_timestamp = current
        if (
            stream_min_gap is not None
            and stream_max_gap is not None
            and stream_max_gap - stream_min_gap > config.maximum_interval_deviation_ns
        ):
            irregular_stream_count += 1

    checks.extend(
        [
            _check(
                "temporal.monotonicity",
                "temporal",
                AssessmentStatus.NOT_EVALUATED
                if not image_timestamp_count
                else AssessmentStatus.FAIL
                if non_monotonic_count
                else AssessmentStatus.PASS,
                "No timestamped image records were available for ordering."
                if not image_timestamp_count
                else "Image timestamps follow camera sequence order."
                if not non_monotonic_count
                else "Image timestamps decrease within camera sequence order.",
                metrics={"non_monotonic_transition_count": non_monotonic_count},
            ),
            _check(
                "temporal.duplicate_timestamps",
                "temporal",
                AssessmentStatus.NOT_EVALUATED
                if not evaluated_streams
                else AssessmentStatus.WARNING
                if duplicate_count
                else AssessmentStatus.PASS,
                "No timestamped streams were available to check for duplicates."
                if not evaluated_streams
                else "No duplicate timestamps were observed within a stream clock."
                if not duplicate_count
                else "Duplicate timestamps occur within one or more stream clocks.",
                metrics={"duplicate_timestamp_count": duplicate_count},
            ),
            _check(
                "temporal.maximum_gap",
                "temporal",
                AssessmentStatus.NOT_EVALUATED
                if gap_count == 0
                else AssessmentStatus.WARNING
                if largest_gap > config.maximum_temporal_gap_ns
                else AssessmentStatus.PASS,
                "No temporal intervals were available to compare."
                if gap_count == 0
                else "Observed temporal gaps are within the configured maximum."
                if largest_gap <= config.maximum_temporal_gap_ns
                else "At least one within-clock stream gap exceeds the configured maximum.",
                metrics={"largest_gap_ns": largest_gap},
                expected_limits={"maximum_temporal_gap_ns": config.maximum_temporal_gap_ns},
            ),
            _check(
                "temporal.image_maximum_gap",
                "temporal",
                AssessmentStatus.NOT_EVALUATED
                if largest_image_gap == 0
                else AssessmentStatus.WARNING
                if largest_image_gap > config.maximum_temporal_gap_ns
                else AssessmentStatus.PASS,
                "No image intervals were available to compare."
                if largest_image_gap == 0
                else "Image-frame gaps are within the configured maximum."
                if largest_image_gap <= config.maximum_temporal_gap_ns
                else "An image-frame gap exceeds the configured maximum.",
                metrics={"largest_image_gap_ns": largest_image_gap},
                expected_limits={"maximum_temporal_gap_ns": config.maximum_temporal_gap_ns},
            ),
            _check(
                "temporal.interval_irregularity",
                "temporal",
                AssessmentStatus.NOT_EVALUATED
                if gap_count == 0
                else AssessmentStatus.WARNING
                if irregular_stream_count
                else AssessmentStatus.PASS,
                "No intervals were available to assess regularity."
                if not gap_count
                else "Intervals are reported, not treated as an authoritative frame rate."
                if irregular_stream_count
                else "No interval variation beyond the configured threshold was observed.",
                metrics={
                    "interval_count": gap_count,
                    "irregular_stream_count": irregular_stream_count,
                    "interval_min_ns": smallest_gap,
                    "interval_max_ns": greatest_gap,
                },
                expected_limits={
                    "maximum_interval_deviation_ns": config.maximum_interval_deviation_ns
                },
            ),
            _check(
                "temporal.stream_evaluation",
                "temporal",
                AssessmentStatus.PASS if evaluated_streams else AssessmentStatus.NOT_EVALUATED,
                "Temporal metrics were computed independently for each stream and clock."
                if evaluated_streams
                else "No timestamped streams were available for temporal analysis.",
                metrics={"stream_count": evaluated_streams},
            ),
        ]
    )
    return checks


def _selected_timeline(counts: _Counts, config: QualityConfig) -> ClockTimeline | None:
    if config.timeline is not None:
        return config.timeline
    image_clocks = counts.clock_ids.get(ObservationKind.IMAGE_FRAME.value, set())
    imu_clocks = counts.clock_ids.get(ObservationKind.IMU_SAMPLE.value, set())
    shared = image_clocks.intersection(imu_clocks)
    if len(shared) == 1:
        domain, clock_id = next(iter(shared))
        return ClockTimeline(clock_domain=ClockDomain(domain), clock_id=clock_id)
    if config.clock_mappings:
        targets = {
            (item.target_clock_domain.value, item.target_clock_id)
            for item in config.clock_mappings
        }
        if len(targets) == 1:
            domain, clock_id = next(iter(targets))
            return ClockTimeline(clock_domain=ClockDomain(domain), clock_id=clock_id)
    return None


def _query_stream(
    reader: DatasetReader,
    kinds: tuple[ObservationKind, ...],
    timeline: ClockTimeline,
    mappings: tuple[ClockSynchronization, ...],
) -> Iterable[TimedObservation]:
    return reader.query(
        TemporalQuery(
            timeline=timeline,
            kinds=kinds,
            order=TemporalOrder.ASCENDING,
            mappings=mappings,
        )
    )


def _readiness(
    profile: QualityProfile,
    checks: list[QualityCheck],
) -> ProfileReadiness:
    by_code = {check.code: check for check in checks}
    definitions = {
        QualityProfile.GENERAL: (
            ("catalog.dataset_state", True, "Dataset must be active or archived."),
            ("catalog.metadata_valid", True, "Dataset catalog metadata must validate."),
            ("catalog.filesystem_consistency", True, "Catalog and payload storage must be consistent."),
            ("observations.contract_validation", True, "Stored observations must validate."),
        ),
        QualityProfile.IMAGE_SEQUENCE: (
            ("catalog.dataset_state", True, "Dataset must be active or archived."),
            ("catalog.metadata_valid", True, "Dataset catalog metadata must validate."),
            ("catalog.filesystem_consistency", True, "Catalog and payload storage must be consistent."),
            ("observations.contract_validation", True, "Stored observations must validate."),
            ("observations.image_frames", True, "At least one valid image frame is required."),
            ("readiness.image_payloads", True, "Every image frame must reference a verified payload."),
            ("temporal.monotonicity", True, "Image timestamps must not decrease in sequence order."),
            ("temporal.image_maximum_gap", True, "Image gaps must satisfy the configured threshold."),
            ("observations.calibrations", False, "Calibration is optional for sequence construction."),
        ),
        QualityProfile.IMAGE_IMU: (
            ("catalog.dataset_state", True, "Dataset must be active or archived."),
            ("catalog.metadata_valid", True, "Dataset catalog metadata must validate."),
            ("catalog.filesystem_consistency", True, "Catalog and payload storage must be consistent."),
            ("observations.contract_validation", True, "Stored observations must validate."),
            ("observations.image_frames", True, "Image observations are required."),
            ("observations.imu_samples", True, "IMU samples are required."),
            ("synchronization.clock_compatibility", True, "Images and IMU must share a mapped timeline."),
            ("synchronization.matching", True, "At least one acceptable image/IMU match is required."),
            ("readiness.image_payloads", True, "Image payload references and integrity must verify."),
        ),
        QualityProfile.POSE_ANALYSIS: (
            ("catalog.dataset_state", True, "Dataset must be active or archived."),
            ("catalog.metadata_valid", True, "Dataset catalog metadata must validate."),
            ("catalog.filesystem_consistency", True, "Catalog and payload storage must be consistent."),
            ("observations.contract_validation", True, "Stored observations must validate."),
            ("observations.poses", True, "At least one valid camera or drone pose is required."),
            ("poses.scale_semantics", True, "Pose scale status must be known, not UNKNOWN."),
        ),
    }

    requirements: list[ReadinessRequirement] = []
    for code, required, description in definitions[profile]:
        check = by_code.get(code)
        status = (
            AssessmentStatus.NOT_EVALUATED
            if check is None
            else check.status
        )
        if (
            required
            and code in {
                "observations.image_frames",
                "observations.imu_samples",
                "observations.poses",
            }
            and check is not None
            and check.metrics.get("count", 1) == 0
        ):
            status = AssessmentStatus.FAIL
        requirements.append(
            ReadinessRequirement(
                code=code,
                required=required,
                status=status,
                description=description,
            )
        )
    required_statuses = [item.status for item in requirements if item.required]
    return ProfileReadiness(
        profile=profile,
        status=_overall_status(required_statuses),
        requirements=tuple(requirements),
    )


def _invalid_metadata_report(
    dataset_id: str,
    schema_version: str,
    profile: QualityProfile,
    error: Exception,
    import_id: str | None = None,
) -> DatasetQualityReport:
    checks = [
        _check(
            "catalog.dataset_state",
            "catalog",
            AssessmentStatus.NOT_EVALUATED,
            "Dataset state could not be trusted because catalog metadata is invalid.",
        ),
        _check(
            "catalog.metadata_valid",
            "catalog",
            AssessmentStatus.FAIL,
            f"Dataset catalog metadata is invalid: {error}",
        ),
    ]
    skipped = (
        ("catalog.filesystem_consistency", "catalog", "Catalog consistency could not be assessed."),
        ("catalog.observation_identity_unique", "catalog", "Observation identity check was not evaluated."),
        ("observations.calibrations", "observations", "Observation scan was not evaluated."),
        ("observations.contract_validation", "observations", "Observation scan was not evaluated."),
        ("observations.image_frames", "observations", "Observation scan was not evaluated."),
        ("observations.imu_samples", "observations", "Observation scan was not evaluated."),
        ("observations.nonempty", "observations", "Observation scan was not evaluated."),
        ("observations.poses", "observations", "Observation scan was not evaluated."),
        ("observations.telemetry", "observations", "Observation scan was not evaluated."),
        ("payload.integrity", "payload", "Payload integrity check was not evaluated."),
        ("temporal.clock_identities", "temporal", "Temporal analysis was not evaluated."),
        ("temporal.duplicate_timestamps", "temporal", "Temporal analysis was not evaluated."),
        ("temporal.image_maximum_gap", "temporal", "Temporal analysis was not evaluated."),
        ("temporal.interval_irregularity", "temporal", "Temporal analysis was not evaluated."),
        ("temporal.maximum_gap", "temporal", "Temporal analysis was not evaluated."),
        ("temporal.monotonicity", "temporal", "Temporal analysis was not evaluated."),
        ("temporal.stream_evaluation", "temporal", "Temporal analysis was not evaluated."),
        ("temporal.timestamp_coverage", "temporal", "Temporal analysis was not evaluated."),
        ("temporal.untimed_calibrations", "temporal", "Calibration timestamp analysis was not evaluated."),
    )
    checks.extend(
        _check(code, category, AssessmentStatus.NOT_EVALUATED, description)
        for code, category, description in skipped
    )
    if profile is QualityProfile.IMAGE_SEQUENCE:
        checks.append(
            _check(
                "readiness.image_payloads",
                "readiness",
                AssessmentStatus.NOT_EVALUATED,
                "Image payload readiness could not be evaluated.",
            )
        )
    elif profile is QualityProfile.IMAGE_IMU:
        checks.extend(
            (
                _check(
                    "readiness.image_payloads",
                    "readiness",
                    AssessmentStatus.NOT_EVALUATED,
                    "Image payload readiness could not be evaluated.",
                ),
                _check(
                    "synchronization.clock_compatibility",
                    "synchronization",
                    AssessmentStatus.NOT_EVALUATED,
                    "Clock compatibility could not be evaluated.",
                ),
                _check(
                    "synchronization.matching",
                    "synchronization",
                    AssessmentStatus.NOT_EVALUATED,
                    "Synchronization matching could not be evaluated.",
                ),
            )
        )
    elif profile is QualityProfile.POSE_ANALYSIS:
        checks.append(
            _check(
                "poses.scale_semantics",
                "poses",
                AssessmentStatus.NOT_EVALUATED,
                "Pose scale semantics could not be evaluated.",
            )
        )
    checks.sort(key=lambda item: (item.category, item.code))
    readiness = _readiness(profile, checks)
    return DatasetQualityReport(
        dataset_id=dataset_id,
        import_id=import_id,
        created_at=datetime.now(timezone.utc),
        dataset_schema_version=schema_version,
        catalog_schema_version=CATALOG_SCHEMA_VERSION,
        profile=profile,
        overall_status=AssessmentStatus.FAIL,
        observation_counts={},
        checks=tuple(checks),
        readiness=readiness,
    )


def assess_dataset(
    store: DatasetStore,
    dataset_id: str,
    *,
    profile: QualityProfile = QualityProfile.GENERAL,
    config: QualityConfig | None = None,
    import_id: str | None = None,
) -> DatasetQualityReport:
    """Analyze catalog and observation metadata without modifying the dataset."""
    if not isinstance(profile, QualityProfile):
        raise TypeError("profile must be a QualityProfile")
    if config is not None and not isinstance(config, QualityConfig):
        raise TypeError("config must be a QualityConfig")
    config = config or QualityConfig()
    with store._reader() as connection:
        dataset_row = connection.execute(
            "SELECT * FROM datasets WHERE dataset_id=?", (dataset_id,)
        ).fetchone()
    if dataset_row is None:
        raise QualityDatasetNotFoundError(f"dataset not found: {dataset_id}")
    try:
        dataset = store._row_to_dataset(dataset_row)
    except (ValidationError, TypeError, ValueError, json.JSONDecodeError) as error:
        version = dataset_row["schema_version"]
        return _invalid_metadata_report(
            dataset_id,
            version if isinstance(version, str) else "unknown",
            profile,
            error,
            import_id,
        )

    checks: list[QualityCheck] = []
    if dataset.status is DatasetStatus.DELETED:
        checks.append(
            _check(
                "catalog.dataset_state",
                "catalog",
                AssessmentStatus.FAIL,
                "Deleted datasets are not eligible for processing.",
            )
        )
    else:
        checks.append(
            _check(
                "catalog.dataset_state",
                "catalog",
                AssessmentStatus.PASS,
                f"Dataset is {dataset.status.value}.",
            )
        )
    checks.append(
        _check(
            "catalog.metadata_valid",
            "catalog",
            AssessmentStatus.PASS,
            "Dataset metadata validated against the strict catalog model.",
            metrics={"dataset_schema_version": dataset.schema_version},
        )
    )

    try:
        if import_id is None:
            consistency = store.check_consistency(dataset_id)
            consistency_valid = consistency.valid
            observation_count = consistency.observation_count
            payload_count = consistency.payload_count
            issues = consistency.issues
        else:
            revision = store.validate_import_revision(
                dataset_id,
                import_id,
                verify_payloads=True,
            )
            consistency_valid = True
            observation_count = revision.observation_count
            payload_count = revision.payload_count
            issues = ()
        consistency_status = AssessmentStatus.FAIL if not consistency_valid else AssessmentStatus.PASS
        checks.append(
            _check(
                "catalog.filesystem_consistency",
                "catalog",
                consistency_status,
                "Catalog references and dataset filesystem are consistent."
                if consistency_valid
                else "Catalog/filesystem inconsistencies were reported.",
                metrics={
                    "observation_count": observation_count,
                    "payload_count": payload_count,
                    "issue_count": len(issues),
                    "issues": json.dumps(
                        list(issues),
                        ensure_ascii=True,
                        separators=(",", ":"),
                    ),
                },
                payload_references=(
                    issue.split(": ", 1)[0].replace("integrity: ", "")
                    for issue in issues
                    if "payload" in issue.lower()
                ),
            )
        )
    except Exception as error:
        consistency = None
        checks.append(
            _check(
                "catalog.filesystem_consistency",
                "catalog",
                AssessmentStatus.FAIL,
                f"Catalog/filesystem check failed: {error}",
            )
        )

    duplicate_rows: tuple[sqlite3.Row, ...]
    with store._reader() as connection:
        membership_join = ""
        membership_filter = ""
        duplicate_parameters: tuple[object, ...] = (dataset_id, _MAX_EVIDENCE_ITEMS)
        count_parameters: tuple[object, ...] = (dataset_id,)
        if import_id is not None:
            membership_join = (
                " JOIN import_observations AS m ON m.dataset_id=o.dataset_id "
                "AND m.kind=o.kind AND m.observation_id=o.observation_id"
            )
            membership_filter = " AND m.import_id=?"
            duplicate_parameters = (dataset_id, import_id, _MAX_EVIDENCE_ITEMS)
            count_parameters = (dataset_id, import_id)
        duplicate_rows = tuple(
            connection.execute(
                "SELECT o.kind, o.observation_id, COUNT(*) AS count FROM observations AS o "
                + membership_join + " WHERE o.dataset_id=?" + membership_filter
                + " GROUP BY o.kind, o.observation_id HAVING COUNT(*) > 1 "
                "ORDER BY o.kind, o.observation_id LIMIT ?",
                duplicate_parameters,
            ).fetchall()
        )
        duplicate_identity_count = connection.execute(
            "SELECT COUNT(*) FROM (SELECT o.kind, o.observation_id FROM observations AS o "
            + membership_join + " WHERE o.dataset_id=?" + membership_filter
            + " GROUP BY o.kind, o.observation_id HAVING COUNT(*) > 1)",
            count_parameters,
        ).fetchone()[0]
    checks.append(
        _check(
            "catalog.observation_identity_unique",
            "catalog",
            AssessmentStatus.FAIL if duplicate_rows else AssessmentStatus.PASS,
            "Observation identities are unique within kind."
            if not duplicate_rows
            else "Duplicate catalog observation identities were found.",
            observation_ids=(row["observation_id"] for row in duplicate_rows),
            metrics={
                "duplicate_identity_count": duplicate_identity_count,
                "duplicate_identity_evidence_count": len(duplicate_rows),
            },
        )
    )

    reader_error: str | None = None
    try:
        reader = DatasetReader(store, dataset_id, import_id=import_id)
    except (InvalidDatasetStateError, DatasetImportRevisionError) as error:
        reader = None
        reader_error = str(error)

    with TemporaryDirectory(prefix="drone3d-quality-") as temporary:
        temporal_db = sqlite3.connect(f"{temporary}/temporal.sqlite3")
        temporal_db.row_factory = sqlite3.Row
        temporal_db.execute(
            "CREATE TABLE events ("
            "stream_kind TEXT NOT NULL, stream_id TEXT NOT NULL, clock_domain TEXT NOT NULL, "
            "clock_id TEXT NOT NULL, timestamp_ns INTEGER NOT NULL, sequence_number INTEGER, "
            "observation_id TEXT NOT NULL, event_index INTEGER NOT NULL)"
        )
        if reader is not None:
            counts = _scan_observations(reader, temporal_db)
        else:
            counts = _Counts(
                observations=Counter(),
                imu_sample_count=0,
                invalid_observations=[],
                invalid_observation_count=0,
                clock_ids={},
                clock_mapping_count=0,
                missing_timestamps=[],
                missing_timestamp_count=0,
                optional_untimed_calibrations=0,
                pose_scale_states=Counter(),
                image_ids=[],
                image_payload_missing_ids=[],
                image_payload_missing_count=0,
                payload_refs=[],
            )

        for kind, code in (
            (ObservationKind.IMAGE_FRAME, "observations.image_frames"),
            (ObservationKind.IMU_SAMPLE, "observations.imu_samples"),
            (ObservationKind.CAMERA_CALIBRATION, "observations.calibrations"),
        ):
            count = counts.observations.get(kind.value, 0)
            if kind is ObservationKind.IMU_SAMPLE:
                count = counts.imu_sample_count
            # Availability is informational unless selected by a readiness profile.
            checks.append(
                _check(
                    code,
                    "observations",
                    AssessmentStatus.PASS if count else AssessmentStatus.WARNING,
                    f"{count} {kind.value} observations are present."
                    if count
                    else f"No {kind.value} observations are present; this may be optional.",
                    metrics={"count": count},
                )
            )
        pose_count = sum(
            counts.observations.get(kind.value, 0)
            for kind in (ObservationKind.CAMERA_POSE, ObservationKind.DRONE_POSE)
        )
        telemetry_count = counts.observations.get(ObservationKind.TELEMETRY.value, 0)
        for code, label, count in (
            ("observations.poses", "pose", pose_count),
            ("observations.telemetry", "telemetry", telemetry_count),
        ):
            checks.append(
                _check(
                    code,
                    "observations",
                    AssessmentStatus.PASS if count else AssessmentStatus.WARNING,
                    f"{count} {label} observations are present."
                    if count
                    else f"No {label} observations are present; this may be optional.",
                    metrics={"count": count},
                )
            )
        total_observations = sum(counts.observations.values())
        checks.append(
            _check(
                "observations.contract_validation",
                "observations",
                AssessmentStatus.FAIL
                if reader is None or counts.invalid_observations
                else AssessmentStatus.PASS,
                "All catalog observations decoded and passed their Phase 2.2 contract."
                if reader is not None and not counts.invalid_observations
                else (
                    f"Reader could not validate the dataset state: {reader_error}"
                    if reader_error
                    else "One or more catalog records are unsupported or invalid."
                ),
                observation_ids=(item[1] for item in counts.invalid_observations),
                metrics={
                    "valid_observation_count": total_observations
                    - counts.invalid_observation_count,
                    "invalid_observation_count": counts.invalid_observation_count,
                    "invalid_observation_evidence_count": len(counts.invalid_observations),
                    "invalid_observations": json.dumps(
                        [
                            {
                                "kind": kind,
                                "observation_id": observation_id,
                                "error": error,
                            }
                            for kind, observation_id, error in sorted(counts.invalid_observations)
                        ],
                        ensure_ascii=True,
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                },
            )
        )
        checks.append(
            _check(
                "observations.nonempty",
                "observations",
                AssessmentStatus.WARNING if total_observations == 0 else AssessmentStatus.PASS,
                "Dataset contains observations."
                if total_observations
                else "Dataset is empty; no processing inputs can be assessed.",
                metrics={"observation_count": total_observations},
            )
        )
        checks.extend(_temporal_checks(temporal_db, counts, config))

        payload_check = next(
            (check for check in checks if check.code == "catalog.filesystem_consistency"),
            None,
        )
        checks.append(
            _check(
                "payload.integrity",
                "payload",
                payload_check.status if payload_check is not None else AssessmentStatus.NOT_EVALUATED,
                "Phase 2.3 consistency verification checked registered payload size/SHA-256 and unregistered files."
                if payload_check is not None
                else "Payload integrity could not be evaluated.",
                payload_references=counts.payload_refs,
                metrics={
                    "payload_count": consistency.payload_count if consistency is not None else None,
                    "integrity_check_reused": consistency is not None,
                },
            )
        )

        if profile is QualityProfile.IMAGE_SEQUENCE:
            image_count = counts.observations.get(ObservationKind.IMAGE_FRAME.value, 0)
            image_payloads_valid = (
                image_count > 0
                and not counts.image_payload_missing_ids
                and payload_check is not None
                and payload_check.status is AssessmentStatus.PASS
                and _check_status(checks, "observations.contract_validation")
                is AssessmentStatus.PASS
            )
            checks.append(
                _check(
                    "readiness.image_payloads",
                    "readiness",
                    AssessmentStatus.PASS if image_payloads_valid else AssessmentStatus.FAIL,
                    "Image frames and referenced payloads are present and verified."
                    if image_payloads_valid
                    else "Image frames or their payload integrity are missing or unverified.",
                    observation_ids=counts.image_ids,
                    payload_references=counts.payload_refs,
                    metrics={
                        "image_count": image_count,
                        "images_without_payload": counts.image_payload_missing_count,
                        "payload_integrity_passed": bool(
                            payload_check is not None
                            and payload_check.status is AssessmentStatus.PASS
                        ),
                    },
                )
            )

        if profile is QualityProfile.IMAGE_IMU:
            image_count = counts.observations.get(ObservationKind.IMAGE_FRAME.value, 0)
            imu_count = counts.imu_sample_count
            timeline = _selected_timeline(counts, config)
            compatible_status = AssessmentStatus.NOT_EVALUATED
            match_status = AssessmentStatus.NOT_EVALUATED
            matched_count = 0
            exact_match_count = 0
            nearest_match_count = 0
            unmatched_image_count = 0
            unmatched_imu_count = 0
            maximum_match_distance: int | None = None
            maximum_uncertainty: int | None = None
            if timeline is not None and reader is not None and image_count and imu_count:
                try:
                    images = _query_stream(
                        reader,
                        (ObservationKind.IMAGE_FRAME,),
                        timeline,
                        config.clock_mappings,
                    )
                    imu = _query_stream(
                        reader,
                        (ObservationKind.IMU_SAMPLE, ObservationKind.IMU_BATCH),
                        timeline,
                        config.clock_mappings,
                    )
                    compatible_status = AssessmentStatus.PASS
                    for group in iter_synchronized_groups(
                        images,
                        imu,
                        maximum_temporal_distance_ns=config.synchronization_tolerance_ns,
                    ):
                        if group.match_kind in {MatchKind.EXACT, MatchKind.NEAREST}:
                            matched_count += 1
                            if group.match_kind is MatchKind.EXACT:
                                exact_match_count += 1
                            else:
                                nearest_match_count += 1
                            maximum_match_distance = max(
                                maximum_match_distance or 0,
                                group.temporal_distance_ns or 0,
                            )
                            maximum_uncertainty = max(
                                maximum_uncertainty or 0,
                                group.uncertainty_ns or 0,
                            )
                        elif group.match_kind is MatchKind.UNMATCHED_IMAGE:
                            unmatched_image_count += 1
                        else:
                            unmatched_imu_count += 1
                    match_status = (
                        AssessmentStatus.PASS
                        if matched_count > 0 and unmatched_image_count == 0
                        else AssessmentStatus.WARNING
                        if matched_count > 0
                        else AssessmentStatus.FAIL
                    )
                except IncompatibleClockDomainError as error:
                    compatible_status = AssessmentStatus.FAIL
                    match_status = AssessmentStatus.NOT_EVALUATED
                    compatibility_description = str(error)
                except Exception as error:
                    compatible_status = AssessmentStatus.FAIL
                    match_status = AssessmentStatus.FAIL
                    compatibility_description = f"Synchronization evaluation failed: {error}"
                else:
                    compatibility_description = (
                        "Image and IMU records were placed on the selected explicit timeline."
                    )
            else:
                compatibility_description = (
                    "No shared clock or explicit mapping selected a common timeline."
                    if timeline is None
                    else "Image or IMU observations are missing."
                )
                if image_count == 0 or imu_count == 0:
                    compatible_status = AssessmentStatus.FAIL
                    match_status = AssessmentStatus.NOT_EVALUATED
            checks.extend(
                [
                    _check(
                        "synchronization.clock_compatibility",
                        "synchronization",
                        compatible_status,
                        compatibility_description,
                        metrics={
                            "selected_clock_domain": timeline.clock_domain.value if timeline else None,
                            "selected_clock_id": timeline.clock_id if timeline else None,
                        },
                    ),
                    _check(
                        "synchronization.matching",
                        "synchronization",
                        match_status,
                        "Image/IMU matches use one-to-one exact or nearest-neighbor associations; "
                        "no interpolation or clock-drift compensation is performed."
                        if match_status is not AssessmentStatus.NOT_EVALUATED
                        else "Synchronization matching could not be evaluated.",
                        metrics={
                            "matched_count": matched_count,
                            "exact_match_count": exact_match_count,
                            "nearest_match_count": nearest_match_count,
                            "unmatched_image_count": unmatched_image_count,
                            "unmatched_imu_count": unmatched_imu_count,
                            "maximum_match_distance_ns": maximum_match_distance,
                            "maximum_combined_uncertainty_ns": maximum_uncertainty,
                            "clock_mapping_count": (
                                len(config.clock_mappings) + counts.clock_mapping_count
                            ),
                        },
                        expected_limits={
                            "synchronization_tolerance_ns": config.synchronization_tolerance_ns
                        },
                    ),
                ]
            )
            image_payloads_valid = (
                image_count > 0
                and not counts.image_payload_missing_ids
                and payload_check is not None
                and payload_check.status is AssessmentStatus.PASS
                and _check_status(checks, "observations.contract_validation")
                is AssessmentStatus.PASS
            )
            checks.append(
                _check(
                    "readiness.image_payloads",
                    "readiness",
                    AssessmentStatus.PASS if image_payloads_valid else AssessmentStatus.FAIL,
                    "Image payload references and registered payload integrity are verified."
                    if image_payloads_valid
                    else "Image payloads are missing or were not verified.",
                    observation_ids=counts.image_payload_missing_ids,
                    payload_references=counts.payload_refs,
                )
            )

        if profile is QualityProfile.POSE_ANALYSIS:
            unknown_scale_count = counts.pose_scale_states.get("unknown", 0)
            pose_status = (
                AssessmentStatus.FAIL
                if pose_count == 0
                else AssessmentStatus.FAIL
                if unknown_scale_count
                else AssessmentStatus.PASS
            )
            checks.append(
                _check(
                    "poses.scale_semantics",
                    "poses",
                    pose_status,
                    "Pose records have explicit non-unknown scale status."
                    if pose_count and not unknown_scale_count
                    else "Pose scale is unknown for one or more records."
                    if pose_count
                    else "No pose records are available.",
                    metrics={
                        "pose_count": pose_count,
                        "unknown_scale_count": unknown_scale_count,
                        "scale_status_values": json.dumps(
                            dict(sorted(counts.pose_scale_states.items())),
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                    },
                )
            )
        temporal_db.close()

    # Keep one result per code and make ordering part of the public report contract.
    by_code = {check.code: check for check in checks}
    checks = sorted(by_code.values(), key=lambda check: (check.category, check.code))
    readiness = _readiness(profile, checks)
    overall = _overall_status([check.status for check in checks])
    return DatasetQualityReport(
        dataset_id=dataset_id,
        import_id=import_id,
        created_at=datetime.now(timezone.utc),
        dataset_schema_version=dataset.schema_version,
        catalog_schema_version=CATALOG_SCHEMA_VERSION,
        profile=profile,
        overall_status=overall,
        observation_counts=dict(sorted(counts.observations.items())),
        checks=tuple(checks),
        readiness=readiness,
    )


def render_report(report: DatasetQualityReport) -> str:
    """Render a stable human-readable summary from a structured report."""
    lines = [
        f"# Dataset quality: {report.dataset_id}",
        "",
        f"- Profile: `{report.profile.value}`",
        f"- Overall: **{report.overall_status.value}**",
        f"- Dataset schema: `{report.dataset_schema_version}`",
        f"- Catalog schema: `{report.catalog_schema_version}`",
        f"- Created: `{report.created_at.isoformat()}`",
        f"- Profile readiness: **{report.readiness.status.value}**",
        "",
        "## Checks",
        "",
        "| Status | Code | Description |",
        "| --- | --- | --- |",
    ]
    for check in report.checks:
        description = check.description.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {check.status.value} | `{check.code}` | {description} |")
    lines.extend(["", "## Readiness requirements", ""])
    for item in report.readiness.requirements:
        marker = "required" if item.required else "optional"
        lines.append(
            f"- `{item.status.value}` ({marker}) `{item.code}` — {item.description}"
        )
    lines.extend(["", "## Observation counts", ""])
    if report.observation_counts:
        lines.extend(
            f"- `{kind}`: {count}"
            for kind, count in sorted(report.observation_counts.items())
        )
    else:
        lines.append("- No observations.")
    return "\n".join(lines)
