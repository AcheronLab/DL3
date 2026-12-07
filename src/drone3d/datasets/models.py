"""Validated dataset catalog and ingestion result models."""

from datetime import datetime
from enum import Enum
import re
from typing import Literal

from pydantic import Field, field_validator, model_validator

from drone3d.contracts.base import ContractModel

DATASET_SCHEMA_VERSION = "1.0"
CATALOG_SCHEMA_VERSION = 2
DATASET_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
JsonScalar = str | int | float | bool | None


class DatasetStatus(str, Enum):
    ACTIVE = "active"
    ARCHIVED = "archived"
    DELETED = "deleted"


class ValidationStatus(str, Enum):
    NOT_VALIDATED = "not_validated"
    VALID = "valid"
    INVALID = "invalid"


class ObservationKind(str, Enum):
    IMAGE_FRAME = "image_frame"
    IMU_SAMPLE = "imu_sample"
    IMU_BATCH = "imu_batch"
    CAMERA_CALIBRATION = "camera_calibration"
    CAMERA_POSE = "camera_pose"
    DRONE_POSE = "drone_pose"
    TRANSFORM = "transform"
    TELEMETRY = "telemetry"


class DatasetSource(ContractModel):
    """Optional source device/recording identity supplied by the importer."""

    source_id: str
    source_type: str | None = None
    metadata: dict[str, JsonScalar] = Field(default_factory=dict)

    @field_validator("source_id", "source_type")
    @classmethod
    def validate_nonblank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("source identifiers and types cannot be blank")
        return value

    @field_validator("metadata")
    @classmethod
    def validate_metadata(cls, value: dict[str, JsonScalar]) -> dict[str, JsonScalar]:
        _validate_metadata(value)
        return value


class DatasetMetadata(ContractModel):
    """Versioned dataset identity and catalog metadata."""

    dataset_id: str
    name: str = Field(min_length=1, max_length=200)
    description: str | None = None
    schema_version: Literal["1.0"] = DATASET_SCHEMA_VERSION
    created_at: datetime
    modified_at: datetime
    source: DatasetSource | None = None
    status: DatasetStatus = DatasetStatus.ACTIVE
    validation_status: ValidationStatus = ValidationStatus.NOT_VALIDATED
    metadata: dict[str, JsonScalar] = Field(default_factory=dict)

    @field_validator("dataset_id")
    @classmethod
    def validate_dataset_id(cls, value: str) -> str:
        if not DATASET_ID_PATTERN.fullmatch(value) or value in {".", ".."}:
            raise ValueError("dataset_id must be a safe stable identifier")
        return value

    @field_validator("name")
    @classmethod
    def validate_name_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("dataset name cannot be blank")
        return value

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str | None) -> str | None:
        if value is not None and len(value) > 4000:
            raise ValueError("dataset description cannot exceed 4000 characters")
        return value

    @field_validator("created_at", "modified_at")
    @classmethod
    def require_timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("dataset timestamps must be timezone-aware")
        return value

    @field_validator("metadata")
    @classmethod
    def validate_metadata(cls, value: dict[str, JsonScalar]) -> dict[str, JsonScalar]:
        _validate_metadata(value)
        return value

    @model_validator(mode="after")
    def validate_modified_time(self) -> "DatasetMetadata":
        if self.modified_at < self.created_at:
            raise ValueError("modified_at cannot precede created_at")
        return self


class DatasetUpdate(ContractModel):
    """Partial metadata update; explicitly supplied null clears nullable fields."""

    name: str | None = None
    description: str | None = None
    source: DatasetSource | None = None
    metadata: dict[str, JsonScalar] | None = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("dataset name cannot be blank")
        return value

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str | None) -> str | None:
        if value is not None and len(value) > 4000:
            raise ValueError("dataset description cannot exceed 4000 characters")
        return value

    @field_validator("metadata")
    @classmethod
    def validate_metadata(cls, value: dict[str, JsonScalar] | None) -> dict[str, JsonScalar] | None:
        if value is not None:
            _validate_metadata(value)
        return value


class DatasetStatistics(ContractModel):
    dataset_id: str
    observation_counts: dict[str, int]
    payload_count: int
    payload_bytes: int


class DatasetSummary(ContractModel):
    dataset: DatasetMetadata
    statistics: DatasetStatistics


class DatasetImportMetadata(ContractModel):
    dataset_id: str
    import_id: str
    format_version: str
    observation_count: int = Field(ge=0)
    payload_count: int = Field(ge=0)
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def require_timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("dataset import timestamps must be timezone-aware")
        return value


class CatalogStatistics(ContractModel):
    dataset_count: int
    active_dataset_count: int
    archived_dataset_count: int
    deleted_dataset_count: int
    observation_count: int
    payload_count: int
    payload_bytes: int


class StoredObservation(ContractModel):
    dataset_id: str
    kind: ObservationKind
    observation_id: str
    record: dict[str, object]
    payload_sha256: str | None = None
    source_path: str | None = None


class ImportResult(ContractModel):
    dataset_id: str
    import_id: str
    added_observations: int
    duplicate_observations: int
    payload_count: int
    idempotent: bool


class IntegrityIssue(ContractModel):
    path: str
    reason: str


class IntegrityReport(ContractModel):
    dataset_id: str
    checked_payloads: int
    issues: tuple[IntegrityIssue, ...]

    @property
    def valid(self) -> bool:
        return not self.issues


class ConsistencyReport(ContractModel):
    dataset_id: str
    valid: bool
    observation_count: int
    payload_count: int
    issues: tuple[str, ...]


def _validate_metadata(value: dict[str, JsonScalar]) -> None:
    from math import isfinite

    for key, item in value.items():
        if not key.strip():
            raise ValueError("metadata keys cannot be blank")
        if isinstance(item, float) and not isfinite(item):
            raise ValueError("metadata numbers must be finite")
