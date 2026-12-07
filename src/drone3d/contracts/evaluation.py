"""Model-independent contracts for reconstruction evaluation."""

from enum import Enum
from hashlib import sha256
import json
from typing import Literal

from pydantic import Field, field_validator, model_validator

from .base import ContractModel
from .geometry import RigidTransform
from .primitives import CoordinateFrame, ScaleStatus
from .synchronization import TimestampAssociation


class EvaluationPoseDirection(str, Enum):
    CAMERA_TO_WORLD = "cam2w"
    WORLD_TO_CAMERA = "world2cam"


class EvaluationTranslationUnit(str, Enum):
    METER = "meter"
    RELATIVE_UNKNOWN = "relative_unknown"
    UNITLESS = "unitless"


class EvaluationTrajectorySource(str, Enum):
    RECONSTRUCTION_ARTIFACT = "reconstruction_artifact"
    INLINE_TRAJECTORY = "inline_trajectory"


class EvaluationRequestStatus(str, Enum):
    PENDING = "pending"
    VALID = "valid"
    REJECTED = "rejected"


class EvaluationIssueCategory(str, Enum):
    INVALID_REQUEST = "invalid_request"
    INCOMPATIBLE_COORDINATE_SEMANTICS = "incompatible_coordinate_semantics"
    INSUFFICIENT_GROUND_TRUTH_COVERAGE = "insufficient_ground_truth_coverage"
    INVALID_PREDICTION_DATA = "invalid_prediction_data"
    INVALID_GROUND_TRUTH_DATA = "invalid_ground_truth_data"


class EvaluationIssueReason(str, Enum):
    EMPTY_FRAME_IDS = "empty_frame_ids"
    DUPLICATE_PREDICTION_FRAME_ID = "duplicate_prediction_frame_id"
    DUPLICATE_GROUND_TRUTH_FRAME_ID = "duplicate_ground_truth_frame_id"
    MISSING_PREDICTION_FRAME = "missing_prediction_frame"
    MISSING_GROUND_TRUTH_FRAME = "missing_ground_truth_frame"
    UNMATCHED_PREDICTION_FRAME = "unmatched_prediction_frame"
    UNMATCHED_GROUND_TRUTH_FRAME = "unmatched_ground_truth_frame"
    INVALID_POSE_DIRECTION = "invalid_pose_direction"
    COORDINATE_FRAME_MISMATCH = "coordinate_frame_mismatch"
    TRANSLATION_UNIT_MISMATCH = "translation_unit_mismatch"
    SCALE_MISMATCH = "scale_mismatch"
    INVALID_POSE_VALUE = "invalid_pose_value"
    INVALID_FRAME_ID = "invalid_frame_id"


class EvaluationConfiguration(ContractModel):
    require_exact_frame_coverage: bool = False
    minimum_correspondence_count: int = Field(default=1, ge=1)


class GroundTruthReference(ContractModel):
    ground_truth_id: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    frame_ids: tuple[str, ...]
    coordinate_frame: CoordinateFrame
    pose_direction: EvaluationPoseDirection
    translation_unit: EvaluationTranslationUnit
    scale_status: ScaleStatus
    source_artifact_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    timestamps: tuple[TimestampAssociation, ...] = ()
    dataset_import_id: str | None = None

    @field_validator("frame_ids")
    @classmethod
    def validate_frame_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not frame_id.strip() for frame_id in value):
            raise ValueError("frame IDs cannot be blank")
        return value


class PredictionReference(ContractModel):
    reconstruction_run_id: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    frame_ids: tuple[str, ...]
    trajectory_source: EvaluationTrajectorySource
    source_artifact_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    coordinate_frame: CoordinateFrame
    pose_direction: EvaluationPoseDirection
    translation_unit: EvaluationTranslationUnit
    scale_status: ScaleStatus
    timestamps: tuple[TimestampAssociation, ...] = ()
    dataset_import_id: str | None = None

    @field_validator("frame_ids")
    @classmethod
    def validate_frame_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not frame_id.strip() for frame_id in value):
            raise ValueError("frame IDs cannot be blank")
        return value


class EvaluationPoseSample(ContractModel):
    frame_id: str = Field(min_length=1)
    transform: RigidTransform
    pose_direction: EvaluationPoseDirection
    coordinate_frame: CoordinateFrame
    translation_unit: EvaluationTranslationUnit
    scale_status: ScaleStatus
    timestamp: TimestampAssociation | None = None


class EvaluationRequest(ContractModel):
    evaluation_id: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    dataset_import_id: str | None = None
    reconstruction_run_id: str = Field(min_length=1)
    ground_truth: GroundTruthReference
    prediction: PredictionReference
    configuration: EvaluationConfiguration = Field(default_factory=EvaluationConfiguration)

    @model_validator(mode="after")
    def validate_request_identity(self) -> "EvaluationRequest":
        if self.dataset_id != self.ground_truth.dataset_id:
            raise ValueError("evaluation dataset ID must match ground-truth dataset ID")
        if self.dataset_id != self.prediction.dataset_id:
            raise ValueError("evaluation dataset ID must match prediction dataset ID")
        if self.reconstruction_run_id != self.prediction.reconstruction_run_id:
            raise ValueError("evaluation run ID must match prediction reconstruction run ID")
        for reference in (self.ground_truth, self.prediction):
            if (
                self.dataset_import_id is not None
                and reference.dataset_import_id != self.dataset_import_id
            ):
                raise ValueError("evaluation references must use the request's exact dataset import")
        reference_imports = {
            reference.dataset_import_id
            for reference in (self.ground_truth, self.prediction)
            if reference.dataset_import_id is not None
        }
        if len(reference_imports) > 1:
            raise ValueError("prediction and ground truth must use the same dataset import")
        return self


class FrameCorrespondence(ContractModel):
    frame_id: str = Field(min_length=1)
    prediction_source_index: int = Field(ge=0)
    ground_truth_source_index: int = Field(ge=0)


class FrameCorrespondenceReport(ContractModel):
    correspondences: tuple[FrameCorrespondence, ...] = ()
    duplicate_prediction_frame_ids: tuple[str, ...] = ()
    duplicate_ground_truth_frame_ids: tuple[str, ...] = ()
    missing_prediction_frames: tuple[str, ...] = ()
    missing_ground_truth_frames: tuple[str, ...] = ()
    unmatched_prediction_frames: tuple[str, ...] = ()
    unmatched_ground_truth_frames: tuple[str, ...] = ()


class EvaluationInputIssue(ContractModel):
    category: EvaluationIssueCategory
    reason: EvaluationIssueReason
    message: str = Field(min_length=1)
    frame_id: str | None = None


class EvaluationInputValidationReport(ContractModel):
    status: EvaluationRequestStatus
    issues: tuple[EvaluationInputIssue, ...] = ()
    correspondence: FrameCorrespondenceReport | None = None


class MetricStatus(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    INVALID_INPUT = "invalid_input"
    INSUFFICIENT_DATA = "insufficient_data"
    FAILED = "failed"
    NOT_SUPPORTED = "not_supported"


class AlignmentMode(str, Enum):
    NONE = "none"
    SE3 = "se3"
    SIM3 = "sim3"


class RPEFrameInterval(str, Enum):
    CONSECUTIVE_CORRESPONDENCES = "consecutive_correspondences"


class MetricAlignment(ContractModel):
    mode: AlignmentMode
    scale_changed_interpretation: bool = False
    source_frame: CoordinateFrame | None = None
    destination_frame: CoordinateFrame | None = None


class MetricDiagnostic(ContractModel):
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    frame_id: str | None = None


class MetricResult(ContractModel):
    metric_id: str = Field(min_length=1)
    metric_name: str = Field(min_length=1)
    metric_version: str = Field(min_length=1)
    evaluation_id: str = Field(min_length=1)
    status: MetricStatus
    numeric_result: dict[str, float] = Field(default_factory=dict)
    output_unit: str | None = None
    valid_sample_count: int = Field(default=0, ge=0)
    rejected_sample_count: int = Field(default=0, ge=0)
    diagnostics: tuple[MetricDiagnostic, ...] = ()
    alignment: MetricAlignment | None = None
    configuration: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_numeric_status(self) -> "MetricResult":
        if self.status in {
            MetricStatus.INVALID_INPUT,
            MetricStatus.INSUFFICIENT_DATA,
            MetricStatus.FAILED,
            MetricStatus.NOT_SUPPORTED,
        } and self.numeric_result:
            raise ValueError("non-numeric metric status cannot contain a numeric result")
        if self.status is MetricStatus.SUCCESS and not self.numeric_result:
            raise ValueError("successful metric result requires numeric output")
        return self


class MetricAggregateReport(ContractModel):
    evaluation_id: str = Field(min_length=1)
    results: tuple[MetricResult, ...] = ()


class EvaluationReportStatus(str, Enum):
    SUCCEEDED = "succeeded"
    PARTIAL = "partial"
    INVALID = "invalid"
    FAILED = "failed"


class EvaluationProvenance(ContractModel):
    software_version: str | None = None
    runtime_name: str | None = None
    runtime_version: str | None = None
    backend: str | None = None
    dataset_schema_version: int | None = Field(default=None, ge=1)
    dataset_import_id: str | None = None
    evaluation_definition_version: str = "3.7d/1"


class EvaluationWarning(ContractModel):
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    frame_id: str | None = None


class EvaluationInputSnapshot(ContractModel):
    """Immutable typed pose inputs supplied to one evaluation execution."""

    prediction_poses: tuple[EvaluationPoseSample, ...]
    ground_truth_poses: tuple[EvaluationPoseSample, ...]
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_digest(self) -> "EvaluationInputSnapshot":
        canonical = json.dumps(
            {
                "prediction_poses": [item.model_dump(mode="json") for item in self.prediction_poses],
                "ground_truth_poses": [item.model_dump(mode="json") for item in self.ground_truth_poses],
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        if sha256(canonical.encode("utf-8")).hexdigest() != self.sha256:
            raise ValueError("evaluation input snapshot digest does not match its content")
        return self


class EvaluationReport(ContractModel):
    schema_version: Literal["1.0"] = "1.0"
    evaluation_id: str = Field(min_length=1)
    created_at: str
    request: EvaluationRequest
    status: EvaluationReportStatus
    validation: EvaluationInputValidationReport
    metric_report: MetricAggregateReport
    provenance: EvaluationProvenance = Field(default_factory=EvaluationProvenance)
    warnings: tuple[EvaluationWarning, ...] = ()
    input_snapshot: EvaluationInputSnapshot | None = None
