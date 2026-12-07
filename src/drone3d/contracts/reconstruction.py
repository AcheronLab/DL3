"""Reconstruction contracts for legacy two-view and generalized adapters."""

from enum import Enum
from math import isclose, isfinite
from typing import Literal

from pydantic import Field, field_validator, model_validator

from .base import ContractModel
from .calibration import CameraCalibration, DistortionModel
from .geometry import Matrix3x3, Vector3
from .primitives import ScaleStatus
from .image import ImageFrameMetadata, PixelFormat


class ReconstructionStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    INSUFFICIENT_DATA = "insufficient_data"
    NOT_AVAILABLE = "not_available"
    NOT_IMPLEMENTED = "not_implemented"
    QUALITY_REJECTED = "quality_rejected"
    CANCELLED = "cancelled"


TERMINAL_RECONSTRUCTION_STATUSES = frozenset({
    ReconstructionStatus.SUCCEEDED,
    ReconstructionStatus.FAILED,
    ReconstructionStatus.INSUFFICIENT_DATA,
    ReconstructionStatus.NOT_AVAILABLE,
    ReconstructionStatus.NOT_IMPLEMENTED,
    ReconstructionStatus.QUALITY_REJECTED,
    ReconstructionStatus.CANCELLED,
})


def validate_reconstruction_transition(
    current: ReconstructionStatus,
    requested: ReconstructionStatus,
) -> None:
    allowed = {
        ReconstructionStatus.PENDING: {
            ReconstructionStatus.RUNNING,
            ReconstructionStatus.FAILED,
            ReconstructionStatus.CANCELLED,
        },
        ReconstructionStatus.RUNNING: TERMINAL_RECONSTRUCTION_STATUSES,
    }
    if current in TERMINAL_RECONSTRUCTION_STATUSES:
        raise ValueError(
            f"terminal reconstruction state {current.value} cannot transition to {requested.value}"
        )
    if requested not in allowed.get(current, set()):
        raise ValueError(
            f"invalid reconstruction state transition: {current.value} -> {requested.value}"
        )


class ReconstructionPreflightStatus(str, Enum):
    READY = "ready"
    FAILED = "failed"
    INSUFFICIENT_DATA = "insufficient_data"


class ReconstructionFailureReason(str, Enum):
    MISSING_IMAGE = "missing_image"
    UNSUPPORTED_IMAGE_FORMAT = "unsupported_image_format"
    MISSING_CALIBRATION = "missing_calibration"
    INVALID_CALIBRATION = "invalid_calibration"
    INVALID_INTRINSICS = "invalid_intrinsics"
    DIMENSION_MISMATCH = "dimension_mismatch"
    DUPLICATE_IMAGE = "duplicate_image"
    INSUFFICIENT_IMAGES = "insufficient_images"
    INVALID_SOURCE_REFERENCE = "invalid_source_reference"
    SOURCE_INTEGRITY_FAILURE = "source_integrity_failure"
    DATASET_IMPORT_UNAVAILABLE = "dataset_import_unavailable"
    DATASET_IMPORT_MISMATCH = "dataset_import_mismatch"
    DECODE_FAILURE = "decode_failure"
    INCOMPATIBLE_TIMELINE = "incompatible_timeline"
    UNSUPPORTED_DISTORTION = "unsupported_distortion"
    ALGORITHM_NOT_CONFIGURED = "algorithm_not_configured"
    ALGORITHM_NOT_AVAILABLE = "algorithm_not_available"
    INTERRUPTED_RUN = "interrupted_run"
    INSUFFICIENT_FEATURES = "insufficient_features"
    INSUFFICIENT_MATCHES = "insufficient_matches"
    INSUFFICIENT_INLIERS = "insufficient_inliers"
    INSUFFICIENT_PARALLAX = "insufficient_parallax"
    POSE_RECOVERY_FAILED = "pose_recovery_failed"
    DEGENERATE_GEOMETRY = "degenerate_geometry"
    INSUFFICIENT_CHEIRALITY = "insufficient_cheirality"
    TRIANGULATION_FAILED = "triangulation_failed"
    EXCESSIVE_REPROJECTION_ERROR = "excessive_reprojection_error"
    ARTIFACT_CREATION_FAILED = "artifact_creation_failed"
    ARTIFACT_PERSISTENCE_FAILED = "artifact_persistence_failed"
    TERMINAL_STATE_PERSISTENCE_FAILED = "terminal_state_persistence_failed"


class ReconstructionObservationReference(ContractModel):
    """Typed reference to one observation used as reconstruction input."""

    dataset_id: str = Field(min_length=1)
    import_id: str | None = None
    observation_kind: Literal[
        "image_frame", "camera_calibration", "imu_sample", "imu_batch", "camera_pose", "other"
    ]
    observation_id: str = Field(min_length=1)
    payload_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class ReconstructionInputCollection(ContractModel):
    """Ordered collection of observations supplied to a reconstruction adapter."""

    dataset_id: str = Field(min_length=1)
    import_id: str | None = None
    observations: tuple[ReconstructionObservationReference, ...]
    calibration_observation_id: str | None = None

    @model_validator(mode="after")
    def validate_collection(self) -> "ReconstructionInputCollection":
        if not self.observations:
            raise ValueError("reconstruction input collection cannot be empty")
        identities = {
            (item.dataset_id, item.import_id, item.observation_kind, item.observation_id)
            for item in self.observations
        }
        if len(identities) != len(self.observations):
            raise ValueError("reconstruction input observations must be distinct")
        if any(item.dataset_id != self.dataset_id for item in self.observations):
            raise ValueError("reconstruction inputs must belong to one dataset")
        if any(item.import_id != self.import_id for item in self.observations):
            raise ValueError("reconstruction inputs must belong to one dataset import")
        return self


class ReconstructionInputSelection(ContractModel):
    """Dataset-local selection for one or more reconstruction observations."""

    dataset_id: str = Field(min_length=1)
    import_id: str | None = None
    image_observation_ids: tuple[str, ...]
    calibration_observation_id: str | None = None
    observations: tuple[ReconstructionObservationReference, ...] = ()

    @field_validator("dataset_id", "import_id", "calibration_observation_id")
    @classmethod
    def reject_blank_identifiers(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("reconstruction identifiers cannot be blank")
        return value

    @field_validator("image_observation_ids")
    @classmethod
    def validate_image_identifiers(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("reconstruction requires at least one image observation")
        if any(not identifier.strip() for identifier in value):
            raise ValueError("reconstruction identifiers cannot be blank")
        if len(set(value)) != len(value):
            raise ValueError("reconstruction image observations must be distinct")
        return value


class ReconstructionImageSource(ContractModel):
    """Validated immutable source identity for one selected image."""

    dataset_id: str = Field(min_length=1)
    import_id: str | None = None
    observation_kind: Literal["image_frame"]
    observation_id: str = Field(min_length=1)
    source_path: str = Field(min_length=1)
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    metadata: ImageFrameMetadata

    @model_validator(mode="after")
    def validate_image_identity(self) -> "ReconstructionImageSource":
        if self.observation_kind != "image_frame":
            raise ValueError("reconstruction source must be an image_frame")
        if self.observation_id != self.metadata.frame_id:
            raise ValueError("source observation ID must match image frame ID")
        if self.import_id is not None and not self.import_id.strip():
            raise ValueError("source import ID cannot be blank")
        return self


class SelectedImagePair(ContractModel):
    """Two chronologically ordered images and their shared calibration."""

    first: ReconstructionImageSource
    second: ReconstructionImageSource
    calibration_observation_id: str = Field(min_length=1)
    calibration: CameraCalibration

    @model_validator(mode="after")
    def validate_pair(self) -> "SelectedImagePair":
        first, second = self.first, self.second
        if first.dataset_id != second.dataset_id:
            raise ValueError("selected images must belong to one dataset")
        if first.import_id != second.import_id:
            raise ValueError("selected images must belong to one dataset import")
        if first.observation_id == second.observation_id:
            raise ValueError("selected image observations must be distinct")
        if first.payload_sha256 == second.payload_sha256:
            raise ValueError("selected image payloads must be distinct")
        if first.metadata.camera_id != second.metadata.camera_id:
            raise ValueError("selected images must use one camera")
        if first.metadata.resolution != second.metadata.resolution:
            raise ValueError("selected image dimensions must match")
        if self.calibration.camera_id != first.metadata.camera_id:
            raise ValueError("calibration camera_id does not match the selected images")
        if self.calibration.resolution != first.metadata.resolution:
            raise ValueError("calibration resolution does not match the selected images")
        first_time = first.metadata.capture_timestamp.source_timestamp
        second_time = second.metadata.capture_timestamp.source_timestamp
        if (first_time.clock_domain, first_time.clock_id) != (
            second_time.clock_domain,
            second_time.clock_id,
        ):
            raise ValueError("selected images must share a source clock timeline")
        if first_time.value_ns >= second_time.value_ns:
            raise ValueError("selected images must be ordered by distinct capture times")
        return self


class ReconstructionCoordinateFrame(ContractModel):
    """Per-run local frame; its axes are the first camera's optical axes."""

    frame_id: str = Field(min_length=1)
    origin_observation_id: str = Field(min_length=1)
    axes: Literal["camera_optical"] = "camera_optical"
    handedness: Literal["right_handed"] = "right_handed"


class RelativeCameraPose(ContractModel):
    """T_local_camera; translation is relative and has no metric unit."""

    observation_id: str = Field(min_length=1)
    rotation: Matrix3x3
    translation_relative: Vector3
    translation_scale: Literal["unknown_relative"] = "unknown_relative"

    @field_validator("rotation")
    @classmethod
    def validate_rotation(cls, value: Matrix3x3) -> Matrix3x3:
        if any(not isfinite(component) for row in value for component in row):
            raise ValueError("camera rotation must be finite")
        for row in range(3):
            for other in range(3):
                dot = sum(value[row][axis] * value[other][axis] for axis in range(3))
                expected = 1.0 if row == other else 0.0
                if not isclose(dot, expected, rel_tol=0.0, abs_tol=1e-6):
                    raise ValueError("camera rotation must be orthonormal")
        determinant = (
            value[0][0] * (value[1][1] * value[2][2] - value[1][2] * value[2][1])
            - value[0][1] * (value[1][0] * value[2][2] - value[1][2] * value[2][0])
            + value[0][2] * (value[1][0] * value[2][1] - value[1][1] * value[2][0])
        )
        if not isclose(determinant, 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError("camera rotation must be right-handed")
        return value


class FeatureObservation(ContractModel):
    observation_id: str = Field(min_length=1)
    feature_index: int = Field(ge=0)
    x_px: float
    y_px: float

    @field_validator("x_px", "y_px")
    @classmethod
    def validate_pixel_coordinate(cls, value: float) -> float:
        if not isfinite(value) or value < 0:
            raise ValueError("feature pixel coordinates must be finite and nonnegative")
        return value


class FeatureCorrespondence(ContractModel):
    correspondence_id: str = Field(min_length=1)
    first: FeatureObservation
    second: FeatureObservation
    descriptor_distance: float = Field(ge=0)
    geometric_inlier: bool

    @field_validator("descriptor_distance")
    @classmethod
    def validate_distance(cls, value: float) -> float:
        if not isfinite(value):
            raise ValueError("descriptor distance must be finite")
        return value

    @model_validator(mode="after")
    def validate_pair(self) -> "FeatureCorrespondence":
        if self.first.observation_id == self.second.observation_id:
            raise ValueError("correspondence must reference two different observations")
        return self


class SparseReconstructionPoint(ContractModel):
    point_id: str = Field(min_length=1)
    coordinates_relative: Vector3
    correspondence_id: str = Field(min_length=1)
    coordinate_unit: Literal["relative_unknown_scale"] = "relative_unknown_scale"


class ReconstructionGeometryRepresentation(str, Enum):
    POSE_ONLY = "pose_only"
    SPARSE_POINT_CLOUD = "sparse_point_cloud"
    DENSE_POINT_CLOUD = "dense_point_cloud"
    DEPTH_MAP = "depth_map"
    CAMERA_TRAJECTORY = "camera_trajectory"
    CONFIDENCE_MAP = "confidence_map"
    MESH = "mesh"
    MIXED = "mixed"
    OTHER = "other"


class ReconstructionCoordinateKind(str, Enum):
    LOCAL_RECONSTRUCTION = "local_reconstruction"
    WORLD = "world"
    CAMERA = "camera"


class ReconstructionPoseDirection(str, Enum):
    CAMERA_TO_WORLD = "camera_to_world"
    WORLD_TO_CAMERA = "world_to_camera"
    LOCAL_CAMERA_TRANSFORM = "local_camera_transform"


class ReconstructionCoordinateUnit(str, Enum):
    METER = "meter"
    RELATIVE_UNKNOWN = "relative_unknown"
    UNITLESS = "unitless"


class ReconstructionCoordinateSemantics(ContractModel):
    """Canonical frame description; it does not reinterpret existing transforms."""

    frame_id: str = Field(min_length=1)
    kind: ReconstructionCoordinateKind
    pose_direction: ReconstructionPoseDirection | None = None
    unit: ReconstructionCoordinateUnit | None = None

    @model_validator(mode="after")
    def validate_pose_direction(self) -> "ReconstructionCoordinateSemantics":
        if self.kind is ReconstructionCoordinateKind.LOCAL_RECONSTRUCTION:
            if self.pose_direction not in (
                ReconstructionPoseDirection.LOCAL_CAMERA_TRANSFORM,
                None,
            ):
                raise ValueError("local reconstruction poses require local transform semantics")
        elif self.kind is ReconstructionCoordinateKind.WORLD:
            if self.pose_direction not in (
                ReconstructionPoseDirection.CAMERA_TO_WORLD,
                ReconstructionPoseDirection.WORLD_TO_CAMERA,
            ):
                raise ValueError("world coordinates require an explicit pose direction")
        elif self.kind is ReconstructionCoordinateKind.CAMERA:
            if self.pose_direction not in (
                ReconstructionPoseDirection.CAMERA_TO_WORLD,
                ReconstructionPoseDirection.WORLD_TO_CAMERA,
                None,
            ):
                raise ValueError("camera coordinates have invalid pose semantics")
        if self.unit is ReconstructionCoordinateUnit.RELATIVE_UNKNOWN:
            if self.kind is ReconstructionCoordinateKind.WORLD:
                raise ValueError("world coordinates cannot use relative_unknown unit")
        return self


class ReconstructionAlgorithmIdentity(ContractModel):
    algorithm_name: str = Field(min_length=1)
    algorithm_version: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    checkpoint_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    effective_config: dict[str, object] = Field(default_factory=dict)


class ReconstructionExecutionEnvironment(ContractModel):
    runtime_name: str | None = None
    runtime_version: str | None = None
    backend: Literal["cpu", "cuda", "rocm", "other", "unknown"] | None = None
    dependency_versions: dict[str, str] = Field(default_factory=dict)
    execution_config: dict[str, object] = Field(default_factory=dict)


class ReconstructionProvenance(ContractModel):
    dataset_schema_version: int | None = Field(default=None, ge=1)
    dataset_import_id: str | None = Field(default=None, min_length=1)


class ReconstructionMetadata(ContractModel):
    schema_version: Literal["1.0"] = "1.0"
    geometry_representations: tuple[ReconstructionGeometryRepresentation, ...]
    scale_status: ScaleStatus
    algorithm: ReconstructionAlgorithmIdentity
    coordinate: ReconstructionCoordinateSemantics | None = None
    execution_environment: ReconstructionExecutionEnvironment | None = None
    provenance: ReconstructionProvenance | None = None
    adapter_diagnostics: dict[str, object] = Field(default_factory=dict)

    @field_validator("geometry_representations")
    @classmethod
    def require_geometry_representations(
        cls,
        value: tuple[ReconstructionGeometryRepresentation, ...],
    ) -> tuple[ReconstructionGeometryRepresentation, ...]:
        if not value:
            raise ValueError("reconstruction metadata requires at least one geometry representation")
        return value


class ReconstructionQuality(ContractModel):
    first_feature_count: int = Field(ge=0)
    second_feature_count: int = Field(ge=0)
    candidate_correspondence_count: int = Field(ge=0)
    geometric_inlier_count: int = Field(ge=0)
    triangulated_point_count: int = Field(ge=0)
    rejected_point_count: int = Field(ge=0)
    median_reprojection_error_px: float | None = Field(default=None, ge=0)
    median_parallax_degrees: float | None = Field(default=None, ge=0, le=180)
    first_feature_count_observed: int | None = Field(default=None, ge=0)
    second_feature_count_observed: int | None = Field(default=None, ge=0)
    ratio_filtered_match_count: int | None = Field(default=None, ge=0)
    mutual_match_count: int | None = Field(default=None, ge=0)
    spatial_distribution_bins: int | None = Field(default=None, ge=0)
    homography_inlier_ratio: float | None = Field(default=None, ge=0, le=1)
    essential_matrix_inlier_count: int | None = Field(default=None, ge=0)
    pose_support_ratio: float | None = Field(default=None, ge=0, le=1)
    positive_depth_support_ratio: float | None = Field(default=None, ge=0, le=1)
    first_inlier_spatial_bin_count: int | None = Field(default=None, ge=0)
    second_inlier_spatial_bin_count: int | None = Field(default=None, ge=0)
    first_inlier_hull_area_ratio: float | None = Field(default=None, ge=0, le=1)
    second_inlier_hull_area_ratio: float | None = Field(default=None, ge=0, le=1)

    @field_validator("median_reprojection_error_px", "median_parallax_degrees")
    @classmethod
    def finite_optional_metrics(cls, value: float | None) -> float | None:
        if value is not None and not isfinite(value):
            raise ValueError("reconstruction quality metrics must be finite")
        return value

    @field_validator(
        "homography_inlier_ratio",
        "pose_support_ratio",
        "positive_depth_support_ratio",
        "first_inlier_hull_area_ratio",
        "second_inlier_hull_area_ratio",
    )
    @classmethod
    def finite_optional_ratios(cls, value: float | None) -> float | None:
        if value is not None and not isfinite(value):
            raise ValueError("reconstruction quality ratios must be finite")
        return value


class ReconstructionArtifactKind(str, Enum):
    SPARSE_POINT_CLOUD = "sparse_point_cloud"
    DENSE_POINT_CLOUD = "dense_point_cloud"
    DEPTH_MAP = "depth_map"
    CAMERA_TRAJECTORY = "camera_trajectory"
    POSE_GRAPH = "pose_graph"
    CONFIDENCE_MAP = "confidence_map"
    MESH = "mesh"
    MANIFEST = "manifest"
    OTHER = "other"


class ReconstructionOutputCollection(ContractModel):
    """Typed declarations for geometry and artifact outputs in a reconstruction run."""

    geometry_representations: tuple[ReconstructionGeometryRepresentation, ...]
    artifact_kinds: tuple[ReconstructionArtifactKind, ...] = ()
    source_observation_ids: tuple[str, ...] = ()
    camera_pose_observation_ids: tuple[str, ...] = ()
    coordinate: ReconstructionCoordinateSemantics | None = None
    scale_status: ScaleStatus | None = None

    @field_validator("geometry_representations")
    @classmethod
    def require_unique_representations(cls, value: tuple[ReconstructionGeometryRepresentation, ...]) -> tuple[ReconstructionGeometryRepresentation, ...]:
        if not value:
            raise ValueError("reconstruction output collection requires at least one geometry representation")
        if len(set(value)) != len(value):
            raise ValueError("reconstruction geometry representations must be unique")
        return value

    @field_validator("artifact_kinds")
    @classmethod
    def require_unique_artifact_kinds(cls, value: tuple[ReconstructionArtifactKind, ...]) -> tuple[ReconstructionArtifactKind, ...]:
        if len(set(value)) != len(value):
            raise ValueError("reconstruction artifact kinds must be unique")
        return value


class ReconstructionArtifactMetadata(ContractModel):
    artifact_id: str = Field(min_length=1)
    kind: ReconstructionArtifactKind
    filename: str = Field(min_length=1)
    media_type: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(ge=0)
    storage_reference: str | None = None
    run_id: str | None = None
    dataset_id: str | None = None
    source_observation_ids: tuple[str, ...] = ()
    coordinate_frame_id: str | None = None
    scale_status: ScaleStatus | None = None
    creation_provenance: dict[str, object] = Field(default_factory=dict)
    dataset_import_id: str | None = None
    algorithm_id: str | None = None
    algorithm_version: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    checkpoint_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    serializer_format: str | None = None
    serializer_version: str | None = None


class ReconstructionIssue(ContractModel):
    reason: ReconstructionFailureReason
    message: str = Field(min_length=1)
    observation_id: str | None = None


class ReconstructionPreflightResult(ContractModel):
    status: ReconstructionPreflightStatus
    selection: ReconstructionInputSelection
    sources: tuple[ReconstructionImageSource, ...] = ()
    selected_pair: SelectedImagePair | None = None
    issues: tuple[ReconstructionIssue, ...] = ()

    @model_validator(mode="after")
    def validate_preflight_state(self) -> "ReconstructionPreflightResult":
        if self.status is ReconstructionPreflightStatus.READY:
            if not self.sources or self.issues:
                raise ValueError("ready preflight requires sources and no issues")
        elif self.selected_pair is not None or not self.issues:
            raise ValueError("non-ready preflight requires issues and no selected pair")
        return self


class ReconstructionRunResult(ContractModel):
    """Persistable run result; successful geometry always has explicit scale."""

    schema_version: Literal["1.0"] = "1.0"
    dataset_id: str = Field(min_length=1)
    selection: ReconstructionInputSelection
    status: ReconstructionStatus
    sources: tuple[ReconstructionImageSource, ...] = ()
    selected_pair: SelectedImagePair | None = None
    algorithm_id: str = "two_view_orb_sfm"
    algorithm_version: str | None = None
    coordinate_frame: ReconstructionCoordinateFrame | None = None
    camera_poses: tuple[RelativeCameraPose, ...] = ()
    correspondences: tuple[FeatureCorrespondence, ...] = ()
    outputs: ReconstructionOutputCollection | None = None
    points: tuple[SparseReconstructionPoint, ...] = ()
    quality: ReconstructionQuality | None = None
    metadata: ReconstructionMetadata | None = None
    artifacts: tuple[ReconstructionArtifactMetadata, ...] = ()
    issues: tuple[ReconstructionIssue, ...] = ()
    created_at: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    effective_config: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_result_state(self) -> "ReconstructionRunResult":
        if self.selection.dataset_id != self.dataset_id:
            raise ValueError("run dataset_id must match its input selection")
        if self.metadata is not None:
            if self.metadata.scale_status is ScaleStatus.METRIC:
                if any(pose.translation_scale == "unknown_relative" for pose in self.camera_poses):
                    raise ValueError("metric reconstruction metadata cannot contain unknown-relative camera poses")
                if any(point.coordinate_unit == "relative_unknown_scale" for point in self.points):
                    raise ValueError("metric reconstruction metadata cannot contain relative-unknown points")
                if (
                    self.metadata.coordinate is not None
                    and self.metadata.coordinate.unit is ReconstructionCoordinateUnit.RELATIVE_UNKNOWN
                ):
                    raise ValueError("metric reconstruction metadata cannot use relative_unknown coordinate units")
        if self.status is ReconstructionStatus.SUCCEEDED:
            if self.outputs is not None:
                if self.metadata is None or not self.artifacts or self.issues:
                    raise ValueError("generalized successful reconstruction requires metadata, artifacts, and no issues")
                if tuple(self.metadata.geometry_representations) != self.outputs.geometry_representations:
                    raise ValueError("output declarations must match reconstruction metadata")
            else:
                if (
                    self.selected_pair is None
                    or self.coordinate_frame is None
                    or len(self.camera_poses) != 2
                    or not self.points
                    or not self.artifacts
                    or self.issues
                ):
                    raise ValueError("legacy successful reconstruction requires a pair, two poses, points, and artifacts")
                expected_ids = (
                    self.selected_pair.first.observation_id,
                    self.selected_pair.second.observation_id,
                )
                if tuple(pose.observation_id for pose in self.camera_poses) != expected_ids:
                    raise ValueError("camera poses must follow the selected image order")
                if self.coordinate_frame.origin_observation_id != expected_ids[0]:
                    raise ValueError("local frame origin must be the first selected camera")
                if any(pose.translation_scale != "unknown_relative" for pose in self.camera_poses):
                    raise ValueError("camera translations must retain unknown relative scale")
        elif self.coordinate_frame is not None or self.camera_poses or self.points or self.artifacts:
            raise ValueError("non-successful runs cannot contain reconstruction artifacts")
        if self.status in {
            ReconstructionStatus.FAILED,
            ReconstructionStatus.INSUFFICIENT_DATA,
            ReconstructionStatus.NOT_AVAILABLE,
            ReconstructionStatus.NOT_IMPLEMENTED,
            ReconstructionStatus.QUALITY_REJECTED,
        } and not self.issues:
            raise ValueError("non-successful terminal runs require actionable issues")
        if self.selected_pair is not None and self.selected_pair.first.dataset_id != self.dataset_id:
            raise ValueError("selected image pair belongs to a different dataset")
        if self.status is ReconstructionStatus.RUNNING and self.completed_at is not None:
            raise ValueError("running reconstruction cannot have a completion timestamp")
        if self.status in {
            ReconstructionStatus.SUCCEEDED,
            ReconstructionStatus.FAILED,
            ReconstructionStatus.INSUFFICIENT_DATA,
            ReconstructionStatus.NOT_AVAILABLE,
            ReconstructionStatus.NOT_IMPLEMENTED,
            ReconstructionStatus.QUALITY_REJECTED,
            ReconstructionStatus.CANCELLED,
        } and self.completed_at is None and self.started_at is not None:
            # Legacy terminal rows are allowed to omit timestamps.
            pass
        if any(source.dataset_id != self.dataset_id for source in self.sources):
            raise ValueError("run sources must belong to the run dataset")
        if any(source.import_id != self.selection.import_id for source in self.sources):
            raise ValueError("run sources must belong to the selected dataset import")
        return self