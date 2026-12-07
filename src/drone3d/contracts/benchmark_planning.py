"""Typed immutable plans and validation reports for benchmark experiments."""

from __future__ import annotations

from enum import Enum
from hashlib import sha256
import json
from typing import Literal

from pydantic import Field, model_validator

from .benchmark import (
    BenchmarkAcceptanceRule,
    BenchmarkDefinitionReference,
    BenchmarkEvaluationConfiguration,
    BenchmarkMetricConfiguration,
    BenchmarkMetricSpecification,
    BenchmarkProvenanceField,
    BenchmarkVariant,
    FrozenContractModel,
)
from .evaluation import AlignmentMode, CoordinateFrame, EvaluationPoseDirection, ScaleStatus
from .reconstruction import (
    ReconstructionAlgorithmIdentity,
    ReconstructionArtifactKind,
    ReconstructionGeometryRepresentation,
)


class BenchmarkPlanningStatus(str, Enum):
    VALID = "valid"
    VALID_WITH_WARNINGS = "valid_with_warnings"
    INVALID = "invalid"
    NOT_SUPPORTED = "not_supported"


class BenchmarkPlanningIssueSeverity(str, Enum):
    WARNING = "warning"
    ERROR = "error"
    NOT_SUPPORTED = "not_supported"


class BenchmarkPlanningIssue(FrozenContractModel):
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    severity: BenchmarkPlanningIssueSeverity
    variant_id: str | None
    metric_id: str | None


class BenchmarkPlanningReport(FrozenContractModel):
    status: BenchmarkPlanningStatus
    issues: tuple[BenchmarkPlanningIssue, ...]

    @model_validator(mode="after")
    def validate_status(self) -> "BenchmarkPlanningReport":
        expected = (
            BenchmarkPlanningStatus.NOT_SUPPORTED
            if any(issue.severity is BenchmarkPlanningIssueSeverity.NOT_SUPPORTED for issue in self.issues)
            else BenchmarkPlanningStatus.INVALID
            if any(issue.severity is BenchmarkPlanningIssueSeverity.ERROR for issue in self.issues)
            else BenchmarkPlanningStatus.VALID_WITH_WARNINGS
            if self.issues
            else BenchmarkPlanningStatus.VALID
        )
        if self.status is not expected:
            raise ValueError("planning status does not match structured issue severities")
        return self


class BenchmarkImageFormatCount(FrozenContractModel):
    image_format: str = Field(min_length=1)
    count: int = Field(ge=0)


class BenchmarkDatasetSnapshot(FrozenContractModel):
    dataset_id: str = Field(min_length=1)
    schema_version: str = Field(min_length=1)
    import_id: str = Field(min_length=1)
    total_observation_count: int = Field(ge=0)
    image_count: int = Field(ge=0)
    image_formats: tuple[str, ...]
    image_format_counts: tuple[BenchmarkImageFormatCount, ...]
    calibration_count: int = Field(ge=0)
    dataset_status: Literal["active", "archived"]
    validation_status: Literal["not_validated", "valid", "invalid"]

    @model_validator(mode="after")
    def validate_counts(self) -> "BenchmarkDatasetSnapshot":
        if self.image_count > self.total_observation_count:
            raise ValueError("dataset image count cannot exceed total observations")
        if len(set(self.image_formats)) != len(self.image_formats):
            raise ValueError("dataset image formats must be unique")
        counts_by_format = {item.image_format: item.count for item in self.image_format_counts}
        if len(counts_by_format) != len(self.image_format_counts):
            raise ValueError("dataset image format counts must be unique")
        if set(counts_by_format) != set(self.image_formats):
            raise ValueError("dataset image formats and counts must describe the same formats")
        if sum(counts_by_format.values()) != self.image_count:
            raise ValueError("dataset image format counts must equal image count")
        return self


class BenchmarkAdapterCapabilitySnapshot(FrozenContractModel):
    adapter_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    version: str | None
    supports_calibration: bool
    supports_sparse_geometry: bool
    supports_dense_geometry: bool
    supports_depth_maps: bool
    supports_camera_poses: bool
    supports_multiple_images: bool
    geometry_representations: tuple[ReconstructionGeometryRepresentation, ...]
    output_artifact_kinds: tuple[ReconstructionArtifactKind, ...]
    supported_scale_statuses: tuple[ScaleStatus, ...]
    minimum_images: int = Field(ge=1)
    maximum_images: int | None = Field(default=None, ge=1)
    requires_calibration: bool
    supported_image_formats: tuple[str, ...]
    required_observation_types: tuple[str, ...] = ()
    supported_backends: tuple[str, ...] = ()
    resource_requirements: dict[str, object] = Field(default_factory=dict)
    execution_constraints: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_capabilities(self) -> "BenchmarkAdapterCapabilitySnapshot":
        if self.maximum_images is not None and self.maximum_images < self.minimum_images:
            raise ValueError("adapter maximum image count cannot be below its minimum")
        if len(set(self.geometry_representations)) != len(self.geometry_representations):
            raise ValueError("adapter geometry capabilities must be unique")
        if len(set(self.output_artifact_kinds)) != len(self.output_artifact_kinds):
            raise ValueError("adapter artifact capabilities must be unique")
        if len(set(self.supported_scale_statuses)) != len(self.supported_scale_statuses):
            raise ValueError("adapter scale capabilities must be unique")
        if len(set(self.supported_image_formats)) != len(self.supported_image_formats):
            raise ValueError("adapter image formats must be unique")
        return self


class BenchmarkRequiredInputs(FrozenContractModel):
    minimum_image_count: int = Field(ge=0)
    maximum_image_count: int | None = Field(default=None, ge=1)
    supported_image_formats: tuple[str, ...]
    calibration_required: bool
    required_geometry_representations: tuple[ReconstructionGeometryRepresentation, ...]
    required_artifact_kinds: tuple[ReconstructionArtifactKind, ...]


class BenchmarkPlannedVariant(FrozenContractModel):
    variant_id: str = Field(min_length=1)
    resolved_dataset: BenchmarkDatasetSnapshot
    adapter: BenchmarkAdapterCapabilitySnapshot
    source_variant: BenchmarkVariant
    effective_model_identity: ReconstructionAlgorithmIdentity
    required_inputs: BenchmarkRequiredInputs

    @model_validator(mode="after")
    def validate_identity_consistency(self) -> "BenchmarkPlannedVariant":
        if self.resolved_dataset.dataset_id != self.source_variant.dataset.dataset_id:
            raise ValueError("resolved dataset identity differs from requested variant")
        if (
            self.source_variant.dataset.schema_version is not None
            and self.resolved_dataset.schema_version != self.source_variant.dataset.schema_version
        ):
            raise ValueError("resolved dataset schema differs from requested variant")
        if (
            self.source_variant.dataset.import_id is not None
            and self.resolved_dataset.import_id != self.source_variant.dataset.import_id
        ):
            raise ValueError("resolved dataset import differs from requested variant")
        if self.adapter.adapter_id != self.source_variant.adapter_id:
            raise ValueError("resolved adapter differs from requested variant")
        if self.source_variant.adapter_version is not None and (
            self.adapter.version != self.source_variant.adapter_version
        ):
            raise ValueError("resolved adapter version differs from requested variant")
        if self.required_inputs.minimum_image_count != self.adapter.minimum_images:
            raise ValueError("planned input requirements differ from resolved adapter")
        if self.required_inputs.maximum_image_count != self.adapter.maximum_images:
            raise ValueError("planned input limits differ from resolved adapter")
        original_model = self.source_variant.model_identity
        effective_model = self.effective_model_identity
        if (
            original_model.algorithm_name != effective_model.algorithm_name
            or original_model.algorithm_version != effective_model.algorithm_version
            or original_model.model_name != effective_model.model_name
            or original_model.model_version != effective_model.model_version
            or original_model.checkpoint_sha256 != effective_model.checkpoint_sha256
        ):
            raise ValueError("plan cannot change model identity under an existing variant")
        return self


class BenchmarkMetricCapabilitySnapshot(FrozenContractModel):
    metric_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    required_coordinate_frames: tuple[CoordinateFrame, ...]
    required_scale_statuses: tuple[ScaleStatus, ...]
    supported_alignments: tuple[AlignmentMode, ...]
    supported_pose_directions: tuple[EvaluationPoseDirection, ...]
    minimum_valid_samples: int = Field(ge=1)
    output_units: tuple[tuple[str, str], ...]


class BenchmarkPlannedMetric(FrozenContractModel):
    specification: BenchmarkMetricSpecification
    effective_configuration: BenchmarkMetricConfiguration
    capability: BenchmarkMetricCapabilitySnapshot

    @model_validator(mode="after")
    def validate_metric_identity(self) -> "BenchmarkPlannedMetric":
        if self.specification.metric_id != self.capability.metric_id:
            raise ValueError("planned metric capability ID does not match specification")
        if self.specification.definition_version != self.capability.version:
            raise ValueError("planned metric capability version does not match specification")
        return self


class BenchmarkExperimentPlan(FrozenContractModel):
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    definition_reference: BenchmarkDefinitionReference
    experiment_id: str = Field(min_length=1)
    status: BenchmarkPlanningStatus
    effective_evaluation_configuration: BenchmarkEvaluationConfiguration | None
    variants: tuple[BenchmarkPlannedVariant, ...]
    metrics: tuple[BenchmarkPlannedMetric, ...]
    required_provenance_fields: tuple[BenchmarkProvenanceField, ...]
    acceptance_criteria: tuple[BenchmarkAcceptanceRule, ...]
    validation: BenchmarkPlanningReport

    @model_validator(mode="after")
    def validate_plan_integrity(self) -> "BenchmarkExperimentPlan":
        if self.status is not self.validation.status:
            raise ValueError("plan status must match its validation report")
        expected_digest = benchmark_experiment_plan_sha256(self)
        if self.plan_sha256 != expected_digest:
            raise ValueError("experiment plan digest does not match canonical plan content")
        return self


def canonical_benchmark_plan_json(plan: BenchmarkExperimentPlan) -> str:
    return json.dumps(
        plan.model_dump(mode="json", exclude={"plan_sha256"}),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def benchmark_experiment_plan_sha256(plan: BenchmarkExperimentPlan) -> str:
    return sha256(canonical_benchmark_plan_json(plan).encode("utf-8")).hexdigest()


def build_benchmark_experiment_plan(**values: object) -> BenchmarkExperimentPlan:
    """Construct a validated plan with a digest over all plan fields except itself."""

    provisional = BenchmarkExperimentPlan.model_construct(plan_sha256="0" * 64, **values)
    digest = benchmark_experiment_plan_sha256(provisional)
    return BenchmarkExperimentPlan(plan_sha256=digest, **values)