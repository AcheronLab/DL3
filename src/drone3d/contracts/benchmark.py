"""Model-independent benchmark definitions, experiment records, and results."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from hashlib import sha256
import json
import math
import re
from typing import Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from .base import ContractModel
from .evaluation import (
    AlignmentMode,
    EvaluationConfiguration,
    EvaluationPoseDirection,
    EvaluationTranslationUnit,
    MetricResult,
    MetricStatus,
    RPEFrameInterval,
)
from .primitives import CoordinateFrame, ScaleStatus
from .reconstruction import (
    ReconstructionAlgorithmIdentity,
    ReconstructionArtifactKind,
    ReconstructionGeometryRepresentation,
    ReconstructionImageSource,
    ReconstructionInputSelection,
)

_STABLE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")
_DATASET_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SEMVER = re.compile(r"\d+\.\d+\.\d+\Z")
BenchmarkScalar = str | int | float | bool | None


class FrozenContractModel(ContractModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        validate_assignment=True,
        frozen=True,
    )


class BenchmarkEvaluationConfiguration(EvaluationConfiguration):
    """Frozen specialization of the shared evaluation configuration contract."""

    model_config = ConfigDict(frozen=True)


def _validate_stable_id(value: str) -> str:
    if not _STABLE_ID.fullmatch(value):
        raise ValueError("identifier must be a non-empty stable identifier")
    return value


def _validate_dataset_id(value: str) -> str:
    if not _DATASET_ID.fullmatch(value) or value in {".", ".."}:
        raise ValueError("dataset ID must match the stable dataset catalog format")
    return value


class DatasetSelectionMode(str, Enum):
    ANY = "any"
    EXPLICIT = "explicit"


class AdapterSelectionMode(str, Enum):
    ANY = "any"
    EXPLICIT = "explicit"


class BenchmarkDatasetRequirements(FrozenContractModel):
    selection_mode: DatasetSelectionMode
    dataset_ids: tuple[str, ...]
    schema_versions: tuple[str, ...]
    minimum_observation_count: int = Field(ge=0)

    @field_validator("dataset_ids")
    @classmethod
    def validate_dataset_ids(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        for value in values:
            _validate_dataset_id(value)
        if len(set(values)) != len(values):
            raise ValueError("dataset IDs must be unique")
        return values

    @field_validator("schema_versions")
    @classmethod
    def validate_schema_versions(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not value.strip() for value in values):
            raise ValueError("schema versions cannot be blank")
        if len(set(values)) != len(values):
            raise ValueError("schema versions must be unique")
        return values

    @model_validator(mode="after")
    def validate_selection(self) -> "BenchmarkDatasetRequirements":
        if (self.selection_mode is DatasetSelectionMode.EXPLICIT) != bool(self.dataset_ids):
            raise ValueError("explicit dataset selection requires IDs; any selection forbids IDs")
        return self


class BenchmarkAdapterRequirements(FrozenContractModel):
    selection_mode: AdapterSelectionMode
    adapter_ids: tuple[str, ...]
    required_geometry_representations: tuple[ReconstructionGeometryRepresentation, ...]
    required_artifact_kinds: tuple[ReconstructionArtifactKind, ...] = ()

    @field_validator("adapter_ids")
    @classmethod
    def validate_adapter_ids(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        for value in values:
            _validate_stable_id(value)
        if len(set(values)) != len(values):
            raise ValueError("adapter IDs must be unique")
        return values

    @model_validator(mode="after")
    def validate_selection(self) -> "BenchmarkAdapterRequirements":
        if (self.selection_mode is AdapterSelectionMode.EXPLICIT) != bool(self.adapter_ids):
            raise ValueError("explicit adapter selection requires IDs; any selection forbids IDs")
        if len(set(self.required_geometry_representations)) != len(self.required_geometry_representations):
            raise ValueError("required geometry representations must be unique")
        if len(set(self.required_artifact_kinds)) != len(self.required_artifact_kinds):
            raise ValueError("required artifact kinds must be unique")
        return self


class BenchmarkMetricParameter(FrozenContractModel):
    name: str = Field(min_length=1)
    value: BenchmarkScalar

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("metric parameter name cannot be blank")
        return value

    @field_validator("value")
    @classmethod
    def validate_finite_float(cls, value: BenchmarkScalar) -> BenchmarkScalar:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("metric configuration values must be finite")
        return value


class BenchmarkMetricConfiguration(FrozenContractModel):
    alignment_mode: AlignmentMode | None = None
    frame_interval: RPEFrameInterval | None = None
    parameters: tuple[BenchmarkMetricParameter, ...] = ()

    @field_validator("parameters")
    @classmethod
    def sort_and_validate_parameters(
        cls,
        values: tuple[BenchmarkMetricParameter, ...],
    ) -> tuple[BenchmarkMetricParameter, ...]:
        names = tuple(parameter.name for parameter in values)
        if len(set(names)) != len(names):
            raise ValueError("metric parameter names must be unique")
        if {"alignment", "frame_interval"}.intersection(names):
            raise ValueError("alignment and frame_interval use dedicated configuration fields")
        return tuple(sorted(values, key=lambda parameter: parameter.name))


class BenchmarkMetricSpecification(FrozenContractModel):
    metric_id: str = Field(min_length=1)
    definition_version: str = Field(min_length=1)
    configuration: BenchmarkMetricConfiguration
    required: bool

    @field_validator("metric_id", "definition_version")
    @classmethod
    def validate_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("metric identity fields cannot be blank")
        return value


class BenchmarkScientificConstraints(FrozenContractModel):
    required_scale_statuses: tuple[ScaleStatus, ...]
    required_coordinate_frames: tuple[CoordinateFrame, ...]
    required_pose_directions: tuple[EvaluationPoseDirection, ...]

    @model_validator(mode="after")
    def validate_unique_constraints(self) -> "BenchmarkScientificConstraints":
        if len(set(self.required_scale_statuses)) != len(self.required_scale_statuses):
            raise ValueError("required scale statuses must be unique")
        if len(set(self.required_coordinate_frames)) != len(self.required_coordinate_frames):
            raise ValueError("required coordinate frames must be unique")
        if len(set(self.required_pose_directions)) != len(self.required_pose_directions):
            raise ValueError("required pose directions must be unique")
        return self


class AcceptanceOperator(str, Enum):
    LESS_THAN = "lt"
    LESS_THAN_OR_EQUAL = "le"
    EQUAL = "eq"
    GREATER_THAN_OR_EQUAL = "ge"
    GREATER_THAN = "gt"


class BenchmarkAcceptanceCriterion(FrozenContractModel):
    metric_id: str = Field(min_length=1)
    value_id: str | None = None
    operator: AcceptanceOperator
    threshold: float
    unit: str = Field(min_length=1)

    @field_validator("threshold")
    @classmethod
    def validate_finite_threshold(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("acceptance threshold must be finite")
        return value

    @field_validator("metric_id", "unit")
    @classmethod
    def validate_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("acceptance criterion fields cannot be blank")
        return value

    @field_validator("value_id")
    @classmethod
    def validate_value_id(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("acceptance output identity cannot be blank")
        return value


class MinimumFrameCoverageCriterion(FrozenContractModel):
    kind: Literal["minimum_frame_coverage"]
    minimum_fraction: float = Field(ge=0.0, le=1.0)


class RequiredSuccessfulMetricsCriterion(FrozenContractModel):
    kind: Literal["required_successful_metrics"]
    metric_ids: tuple[str, ...]

    @field_validator("metric_ids")
    @classmethod
    def validate_metric_ids(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if not values or any(not value.strip() for value in values):
            raise ValueError("required successful metrics must name at least one metric")
        if len(set(values)) != len(values):
            raise ValueError("required successful metric IDs must be unique")
        return values


class MaximumFailedTrialsCriterion(FrozenContractModel):
    kind: Literal["maximum_failed_trials"]
    maximum: int = Field(ge=0)


class MinimumSuccessfulTrialsCriterion(FrozenContractModel):
    kind: Literal["minimum_successful_trials"]
    minimum: int = Field(ge=1)


class MaximumInvalidTrialsCriterion(FrozenContractModel):
    kind: Literal["maximum_invalid_trials"]
    maximum: int = Field(ge=0)


class RequiredProvenanceCriterion(FrozenContractModel):
    kind: Literal["required_provenance_fields"]
    fields: tuple[BenchmarkProvenanceField, ...]

    @field_validator("fields")
    @classmethod
    def validate_fields(cls, values: tuple[BenchmarkProvenanceField, ...]) -> tuple[BenchmarkProvenanceField, ...]:
        if not values or len(set(values)) != len(values):
            raise ValueError("required provenance fields must be nonempty and unique")
        return values


class RequiredGeometryCriterion(FrozenContractModel):
    kind: Literal["required_geometry"]
    representations: tuple[ReconstructionGeometryRepresentation, ...]

    @field_validator("representations")
    @classmethod
    def validate_representations(
        cls,
        values: tuple[ReconstructionGeometryRepresentation, ...],
    ) -> tuple[ReconstructionGeometryRepresentation, ...]:
        if not values or len(set(values)) != len(values):
            raise ValueError("required geometry representations must be nonempty and unique")
        return values


class RequiredCalibrationCriterion(FrozenContractModel):
    kind: Literal["required_calibration"]


class RequiredScaleCriterion(FrozenContractModel):
    kind: Literal["required_scale_status"]
    statuses: tuple[ScaleStatus, ...]

    @field_validator("statuses")
    @classmethod
    def validate_statuses(cls, values: tuple[ScaleStatus, ...]) -> tuple[ScaleStatus, ...]:
        if not values or len(set(values)) != len(values):
            raise ValueError("required scale statuses must be nonempty and unique")
        return values


BenchmarkAcceptanceRule = (
    BenchmarkAcceptanceCriterion
    | MinimumFrameCoverageCriterion
    | RequiredSuccessfulMetricsCriterion
    | MinimumSuccessfulTrialsCriterion
    | MaximumFailedTrialsCriterion
    | MaximumInvalidTrialsCriterion
    | RequiredProvenanceCriterion
    | RequiredGeometryCriterion
    | RequiredCalibrationCriterion
    | RequiredScaleCriterion
)


class BenchmarkProvenanceField(str, Enum):
    DATASET_SCHEMA_VERSION = "dataset_schema_version"
    DATASET_IMPORT_ID = "dataset_import_id"
    ADAPTER_VERSION = "adapter_version"
    ALGORITHM_VERSION = "algorithm_version"
    MODEL_NAME = "model_name"
    MODEL_VERSION = "model_version"
    CHECKPOINT_SHA256 = "checkpoint_sha256"
    SOFTWARE_VERSION = "software_version"
    RUNTIME_NAME = "runtime_name"
    RUNTIME_VERSION = "runtime_version"
    BACKEND = "backend"
    DEPENDENCY_VERSIONS = "dependency_versions"


class ProvenanceAvailability(str, Enum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    NOT_CAPTURED = "not_captured"


class BenchmarkProvenanceFact(FrozenContractModel):
    field: BenchmarkProvenanceField
    availability: ProvenanceAvailability
    value: str | None
    reason: str | None

    @model_validator(mode="after")
    def validate_availability(self) -> "BenchmarkProvenanceFact":
        if self.availability is ProvenanceAvailability.AVAILABLE:
            if self.value is None or not self.value.strip():
                raise ValueError("available provenance requires a non-blank value")
            if self.reason is not None:
                raise ValueError("available provenance cannot have an unavailability reason")
        else:
            if self.value is not None:
                raise ValueError("unavailable provenance cannot contain a fabricated value")
            if self.reason is None or not self.reason.strip():
                raise ValueError("unavailable provenance requires a reason")
        if (
            self.field is BenchmarkProvenanceField.CHECKPOINT_SHA256
            and self.value is not None
            and not re.fullmatch(r"[0-9a-f]{64}", self.value)
        ):
            raise ValueError("checkpoint provenance must be a lowercase SHA-256 digest")
        return self


class BenchmarkProvenance(FrozenContractModel):
    facts: tuple[BenchmarkProvenanceFact, ...]

    @model_validator(mode="after")
    def validate_unique_facts(self) -> "BenchmarkProvenance":
        fields = tuple(fact.field for fact in self.facts)
        if not fields:
            raise ValueError("benchmark provenance requires explicit facts")
        if len(set(fields)) != len(fields):
            raise ValueError("provenance fields must be unique")
        return self


class BenchmarkDefinition(FrozenContractModel):
    schema_version: Literal["1.0"] = "1.0"
    benchmark_id: str = Field(min_length=1)
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    name: str = Field(min_length=1)
    description: str | None = None
    dataset_requirements: BenchmarkDatasetRequirements
    adapter_requirements: BenchmarkAdapterRequirements
    evaluation_configuration: BenchmarkEvaluationConfiguration
    metrics: tuple[BenchmarkMetricSpecification, ...]
    provenance_requirements: tuple[BenchmarkProvenanceField, ...]
    scientific_constraints: BenchmarkScientificConstraints
    acceptance_criteria: tuple[BenchmarkAcceptanceRule, ...]

    @field_validator("benchmark_id")
    @classmethod
    def validate_benchmark_id(cls, value: str) -> str:
        return _validate_stable_id(value)

    @field_validator("version")
    @classmethod
    def validate_semver(cls, value: str) -> str:
        if not _SEMVER.fullmatch(value):
            raise ValueError("benchmark version must use semantic version syntax")
        return value

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("benchmark name cannot be blank")
        return value

    @model_validator(mode="after")
    def validate_definition(self) -> "BenchmarkDefinition":
        metric_ids = tuple(metric.metric_id for metric in self.metrics)
        if not metric_ids:
            raise ValueError("benchmark definition requires at least one metric")
        if len(set(metric_ids)) != len(metric_ids):
            raise ValueError("benchmark metric IDs must be unique")
        if len(set(self.provenance_requirements)) != len(self.provenance_requirements):
            raise ValueError("provenance requirements must be unique")
        for item in self.acceptance_criteria:
            criterion_metric_ids = (
                (item.metric_id,)
                if isinstance(item, BenchmarkAcceptanceCriterion)
                else item.metric_ids
                if isinstance(item, RequiredSuccessfulMetricsCriterion)
                else ()
            )
            if any(metric_id not in metric_ids for metric_id in criterion_metric_ids):
                raise ValueError("acceptance criteria must reference requested metrics")
        return self

    def reference(self) -> "BenchmarkDefinitionReference":
        return BenchmarkDefinitionReference(
            benchmark_id=self.benchmark_id,
            version=self.version,
            definition_sha256=benchmark_definition_sha256(self),
        )


class BenchmarkDefinitionReference(FrozenContractModel):
    benchmark_id: str = Field(min_length=1)
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    definition_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("benchmark_id")
    @classmethod
    def validate_benchmark_id(cls, value: str) -> str:
        return _validate_stable_id(value)

    @field_validator("version")
    @classmethod
    def validate_semver(cls, value: str) -> str:
        if not _SEMVER.fullmatch(value):
            raise ValueError("benchmark version must use semantic version syntax")
        return value


def canonical_benchmark_json(model: ContractModel) -> str:
    """Serialize a contract with stable object-key ordering for content digests."""

    return json.dumps(
        model.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def benchmark_definition_sha256(definition: BenchmarkDefinition) -> str:
    return sha256(canonical_benchmark_json(definition).encode("utf-8")).hexdigest()


class BenchmarkExecutionIntent(str, Enum):
    PLAN_ONLY = "plan_only"
    EXECUTE = "execute"


class BenchmarkExperimentStatus(str, Enum):
    PLANNED = "planned"
    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"


class BenchmarkTrialStatus(str, Enum):
    PLANNED = "planned"
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    INVALID = "invalid"
    NOT_SUPPORTED = "not_supported"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"
    OUTCOME_UNKNOWN = "outcome_unknown"


TERMINAL_BENCHMARK_TRIAL_STATUSES = frozenset({
    BenchmarkTrialStatus.SUCCEEDED,
    BenchmarkTrialStatus.COMPLETED,
    BenchmarkTrialStatus.PARTIAL,
    BenchmarkTrialStatus.FAILED,
    BenchmarkTrialStatus.INVALID,
    BenchmarkTrialStatus.NOT_SUPPORTED,
    BenchmarkTrialStatus.SKIPPED,
    BenchmarkTrialStatus.CANCELLED,
    BenchmarkTrialStatus.OUTCOME_UNKNOWN,
})


def validate_benchmark_trial_transition(
    current: BenchmarkTrialStatus,
    requested: BenchmarkTrialStatus,
) -> None:
    if current is requested is BenchmarkTrialStatus.RUNNING:
        return
    allowed = {
        BenchmarkTrialStatus.PLANNED: {
            BenchmarkTrialStatus.PENDING,
            BenchmarkTrialStatus.INVALID,
            BenchmarkTrialStatus.NOT_SUPPORTED,
            BenchmarkTrialStatus.CANCELLED,
            BenchmarkTrialStatus.SKIPPED,
        },
        BenchmarkTrialStatus.PENDING: {
            BenchmarkTrialStatus.RUNNING,
            BenchmarkTrialStatus.FAILED,
            BenchmarkTrialStatus.INVALID,
            BenchmarkTrialStatus.NOT_SUPPORTED,
            BenchmarkTrialStatus.CANCELLED,
        },
        BenchmarkTrialStatus.RUNNING: {
            BenchmarkTrialStatus.SUCCEEDED,
            BenchmarkTrialStatus.PARTIAL,
            BenchmarkTrialStatus.FAILED,
            BenchmarkTrialStatus.INVALID,
            BenchmarkTrialStatus.NOT_SUPPORTED,
            BenchmarkTrialStatus.CANCELLED,
            BenchmarkTrialStatus.OUTCOME_UNKNOWN,
        },
    }
    if current in TERMINAL_BENCHMARK_TRIAL_STATUSES or requested not in allowed.get(current, set()):
        raise ValueError(
            f"benchmark trial cannot transition from {current.value} to {requested.value}"
        )


class BenchmarkOverrideScope(str, Enum):
    EVALUATION = "evaluation"
    METRIC = "metric"
    VARIANT = "variant"


class BenchmarkConfigurationOverride(FrozenContractModel):
    scope: BenchmarkOverrideScope
    target_id: str | None
    configuration: BenchmarkEvaluationConfiguration | BenchmarkMetricConfiguration | ReconstructionAlgorithmIdentity
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_override_type(self) -> "BenchmarkConfigurationOverride":
        if self.scope is BenchmarkOverrideScope.EVALUATION:
            valid = self.target_id is None and isinstance(
                self.configuration,
                BenchmarkEvaluationConfiguration,
            )
        elif self.scope is BenchmarkOverrideScope.METRIC:
            valid = (
                self.target_id is not None
                and isinstance(self.configuration, BenchmarkMetricConfiguration)
            )
        else:
            valid = (
                self.target_id is not None
                and isinstance(self.configuration, ReconstructionAlgorithmIdentity)
            )
        if not valid:
            raise ValueError("override scope, target, and configuration type do not match")
        if self.target_id is not None:
            _validate_stable_id(self.target_id)
        if not self.reason.strip():
            raise ValueError("override reason cannot be blank")
        return self


class BenchmarkDatasetReference(FrozenContractModel):
    dataset_id: str = Field(min_length=1)
    schema_version: str | None = None
    import_id: str | None = None

    @field_validator("dataset_id")
    @classmethod
    def validate_dataset_id(cls, value: str) -> str:
        return _validate_dataset_id(value)

    @field_validator("schema_version", "import_id")
    @classmethod
    def validate_optional_identity(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("provided dataset identity values cannot be blank")
        return value


class BenchmarkVariant(FrozenContractModel):
    variant_id: str = Field(min_length=1)
    dataset: BenchmarkDatasetReference
    adapter_id: str = Field(min_length=1)
    adapter_version: str | None = None
    model_identity: ReconstructionAlgorithmIdentity
    provenance: BenchmarkProvenance

    @field_validator("variant_id", "adapter_id")
    @classmethod
    def validate_identity(cls, value: str) -> str:
        return _validate_stable_id(value)

    @field_validator("adapter_version")
    @classmethod
    def validate_adapter_version(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("adapter version cannot be blank")
        return value

    @model_validator(mode="after")
    def validate_missing_identity_provenance(self) -> "BenchmarkVariant":
        provenance_by_field = {fact.field: fact for fact in self.provenance.facts}
        values = {
            BenchmarkProvenanceField.DATASET_SCHEMA_VERSION: self.dataset.schema_version,
            BenchmarkProvenanceField.DATASET_IMPORT_ID: self.dataset.import_id,
            BenchmarkProvenanceField.ADAPTER_VERSION: self.adapter_version,
            BenchmarkProvenanceField.ALGORITHM_VERSION: self.model_identity.algorithm_version,
            BenchmarkProvenanceField.MODEL_NAME: self.model_identity.model_name,
            BenchmarkProvenanceField.MODEL_VERSION: self.model_identity.model_version,
            BenchmarkProvenanceField.CHECKPOINT_SHA256: self.model_identity.checkpoint_sha256,
        }
        for field, value in values.items():
            provenance_fact = provenance_by_field.get(field)
            fact_availability = (
                provenance_fact.availability if provenance_fact is not None else None
            )
            if value is None and fact_availability not in {
                ProvenanceAvailability.UNAVAILABLE,
                ProvenanceAvailability.NOT_CAPTURED,
            }:
                raise ValueError(f"missing {field.value} requires explicit unavailable provenance")
            if value is not None and provenance_fact is not None:
                if (
                    provenance_fact.availability is not ProvenanceAvailability.AVAILABLE
                    or provenance_fact.value != value
                ):
                    raise ValueError(f"available {field.value} conflicts with provenance state")
        return self


class BenchmarkExperiment(FrozenContractModel):
    experiment_id: str = Field(min_length=1)
    benchmark_definition: BenchmarkDefinitionReference
    created_at: datetime
    execution_intent: BenchmarkExecutionIntent
    status: BenchmarkExperimentStatus
    configuration_overrides: tuple[BenchmarkConfigurationOverride, ...]
    variants: tuple[BenchmarkVariant, ...]
    trial_ids: tuple[str, ...]
    provenance: BenchmarkProvenance

    @field_validator("experiment_id")
    @classmethod
    def validate_experiment_id(cls, value: str) -> str:
        return _validate_stable_id(value)

    @field_validator("created_at")
    @classmethod
    def require_timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("experiment creation time must be timezone-aware")
        return value

    @field_validator("trial_ids")
    @classmethod
    def validate_trial_ids(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        for value in values:
            _validate_stable_id(value)
        if len(set(values)) != len(values):
            raise ValueError("trial IDs must be unique")
        return values

    @model_validator(mode="after")
    def validate_experiment(self) -> "BenchmarkExperiment":
        if not self.variants:
            raise ValueError("experiment requires at least one explicit variant")
        variant_ids = tuple(variant.variant_id for variant in self.variants)
        if len(set(variant_ids)) != len(variant_ids):
            raise ValueError("variant IDs must be unique within an experiment")
        override_keys = tuple((item.scope, item.target_id) for item in self.configuration_overrides)
        if len(set(override_keys)) != len(override_keys):
            raise ValueError("experiment override targets must be unique")
        known_variants = {
            override.target_id
            for override in self.configuration_overrides
            if override.scope is BenchmarkOverrideScope.VARIANT
        }
        variant_ids_set = set(variant_ids)
        if known_variants - variant_ids_set:
            raise ValueError("variant override references an unknown variant")
        variants_by_id = {variant.variant_id: variant for variant in self.variants}
        for override in self.configuration_overrides:
            if override.scope is not BenchmarkOverrideScope.VARIANT:
                continue
            original = variants_by_id[override.target_id].model_identity
            effective = override.configuration
            if not isinstance(effective, ReconstructionAlgorithmIdentity):
                raise ValueError("variant overrides require a reconstruction identity")
            if (
                original.algorithm_name != effective.algorithm_name
                or original.algorithm_version != effective.algorithm_version
                or original.model_name != effective.model_name
                or original.model_version != effective.model_version
                or original.checkpoint_sha256 != effective.checkpoint_sha256
            ):
                raise ValueError("variant overrides cannot change model identity; declare a separate variant")
        return self


class BenchmarkDiagnosticSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class BenchmarkDiagnostic(FrozenContractModel):
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    severity: BenchmarkDiagnosticSeverity

    @field_validator("code", "message")
    @classmethod
    def validate_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("diagnostic code and message cannot be blank")
        return value


class BenchmarkArtifactReference(FrozenContractModel):
    kind: ReconstructionArtifactKind
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    storage_reference: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)


class BenchmarkTrial(FrozenContractModel):
    trial_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    variant_id: str = Field(min_length=1)
    status: BenchmarkTrialStatus
    reconstruction_run_id: str | None
    evaluation_run_id: str | None
    warnings: tuple[BenchmarkDiagnostic, ...]
    failures: tuple[BenchmarkDiagnostic, ...]
    definition_reference: BenchmarkDefinitionReference | None = None
    plan_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    attempt_id: str | None = None
    created_at: datetime | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    dataset: BenchmarkDatasetReference | None = None
    input_selection: ReconstructionInputSelection | None = None
    source_references: tuple[ReconstructionImageSource, ...] = ()
    effective_model_identity: ReconstructionAlgorithmIdentity | None = None
    evaluation_required: bool | None = None
    evaluation_report_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    artifact_references: tuple[BenchmarkArtifactReference, ...] = ()
    provenance: BenchmarkProvenance | None = None
    execution_provenance: BenchmarkProvenance | None = None
    evaluation_provenance: BenchmarkProvenance | None = None

    @field_validator("trial_id", "experiment_id", "variant_id")
    @classmethod
    def validate_ids(cls, value: str) -> str:
        return _validate_stable_id(value)

    @field_validator("reconstruction_run_id", "evaluation_run_id")
    @classmethod
    def validate_optional_run_ids(cls, value: str | None) -> str | None:
        if value is not None:
            _validate_stable_id(value)
        return value

    @field_validator("attempt_id")
    @classmethod
    def validate_attempt_id(cls, value: str | None) -> str | None:
        if value is not None:
            _validate_stable_id(value)
        return value

    @field_validator("created_at", "started_at", "completed_at")
    @classmethod
    def validate_optional_timestamps(cls, value: datetime | None) -> datetime | None:
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("benchmark trial timestamps must be timezone-aware")
        return value

    @model_validator(mode="after")
    def validate_outcome_diagnostics(self) -> "BenchmarkTrial":
        if self.status is BenchmarkTrialStatus.FAILED and not self.failures:
            raise ValueError("failed trials require failure diagnostics")
        if self.status is BenchmarkTrialStatus.SKIPPED and not (self.warnings or self.failures):
            raise ValueError("skipped trials require an explanatory diagnostic")
        if any(item.severity is BenchmarkDiagnosticSeverity.ERROR for item in self.warnings):
            raise ValueError("trial warnings cannot have error severity")
        if any(item.severity is not BenchmarkDiagnosticSeverity.ERROR for item in self.failures):
            raise ValueError("trial failure diagnostics must have error severity")
        if self.evaluation_report_sha256 is not None and self.evaluation_run_id is None:
            raise ValueError("evaluation report digest requires an evaluation run reference")
        if self.evaluation_provenance is not None and self.evaluation_run_id is None:
            raise ValueError("evaluation provenance requires an evaluation run reference")
        if self.plan_sha256 is not None:
            if any(value is None for value in (
                self.definition_reference,
                self.attempt_id,
                self.created_at,
                self.dataset,
                self.input_selection,
                self.source_references,
                self.effective_model_identity,
                self.evaluation_required,
                self.provenance,
            )):
                raise ValueError("materialized trial requires complete plan, input, and provenance references")
            if self.input_selection.dataset_id != self.dataset.dataset_id:
                raise ValueError("trial input selection dataset must match its exact dataset reference")
            if len(self.source_references) != len(self.input_selection.image_observation_ids):
                raise ValueError("trial must preserve every selected image source reference")
            if tuple(source.observation_id for source in self.source_references) != self.input_selection.image_observation_ids:
                raise ValueError("trial source references must follow selected image order")
            if any(source.dataset_id != self.dataset.dataset_id for source in self.source_references):
                raise ValueError("trial source references must match its exact dataset")
            if self.started_at is not None and self.started_at < self.created_at:
                raise ValueError("trial start cannot precede creation")
            if self.completed_at is not None:
                if self.started_at is not None and self.completed_at < self.started_at:
                    raise ValueError("trial completion cannot precede start")
            if self.status is BenchmarkTrialStatus.PENDING and (
                self.started_at is not None or self.completed_at is not None
            ):
                raise ValueError("pending trials cannot have start or completion timestamps")
            if self.status is BenchmarkTrialStatus.RUNNING and (
                self.started_at is None or self.completed_at is not None
            ):
                raise ValueError("running trials require a start time and no completion time")
            if self.status in TERMINAL_BENCHMARK_TRIAL_STATUSES and self.completed_at is None:
                raise ValueError("terminal execution trials require a completion timestamp")
            if self.status is BenchmarkTrialStatus.SUCCEEDED:
                if self.reconstruction_run_id is None:
                    raise ValueError("successful trial requires a reconstruction run reference")
                if self.evaluation_required and self.evaluation_run_id is None:
                    raise ValueError("successful trial requires its required evaluation run")
            if self.status in {
                BenchmarkTrialStatus.FAILED,
                BenchmarkTrialStatus.INVALID,
                BenchmarkTrialStatus.NOT_SUPPORTED,
            } and not self.failures:
                raise ValueError("failed, invalid, or unsupported execution trials require diagnostics")
            if self.status is BenchmarkTrialStatus.OUTCOME_UNKNOWN and not self.failures:
                raise ValueError("unknown execution outcomes require an interruption diagnostic")
            if any(
                artifact.run_id != self.reconstruction_run_id
                for artifact in self.artifact_references
            ):
                raise ValueError("trial artifact references must belong to its reconstruction run")
        return self


class BenchmarkTrialRecoveryReport(FrozenContractModel):
    recoverable_pending_trial_ids: tuple[str, ...]
    outcome_unknown_trial_ids: tuple[str, ...]

    @model_validator(mode="after")
    def validate_unique_recovery_ids(self) -> "BenchmarkTrialRecoveryReport":
        pending = set(self.recoverable_pending_trial_ids)
        unknown = set(self.outcome_unknown_trial_ids)
        if len(pending) != len(self.recoverable_pending_trial_ids):
            raise ValueError("pending recovery trial IDs must be unique")
        if len(unknown) != len(self.outcome_unknown_trial_ids):
            raise ValueError("unknown-outcome trial IDs must be unique")
        if pending & unknown:
            raise ValueError("recovery states cannot overlap")
        return self


class BenchmarkCorrespondencePolicy(str, Enum):
    STABLE_FRAME_ID = "stable_frame_id"


class BenchmarkCorrespondenceCoverage(FrozenContractModel):
    policy: BenchmarkCorrespondencePolicy
    matched_frame_count: int = Field(ge=0)
    prediction_frame_count: int = Field(ge=0)
    ground_truth_frame_count: int = Field(ge=0)
    unmatched_prediction_count: int = Field(ge=0)
    unmatched_ground_truth_count: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_counts(self) -> "BenchmarkCorrespondenceCoverage":
        if self.matched_frame_count > min(self.prediction_frame_count, self.ground_truth_frame_count):
            raise ValueError("matched frame count cannot exceed either source count")
        if self.unmatched_prediction_count > self.prediction_frame_count:
            raise ValueError("unmatched prediction count exceeds source count")
        if self.unmatched_ground_truth_count > self.ground_truth_frame_count:
            raise ValueError("unmatched ground-truth count exceeds source count")
        return self


class BenchmarkEvaluationReference(FrozenContractModel):
    evaluation_id: str = Field(min_length=1)
    report_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @field_validator("evaluation_id")
    @classmethod
    def validate_evaluation_id(cls, value: str) -> str:
        return _validate_stable_id(value)


class BenchmarkOutputUnit(FrozenContractModel):
    value_id: str = Field(min_length=1)
    unit: str | None

    @field_validator("value_id")
    @classmethod
    def validate_value_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("metric output key cannot be blank")
        return value

    @field_validator("unit")
    @classmethod
    def validate_unit(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("provided metric units cannot be blank")
        return value


class MetricComparabilityMetadata(FrozenContractModel):
    metric_id: str = Field(min_length=1)
    metric_definition_version: str = Field(min_length=1)
    configuration: BenchmarkMetricConfiguration
    output_units: tuple[BenchmarkOutputUnit, ...]
    scale_status: ScaleStatus
    alignment_mode: AlignmentMode
    coordinate_frame: CoordinateFrame
    pose_direction: EvaluationPoseDirection
    correspondence_policy: BenchmarkCorrespondencePolicy
    dataset_id: str = Field(min_length=1)
    dataset_schema_version: str | None
    dataset_import_id: str | None
    variant_id: str = Field(min_length=1)
    translation_unit: EvaluationTranslationUnit | None = None
    evaluation_configuration: BenchmarkEvaluationConfiguration | None = None
    prediction_frame_ids: tuple[str, ...] | None = None
    ground_truth_frame_ids: tuple[str, ...] | None = None
    matched_frame_ids: tuple[str, ...] | None = None

    @field_validator("metric_id", "metric_definition_version", "variant_id")
    @classmethod
    def validate_ids(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("comparability identity fields cannot be blank")
        return value

    @field_validator("dataset_id")
    @classmethod
    def validate_dataset_id(cls, value: str) -> str:
        return _validate_dataset_id(value)

    @field_validator("dataset_schema_version", "dataset_import_id")
    @classmethod
    def validate_optional_dataset_provenance(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("provided dataset provenance cannot be blank")
        return value

    @model_validator(mode="after")
    def validate_unique_output_keys(self) -> "MetricComparabilityMetadata":
        keys = tuple(item.value_id for item in self.output_units)
        if len(set(keys)) != len(keys):
            raise ValueError("metric output-unit keys must be unique")
        return self


class BenchmarkMetricAvailability(str, Enum):
    PRESENT = "present"
    MISSING = "missing"


class BenchmarkMetricObservation(FrozenContractModel):
    availability: BenchmarkMetricAvailability
    source_evaluation: BenchmarkEvaluationReference | None
    result: MetricResult | None
    comparability: MetricComparabilityMetadata

    @model_validator(mode="after")
    def validate_observation(self) -> "BenchmarkMetricObservation":
        if self.availability is BenchmarkMetricAvailability.MISSING:
            if self.source_evaluation is not None or self.result is not None:
                raise ValueError("missing metric observations cannot contain a report or numeric result")
            return self
        if self.source_evaluation is None or self.result is None:
            raise ValueError("present metric observations require a report reference and MetricResult")
        if self.source_evaluation.evaluation_id != self.result.evaluation_id:
            raise ValueError("metric result and source evaluation IDs must match")
        if self.result.metric_id != self.comparability.metric_id:
            raise ValueError("metric result and comparability metric IDs must match")
        if self.result.metric_version != self.comparability.metric_definition_version:
            raise ValueError("metric result and comparability versions must match")
        if self.result.numeric_result:
            declared_keys = {item.value_id for item in self.comparability.output_units}
            if set(self.result.numeric_result) != declared_keys:
                raise ValueError("metric result keys must match declared output-unit keys")
        if self.result.status in {MetricStatus.SUCCESS, MetricStatus.PARTIAL}:
            if self.result.alignment is None:
                raise ValueError("successful metric results require explicit alignment metadata")
            if self.result.alignment.mode is not self.comparability.alignment_mode:
                raise ValueError("metric result alignment conflicts with comparability metadata")
            if (
                self.comparability.configuration.alignment_mode is not None
                and self.comparability.configuration.alignment_mode
                is not self.comparability.alignment_mode
            ):
                raise ValueError("configured alignment conflicts with result alignment")
            effective_configuration = self.result.configuration
            if "alignment" in effective_configuration:
                if effective_configuration["alignment"] != self.comparability.alignment_mode.value:
                    raise ValueError("metric configuration alignment conflicts with result alignment")
                if self.comparability.configuration.alignment_mode is None:
                    raise ValueError("effective alignment must be represented in typed metric configuration")
            if "frame_interval" in effective_configuration:
                configured_interval = self.comparability.configuration.frame_interval
                if (
                    configured_interval is None
                    or effective_configuration["frame_interval"] != configured_interval.value
                ):
                    raise ValueError("metric frame interval conflicts with typed configuration")
            elif self.comparability.configuration.frame_interval is not None:
                raise ValueError("typed frame interval is absent from the source metric result")
            expected_parameters = {
                parameter.name: parameter.value
                for parameter in self.comparability.configuration.parameters
            }
            actual_parameters = {
                key: value
                for key, value in effective_configuration.items()
                if key not in {"alignment", "frame_interval"}
            }
            if canonical_json_value(expected_parameters) != canonical_json_value(actual_parameters):
                raise ValueError("metric parameters conflict with typed comparability configuration")
        return self
    
def canonical_json_value(value: object) -> str:
    """Canonicalize JSON-compatible values while retaining scalar type distinctions."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


class BenchmarkResult(FrozenContractModel):
    result_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    trial_id: str = Field(min_length=1)
    variant_id: str = Field(min_length=1)
    dataset: BenchmarkDatasetReference
    model_identity: ReconstructionAlgorithmIdentity
    correspondence_coverage: BenchmarkCorrespondenceCoverage
    metric_observations: tuple[BenchmarkMetricObservation, ...]
    provenance: BenchmarkProvenance
    warnings: tuple[BenchmarkDiagnostic, ...]
    failures: tuple[BenchmarkDiagnostic, ...]

    @field_validator("result_id", "experiment_id", "trial_id", "variant_id")
    @classmethod
    def validate_ids(cls, value: str) -> str:
        return _validate_stable_id(value)

    @model_validator(mode="after")
    def validate_result_identity(self) -> "BenchmarkResult":
        if not self.metric_observations:
            raise ValueError("benchmark result requires at least one metric observation")
        metric_ids = tuple(item.comparability.metric_id for item in self.metric_observations)
        if len(set(metric_ids)) != len(metric_ids):
            raise ValueError("benchmark result metric observations must be unique by metric ID")
        for observation in self.metric_observations:
            metadata = observation.comparability
            if metadata.variant_id != self.variant_id or metadata.dataset_id != self.dataset.dataset_id:
                raise ValueError("metric comparability identity must match its benchmark result")
            if metadata.dataset_schema_version != self.dataset.schema_version:
                raise ValueError("metric dataset schema version must match benchmark result dataset")
            if metadata.dataset_import_id != self.dataset.import_id:
                raise ValueError("metric dataset import ID must match benchmark result dataset")
        if any(item.severity is BenchmarkDiagnosticSeverity.ERROR for item in self.warnings):
            raise ValueError("benchmark result warnings cannot have error severity")
        if any(item.severity is not BenchmarkDiagnosticSeverity.ERROR for item in self.failures):
            raise ValueError("benchmark result failure diagnostics must have error severity")
        return self


class MetricComparabilityStatus(str, Enum):
    COMPARABLE = "comparable"
    INCOMPATIBLE = "incompatible"
    MISSING = "missing"
    INVALID = "invalid"
    UNSUPPORTED = "unsupported"
    PARTIAL = "partial"


class MetricComparabilityReason(str, Enum):
    METRIC_ID_MISMATCH = "metric_id_mismatch"
    METRIC_VERSION_MISMATCH = "metric_version_mismatch"
    CONFIGURATION_MISMATCH = "configuration_mismatch"
    OUTPUT_KEYS_MISMATCH = "output_keys_mismatch"
    OUTPUT_UNITS_MISMATCH = "output_units_mismatch"
    SCALE_MISMATCH = "scale_mismatch"
    ALIGNMENT_MISMATCH = "alignment_mismatch"
    COORDINATE_FRAME_MISMATCH = "coordinate_frame_mismatch"
    POSE_DIRECTION_MISMATCH = "pose_direction_mismatch"
    CORRESPONDENCE_POLICY_MISMATCH = "correspondence_policy_mismatch"
    DATASET_ID_MISMATCH = "dataset_id_mismatch"
    DATASET_SCHEMA_MISMATCH = "dataset_schema_mismatch"
    DATASET_IMPORT_MISMATCH = "dataset_import_mismatch"
    TRANSLATION_UNIT_MISMATCH = "translation_unit_mismatch"
    EVALUATION_CONFIGURATION_MISMATCH = "evaluation_configuration_mismatch"
    PREDICTION_COVERAGE_MISMATCH = "prediction_coverage_mismatch"
    GROUND_TRUTH_COVERAGE_MISMATCH = "ground_truth_coverage_mismatch"
    MATCHED_FRAME_SET_MISMATCH = "matched_frame_set_mismatch"
    MISSING_METRIC = "missing_metric"
    MISSING_COMPARABILITY_METADATA = "missing_comparability_metadata"
    INVALID_METRIC_RESULT = "invalid_metric_result"
    UNSUPPORTED_METRIC = "unsupported_metric"
    PARTIAL_METRIC_RESULT = "partial_metric_result"


class MetricComparabilityReport(FrozenContractModel):
    status: MetricComparabilityStatus
    left_variant_id: str
    right_variant_id: str
    reasons: tuple[MetricComparabilityReason, ...]

    @model_validator(mode="after")
    def validate_status_reasons(self) -> "MetricComparabilityReport":
        if self.status is MetricComparabilityStatus.COMPARABLE and self.reasons:
            raise ValueError("comparable results cannot have incompatibility reasons")
        if self.status is not MetricComparabilityStatus.COMPARABLE and not self.reasons:
            raise ValueError("non-comparable results require a reason")
        return self


def assess_metric_comparability(
    left: BenchmarkMetricObservation,
    right: BenchmarkMetricObservation,
) -> MetricComparabilityReport:
    """Return whether two reported metric observations share scientific semantics."""

    left_metadata = left.comparability
    right_metadata = right.comparability
    left_variant = left_metadata.variant_id
    right_variant = right_metadata.variant_id

    if (
        left.availability is BenchmarkMetricAvailability.MISSING
        or right.availability is BenchmarkMetricAvailability.MISSING
    ):
        return MetricComparabilityReport(
            status=MetricComparabilityStatus.MISSING,
            left_variant_id=left_variant,
            right_variant_id=right_variant,
            reasons=(MetricComparabilityReason.MISSING_METRIC,),
        )

    if left.result is None or right.result is None:
        return MetricComparabilityReport(
            status=MetricComparabilityStatus.MISSING,
            left_variant_id=left_variant,
            right_variant_id=right_variant,
            reasons=(MetricComparabilityReason.MISSING_METRIC,),
        )
    result_statuses = (left.result.status, right.result.status)
    if MetricStatus.NOT_SUPPORTED in result_statuses:
        status = MetricComparabilityStatus.UNSUPPORTED
        reasons = (MetricComparabilityReason.UNSUPPORTED_METRIC,)
    elif any(item in result_statuses for item in (
        MetricStatus.INVALID_INPUT,
        MetricStatus.INSUFFICIENT_DATA,
        MetricStatus.FAILED,
    )) or any(
        not result.numeric_result
        or result.valid_sample_count < 1
        or any(not math.isfinite(value) for value in result.numeric_result.values())
        for result in (left.result, right.result)
    ):
        status = MetricComparabilityStatus.INVALID
        reasons = (MetricComparabilityReason.INVALID_METRIC_RESULT,)
    elif MetricStatus.PARTIAL in result_statuses:
        status = MetricComparabilityStatus.PARTIAL
        reasons = (MetricComparabilityReason.PARTIAL_METRIC_RESULT,)
    else:
        status = MetricComparabilityStatus.COMPARABLE
        reasons = ()

    if status is not MetricComparabilityStatus.COMPARABLE:
        return MetricComparabilityReport(
            status=status,
            left_variant_id=left_variant,
            right_variant_id=right_variant,
            reasons=reasons,
        )

    mismatches: list[MetricComparabilityReason] = []
    missing: list[MetricComparabilityReason] = []
    if left_metadata.metric_id != right_metadata.metric_id:
        mismatches.append(MetricComparabilityReason.METRIC_ID_MISMATCH)
    if left_metadata.metric_definition_version != right_metadata.metric_definition_version:
        mismatches.append(MetricComparabilityReason.METRIC_VERSION_MISMATCH)
    if canonical_benchmark_json(left_metadata.configuration) != canonical_benchmark_json(
        right_metadata.configuration
    ):
        mismatches.append(MetricComparabilityReason.CONFIGURATION_MISMATCH)

    left_units = {item.value_id: item.unit for item in left_metadata.output_units}
    right_units = {item.value_id: item.unit for item in right_metadata.output_units}
    if left_units.keys() != right_units.keys():
        mismatches.append(MetricComparabilityReason.OUTPUT_KEYS_MISMATCH)
    elif any(
        left_units[key] is None or right_units[key] is None
        for key in left_units
    ):
        return MetricComparabilityReport(
            status=MetricComparabilityStatus.MISSING,
            left_variant_id=left_variant,
            right_variant_id=right_variant,
            reasons=(MetricComparabilityReason.MISSING_COMPARABILITY_METADATA,),
        )
    elif left_units != right_units:
        mismatches.append(MetricComparabilityReason.OUTPUT_UNITS_MISMATCH)

    dimensions = (
        ("scale_status", MetricComparabilityReason.SCALE_MISMATCH),
        ("alignment_mode", MetricComparabilityReason.ALIGNMENT_MISMATCH),
        ("coordinate_frame", MetricComparabilityReason.COORDINATE_FRAME_MISMATCH),
        ("pose_direction", MetricComparabilityReason.POSE_DIRECTION_MISMATCH),
        ("correspondence_policy", MetricComparabilityReason.CORRESPONDENCE_POLICY_MISMATCH),
        ("dataset_id", MetricComparabilityReason.DATASET_ID_MISMATCH),
        ("dataset_schema_version", MetricComparabilityReason.DATASET_SCHEMA_MISMATCH),
        ("dataset_import_id", MetricComparabilityReason.DATASET_IMPORT_MISMATCH),
    )
    for attribute, reason in dimensions:
        if getattr(left_metadata, attribute) != getattr(right_metadata, attribute):
            mismatches.append(reason)
    optional_dimensions = (
        ("translation_unit", MetricComparabilityReason.TRANSLATION_UNIT_MISMATCH),
        (
            "evaluation_configuration",
            MetricComparabilityReason.EVALUATION_CONFIGURATION_MISMATCH,
        ),
        ("prediction_frame_ids", MetricComparabilityReason.PREDICTION_COVERAGE_MISMATCH),
        ("ground_truth_frame_ids", MetricComparabilityReason.GROUND_TRUTH_COVERAGE_MISMATCH),
        ("matched_frame_ids", MetricComparabilityReason.MATCHED_FRAME_SET_MISMATCH),
    )
    for attribute, reason in optional_dimensions:
        left_value = getattr(left_metadata, attribute)
        right_value = getattr(right_metadata, attribute)
        if left_value is None or right_value is None:
            missing.append(MetricComparabilityReason.MISSING_COMPARABILITY_METADATA)
        elif left_value != right_value:
            mismatches.append(reason)
    if (
        left_metadata.dataset_schema_version is None
        or right_metadata.dataset_schema_version is None
        or left_metadata.dataset_import_id is None
        or right_metadata.dataset_import_id is None
    ):
        return MetricComparabilityReport(
            status=MetricComparabilityStatus.MISSING,
            left_variant_id=left_variant,
            right_variant_id=right_variant,
            reasons=(MetricComparabilityReason.MISSING_COMPARABILITY_METADATA,),
        )
    if missing and not mismatches:
        return MetricComparabilityReport(
            status=MetricComparabilityStatus.MISSING,
            left_variant_id=left_variant,
            right_variant_id=right_variant,
            reasons=tuple(sorted(set(missing), key=lambda item: item.value)),
        )

    return MetricComparabilityReport(
        status=(
            MetricComparabilityStatus.INCOMPATIBLE
            if mismatches
            else MetricComparabilityStatus.COMPARABLE
        ),
        left_variant_id=left_variant,
        right_variant_id=right_variant,
        reasons=tuple(mismatches),
    )