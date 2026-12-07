"""Typed requests and immutable results for persisted benchmark aggregation."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from enum import Enum
from hashlib import sha256
import json
import math
from typing import Literal
from collections.abc import Mapping, Sequence

from pydantic import Field, field_validator, model_validator

from .benchmark import (
    BenchmarkAcceptanceRule,
    BenchmarkArtifactReference,
    BenchmarkDiagnostic,
    BenchmarkDefinitionReference,
    BenchmarkDatasetReference,
    BenchmarkMetricConfiguration,
    BenchmarkProvenance,
    BenchmarkTrialStatus,
    FrozenContractModel,
    MetricComparabilityMetadata,
    MetricComparabilityReport,
    ReconstructionAlgorithmIdentity,
)


class BenchmarkAggregationScope(str, Enum):
    ALL_PLAN_TRIALS = "all_plan_trials"
    EXPLICIT_TRIALS = "explicit_trials"


class BenchmarkAggregationConfiguration(FrozenContractModel):
    quantile_probabilities: tuple[float, ...] = (0.25, 0.5, 0.75)
    acceptance_statistic: Literal["mean"] = "mean"

    @field_validator("quantile_probabilities")
    @classmethod
    def validate_quantiles(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
            raise ValueError("quantile probabilities must be finite values from zero to one")
        if tuple(sorted(set(values))) != values:
            raise ValueError("quantile probabilities must be sorted and unique")
        return values


class BenchmarkAggregationRequest(FrozenContractModel):
    schema_version: Literal["1.0"] = "1.0"
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    scope: BenchmarkAggregationScope
    trial_ids: tuple[str, ...] = ()
    configuration: BenchmarkAggregationConfiguration = Field(
        default_factory=BenchmarkAggregationConfiguration
    )

    @field_validator("trial_ids")
    @classmethod
    def validate_trial_ids(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not value.strip() for value in values):
            raise ValueError("trial IDs cannot be blank")
        if len(set(values)) != len(values):
            raise ValueError("trial IDs must be unique")
        return values

    @model_validator(mode="after")
    def validate_scope(self) -> "BenchmarkAggregationRequest":
        if self.scope is BenchmarkAggregationScope.EXPLICIT_TRIALS and not self.trial_ids:
            raise ValueError("explicit trial scope requires at least one trial ID")
        if self.scope is BenchmarkAggregationScope.ALL_PLAN_TRIALS and self.trial_ids:
            raise ValueError("all-plan scope cannot also specify trial IDs")
        return self


class TrialAggregationClassification(str, Enum):
    SUCCEEDED_ELIGIBLE = "succeeded_eligible"
    FAILED = "failed"
    INVALID = "invalid"
    CANCELLED = "cancelled"
    OUTCOME_UNKNOWN = "outcome_unknown"
    INCOMPLETE = "incomplete"
    UNSUPPORTED = "unsupported"
    NOT_COMPARABLE = "not_comparable"


class MetricTrialEligibilityStatus(str, Enum):
    ELIGIBLE = "eligible"
    MISSING = "missing"
    INVALID = "invalid"
    PARTIAL = "partial"
    UNSUPPORTED = "unsupported"
    NOT_COMPARABLE = "not_comparable"
    INCOMPLETE = "incomplete"


class MetricTrialEligibility(FrozenContractModel):
    trial_id: str
    metric_id: str
    status: MetricTrialEligibilityStatus
    evaluation_id: str | None
    reason: str | None
    prediction_frame_count: int | None = Field(default=None, ge=0)
    ground_truth_frame_count: int | None = Field(default=None, ge=0)
    matched_frame_count: int | None = Field(default=None, ge=0)
    coverage_fraction: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_evidence(self) -> "MetricTrialEligibility":
        counts = (
            self.prediction_frame_count,
            self.ground_truth_frame_count,
            self.matched_frame_count,
        )
        if any(value is not None for value in counts) and any(value is None for value in counts):
            raise ValueError("frame coverage counts must be supplied together")
        if self.status is MetricTrialEligibilityStatus.ELIGIBLE and self.evaluation_id is None:
            raise ValueError("eligible metric trials require an evaluation reference")
        if self.coverage_fraction is not None and self.matched_frame_count is None:
            raise ValueError("coverage fraction requires source and matched-frame counts")
        if self.matched_frame_count is not None:
            if self.matched_frame_count > min(self.prediction_frame_count, self.ground_truth_frame_count):
                raise ValueError("matched-frame count cannot exceed either source frame count")
            denominator = max(self.prediction_frame_count, self.ground_truth_frame_count)
            if denominator == 0 and self.coverage_fraction is not None:
                raise ValueError("empty frame sets cannot have a coverage fraction")
            if denominator and self.coverage_fraction is not None:
                expected_fraction = self.matched_frame_count / denominator
                if not math.isclose(self.coverage_fraction, expected_fraction, rel_tol=0.0, abs_tol=1e-12):
                    raise ValueError("coverage fraction conflicts with frame counts")
        if self.status is not MetricTrialEligibilityStatus.ELIGIBLE and not self.reason:
            raise ValueError("ineligible metric trials require an exclusion reason")
        return self


class TrialAggregationEligibility(FrozenContractModel):
    trial_id: str
    trial_status: BenchmarkTrialStatus
    classification: TrialAggregationClassification
    metric_eligibility: tuple[MetricTrialEligibility, ...]
    reason: str | None
    created_at: datetime | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    reconstruction_run_id: str | None = None
    evaluation_run_id: str | None = None
    dataset: BenchmarkDatasetReference | None = None
    variant_id: str | None = None
    model_identity: ReconstructionAlgorithmIdentity | None = None
    adapter_id: str | None = None
    adapter_version: str | None = None
    evaluation_report_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    artifact_references: tuple[BenchmarkArtifactReference, ...] = ()
    diagnostics: tuple[BenchmarkDiagnostic, ...] = ()
    provenance: tuple[BenchmarkProvenance, ...] = ()

    @model_validator(mode="after")
    def validate_metric_uniqueness(self) -> "TrialAggregationEligibility":
        ids = tuple(item.metric_id for item in self.metric_eligibility)
        if len(set(ids)) != len(ids):
            raise ValueError("trial metric eligibility must be unique by metric ID")
        if (
            self.classification is not TrialAggregationClassification.SUCCEEDED_ELIGIBLE
            and not self.reason
        ):
            raise ValueError("excluded trials require an explicit classification reason")
        if any(
            value is not None and (value.tzinfo is None or value.utcoffset() is None)
            for value in (self.created_at, self.started_at, self.completed_at)
        ):
            raise ValueError("trial snapshot timestamps must be timezone-aware")
        return self


class AggregationComparabilityStatus(str, Enum):
    DIRECTLY_COMPARABLE = "directly_comparable"
    COMPARABLE_WITHIN_SUBGROUP = "comparable_within_subgroup"
    NOT_COMPARABLE = "not_comparable"
    INSUFFICIENT_PROVENANCE = "insufficient_provenance"


class AggregationPairDecision(FrozenContractModel):
    metric_id: str
    left_trial_id: str
    right_trial_id: str
    status: AggregationComparabilityStatus
    source_decision: MetricComparabilityReport | None
    reasons: tuple[str, ...]

    @model_validator(mode="after")
    def validate_reasons(self) -> "AggregationPairDecision":
        if self.status is AggregationComparabilityStatus.DIRECTLY_COMPARABLE and self.reasons:
            raise ValueError("directly comparable pairs cannot have incompatibility reasons")
        if self.status is not AggregationComparabilityStatus.DIRECTLY_COMPARABLE and not self.reasons:
            raise ValueError("non-direct comparability decisions require reasons")
        return self


class AggregationComparabilityReport(FrozenContractModel):
    decisions: tuple[AggregationPairDecision, ...]
    metric_group_ids: tuple[tuple[str, tuple[str, ...]], ...]


class MetricDirection(str, Enum):
    UNKNOWN = "unknown"
    LOWER_IS_BETTER = "lower_is_better"
    HIGHER_IS_BETTER = "higher_is_better"


class StandardDeviationConvention(str, Enum):
    POPULATION_STANDARD_DEVIATION = "population_standard_deviation"


class QuantileConvention(str, Enum):
    TYPE_7_LINEAR_QUANTILES = "type_7_linear_quantiles"


class QuantileValue(FrozenContractModel):
    probability: float = Field(ge=0.0, le=1.0)
    value: float

    @field_validator("value")
    @classmethod
    def require_finite_value(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("quantile values must be finite")
        return value


class DistributionStatistics(FrozenContractModel):
    value_id: str
    unit: str | None
    direction: MetricDirection
    count: int = Field(ge=1)
    mean: float
    median: float
    minimum: float
    maximum: float
    standard_deviation: float = Field(ge=0.0)
    quantiles: tuple[QuantileValue, ...]
    standard_deviation_convention: StandardDeviationConvention = StandardDeviationConvention.POPULATION_STANDARD_DEVIATION
    quantile_convention: QuantileConvention = QuantileConvention.TYPE_7_LINEAR_QUANTILES

    @field_validator("mean", "median", "minimum", "maximum", "standard_deviation")
    @classmethod
    def require_finite_statistics(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("aggregate statistics must be finite")
        return value

    @model_validator(mode="after")
    def validate_statistics(self) -> "DistributionStatistics":
        if self.minimum > self.maximum or not self.minimum <= self.mean <= self.maximum:
            raise ValueError("distribution statistic bounds are inconsistent")
        probabilities = tuple(item.probability for item in self.quantiles)
        if tuple(sorted(set(probabilities))) != probabilities:
            raise ValueError("aggregate quantiles must be sorted and unique")
        if any(not self.minimum <= item.value <= self.maximum for item in self.quantiles):
            raise ValueError("quantile values must be within the observed distribution bounds")
        return self


class AggregateMetricSource(FrozenContractModel):
    trial_id: str
    evaluation_id: str
    reconstruction_run_id: str
    dataset: BenchmarkDatasetReference
    variant_id: str
    model_identity: ReconstructionAlgorithmIdentity
    adapter_id: str
    adapter_version: str | None
    evaluation_report_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    artifact_references: tuple[BenchmarkArtifactReference, ...] = ()
    provenance: tuple[BenchmarkProvenance, ...]


class AggregateMetricGroup(FrozenContractModel):
    group_id: str
    metric_id: str
    metric_version: str
    configuration: BenchmarkMetricConfiguration
    comparability_basis: MetricComparabilityMetadata | None
    comparability: AggregationComparabilityStatus
    sources: tuple[AggregateMetricSource, ...]
    distributions: tuple[DistributionStatistics, ...]

    @model_validator(mode="after")
    def validate_group(self) -> "AggregateMetricGroup":
        trial_ids = tuple(item.trial_id for item in self.sources)
        if len(set(trial_ids)) != len(trial_ids):
            raise ValueError("aggregate group sources must have unique trials")
        value_ids = tuple(item.value_id for item in self.distributions)
        if len(set(value_ids)) != len(value_ids):
            raise ValueError("aggregate group output statistics must be unique")
        if any(item.count != len(self.sources) for item in self.distributions):
            raise ValueError("distribution counts must match aggregate sources")
        if bool(self.sources) != bool(self.distributions):
            raise ValueError("aggregate groups require both sources and statistics, or neither")
        if self.comparability_basis is not None and (
            self.comparability_basis.metric_id != self.metric_id
            or self.comparability_basis.metric_definition_version != self.metric_version
            or self.comparability_basis.configuration != self.configuration
        ):
            raise ValueError("comparability basis must match its metric group")
        return self


class AcceptanceOutcomeStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    INDETERMINATE = "indeterminate"
    NOT_APPLICABLE = "not_applicable"
    NOT_SUPPORTED = "not_supported"


class AcceptanceCriterionOutcome(FrozenContractModel):
    outcome_id: str
    criterion: BenchmarkAcceptanceRule
    status: AcceptanceOutcomeStatus
    evidence: tuple[str, ...]
    reason: str | None
    metric_group_id: str | None = None

    @model_validator(mode="after")
    def validate_outcome(self) -> "AcceptanceCriterionOutcome":
        if self.status is not AcceptanceOutcomeStatus.PASSED and not self.reason:
            raise ValueError("non-passing acceptance outcomes require an explanation")
        if self.status is AcceptanceOutcomeStatus.PASSED and not self.evidence:
            raise ValueError("passing acceptance outcomes require recorded evidence")
        return self


class AggregationStatus(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    EMPTY = "empty"


class AcceptanceSummaryStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    INDETERMINATE = "indeterminate"
    NOT_SUPPORTED = "not_supported"
    NOT_APPLICABLE = "not_applicable"


class BenchmarkAggregationResult(FrozenContractModel):
    schema_version: Literal["1.0"] = "1.0"
    aggregation_id: str
    aggregation_version: str
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    inputs_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    definition_reference: BenchmarkDefinitionReference
    experiment_id: str
    scope: BenchmarkAggregationScope
    configuration: BenchmarkAggregationConfiguration
    selected_trial_ids: tuple[str, ...]
    trial_eligibility: tuple[TrialAggregationEligibility, ...]
    metric_eligibility: tuple[MetricTrialEligibility, ...]
    metric_groups: tuple[AggregateMetricGroup, ...]
    comparability: AggregationComparabilityReport
    acceptance_outcomes: tuple[AcceptanceCriterionOutcome, ...]
    aggregation_status: AggregationStatus
    acceptance_status: AcceptanceSummaryStatus
    provenance: BenchmarkProvenance
    created_at: datetime
    result_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("created_at")
    @classmethod
    def require_timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("aggregate creation time must be timezone-aware")
        return value

    @model_validator(mode="after")
    def validate_result(self) -> "BenchmarkAggregationResult":
        if any(not trial_id.strip() for trial_id in self.selected_trial_ids):
            raise ValueError("aggregate trial references cannot be blank")
        if len(set(self.selected_trial_ids)) != len(self.selected_trial_ids):
            raise ValueError("aggregate trial references must be unique")
        if tuple(sorted(self.selected_trial_ids)) != self.selected_trial_ids:
            raise ValueError("aggregate trial references must be deterministically ordered")
        if tuple(item.trial_id for item in self.trial_eligibility) != self.selected_trial_ids:
            raise ValueError("trial eligibility must follow selected-trial ordering")
        eligibility_keys = tuple((item.trial_id, item.metric_id) for item in self.metric_eligibility)
        if tuple(sorted(set(eligibility_keys))) != eligibility_keys:
            raise ValueError("metric eligibility must be unique and deterministically ordered")
        group_ids = tuple(item.group_id for item in self.metric_groups)
        if len(set(group_ids)) != len(group_ids):
            raise ValueError("aggregate metric group IDs must be unique")
        for group in self.metric_groups:
            for source in group.sources:
                if source.trial_id not in self.selected_trial_ids:
                    raise ValueError("aggregate metric source must be a selected trial")
                eligibility = next(
                    (
                        item for item in self.metric_eligibility
                        if item.trial_id == source.trial_id and item.metric_id == group.metric_id
                    ),
                    None,
                )
                if (source.trial_id, group.metric_id) not in eligibility_keys or eligibility is None:
                    raise ValueError("aggregate metric source requires per-metric eligibility")
                if eligibility.status is not MetricTrialEligibilityStatus.ELIGIBLE:
                    raise ValueError("aggregate metric sources must be eligible")
        if len({item.outcome_id for item in self.acceptance_outcomes}) != len(self.acceptance_outcomes):
            raise ValueError("acceptance outcome IDs must be unique")
        expected_acceptance = (
            AcceptanceSummaryStatus.NOT_APPLICABLE
            if not self.acceptance_outcomes
            else AcceptanceSummaryStatus.FAILED
            if any(item.status is AcceptanceOutcomeStatus.FAILED for item in self.acceptance_outcomes)
            else AcceptanceSummaryStatus.NOT_SUPPORTED
            if any(item.status is AcceptanceOutcomeStatus.NOT_SUPPORTED for item in self.acceptance_outcomes)
            else AcceptanceSummaryStatus.INDETERMINATE
            if any(item.status is AcceptanceOutcomeStatus.INDETERMINATE for item in self.acceptance_outcomes)
            else AcceptanceSummaryStatus.NOT_APPLICABLE
            if all(item.status is AcceptanceOutcomeStatus.NOT_APPLICABLE for item in self.acceptance_outcomes)
            else AcceptanceSummaryStatus.PASSED
        )
        if self.acceptance_status is not expected_acceptance:
            raise ValueError("acceptance summary does not match criterion outcomes")
        has_values = any(group.distributions for group in self.metric_groups)
        if (self.aggregation_status is AggregationStatus.EMPTY) == has_values:
            raise ValueError("empty aggregation status must match the absence of numeric groups")
        expected_id = benchmark_aggregation_identity(
            BenchmarkAggregationRequest(
                plan_sha256=self.plan_sha256,
                scope=self.scope,
                trial_ids=self.selected_trial_ids if self.scope is BenchmarkAggregationScope.EXPLICIT_TRIALS else (),
                configuration=self.configuration,
            ),
            self.selected_trial_ids,
            self.aggregation_version,
            self.inputs_sha256,
        )
        if self.aggregation_id != expected_id:
            raise ValueError("aggregate ID does not match its exact inputs and configuration")
        expected_digest = benchmark_aggregation_result_sha256(self)
        if self.result_sha256 != expected_digest:
            raise ValueError("aggregate result digest does not match canonical content")
        return self


def canonical_benchmark_aggregation_json(result: BenchmarkAggregationResult) -> str:
    return json.dumps(
        result.model_dump(mode="json", exclude={"result_sha256", "created_at"}),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def benchmark_aggregation_result_sha256(result: BenchmarkAggregationResult) -> str:
    return sha256(canonical_benchmark_aggregation_json(result).encode("utf-8")).hexdigest()


def build_benchmark_aggregation_result(**values: object) -> BenchmarkAggregationResult:
    provisional = BenchmarkAggregationResult.model_construct(result_sha256="0" * 64, **values)
    digest = benchmark_aggregation_result_sha256(provisional)
    return BenchmarkAggregationResult(result_sha256=digest, **values)


def benchmark_aggregation_identity(
    request: BenchmarkAggregationRequest,
    selected_trial_ids: tuple[str, ...] | None = None,
    aggregation_version: str = "1.0",
    inputs_sha256: str | None = None,
) -> str:
    trial_ids = tuple(sorted(
        selected_trial_ids if selected_trial_ids is not None else request.trial_ids
    ))
    digest = sha256(
        json.dumps(
            {
                "schema_version": request.schema_version,
                "plan_sha256": request.plan_sha256,
                "aggregation_version": aggregation_version,
                "inputs_sha256": inputs_sha256,
                "scope": request.scope.value,
                "trial_ids": trial_ids,
                "configuration": request.configuration.model_dump(mode="json"),
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    return f"aggregation-{digest}"


def benchmark_aggregation_input_snapshot(
    plan_sha256: str,
    trials: Sequence[object],
    evaluation_reports_by_trial: Mapping[str, object | None],
    reconstruction_results_by_trial: Mapping[str, object | None],
) -> str:
    def serialize(value: object) -> object:
        if isinstance(value, Enum):
            return value.value
        if isinstance(value, datetime):
            return value.isoformat()
        if isinstance(value, float) and not math.isfinite(value):
            return {"non_finite_float": repr(value)}
        dump = getattr(value, "model_dump", None)
        if dump is not None:
            return serialize(dump(mode="json"))
        if isinstance(value, Mapping):
            return {key: serialize(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [serialize(item) for item in value]
        if hasattr(value, "__dict__"):
            return serialize(vars(value))
        return value

    snapshot = {
        "snapshot_version": "1.0",
        "plan_sha256": plan_sha256,
        "trials": [serialize(item) for item in sorted(trials, key=lambda trial: trial.trial_id)],
        "evaluation_reports": [
            (trial_id, serialize(evaluation_reports_by_trial.get(trial_id)))
            for trial_id in sorted(evaluation_reports_by_trial)
        ],
        "reconstruction_results": [
            (trial_id, serialize(reconstruction_results_by_trial.get(trial_id)))
            for trial_id in sorted(reconstruction_results_by_trial)
        ],
    }
    return json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def benchmark_aggregation_inputs_sha256(
    plan_sha256: str,
    trials: Sequence[object],
    evaluation_reports_by_trial: Mapping[str, object | None],
    reconstruction_results_by_trial: Mapping[str, object | None],
) -> str:
    def safe_json(value: object) -> object:
        if isinstance(value, Enum):
            return value.value
        if isinstance(value, datetime):
            return value.isoformat()
        if isinstance(value, float) and not math.isfinite(value):
            return {"non_finite_float": repr(value)}
        if isinstance(value, Mapping):
            return {key: safe_json(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [safe_json(item) for item in value]
        if hasattr(value, "__dict__"):
            return safe_json(vars(value))
        return value

    def serialize(value: object) -> object:
        if value is None:
            return None
        dump = getattr(value, "model_dump", None)
        return safe_json(dump(mode="json") if dump is not None else value)

    snapshot = {
        "plan_sha256": plan_sha256,
        "trials": [serialize(item) for item in sorted(trials, key=lambda trial: trial.trial_id)],
        "evaluation_reports": [
            (trial_id, serialize(evaluation_reports_by_trial.get(trial_id)))
            for trial_id in sorted(evaluation_reports_by_trial)
        ],
        "reconstruction_results": [
            (trial_id, serialize(reconstruction_results_by_trial.get(trial_id)))
            for trial_id in sorted(reconstruction_results_by_trial)
        ],
    }
    canonical = json.dumps(
        snapshot,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return sha256(canonical.encode("utf-8")).hexdigest()