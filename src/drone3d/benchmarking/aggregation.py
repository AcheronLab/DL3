"""Deterministic aggregation of persisted benchmark trial results."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import math
import platform
from typing import Protocol

from pydantic import ValidationError

from drone3d.contracts import (
    AcceptanceCriterionOutcome,
    AcceptanceOutcomeStatus,
    AcceptanceSummaryStatus,
    AggregateMetricGroup,
    AggregateMetricSource,
    AggregationComparabilityReport,
    AggregationComparabilityStatus,
    AggregationPairDecision,
    AggregationStatus,
    BenchmarkAcceptanceCriterion,
    BenchmarkCorrespondencePolicy,
    BenchmarkEvaluationReference,
    BenchmarkAggregationRequest,
    BenchmarkAggregationResult,
    BenchmarkAggregationScope,
    BenchmarkDiagnostic,
    BenchmarkMetricAvailability,
    BenchmarkMetricObservation,
    BenchmarkOutputUnit,
    BenchmarkProvenance,
    BenchmarkProvenanceFact,
    BenchmarkProvenanceField,
    BenchmarkTrial,
    BenchmarkTrialStatus,
    DistributionStatistics,
    MetricComparabilityMetadata,
    MetricComparabilityStatus,
    MetricDirection,
    MetricTrialEligibility,
    MetricTrialEligibilityStatus,
    ProvenanceAvailability,
    QuantileValue,
    TrialAggregationClassification,
    TrialAggregationEligibility,
    assess_metric_comparability,
    benchmark_aggregation_identity,
    benchmark_aggregation_inputs_sha256,
    build_benchmark_aggregation_result,
    canonical_benchmark_json,
)
from drone3d.contracts.benchmark import (
    MaximumFailedTrialsCriterion,
    MaximumInvalidTrialsCriterion,
    MinimumFrameCoverageCriterion,
    MinimumSuccessfulTrialsCriterion,
    RequiredCalibrationCriterion,
    RequiredGeometryCriterion,
    RequiredProvenanceCriterion,
    RequiredScaleCriterion,
    RequiredSuccessfulMetricsCriterion,
)
from drone3d.contracts.evaluation import (
    EvaluationReport,
    EvaluationReportStatus,
    EvaluationTranslationUnit,
    MetricResult,
    MetricStatus,
)
from drone3d.contracts.reconstruction import ReconstructionRunResult, ReconstructionStatus
from drone3d.contracts.benchmark_planning import (
    BenchmarkExperimentPlan,
    BenchmarkPlanningStatus,
    BenchmarkPlannedMetric,
)


class BenchmarkAggregationError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class BenchmarkAggregationStore(Protocol):
    def get_benchmark_plan(self, plan_sha256: str) -> BenchmarkExperimentPlan | None: ...

    def resolve_benchmark_definition(self, reference: object) -> object | None: ...

    def list_benchmark_trials_for_experiment(self, experiment_id: str) -> tuple[BenchmarkTrial, ...]: ...

    def get_evaluation_report(self, evaluation_id: str) -> EvaluationReport | None: ...

    def get_reconstruction_result(self, run_id: str) -> ReconstructionRunResult | None: ...

    def record_benchmark_aggregate(self, result: BenchmarkAggregationResult) -> str: ...


class BenchmarkAggregationService:
    """Aggregate stored trial outputs without running reconstruction or metrics."""

    aggregation_version = "1.0"

    def __init__(self, store: BenchmarkAggregationStore):
        self.store = store

    def aggregate(self, request: BenchmarkAggregationRequest) -> BenchmarkAggregationResult:
        plan = self.store.get_benchmark_plan(request.plan_sha256)
        if plan is None:
            raise BenchmarkAggregationError("plan_not_found", "Persisted benchmark plan was not found.")
        if plan.status not in {BenchmarkPlanningStatus.VALID, BenchmarkPlanningStatus.VALID_WITH_WARNINGS}:
            raise BenchmarkAggregationError("plan_not_valid", "Only a validated benchmark plan can be aggregated.")
        definition = self.store.resolve_benchmark_definition(plan.definition_reference)
        if definition is None:
            raise BenchmarkAggregationError("definition_not_found", "Exact benchmark definition was not found.")

        all_trials = self.store.list_benchmark_trials_for_experiment(plan.experiment_id)
        trials_by_id = {trial.trial_id: trial for trial in all_trials if trial.plan_sha256 == plan.plan_sha256}
        if request.scope is BenchmarkAggregationScope.ALL_PLAN_TRIALS:
            selected = tuple(trials_by_id[key] for key in sorted(trials_by_id))
        else:
            missing = set(request.trial_ids) - trials_by_id.keys()
            if missing:
                raise BenchmarkAggregationError(
                    "trial_not_found",
                    f"Selected trials are absent from this exact plan: {', '.join(sorted(missing))}.",
                )
            selected = tuple(trials_by_id[key] for key in sorted(request.trial_ids))

        variants = {item.variant_id: item for item in plan.variants}
        reports: dict[str, EvaluationReport | None] = {}
        reconstructions: dict[str, ReconstructionRunResult | None] = {}
        classifications: list[TrialAggregationEligibility] = []
        metric_eligibility: list[MetricTrialEligibility] = []
        observations_by_metric: dict[str, list[tuple[BenchmarkTrial, BenchmarkPlannedMetric, EvaluationReport, MetricResult, BenchmarkMetricObservation, AggregateMetricSource, bool]]] = defaultdict(list)

        for trial in selected:
            planned_variant = variants.get(trial.variant_id)
            if planned_variant is None:
                raise BenchmarkAggregationError(
                    "variant_not_in_plan",
                    f"Trial {trial.trial_id!r} references a variant outside its plan.",
                )
            report = self.store.get_evaluation_report(trial.evaluation_run_id) if trial.evaluation_run_id else None
            reconstruction = (
                self.store.get_reconstruction_result(trial.reconstruction_run_id)
                if trial.reconstruction_run_id else None
            )
            trial_classification, trial_reason = self._classify_trial(
                trial,
                reconstruction,
                report,
            )
            reports[trial.trial_id] = report
            reconstructions[trial.trial_id] = reconstruction
            local_eligibility: list[MetricTrialEligibility] = []

            for planned_metric in sorted(plan.metrics, key=lambda item: item.specification.metric_id):
                eligibility, observation = self._classify_metric(
                    trial,
                    planned_variant,
                    planned_metric,
                    report,
                    reconstruction,
                    plan,
                )
                local_eligibility.append(eligibility)
                metric_eligibility.append(eligibility)
                if observation is not None:
                    source = AggregateMetricSource(
                        trial_id=trial.trial_id,
                        evaluation_id=report.evaluation_id,
                        reconstruction_run_id=trial.reconstruction_run_id,
                        dataset=trial.dataset,
                        variant_id=trial.variant_id,
                        model_identity=planned_variant.effective_model_identity,
                        adapter_id=planned_variant.adapter.adapter_id,
                        adapter_version=planned_variant.adapter.version,
                        evaluation_report_sha256=trial.evaluation_report_sha256,
                        artifact_references=trial.artifact_references,
                        provenance=tuple(
                            item for item in (
                                trial.provenance,
                                trial.execution_provenance,
                                trial.evaluation_provenance,
                            ) if item is not None
                        ),
                    )
                    insufficient = self._has_insufficient_comparability_provenance(
                        observation.comparability,
                        source,
                    )
                    observations_by_metric[planned_metric.specification.metric_id].append(
                        (trial, planned_metric, report, observation.result, observation, source, insufficient)
                    )

            if (
                trial_classification is TrialAggregationClassification.SUCCEEDED_ELIGIBLE
                and local_eligibility
                and all(
                    item.status is MetricTrialEligibilityStatus.NOT_COMPARABLE
                    for item in local_eligibility
                )
            ):
                trial_classification = TrialAggregationClassification.NOT_COMPARABLE
                trial_reason = "No planned metric has sufficient comparable scientific metadata."

            classifications.append(TrialAggregationEligibility(
                trial_id=trial.trial_id,
                trial_status=trial.status,
                classification=trial_classification,
                metric_eligibility=tuple(local_eligibility),
                reason=trial_reason,
                created_at=trial.created_at,
                started_at=trial.started_at,
                completed_at=trial.completed_at,
                reconstruction_run_id=trial.reconstruction_run_id,
                evaluation_run_id=trial.evaluation_run_id,
                dataset=trial.dataset,
                variant_id=trial.variant_id,
                model_identity=trial.effective_model_identity,
                adapter_id=planned_variant.adapter.adapter_id,
                adapter_version=planned_variant.adapter.version,
                evaluation_report_sha256=trial.evaluation_report_sha256,
                artifact_references=trial.artifact_references,
                diagnostics=trial.warnings + trial.failures,
                provenance=tuple(
                    item for item in (
                        trial.provenance,
                        trial.execution_provenance,
                        trial.evaluation_provenance,
                    ) if item is not None
                ),
            ))

        groups, comparability = self._build_groups(
            plan,
            observations_by_metric,
            request.configuration.quantile_probabilities,
        )
        criterion_outcomes = self._evaluate_criteria(
            plan,
            selected,
            classifications,
            metric_eligibility,
            groups,
            reports,
            reconstructions,
        )
        all_eligible = all(
            item.status is MetricTrialEligibilityStatus.ELIGIBLE
            for item in metric_eligibility
        ) and all(
            item.classification is TrialAggregationClassification.SUCCEEDED_ELIGIBLE
            for item in classifications
        )
        aggregation_status = (
            AggregationStatus.EMPTY
            if not any(group.distributions for group in groups)
            else AggregationStatus.COMPLETE
            if all_eligible
            else AggregationStatus.PARTIAL
        )
        acceptance_status = self._acceptance_summary(criterion_outcomes)
        created_at = datetime.now(timezone.utc)
        selected_ids = tuple(trial.trial_id for trial in selected)
        inputs_sha256 = benchmark_aggregation_inputs_sha256(
            plan.plan_sha256,
            selected,
            reports,
            reconstructions,
        )
        result = build_benchmark_aggregation_result(
            aggregation_id=benchmark_aggregation_identity(
                request,
                selected_ids,
                self.aggregation_version,
                inputs_sha256,
            ),
            aggregation_version=self.aggregation_version,
            plan_sha256=plan.plan_sha256,
            inputs_sha256=inputs_sha256,
            definition_reference=plan.definition_reference,
            experiment_id=plan.experiment_id,
            scope=request.scope,
            configuration=request.configuration,
            selected_trial_ids=selected_ids,
            trial_eligibility=tuple(classifications),
            metric_eligibility=tuple(metric_eligibility),
            metric_groups=groups,
            comparability=comparability,
            acceptance_outcomes=criterion_outcomes,
            aggregation_status=aggregation_status,
            acceptance_status=acceptance_status,
            provenance=self._aggregate_provenance(),
            created_at=created_at,
        )
        self.store.record_benchmark_aggregate(result)
        return result

    @staticmethod
    def _classify_trial(
        trial: BenchmarkTrial,
        reconstruction: ReconstructionRunResult | None,
        report: EvaluationReport | None,
    ) -> tuple[TrialAggregationClassification, str | None]:
        mapping = {
            BenchmarkTrialStatus.SUCCEEDED: TrialAggregationClassification.SUCCEEDED_ELIGIBLE,
            BenchmarkTrialStatus.FAILED: TrialAggregationClassification.FAILED,
            BenchmarkTrialStatus.INVALID: TrialAggregationClassification.INVALID,
            BenchmarkTrialStatus.CANCELLED: TrialAggregationClassification.CANCELLED,
            BenchmarkTrialStatus.OUTCOME_UNKNOWN: TrialAggregationClassification.OUTCOME_UNKNOWN,
            BenchmarkTrialStatus.NOT_SUPPORTED: TrialAggregationClassification.UNSUPPORTED,
        }
        classification = mapping.get(trial.status, TrialAggregationClassification.INCOMPLETE)
        if classification is TrialAggregationClassification.SUCCEEDED_ELIGIBLE and (
            trial.reconstruction_run_id is None
            or trial.plan_sha256 is None
            or reconstruction is None
            or reconstruction.status is not ReconstructionStatus.SUCCEEDED
        ):
            return TrialAggregationClassification.INCOMPLETE, "Successful trial is missing a successful persisted reconstruction reference."
        if (
            classification is TrialAggregationClassification.SUCCEEDED_ELIGIBLE
            and trial.evaluation_required
            and (trial.evaluation_run_id is None or report is None)
        ):
            return TrialAggregationClassification.INCOMPLETE, "Successful trial is missing its required persisted evaluation report."
        if (
            classification is TrialAggregationClassification.SUCCEEDED_ELIGIBLE
            and trial.evaluation_required
            and report.status is not EvaluationReportStatus.SUCCEEDED
        ):
            return TrialAggregationClassification.INCOMPLETE, "Required evaluation did not complete successfully."
        reason = None if classification is TrialAggregationClassification.SUCCEEDED_ELIGIBLE else (
            f"Trial lifecycle status is {trial.status.value}; it is not a complete successful trial."
        )
        return classification, reason

    def _classify_metric(
        self,
        trial: BenchmarkTrial,
        planned_variant,
        planned_metric: BenchmarkPlannedMetric,
        report: EvaluationReport | None,
        reconstruction: ReconstructionRunResult | None,
        plan: BenchmarkExperimentPlan,
    ) -> tuple[MetricTrialEligibility, BenchmarkMetricObservation | None]:
        metric_id = planned_metric.specification.metric_id
        coverage = self._coverage(report)
        coverage_fields = {
            "prediction_frame_count": coverage[0] if coverage else None,
            "ground_truth_frame_count": coverage[1] if coverage else None,
            "matched_frame_count": coverage[2] if coverage else None,
            "coverage_fraction": coverage[3] if coverage else None,
        }

        def result(status, reason, evaluation_id=None):
            return MetricTrialEligibility(
                trial_id=trial.trial_id,
                metric_id=metric_id,
                status=status,
                evaluation_id=evaluation_id,
                reason=reason,
                **coverage_fields,
            ), None

        if trial.status is BenchmarkTrialStatus.OUTCOME_UNKNOWN:
            return result(MetricTrialEligibilityStatus.INCOMPLETE, "Execution outcome is unknown; no metric value is attributed.")
        if reconstruction is None or reconstruction.status is not ReconstructionStatus.SUCCEEDED:
            return result(MetricTrialEligibilityStatus.INCOMPLETE, "No successful persisted reconstruction is available.")
        if report is None:
            return result(MetricTrialEligibilityStatus.MISSING, "No persisted evaluation report is available.")
        if trial.evaluation_run_id is None and not planned_metric.specification.required:
            return result(MetricTrialEligibilityStatus.MISSING, "An unrequired metric cannot be inferred for a reconstruction-only trial.")
        if (
            report.evaluation_id != trial.evaluation_run_id
            or report.request.reconstruction_run_id != trial.reconstruction_run_id
            or report.request.dataset_id != trial.dataset.dataset_id
            or report.request.dataset_import_id != trial.dataset.import_id
            or report.request.prediction.dataset_import_id != trial.dataset.import_id
            or report.request.ground_truth.dataset_import_id != trial.dataset.import_id
        ):
            return result(MetricTrialEligibilityStatus.NOT_COMPARABLE, "Evaluation report references a different trial run or dataset.", report.evaluation_id)
        try:
            report_digest = sha256(canonical_benchmark_json(report).encode("utf-8")).hexdigest()
        except (TypeError, ValueError):
            return result(MetricTrialEligibilityStatus.INVALID, "Evaluation report contains non-canonical or non-finite content.", report.evaluation_id)
        if trial.evaluation_report_sha256 is None:
            return result(MetricTrialEligibilityStatus.NOT_COMPARABLE, "The exact evaluation report digest was not captured.", report.evaluation_id)
        if report_digest != trial.evaluation_report_sha256:
            return result(MetricTrialEligibilityStatus.NOT_COMPARABLE, "Evaluation report digest differs from the persisted trial reference.", report.evaluation_id)
        if report.status in {EvaluationReportStatus.INVALID, EvaluationReportStatus.FAILED}:
            return result(MetricTrialEligibilityStatus.INVALID, f"Evaluation report status is {report.status.value}.", report.evaluation_id)
        metric_result = next(
            (item for item in report.metric_report.results if item.metric_id == metric_id),
            None,
        )
        if metric_result is None:
            return result(MetricTrialEligibilityStatus.MISSING, "The evaluation report does not contain this planned metric.", report.evaluation_id)
        if metric_result.metric_version != planned_metric.specification.definition_version:
            return result(MetricTrialEligibilityStatus.NOT_COMPARABLE, "Persisted metric version differs from the exact plan.", report.evaluation_id)
        if metric_result.status is MetricStatus.NOT_SUPPORTED:
            return result(MetricTrialEligibilityStatus.UNSUPPORTED, "The requested metric capability was unsupported.", report.evaluation_id)
        if metric_result.status in {MetricStatus.INVALID_INPUT, MetricStatus.INSUFFICIENT_DATA, MetricStatus.FAILED}:
            return result(MetricTrialEligibilityStatus.INVALID, f"Metric status is {metric_result.status.value}.", report.evaluation_id)
        if metric_result.status is MetricStatus.PARTIAL:
            return result(MetricTrialEligibilityStatus.PARTIAL, "Partial metric results are not pooled as complete observations.", report.evaluation_id)
        if report.validation.status.value != "valid":
            return result(MetricTrialEligibilityStatus.INVALID, "Evaluation inputs were not validated.", report.evaluation_id)
        if self._canonical(report.request.configuration) != self._canonical(plan.effective_evaluation_configuration):
            return result(MetricTrialEligibilityStatus.NOT_COMPARABLE, "Evaluation configuration differs from the plan.", report.evaluation_id)
        expected_configuration = self._metric_configuration(planned_metric.effective_configuration)
        if self._canonical(metric_result.configuration) != self._canonical(expected_configuration):
            return result(MetricTrialEligibilityStatus.NOT_COMPARABLE, "Metric configuration differs from the plan.", report.evaluation_id)
        if not metric_result.numeric_result or any(
            not math.isfinite(value) for value in metric_result.numeric_result.values()
        ):
            return result(MetricTrialEligibilityStatus.INVALID, "Metric output is empty or non-finite.", report.evaluation_id)
        if metric_result.valid_sample_count < 1:
            return result(MetricTrialEligibilityStatus.INVALID, "Metric result has no valid samples.", report.evaluation_id)
        if metric_result.valid_sample_count < planned_metric.capability.minimum_valid_samples:
            return result(MetricTrialEligibilityStatus.INVALID, "Metric result is below the planned minimum valid-sample count.", report.evaluation_id)
        if report.validation.correspondence is None:
            return result(MetricTrialEligibilityStatus.NOT_COMPARABLE, "Exact matched-frame coverage is unavailable.", report.evaluation_id)
        if metric_result.alignment is None:
            return result(MetricTrialEligibilityStatus.NOT_COMPARABLE, "Metric alignment semantics are unavailable.", report.evaluation_id)

        request = report.request
        correspondence = report.validation.correspondence
        metadata = MetricComparabilityMetadata(
            metric_id=metric_id,
            metric_definition_version=metric_result.metric_version,
            configuration=planned_metric.effective_configuration,
            output_units=tuple(
                BenchmarkOutputUnit(value_id=key, unit=unit)
                for key, unit in planned_metric.capability.output_units
            ),
            scale_status=request.prediction.scale_status,
            alignment_mode=(
                metric_result.alignment.mode
                if metric_result.alignment is not None
                else planned_metric.effective_configuration.alignment_mode
            ),
            coordinate_frame=request.prediction.coordinate_frame,
            pose_direction=request.prediction.pose_direction,
            correspondence_policy=BenchmarkCorrespondencePolicy.STABLE_FRAME_ID,
            dataset_id=trial.dataset.dataset_id,
            dataset_schema_version=trial.dataset.schema_version,
            dataset_import_id=trial.dataset.import_id,
            variant_id=trial.variant_id,
            translation_unit=request.prediction.translation_unit,
            evaluation_configuration=plan.effective_evaluation_configuration,
            prediction_frame_ids=request.prediction.frame_ids,
            ground_truth_frame_ids=request.ground_truth.frame_ids,
            matched_frame_ids=tuple(item.frame_id for item in correspondence.correspondences),
        )
        try:
            observation = BenchmarkMetricObservation(
                availability=BenchmarkMetricAvailability.PRESENT,
                source_evaluation=BenchmarkEvaluationReference(
                    evaluation_id=report.evaluation_id,
                    report_sha256=trial.evaluation_report_sha256,
                ),
                result=metric_result,
                comparability=metadata,
            )
        except (ValidationError, ValueError, TypeError) as error:
            details = error.errors(include_url=False) if isinstance(error, ValidationError) else str(error)
            return result(MetricTrialEligibilityStatus.NOT_COMPARABLE, f"Metric comparability metadata is inconsistent: {details}", report.evaluation_id)
        return MetricTrialEligibility(
            trial_id=trial.trial_id,
            metric_id=metric_id,
            status=MetricTrialEligibilityStatus.ELIGIBLE,
            evaluation_id=report.evaluation_id,
            reason=None,
            **coverage_fields,
        ), observation

    @staticmethod
    def _coverage(report: EvaluationReport | None) -> tuple[int, int, int, float] | None:
        if report is None or report.validation.correspondence is None:
            return None
        correspondence = report.validation.correspondence
        prediction_count = len(report.request.prediction.frame_ids)
        ground_truth_count = len(report.request.ground_truth.frame_ids)
        matched_count = len(correspondence.correspondences)
        denominator = max(prediction_count, ground_truth_count)
        if denominator == 0:
            return None
        return prediction_count, ground_truth_count, matched_count, matched_count / denominator

    @staticmethod
    def _metric_configuration(configuration) -> dict[str, object]:
        result = {parameter.name: parameter.value for parameter in configuration.parameters}
        if configuration.alignment_mode is not None:
            result["alignment"] = configuration.alignment_mode.value
        if configuration.frame_interval is not None:
            result["frame_interval"] = configuration.frame_interval.value
        return result

    @staticmethod
    def _canonical(value: object) -> str:
        if hasattr(value, "model_dump"):
            value = value.model_dump(mode="json")
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)

    @staticmethod
    def _has_insufficient_comparability_provenance(
        metadata: MetricComparabilityMetadata,
        source: AggregateMetricSource,
    ) -> bool:
        model = source.model_identity
        return any(value is None for value in (
            metadata.dataset_schema_version,
            metadata.dataset_import_id,
            metadata.translation_unit,
            metadata.evaluation_configuration,
            metadata.prediction_frame_ids,
            metadata.ground_truth_frame_ids,
            metadata.matched_frame_ids,
            source.adapter_version,
            model.algorithm_version,
            model.model_version if model.model_name is not None else None,
            model.checkpoint_sha256 if model.model_name is not None else None,
        )) or any(item.unit is None for item in metadata.output_units)

    def _build_groups(self, plan, observations_by_metric, quantile_probabilities):
        groups: list[AggregateMetricGroup] = []
        decisions: list[AggregationPairDecision] = []
        group_ids_by_metric: list[tuple[str, tuple[str, ...]]] = []

        for metric_id in sorted(item.specification.metric_id for item in plan.metrics):
            observations = sorted(
                observations_by_metric.get(metric_id, ()),
                key=lambda item: item[0].trial_id,
            )
            partitions: dict[str, list[tuple]] = defaultdict(list)
            for item in observations:
                observation, insufficient = item[4], item[6]
                semantic = observation.comparability.model_dump(mode="json", exclude={"variant_id"})
                semantic["model_identity"] = item[5].model_identity.model_dump(mode="json")
                semantic["adapter_id"] = item[5].adapter_id
                semantic["adapter_version"] = item[5].adapter_version
                if insufficient:
                    semantic["single_trial_provenance_boundary"] = item[0].trial_id
                signature = json.dumps(semantic, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
                partitions[signature].append(item)

            metric_group_ids: list[str] = []
            for signature, items in sorted(partitions.items()):
                group_id = "metric-group-" + sha256(signature.encode("utf-8")).hexdigest()[:24]
                metric_group_ids.append(group_id)
                first_observation = items[0][4]
                output_units = {unit.value_id: unit.unit for unit in first_observation.comparability.output_units}
                sources = tuple(item[5] for item in items)
                distributions = tuple(
                    self._distribution(
                        value_id,
                        output_units.get(value_id),
                        tuple((item[0].trial_id, item[3].numeric_result[value_id]) for item in items),
                        quantile_probabilities,
                    )
                    for value_id in sorted(first_observation.result.numeric_result)
                )
                insufficient = any(item[6] for item in items)
                variant_ids = {item[0].variant_id for item in items}
                if insufficient:
                    status = AggregationComparabilityStatus.INSUFFICIENT_PROVENANCE
                elif len(items) < 2:
                    status = AggregationComparabilityStatus.COMPARABLE_WITHIN_SUBGROUP
                elif len(partitions) > 1:
                    status = AggregationComparabilityStatus.COMPARABLE_WITHIN_SUBGROUP
                else:
                    status = AggregationComparabilityStatus.DIRECTLY_COMPARABLE
                groups.append(AggregateMetricGroup(
                    group_id=group_id,
                    metric_id=metric_id,
                    metric_version=items[0][1].specification.definition_version,
                    configuration=items[0][1].effective_configuration,
                    comparability_basis=first_observation.comparability,
                    comparability=status,
                    sources=sources,
                    distributions=distributions,
                ))
                for left_index, left in enumerate(items):
                    for right in items[left_index + 1:]:
                        report = assess_metric_comparability(left[4], right[4])
                        decisions.append(AggregationPairDecision(
                            metric_id=metric_id,
                            left_trial_id=left[0].trial_id,
                            right_trial_id=right[0].trial_id,
                            status=(
                                AggregationComparabilityStatus.DIRECTLY_COMPARABLE
                                if report.status is MetricComparabilityStatus.COMPARABLE
                                else AggregationComparabilityStatus.INSUFFICIENT_PROVENANCE
                                if report.status is MetricComparabilityStatus.MISSING
                                else AggregationComparabilityStatus.NOT_COMPARABLE
                            ),
                            source_decision=report,
                            reasons=tuple(reason.value for reason in report.reasons),
                        ))

            for left_index, left in enumerate(observations):
                for right in observations[left_index + 1:]:
                    left_signature = self._group_signature(left)
                    right_signature = self._group_signature(right)
                    if left_signature == right_signature:
                        continue
                    report = assess_metric_comparability(left[4], right[4])
                    decisions.append(AggregationPairDecision(
                        metric_id=metric_id,
                        left_trial_id=left[0].trial_id,
                        right_trial_id=right[0].trial_id,
                        status=(
                            AggregationComparabilityStatus.INSUFFICIENT_PROVENANCE
                            if report.status is MetricComparabilityStatus.MISSING
                            else AggregationComparabilityStatus.COMPARABLE_WITHIN_SUBGROUP
                            if report.status is MetricComparabilityStatus.COMPARABLE
                            else AggregationComparabilityStatus.NOT_COMPARABLE
                        ),
                        source_decision=report,
                        reasons=tuple(reason.value for reason in report.reasons) or ("incompatible_group_dimensions",),
                    ))

            if not metric_group_ids:
                signature = f"{plan.plan_sha256}:{metric_id}:no-eligible-values"
                group_id = "metric-group-" + sha256(signature.encode("utf-8")).hexdigest()[:24]
                groups.append(AggregateMetricGroup(
                    group_id=group_id,
                    metric_id=metric_id,
                    metric_version=next(item.specification.definition_version for item in plan.metrics if item.specification.metric_id == metric_id),
                    configuration=next(item.effective_configuration for item in plan.metrics if item.specification.metric_id == metric_id),
                    comparability_basis=None,
                    comparability=AggregationComparabilityStatus.INSUFFICIENT_PROVENANCE,
                    sources=(),
                    distributions=(),
                ))
                metric_group_ids.append(group_id)
            group_ids_by_metric.append((metric_id, tuple(sorted(metric_group_ids))))

        return tuple(sorted(groups, key=lambda item: (item.metric_id, item.group_id))), AggregationComparabilityReport(
            decisions=tuple(sorted(decisions, key=lambda item: (item.metric_id, item.left_trial_id, item.right_trial_id))),
            metric_group_ids=tuple(group_ids_by_metric),
        )

    @staticmethod
    def _group_signature(item: tuple) -> str:
        semantic = item[4].comparability.model_dump(mode="json", exclude={"variant_id"})
        semantic["model_identity"] = item[5].model_identity.model_dump(mode="json")
        semantic["adapter_id"] = item[5].adapter_id
        semantic["adapter_version"] = item[5].adapter_version
        if item[6]:
            semantic["single_trial_provenance_boundary"] = item[0].trial_id
        return json.dumps(semantic, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    @staticmethod
    def _distribution(value_id, unit, trial_values, quantile_probabilities):
        values = tuple(value for _trial_id, value in sorted(trial_values))
        if not values or any(not math.isfinite(value) for value in values):
            raise BenchmarkAggregationError("invalid_metric_value", "Aggregate values must be finite and nonempty.")
        ordered = tuple(sorted(values))
        count = len(ordered)
        scale = max(abs(value) for value in ordered)
        if scale == 0.0:
            mean = 0.0
            stddev = 0.0
        else:
            normalized = tuple(value / scale for value in ordered)
            normalized_mean = math.fsum(normalized) / count
            mean = scale * normalized_mean
            stddev = scale * math.sqrt(
                math.fsum((value - normalized_mean) ** 2 for value in normalized) / count
            )
        quantiles = []
        for probability in quantile_probabilities:
            position = (count - 1) * probability
            lower = math.floor(position)
            upper = math.ceil(position)
            fraction = position - lower
            value = ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction
            quantiles.append(QuantileValue(probability=probability, value=value))
        return DistributionStatistics(
            value_id=value_id,
            unit=unit,
            direction=MetricDirection.UNKNOWN,
            count=count,
            mean=mean,
            median=next(item.value for item in quantiles if item.probability == 0.5)
            if 0.5 in quantile_probabilities
            else ordered[count // 2]
            if count % 2
            else ordered[count // 2 - 1] / 2.0 + ordered[count // 2] / 2.0,
            minimum=ordered[0],
            maximum=ordered[-1],
            standard_deviation=stddev,
            quantiles=tuple(quantiles),
        )

    def _evaluate_criteria(self, plan, trials, classifications, metric_eligibility, groups, reports, reconstructions):
        outcomes: list[AcceptanceCriterionOutcome] = []
        classification_by_id = {item.trial_id: item for item in classifications}
        metrics_by_key = {(item.trial_id, item.metric_id): item for item in metric_eligibility}

        def outcome(index, criterion, status, evidence=(), reason=None, group_id=None):
            outcomes.append(AcceptanceCriterionOutcome(
                outcome_id=f"acceptance-{index}-{group_id or 'scope'}",
                criterion=criterion,
                status=status,
                evidence=tuple(evidence),
                reason=reason,
                metric_group_id=group_id,
            ))

        for index, criterion in enumerate(plan.acceptance_criteria):
            if isinstance(criterion, MinimumSuccessfulTrialsCriterion):
                count = sum(item.classification is TrialAggregationClassification.SUCCEEDED_ELIGIBLE for item in classifications)
                unresolved = sum(item.classification in {
                    TrialAggregationClassification.INCOMPLETE,
                    TrialAggregationClassification.OUTCOME_UNKNOWN,
                } for item in classifications)
                if count >= criterion.minimum:
                    status, reason = AcceptanceOutcomeStatus.PASSED, None
                elif count + unresolved >= criterion.minimum:
                    status, reason = AcceptanceOutcomeStatus.INDETERMINATE, "Unresolved trials could change the successful-trial count."
                else:
                    status, reason = AcceptanceOutcomeStatus.FAILED, "Successful trial count is below the required minimum."
                outcome(index, criterion, status, (f"successful_trials={count}", f"minimum={criterion.minimum}", f"unresolved_trials={unresolved}"), reason)
            elif isinstance(criterion, MaximumFailedTrialsCriterion):
                count = sum(item.trial_status is BenchmarkTrialStatus.FAILED for item in classifications)
                unresolved = any(item.classification in {
                    TrialAggregationClassification.INCOMPLETE,
                    TrialAggregationClassification.OUTCOME_UNKNOWN,
                } for item in classifications)
                status = AcceptanceOutcomeStatus.FAILED if count > criterion.maximum else AcceptanceOutcomeStatus.INDETERMINATE if unresolved else AcceptanceOutcomeStatus.PASSED
                reason = "Failed trial count exceeds the allowed maximum." if status is AcceptanceOutcomeStatus.FAILED else "Unresolved trials could change the failed-trial count." if status is AcceptanceOutcomeStatus.INDETERMINATE else None
                outcome(index, criterion, status, (f"failed_trials={count}", f"maximum={criterion.maximum}"), reason)
            elif isinstance(criterion, MaximumInvalidTrialsCriterion):
                count = sum(item.trial_status is BenchmarkTrialStatus.INVALID for item in classifications)
                unresolved = any(item.classification in {
                    TrialAggregationClassification.INCOMPLETE,
                    TrialAggregationClassification.OUTCOME_UNKNOWN,
                } for item in classifications)
                status = AcceptanceOutcomeStatus.FAILED if count > criterion.maximum else AcceptanceOutcomeStatus.INDETERMINATE if unresolved else AcceptanceOutcomeStatus.PASSED
                reason = "Invalid trial count exceeds the allowed maximum." if status is AcceptanceOutcomeStatus.FAILED else "Unresolved trials could change the invalid-trial count." if status is AcceptanceOutcomeStatus.INDETERMINATE else None
                outcome(index, criterion, status, (f"invalid_trials={count}", f"maximum={criterion.maximum}"), reason)
            elif isinstance(criterion, MinimumFrameCoverageCriterion):
                successful_ids = {
                    item.trial_id for item in classifications
                    if item.classification is TrialAggregationClassification.SUCCEEDED_ELIGIBLE
                }
                coverage_by_trial = {}
                for item in metric_eligibility:
                    if item.trial_id in successful_ids and item.coverage_fraction is not None:
                        coverage_by_trial[item.trial_id] = min(
                            coverage_by_trial.get(item.trial_id, 1.0), item.coverage_fraction
                        )
                missing = successful_ids - coverage_by_trial.keys()
                unresolved = any(item.classification in {
                    TrialAggregationClassification.INCOMPLETE,
                    TrialAggregationClassification.OUTCOME_UNKNOWN,
                } for item in classifications)
                if not coverage_by_trial or missing:
                    outcome(index, criterion, AcceptanceOutcomeStatus.INDETERMINATE, tuple(sorted(coverage_by_trial)), "Coverage evidence is missing for one or more successful trials.")
                elif any(value < criterion.minimum_fraction for value in coverage_by_trial.values()):
                    outcome(index, criterion, AcceptanceOutcomeStatus.FAILED, tuple(f"{key}={value:.12g}" for key, value in sorted(coverage_by_trial.items())), "At least one successful trial is below the required coverage.")
                elif unresolved:
                    outcome(index, criterion, AcceptanceOutcomeStatus.INDETERMINATE, tuple(f"{key}={value:.12g}" for key, value in sorted(coverage_by_trial.items())), "Unresolved trials could change the coverage outcome.")
                else:
                    outcome(index, criterion, AcceptanceOutcomeStatus.PASSED, tuple(f"{key}={value:.12g}" for key, value in sorted(coverage_by_trial.items())))
            elif isinstance(criterion, RequiredSuccessfulMetricsCriterion):
                successful_ids = [item.trial_id for item in classifications if item.classification is TrialAggregationClassification.SUCCEEDED_ELIGIBLE]
                for metric_id in criterion.metric_ids:
                    selected_metrics = [metrics_by_key.get((trial_id, metric_id)) for trial_id in successful_ids]
                    unresolved_metric = any(
                        classification.classification in {
                            TrialAggregationClassification.INCOMPLETE,
                            TrialAggregationClassification.OUTCOME_UNKNOWN,
                        }
                        and (
                            metrics_by_key.get((classification.trial_id, metric_id)) is None
                            or metrics_by_key[(classification.trial_id, metric_id)].status
                            is not MetricTrialEligibilityStatus.ELIGIBLE
                        )
                        for classification in classifications
                    )
                    if not selected_metrics:
                        status, reason = AcceptanceOutcomeStatus.INDETERMINATE, "No successful trials provide evidence for this metric."
                    elif any(item is None or item.status in {MetricTrialEligibilityStatus.MISSING, MetricTrialEligibilityStatus.INCOMPLETE, MetricTrialEligibilityStatus.NOT_COMPARABLE} for item in selected_metrics):
                        status, reason = AcceptanceOutcomeStatus.INDETERMINATE, "Metric evidence is missing or not comparable."
                    elif any(item.status is MetricTrialEligibilityStatus.UNSUPPORTED for item in selected_metrics):
                        status, reason = AcceptanceOutcomeStatus.NOT_SUPPORTED, "A required metric capability is unsupported."
                    elif any(item.status is not MetricTrialEligibilityStatus.ELIGIBLE for item in selected_metrics):
                        status, reason = AcceptanceOutcomeStatus.FAILED, "At least one required metric result is not successful."
                    elif unresolved_metric:
                        status, reason = AcceptanceOutcomeStatus.INDETERMINATE, "Unresolved trials could change required metric availability."
                    else:
                        status, reason = AcceptanceOutcomeStatus.PASSED, None
                    outcome(index, criterion, status, tuple(successful_ids), reason, f"metric:{metric_id}")
            elif isinstance(criterion, BenchmarkAcceptanceCriterion):
                metric_groups = [item for item in groups if item.metric_id == criterion.metric_id and item.distributions]
                if not metric_groups:
                    outcome(index, criterion, AcceptanceOutcomeStatus.INDETERMINATE, (), "No eligible aggregate metric values are available.")
                    continue
                for group in metric_groups:
                    metric_missing = any(
                        classification.classification in {
                            TrialAggregationClassification.SUCCEEDED_ELIGIBLE,
                            TrialAggregationClassification.INCOMPLETE,
                            TrialAggregationClassification.OUTCOME_UNKNOWN,
                        }
                        and (
                            metrics_by_key.get((classification.trial_id, criterion.metric_id)) is None
                            or metrics_by_key[(classification.trial_id, criterion.metric_id)].status
                            is not MetricTrialEligibilityStatus.ELIGIBLE
                        )
                        for classification in classifications
                    )
                    if metric_missing:
                        outcome(index, criterion, AcceptanceOutcomeStatus.INDETERMINATE, tuple(source.trial_id for source in group.sources), "Metric evidence is incomplete for the selected trial scope.", group.group_id)
                        continue
                    if group.comparability is AggregationComparabilityStatus.INSUFFICIENT_PROVENANCE:
                        outcome(index, criterion, AcceptanceOutcomeStatus.INDETERMINATE, tuple(source.trial_id for source in group.sources), "Metric units or scientific comparison provenance are incomplete.", group.group_id)
                        continue
                    units = [item for item in group.distributions if item.unit == criterion.unit]
                    if criterion.value_id is not None:
                        units = [item for item in units if item.value_id == criterion.value_id]
                    if len(units) != 1:
                        outcome(index, criterion, AcceptanceOutcomeStatus.NOT_SUPPORTED, (), "Criterion unit/output does not identify exactly one aggregate value without conversion.", group.group_id)
                        continue
                    value = units[0].mean
                    passed = {
                        "lt": value < criterion.threshold,
                        "le": value <= criterion.threshold,
                        "eq": value == criterion.threshold,
                        "ge": value >= criterion.threshold,
                        "gt": value > criterion.threshold,
                    }[criterion.operator.value]
                    status = AcceptanceOutcomeStatus.PASSED if passed else AcceptanceOutcomeStatus.FAILED
                    outcome(index, criterion, status, (f"{units[0].value_id}.mean={value:.17g} {criterion.unit}", f"threshold={criterion.threshold:.17g} {criterion.unit}"), None if passed else "Aggregate mean does not satisfy the threshold.", group.group_id)
            elif isinstance(criterion, RequiredProvenanceCriterion):
                successful = [trial for trial in trials if classification_by_id[trial.trial_id].classification is TrialAggregationClassification.SUCCEEDED_ELIGIBLE]
                evidence = []
                unavailable = []
                not_captured = []
                for trial in successful:
                    facts = {}
                    for provenance in (trial.provenance, trial.execution_provenance, trial.evaluation_provenance):
                        if provenance is not None:
                            facts.update({item.field: item for item in provenance.facts})
                    for field in criterion.fields:
                        fact = facts.get(field)
                        if fact is None or fact.availability is ProvenanceAvailability.NOT_CAPTURED:
                            not_captured.append(f"{trial.trial_id}:{field.value}")
                        elif fact.availability is ProvenanceAvailability.UNAVAILABLE:
                            unavailable.append(f"{trial.trial_id}:{field.value}")
                        else:
                            evidence.append(f"{trial.trial_id}:{field.value}={fact.value}")
                unresolved = any(item.classification in {
                    TrialAggregationClassification.INCOMPLETE,
                    TrialAggregationClassification.OUTCOME_UNKNOWN,
                } for item in classifications)
                if unavailable:
                    outcome(index, criterion, AcceptanceOutcomeStatus.FAILED, tuple(unavailable), "Required provenance is explicitly unavailable.")
                elif not successful or not_captured:
                    outcome(index, criterion, AcceptanceOutcomeStatus.INDETERMINATE, tuple(not_captured), "Required provenance was not captured for every successful trial.")
                elif unresolved:
                    outcome(index, criterion, AcceptanceOutcomeStatus.INDETERMINATE, tuple(sorted(evidence)), "Unresolved trials could change required provenance availability.")
                else:
                    outcome(index, criterion, AcceptanceOutcomeStatus.PASSED, tuple(sorted(evidence)))
            elif isinstance(criterion, RequiredCalibrationCriterion):
                successful = [trial for trial in trials if classification_by_id[trial.trial_id].classification is TrialAggregationClassification.SUCCEEDED_ELIGIBLE]
                missing = [trial.trial_id for trial in successful if trial.input_selection is None or trial.input_selection.calibration_observation_id is None]
                if not successful:
                    outcome(index, criterion, AcceptanceOutcomeStatus.INDETERMINATE, (), "No successful trial provides calibration evidence.")
                elif missing:
                    outcome(index, criterion, AcceptanceOutcomeStatus.FAILED, tuple(missing), "A successful trial has no explicit calibration reference.")
                elif any(item.classification in {
                    TrialAggregationClassification.INCOMPLETE,
                    TrialAggregationClassification.OUTCOME_UNKNOWN,
                } for item in classifications):
                    outcome(index, criterion, AcceptanceOutcomeStatus.INDETERMINATE, tuple(trial.input_selection.calibration_observation_id for trial in successful), "Unresolved trials could change calibration availability.")
                else:
                    outcome(index, criterion, AcceptanceOutcomeStatus.PASSED, tuple(trial.input_selection.calibration_observation_id for trial in successful))
            elif isinstance(criterion, (RequiredGeometryCriterion, RequiredScaleCriterion)):
                successful = [trial for trial in trials if classification_by_id[trial.trial_id].classification is TrialAggregationClassification.SUCCEEDED_ELIGIBLE]
                missing = []
                mismatched = []
                evidence = []
                for trial in successful:
                    reconstruction = reconstructions.get(trial.trial_id)
                    metadata = reconstruction.metadata if reconstruction is not None else None
                    if metadata is None:
                        missing.append(trial.trial_id)
                    elif isinstance(criterion, RequiredGeometryCriterion):
                        actual = set(metadata.geometry_representations)
                        evidence.append(f"{trial.trial_id}:{','.join(sorted(item.value for item in actual))}")
                        if not set(criterion.representations).issubset(actual):
                            mismatched.append(trial.trial_id)
                    else:
                        evidence.append(f"{trial.trial_id}:{metadata.scale_status.value}")
                        if metadata.scale_status not in criterion.statuses:
                            mismatched.append(trial.trial_id)
                if not successful or missing:
                    outcome(index, criterion, AcceptanceOutcomeStatus.INDETERMINATE, tuple(missing), "Reconstruction metadata is missing for one or more successful trials.")
                elif mismatched:
                    outcome(index, criterion, AcceptanceOutcomeStatus.FAILED, tuple(evidence), "Reconstruction metadata does not satisfy the declared geometry/scale criterion.")
                elif any(item.classification in {
                    TrialAggregationClassification.INCOMPLETE,
                    TrialAggregationClassification.OUTCOME_UNKNOWN,
                } for item in classifications):
                    outcome(index, criterion, AcceptanceOutcomeStatus.INDETERMINATE, tuple(evidence), "Unresolved trials could change geometry/scale evidence.")
                else:
                    outcome(index, criterion, AcceptanceOutcomeStatus.PASSED, tuple(evidence))
        return tuple(outcomes)

    @staticmethod
    def _acceptance_summary(outcomes) -> AcceptanceSummaryStatus:
        if not outcomes:
            return AcceptanceSummaryStatus.NOT_APPLICABLE
        statuses = {item.status for item in outcomes}
        if AcceptanceOutcomeStatus.FAILED in statuses:
            return AcceptanceSummaryStatus.FAILED
        if AcceptanceOutcomeStatus.NOT_SUPPORTED in statuses:
            return AcceptanceSummaryStatus.NOT_SUPPORTED
        if AcceptanceOutcomeStatus.INDETERMINATE in statuses:
            return AcceptanceSummaryStatus.INDETERMINATE
        if statuses == {AcceptanceOutcomeStatus.NOT_APPLICABLE}:
            return AcceptanceSummaryStatus.NOT_APPLICABLE
        return AcceptanceSummaryStatus.PASSED

    @staticmethod
    def _aggregate_provenance() -> BenchmarkProvenance:
        facts: list[BenchmarkProvenanceFact] = []
        values = {
            BenchmarkProvenanceField.RUNTIME_NAME: platform.python_implementation().lower(),
            BenchmarkProvenanceField.RUNTIME_VERSION: platform.python_version(),
        }
        try:
            values[BenchmarkProvenanceField.SOFTWARE_VERSION] = version("drone3d")
        except PackageNotFoundError:
            values[BenchmarkProvenanceField.SOFTWARE_VERSION] = None
        values[BenchmarkProvenanceField.BACKEND] = None
        values[BenchmarkProvenanceField.DEPENDENCY_VERSIONS] = None
        for field, value in values.items():
            facts.append(BenchmarkProvenanceFact(
                field=field,
                availability=ProvenanceAvailability.AVAILABLE if value is not None else ProvenanceAvailability.NOT_CAPTURED,
                value=value,
                reason=None if value is not None else "Aggregation does not identify a backend or enumerate runtime dependencies.",
            ))
        return BenchmarkProvenance(facts=tuple(facts))