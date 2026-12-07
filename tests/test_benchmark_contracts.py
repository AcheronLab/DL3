from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys

import pytest
from pydantic import ValidationError

from drone3d.contracts import (
    AcceptanceOperator,
    AdapterSelectionMode,
    AlignmentMode,
    BenchmarkAcceptanceCriterion,
    BenchmarkAdapterRequirements,
    BenchmarkConfigurationOverride,
    BenchmarkCorrespondenceCoverage,
    BenchmarkCorrespondencePolicy,
    BenchmarkDatasetReference,
    BenchmarkDatasetRequirements,
    BenchmarkDefinition,
    BenchmarkDiagnostic,
    BenchmarkDiagnosticSeverity,
    BenchmarkEvaluationReference,
    BenchmarkExecutionIntent,
    BenchmarkExperiment,
    BenchmarkExperimentStatus,
    BenchmarkMetricAvailability,
    BenchmarkMetricConfiguration,
    BenchmarkMetricObservation,
    BenchmarkMetricParameter,
    BenchmarkMetricSpecification,
    BenchmarkOutputUnit,
    BenchmarkOverrideScope,
    BenchmarkProvenance,
    BenchmarkProvenanceFact,
    BenchmarkProvenanceField,
    BenchmarkResult,
    BenchmarkScientificConstraints,
    BenchmarkTrial,
    BenchmarkTrialStatus,
    BenchmarkVariant,
    CoordinateFrame,
    DatasetSelectionMode,
    BenchmarkEvaluationConfiguration,
    EvaluationPoseDirection,
    EvaluationTranslationUnit,
    MetricComparabilityMetadata,
    MetricComparabilityReason,
    MetricComparabilityStatus,
    MetricAlignment,
    MetricResult,
    MetricStatus,
    MaximumFailedTrialsCriterion,
    MaximumInvalidTrialsCriterion,
    MinimumFrameCoverageCriterion,
    ProvenanceAvailability,
    RequiredCalibrationCriterion,
    RequiredGeometryCriterion,
    RequiredProvenanceCriterion,
    RequiredScaleCriterion,
    RequiredSuccessfulMetricsCriterion,
    ReconstructionAlgorithmIdentity,
    ReconstructionGeometryRepresentation,
    ReconstructionInputSelection,
    ReconstructionRunResult,
    ReconstructionStatus,
    RPEFrameInterval,
    ScaleStatus,
    assess_metric_comparability,
    benchmark_definition_sha256,
    canonical_benchmark_json,
)


def _fact(field, value, availability=ProvenanceAvailability.AVAILABLE, reason=None):
    return BenchmarkProvenanceFact(
        field=field,
        availability=availability,
        value=value,
        reason=reason,
    )


def _provenance(*facts):
    return BenchmarkProvenance(facts=tuple(facts))


def _model_identity(
    *,
    algorithm_name="reconstructor-a",
    algorithm_version="1.2.0",
    model_name="model-a",
    model_version="3.1",
    checkpoint_sha256="a" * 64,
    effective_config=None,
):
    return ReconstructionAlgorithmIdentity(
        algorithm_name=algorithm_name,
        algorithm_version=algorithm_version,
        model_name=model_name,
        model_version=model_version,
        checkpoint_sha256=checkpoint_sha256,
        effective_config=effective_config or {"iterations": 10},
    )


def _variant(
    variant_id="variant-a",
    dataset_id="dataset-a",
    import_id="import-a",
    adapter_id="adapter-a",
    model_identity=None,
    provenance=None,
):
    model_identity = model_identity or _model_identity()
    if provenance is None:
        provenance = _provenance(
            _fact(BenchmarkProvenanceField.DATASET_SCHEMA_VERSION, "1.0"),
            _fact(BenchmarkProvenanceField.DATASET_IMPORT_ID, import_id),
            _fact(BenchmarkProvenanceField.ADAPTER_VERSION, "1.0"),
            _fact(BenchmarkProvenanceField.ALGORITHM_VERSION, model_identity.algorithm_version),
            _fact(BenchmarkProvenanceField.MODEL_NAME, model_identity.model_name),
            _fact(BenchmarkProvenanceField.MODEL_VERSION, model_identity.model_version),
            _fact(BenchmarkProvenanceField.CHECKPOINT_SHA256, model_identity.checkpoint_sha256),
        )
    return BenchmarkVariant(
        variant_id=variant_id,
        dataset=BenchmarkDatasetReference(
            dataset_id=dataset_id,
            schema_version="1.0",
            import_id=import_id,
        ),
        adapter_id=adapter_id,
        adapter_version="1.0",
        model_identity=model_identity,
        provenance=provenance,
    )


def _definition(**updates):
    values = {
        "benchmark_id": "trajectory-quality",
        "version": "1.0.0",
        "name": "Trajectory quality comparison",
        "description": "Stable-ID trajectory metrics on selected datasets.",
        "dataset_requirements": BenchmarkDatasetRequirements(
            selection_mode=DatasetSelectionMode.EXPLICIT,
            dataset_ids=("dataset-a", "dataset-b"),
            schema_versions=("1.0",),
            minimum_observation_count=2,
        ),
        "adapter_requirements": BenchmarkAdapterRequirements(
            selection_mode=AdapterSelectionMode.EXPLICIT,
            adapter_ids=("adapter-a", "adapter-b"),
            required_geometry_representations=(
                ReconstructionGeometryRepresentation.CAMERA_TRAJECTORY,
            ),
        ),
        "evaluation_configuration": BenchmarkEvaluationConfiguration(
            require_exact_frame_coverage=True,
            minimum_correspondence_count=2,
        ),
        "metrics": (
            BenchmarkMetricSpecification(
                metric_id="rpe",
                definition_version="1.0",
                configuration=BenchmarkMetricConfiguration(
                    frame_interval=RPEFrameInterval.CONSECUTIVE_CORRESPONDENCES,
                    parameters=(
                        BenchmarkMetricParameter(name="zeta", value=2),
                        BenchmarkMetricParameter(name="alpha", value=1),
                    ),
                ),
                required=True,
            ),
        ),
        "provenance_requirements": (
            BenchmarkProvenanceField.DATASET_IMPORT_ID,
            BenchmarkProvenanceField.CHECKPOINT_SHA256,
            BenchmarkProvenanceField.SOFTWARE_VERSION,
        ),
        "scientific_constraints": BenchmarkScientificConstraints(
            required_scale_statuses=(ScaleStatus.METRIC,),
            required_coordinate_frames=(CoordinateFrame.WORLD_ENU,),
            required_pose_directions=(EvaluationPoseDirection.CAMERA_TO_WORLD,),
        ),
        "acceptance_criteria": (
            BenchmarkAcceptanceCriterion(
                metric_id="rpe",
                value_id="rpe_translation_mean_m",
                operator=AcceptanceOperator.LESS_THAN,
                threshold=0.25,
                unit="m",
            ),
        ),
    }
    values.update(updates)
    return BenchmarkDefinition(**values)


def _metric_configuration(**updates):
    values = {
        "metric_id": "rpe",
        "metric_definition_version": "1.0",
        "configuration": BenchmarkMetricConfiguration(
            frame_interval=RPEFrameInterval.CONSECUTIVE_CORRESPONDENCES,
        ),
        "output_units": (
            BenchmarkOutputUnit(value_id="rpe_translation_mean_m", unit="m"),
            BenchmarkOutputUnit(value_id="rpe_rotation_mean_deg", unit="deg"),
        ),
        "scale_status": ScaleStatus.METRIC,
        "alignment_mode": AlignmentMode.NONE,
        "coordinate_frame": CoordinateFrame.WORLD_ENU,
        "pose_direction": EvaluationPoseDirection.CAMERA_TO_WORLD,
        "correspondence_policy": BenchmarkCorrespondencePolicy.STABLE_FRAME_ID,
        "dataset_id": "dataset-a",
        "dataset_schema_version": "1.0",
        "dataset_import_id": "import-a",
        "variant_id": "variant-a",
        "translation_unit": EvaluationTranslationUnit.METER,
        "evaluation_configuration": BenchmarkEvaluationConfiguration(
            require_exact_frame_coverage=True,
            minimum_correspondence_count=2,
        ),
        "prediction_frame_ids": ("frame-a", "frame-b"),
        "ground_truth_frame_ids": ("frame-a", "frame-b"),
        "matched_frame_ids": ("frame-a", "frame-b"),
    }
    values.update(updates)
    return MetricComparabilityMetadata(**values)


def _observation(
    *,
    variant_id="variant-a",
    evaluation_id="evaluation-a",
    result_status=MetricStatus.SUCCESS,
    availability=BenchmarkMetricAvailability.PRESENT,
    metric_configuration_updates=None,
    numeric_result=None,
    valid_sample_count=2,
    result_configuration=None,
):
    metadata_values = {"variant_id": variant_id}
    metadata_values.update(metric_configuration_updates or {})
    metadata = _metric_configuration(**metadata_values)
    if availability is BenchmarkMetricAvailability.MISSING:
        return BenchmarkMetricObservation(
            availability=availability,
            source_evaluation=None,
            result=None,
            comparability=metadata,
        )
    if numeric_result is None:
        numeric_result = {
            "rpe_translation_mean_m": 0.1,
            "rpe_rotation_mean_deg": 0.5,
        }
    if result_configuration is None:
        result_configuration = {
            parameter.name: parameter.value
            for parameter in metadata.configuration.parameters
        }
        if metadata.configuration.alignment_mode is not None:
            result_configuration["alignment"] = metadata.configuration.alignment_mode.value
        if metadata.configuration.frame_interval is not None:
            result_configuration["frame_interval"] = metadata.configuration.frame_interval.value
    result = MetricResult(
        metric_id=metadata.metric_id,
        metric_name="Relative Pose Error",
        metric_version=metadata.metric_definition_version,
        evaluation_id=evaluation_id,
        status=result_status,
        numeric_result=numeric_result,
        output_unit="m_and_deg",
        valid_sample_count=valid_sample_count,
        alignment=MetricAlignment(mode=metadata.alignment_mode),
        configuration=result_configuration,
    )
    return BenchmarkMetricObservation(
        availability=availability,
        source_evaluation=BenchmarkEvaluationReference(evaluation_id=evaluation_id),
        result=result,
        comparability=metadata,
    )


def test_benchmark_definition_is_strict_versioned_and_result_free():
    definition = _definition()

    assert definition.metrics[0].metric_id == "rpe"
    assert [item.name for item in definition.metrics[0].configuration.parameters] == [
        "alpha",
        "zeta",
    ]
    assert benchmark_definition_sha256(definition) == definition.reference().definition_sha256
    with pytest.raises(ValidationError):
        definition.name = "mutated"
    with pytest.raises(ValidationError):
        definition.evaluation_configuration.minimum_correspondence_count = 1
    with pytest.raises(ValidationError):
        BenchmarkDefinition.model_validate({**definition.model_dump(), "result": {}})


@pytest.mark.parametrize(
    "updates",
    [
        {"version": "latest"},
        {"name": "   "},
        {"metrics": ()},
        {"acceptance_criteria": (
            BenchmarkAcceptanceCriterion(
                metric_id="unknown",
                operator=AcceptanceOperator.GREATER_THAN,
                threshold=1.0,
                unit="m",
            ),
        )},
    ],
)
def test_benchmark_definition_rejects_invalid_requirements(updates):
    with pytest.raises(ValidationError):
        _definition(**updates)


def test_dataset_selection_requires_ids_for_explicit_mode():
    with pytest.raises(ValidationError, match="explicit dataset selection requires IDs"):
        BenchmarkDatasetRequirements(
            selection_mode=DatasetSelectionMode.EXPLICIT,
            dataset_ids=(),
            schema_versions=("1.0",),
            minimum_observation_count=0,
        )


@pytest.mark.parametrize("dataset_id", ["../escape", "dataset:colon", ".."])
def test_benchmark_dataset_reference_rejects_non_catalog_ids(dataset_id):
    with pytest.raises(ValidationError, match="stable dataset catalog format"):
        BenchmarkDatasetReference(
            dataset_id=dataset_id,
            schema_version=None,
            import_id=None,
        )


def test_definition_reference_pins_version_and_canonical_digest():
    first = _definition()
    changed = first.model_copy(update={"version": "1.1.0"})

    assert first.reference().benchmark_id == changed.reference().benchmark_id
    assert first.reference().version == "1.0.0"
    assert changed.reference().version == "1.1.0"
    assert first.reference().definition_sha256 != changed.reference().definition_sha256
    assert canonical_benchmark_json(first) == canonical_benchmark_json(
        BenchmarkDefinition.model_validate_json(canonical_benchmark_json(first))
    )


def test_typed_acceptance_criteria_round_trip_and_preserve_explicit_thresholds():
    definition = _definition(
        acceptance_criteria=(
            BenchmarkAcceptanceCriterion(
                metric_id="rpe",
                value_id="rpe_translation_mean_m",
                operator=AcceptanceOperator.LESS_THAN,
                threshold=0.25,
                unit="m",
            ),
            MinimumFrameCoverageCriterion(
                kind="minimum_frame_coverage",
                minimum_fraction=0.9,
            ),
            RequiredSuccessfulMetricsCriterion(
                kind="required_successful_metrics",
                metric_ids=("rpe",),
            ),
            MaximumFailedTrialsCriterion(
                kind="maximum_failed_trials",
                maximum=1,
            ),
            MaximumInvalidTrialsCriterion(
                kind="maximum_invalid_trials",
                maximum=2,
            ),
            RequiredProvenanceCriterion(
                kind="required_provenance_fields",
                fields=(BenchmarkProvenanceField.DATASET_IMPORT_ID,),
            ),
            RequiredGeometryCriterion(
                kind="required_geometry",
                representations=(ReconstructionGeometryRepresentation.CAMERA_TRAJECTORY,),
            ),
            RequiredCalibrationCriterion(kind="required_calibration"),
            RequiredScaleCriterion(
                kind="required_scale_status",
                statuses=(ScaleStatus.METRIC,),
            ),
        ),
    )

    restored = BenchmarkDefinition.model_validate_json(definition.model_dump_json())
    assert restored == definition
    assert restored.acceptance_criteria[1].minimum_fraction == 0.9
    assert restored.acceptance_criteria[3].maximum == 1


@pytest.mark.parametrize(
    "criterion",
    [
        {"kind": "minimum_frame_coverage", "minimum_fraction": 1.1},
        {"kind": "maximum_failed_trials", "maximum": -1},
        {"kind": "required_successful_metrics", "metric_ids": []},
        {"kind": "required_provenance_fields", "fields": []},
        {"kind": "custom_unimplemented_criterion", "threshold": 0},
    ],
)
def test_unsupported_or_invalid_acceptance_criteria_are_rejected(criterion):
    import json

    payload = json.loads(_definition().model_dump_json())
    payload["acceptance_criteria"] = [criterion]
    with pytest.raises(ValidationError):
        BenchmarkDefinition.model_validate_json(json.dumps(payload))


def test_experiment_explicitly_lists_multiple_dataset_model_variants_and_overrides():
    definition = _definition()
    variants = (
        _variant("variant-a", "dataset-a", "import-a", "adapter-a"),
        _variant(
            "variant-b",
            "dataset-a",
            "import-a",
            "adapter-b",
            _model_identity(
                algorithm_name="reconstructor-b",
                model_name="model-b",
                effective_config={"iterations": 20},
            ),
        ),
        _variant("variant-c", "dataset-b", "import-b", "adapter-b"),
    )
    experiment = BenchmarkExperiment(
        experiment_id="experiment-1",
        benchmark_definition=definition.reference(),
        created_at=datetime(2026, 12, 6, tzinfo=timezone.utc),
        execution_intent=BenchmarkExecutionIntent.PLAN_ONLY,
        status=BenchmarkExperimentStatus.PLANNED,
        configuration_overrides=(
            BenchmarkConfigurationOverride(
                scope=BenchmarkOverrideScope.EVALUATION,
                target_id=None,
                    configuration=BenchmarkEvaluationConfiguration(
                    require_exact_frame_coverage=False,
                    minimum_correspondence_count=3,
                ),
                reason="Use the pre-registered three-frame subset.",
            ),
            BenchmarkConfigurationOverride(
                scope=BenchmarkOverrideScope.VARIANT,
                target_id="variant-b",
                configuration=_model_identity(
                    algorithm_name="reconstructor-b",
                    model_name="model-b",
                    effective_config={"iterations": 25},
                ),
                reason="Pre-registered model configuration variant.",
            ),
        ),
        variants=variants,
        trial_ids=("trial-a", "trial-b", "trial-c"),
        provenance=_provenance(
            _fact(BenchmarkProvenanceField.SOFTWARE_VERSION, "0.1.0"),
            _fact(
                BenchmarkProvenanceField.RUNTIME_VERSION,
                None,
                ProvenanceAvailability.NOT_CAPTURED,
                "Experiment planning does not capture runtime details.",
            ),
        ),
    )

    assert experiment.benchmark_definition == definition.reference()
    assert [variant.dataset.dataset_id for variant in experiment.variants] == [
        "dataset-a",
        "dataset-a",
        "dataset-b",
    ]
    assert [variant.adapter_id for variant in experiment.variants] == [
        "adapter-a",
        "adapter-b",
        "adapter-b",
    ]
    assert experiment.variants[1].model_identity.effective_config == {"iterations": 20}

    identity_changing_override = BenchmarkConfigurationOverride(
        scope=BenchmarkOverrideScope.VARIANT,
        target_id="variant-b",
        configuration=_model_identity(
            algorithm_name="different-model",
            model_name="different-model",
            effective_config={"iterations": 25},
        ),
        reason="This must be a separate model variant.",
    )
    with pytest.raises(ValidationError, match="cannot change model identity"):
        BenchmarkExperiment(
            experiment_id=experiment.experiment_id,
            benchmark_definition=experiment.benchmark_definition,
            created_at=experiment.created_at,
            execution_intent=experiment.execution_intent,
            status=experiment.status,
            configuration_overrides=(identity_changing_override,),
            variants=experiment.variants,
            trial_ids=experiment.trial_ids,
            provenance=experiment.provenance,
        )


def test_variant_requires_explicit_unavailable_provenance_for_missing_model_metadata():
    identity = _model_identity(model_version=None, checkpoint_sha256=None)
    variant = _variant(
        model_identity=identity,
        provenance=_provenance(
            _fact(BenchmarkProvenanceField.DATASET_SCHEMA_VERSION, "1.0"),
            _fact(BenchmarkProvenanceField.DATASET_IMPORT_ID, "import-a"),
            _fact(BenchmarkProvenanceField.ADAPTER_VERSION, "1.0"),
            _fact(BenchmarkProvenanceField.ALGORITHM_VERSION, "1.2.0"),
            _fact(BenchmarkProvenanceField.MODEL_NAME, "model-a"),
            _fact(
                BenchmarkProvenanceField.MODEL_VERSION,
                None,
                ProvenanceAvailability.UNAVAILABLE,
                "The adapter does not report a model package version.",
            ),
            _fact(
                BenchmarkProvenanceField.CHECKPOINT_SHA256,
                None,
                ProvenanceAvailability.NOT_CAPTURED,
                "The model has no separately addressable checkpoint.",
            ),
        ),
    )
    assert variant.model_identity.model_version is None
    assert variant.provenance.facts[-1].availability is ProvenanceAvailability.NOT_CAPTURED

    with pytest.raises(ValidationError, match="explicit unavailable provenance"):
        _variant(
            model_identity=identity,
            provenance=_provenance(
                _fact(BenchmarkProvenanceField.DATASET_SCHEMA_VERSION, "1.0"),
                _fact(BenchmarkProvenanceField.DATASET_IMPORT_ID, "import-a"),
                _fact(BenchmarkProvenanceField.ADAPTER_VERSION, "1.0"),
                _fact(BenchmarkProvenanceField.ALGORITHM_VERSION, "1.2.0"),
                _fact(BenchmarkProvenanceField.MODEL_NAME, "model-a"),
            ),
        )


def test_provenance_rejects_fabricated_values_and_duplicate_fields():
    with pytest.raises(ValidationError, match="unavailable provenance cannot contain"):
        _fact(
            BenchmarkProvenanceField.CHECKPOINT_SHA256,
            "f" * 64,
            ProvenanceAvailability.UNAVAILABLE,
            "Unavailable.",
        )
    with pytest.raises(ValidationError, match="fields must be unique"):
        _provenance(
            _fact(BenchmarkProvenanceField.SOFTWARE_VERSION, "1.0"),
            _fact(BenchmarkProvenanceField.SOFTWARE_VERSION, "2.0"),
        )
    with pytest.raises(ValidationError, match="lowercase SHA-256"):
        _fact(BenchmarkProvenanceField.CHECKPOINT_SHA256, "not-a-hash")


def test_trial_and_result_reference_source_runs_and_preserve_metric_result():
    trial = BenchmarkTrial(
        trial_id="trial-a",
        experiment_id="experiment-1",
        variant_id="variant-a",
        status=BenchmarkTrialStatus.COMPLETED,
        reconstruction_run_id="reconstruction-run-1",
        evaluation_run_id="evaluation-a",
        warnings=(
            BenchmarkDiagnostic(
                code="partial_overlap",
                message="Some frames were not matched.",
                severity=BenchmarkDiagnosticSeverity.WARNING,
            ),
        ),
        failures=(),
    )
    observation = _observation()
    result = BenchmarkResult(
        result_id="result-a",
        experiment_id="experiment-1",
        trial_id=trial.trial_id,
        variant_id="variant-a",
        dataset=BenchmarkDatasetReference(
            dataset_id="dataset-a",
            schema_version="1.0",
            import_id="import-a",
        ),
        model_identity=_model_identity(),
        correspondence_coverage=BenchmarkCorrespondenceCoverage(
            policy=BenchmarkCorrespondencePolicy.STABLE_FRAME_ID,
            matched_frame_count=3,
            prediction_frame_count=4,
            ground_truth_frame_count=3,
            unmatched_prediction_count=1,
            unmatched_ground_truth_count=0,
        ),
        metric_observations=(observation,),
        provenance=_provenance(_fact(BenchmarkProvenanceField.SOFTWARE_VERSION, "0.1.0")),
        warnings=trial.warnings,
        failures=(),
    )

    restored = BenchmarkResult.model_validate_json(result.model_dump_json())
    assert restored == result
    assert restored.metric_observations[0].result == observation.result
    assert restored.metric_observations[0].source_evaluation == BenchmarkEvaluationReference(
        evaluation_id="evaluation-a"
    )

    failed = BenchmarkTrial(
        trial_id="trial-failed",
        experiment_id="experiment-1",
        variant_id="variant-a",
        status=BenchmarkTrialStatus.FAILED,
        reconstruction_run_id=None,
        evaluation_run_id=None,
        warnings=(),
        failures=(
            BenchmarkDiagnostic(
                code="adapter_failed",
                message="No reconstruction run was produced.",
                severity=BenchmarkDiagnosticSeverity.ERROR,
            ),
        ),
    )
    assert failed.status is BenchmarkTrialStatus.FAILED
    with pytest.raises(ValidationError, match="require failure diagnostics"):
        BenchmarkTrial(
            trial_id="trial-invalid",
            experiment_id="experiment-1",
            variant_id="variant-a",
            status=BenchmarkTrialStatus.FAILED,
            reconstruction_run_id=None,
            evaluation_run_id=None,
            warnings=(),
            failures=(),
        )
    with pytest.raises(ValidationError, match="skipped trials require an explanatory diagnostic"):
        BenchmarkTrial(
            trial_id="trial-skipped",
            experiment_id="experiment-1",
            variant_id="variant-a",
            status=BenchmarkTrialStatus.SKIPPED,
            reconstruction_run_id=None,
            evaluation_run_id=None,
            warnings=(),
            failures=(),
        )


def test_missing_metric_is_explicit_and_never_uses_zero():
    missing = _observation(availability=BenchmarkMetricAvailability.MISSING)
    report = assess_metric_comparability(missing, _observation(variant_id="variant-b"))

    assert missing.result is None
    assert report.status is MetricComparabilityStatus.MISSING
    assert report.reasons == (MetricComparabilityReason.MISSING_METRIC,)


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"metric_definition_version": "2.0"}, MetricComparabilityReason.METRIC_VERSION_MISMATCH),
        (
            {"configuration": BenchmarkMetricConfiguration(
                frame_interval=RPEFrameInterval.CONSECUTIVE_CORRESPONDENCES,
                parameters=(BenchmarkMetricParameter(name="delta", value=2),),
            )},
            MetricComparabilityReason.CONFIGURATION_MISMATCH,
        ),
        (
            {"output_units": (
                BenchmarkOutputUnit(value_id="rpe_translation_mean_m", unit="cm"),
                BenchmarkOutputUnit(value_id="rpe_rotation_mean_deg", unit="deg"),
            )},
            MetricComparabilityReason.OUTPUT_UNITS_MISMATCH,
        ),
        ({"scale_status": ScaleStatus.RELATIVE}, MetricComparabilityReason.SCALE_MISMATCH),
        ({"alignment_mode": AlignmentMode.SE3}, MetricComparabilityReason.ALIGNMENT_MISMATCH),
        ({"coordinate_frame": CoordinateFrame.CAMERA_OPTICAL}, MetricComparabilityReason.COORDINATE_FRAME_MISMATCH),
        ({"pose_direction": EvaluationPoseDirection.WORLD_TO_CAMERA}, MetricComparabilityReason.POSE_DIRECTION_MISMATCH),
        ({"dataset_id": "dataset-b"}, MetricComparabilityReason.DATASET_ID_MISMATCH),
        ({"dataset_import_id": "import-b"}, MetricComparabilityReason.DATASET_IMPORT_MISMATCH),
    ],
)
def test_metric_comparability_rejects_semantic_mismatches(updates, reason):
    left = _observation()
    right = _observation(
        variant_id="variant-b",
        metric_configuration_updates=updates,
    )

    report = assess_metric_comparability(left, right)

    assert report.status is MetricComparabilityStatus.INCOMPATIBLE
    assert reason in report.reasons
    assert report.left_variant_id == "variant-a"
    assert report.right_variant_id == "variant-b"


def test_distinct_model_variants_are_comparable_on_the_same_dataset_revision():
    report = assess_metric_comparability(
        _observation(variant_id="variant-model-a"),
        _observation(variant_id="variant-model-b", evaluation_id="evaluation-b"),
    )

    assert report.status is MetricComparabilityStatus.COMPARABLE
    assert report.reasons == ()
    assert report.left_variant_id != report.right_variant_id


@pytest.mark.parametrize(
    ("field", "left_value", "right_value", "reason"),
    [
        (
            "translation_unit",
            EvaluationTranslationUnit.METER,
            EvaluationTranslationUnit.RELATIVE_UNKNOWN,
            MetricComparabilityReason.TRANSLATION_UNIT_MISMATCH,
        ),
        (
            "prediction_frame_ids",
            ("frame-a", "frame-b"),
            ("frame-a", "frame-c"),
            MetricComparabilityReason.PREDICTION_COVERAGE_MISMATCH,
        ),
        (
            "ground_truth_frame_ids",
            ("frame-a", "frame-b"),
            ("frame-a", "frame-c"),
            MetricComparabilityReason.GROUND_TRUTH_COVERAGE_MISMATCH,
        ),
        (
            "matched_frame_ids",
            ("frame-a", "frame-b"),
            ("frame-a",),
            MetricComparabilityReason.MATCHED_FRAME_SET_MISMATCH,
        ),
        (
            "evaluation_configuration",
            BenchmarkEvaluationConfiguration(
                require_exact_frame_coverage=True,
                minimum_correspondence_count=2,
            ),
            BenchmarkEvaluationConfiguration(
                require_exact_frame_coverage=False,
                minimum_correspondence_count=2,
            ),
            MetricComparabilityReason.EVALUATION_CONFIGURATION_MISMATCH,
        ),
    ],
)
def test_metric_comparability_accounts_for_units_and_frame_coverage(field, left_value, right_value, reason):
    left = _observation()
    right = _observation(variant_id="variant-b", evaluation_id="evaluation-b")
    left_metadata = left.comparability.model_copy(update={field: left_value})
    right_metadata = right.comparability.model_copy(update={field: right_value})

    report = assess_metric_comparability(
        left.model_copy(update={"comparability": left_metadata}),
        right.model_copy(update={"comparability": right_metadata}),
    )

    assert report.status is MetricComparabilityStatus.INCOMPATIBLE
    assert reason in report.reasons


def test_missing_evaluation_or_coverage_metadata_is_not_comparable():
    left = _observation()
    right = _observation(variant_id="variant-b", evaluation_id="evaluation-b")
    right_metadata = right.comparability.model_copy(update={"matched_frame_ids": None})

    report = assess_metric_comparability(
        left,
        right.model_copy(update={"comparability": right_metadata}),
    )

    assert report.status is MetricComparabilityStatus.MISSING
    assert report.reasons == (MetricComparabilityReason.MISSING_COMPARABILITY_METADATA,)


def test_metric_configuration_comparison_preserves_integer_and_float_types():
    integer_config = BenchmarkMetricConfiguration(
        frame_interval=RPEFrameInterval.CONSECUTIVE_CORRESPONDENCES,
        parameters=(BenchmarkMetricParameter(name="threshold", value=1),),
    )
    float_config = BenchmarkMetricConfiguration(
        frame_interval=RPEFrameInterval.CONSECUTIVE_CORRESPONDENCES,
        parameters=(BenchmarkMetricParameter(name="threshold", value=1.0),),
    )
    report = assess_metric_comparability(
        _observation(
            metric_configuration_updates={"configuration": integer_config},
        ),
        _observation(
            variant_id="variant-b",
            evaluation_id="evaluation-b",
            metric_configuration_updates={"configuration": float_config},
        ),
    )

    assert report.status is MetricComparabilityStatus.INCOMPATIBLE
    assert MetricComparabilityReason.CONFIGURATION_MISMATCH in report.reasons


def test_metric_observation_rejects_configuration_that_differs_from_source_result():
    with pytest.raises(ValidationError, match="frame interval conflicts"):
        _observation(result_configuration={"frame_interval": "timestamp_delta"})


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (MetricStatus.INVALID_INPUT, MetricComparabilityStatus.INVALID),
        (MetricStatus.FAILED, MetricComparabilityStatus.INVALID),
        (MetricStatus.NOT_SUPPORTED, MetricComparabilityStatus.UNSUPPORTED),
        (MetricStatus.PARTIAL, MetricComparabilityStatus.PARTIAL),
    ],
)
def test_comparability_preserves_non_success_metric_statuses(status, expected):
    numeric_result = (
        {} if status in {
            MetricStatus.INVALID_INPUT,
            MetricStatus.FAILED,
            MetricStatus.NOT_SUPPORTED,
        }
        else {"rpe_translation_mean_m": 0.1, "rpe_rotation_mean_deg": 0.5}
    )
    valid_sample_count = 0 if not numeric_result else 1
    report = assess_metric_comparability(
        _observation(result_status=status, numeric_result=numeric_result, valid_sample_count=valid_sample_count),
        _observation(variant_id="variant-b", evaluation_id="evaluation-b"),
    )

    assert report.status is expected
    assert report.status is not MetricComparabilityStatus.COMPARABLE


def test_metric_comparability_requires_known_dataset_revision_and_output_units():
    no_revision = _observation(
        metric_configuration_updates={"dataset_import_id": None},
    )
    report = assess_metric_comparability(no_revision, no_revision)
    assert report.status is MetricComparabilityStatus.MISSING
    assert report.reasons == (MetricComparabilityReason.MISSING_COMPARABILITY_METADATA,)

    unknown_unit = _observation(
        metric_configuration_updates={
            "output_units": (
                BenchmarkOutputUnit(value_id="rpe_translation_mean_m", unit=None),
                BenchmarkOutputUnit(value_id="rpe_rotation_mean_deg", unit="deg"),
            ),
        },
    )
    unit_report = assess_metric_comparability(unknown_unit, unknown_unit)
    assert unit_report.status is MetricComparabilityStatus.MISSING


def test_legacy_reconstruction_and_evaluation_contract_round_trips_remain_compatible():
    selection = ReconstructionInputSelection(
        dataset_id="dataset-a",
        image_observation_ids=("frame-a", "frame-b"),
    )
    legacy = ReconstructionRunResult(
        dataset_id="dataset-a",
        selection=selection,
        status=ReconstructionStatus.PENDING,
        algorithm_id="two_view_orb_sfm",
    )
    restored_legacy = ReconstructionRunResult.model_validate_json(legacy.model_dump_json())
    assert restored_legacy.metadata is None
    assert restored_legacy.algorithm_id == "two_view_orb_sfm"

    observation = _observation()
    restored_metric = MetricResult.model_validate_json(observation.result.model_dump_json())
    assert restored_metric == observation.result


def test_benchmark_contract_import_does_not_load_optional_numerics():
    repository_root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(repository_root / "src")
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys; import drone3d.contracts.benchmark; "
            "assert 'numpy' not in sys.modules; assert 'cv2' not in sys.modules; "
            "assert 'torch' not in sys.modules",
        ],
        cwd=repository_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr