from dataclasses import dataclass
from datetime import datetime, timezone
import os
import sqlite3
from pathlib import Path
import subprocess
import sys

import pytest

from drone3d.benchmarking import (
    BenchmarkExperimentPlanner,
    CatalogDatasetResolver,
    ReconstructionAdapterCatalog,
)
from drone3d.benchmarking.planning import DatasetPlanningResolutionError
from drone3d.contracts import (
    AcceptanceOperator,
    AdapterSelectionMode,
    AlignmentMode,
    BenchmarkAcceptanceCriterion,
    BenchmarkAdapterRequirements,
    BenchmarkConfigurationOverride,
    BenchmarkCorrespondencePolicy,
    BenchmarkDatasetReference,
    BenchmarkDatasetRequirements,
    BenchmarkDefinition,
    BenchmarkEvaluationConfiguration,
    BenchmarkExperiment,
    BenchmarkExperimentStatus,
    BenchmarkExecutionIntent,
    BenchmarkMetricConfiguration,
    BenchmarkMetricParameter,
    BenchmarkMetricSpecification,
    BenchmarkPlanningStatus,
    BenchmarkProvenance,
    BenchmarkProvenanceFact,
    BenchmarkProvenanceField,
    BenchmarkOverrideScope,
    BenchmarkScientificConstraints,
    BenchmarkVariant,
    DatasetSelectionMode,
    EvaluationPoseDirection,
    MaximumFailedTrialsCriterion,
    MinimumFrameCoverageCriterion,
    ProvenanceAvailability,
    ReconstructionAlgorithmIdentity,
    ReconstructionArtifactKind,
    ReconstructionGeometryRepresentation,
    RequiredCalibrationCriterion,
    RequiredGeometryCriterion,
    RequiredProvenanceCriterion,
    RequiredScaleCriterion,
    RequiredSuccessfulMetricsCriterion,
    RPEFrameInterval,
    ScaleStatus,
    CoordinateFrame,
    canonical_benchmark_json,
)
from drone3d.api.state import (
    ApplicationResultStore,
    ApplicationStateError,
    BenchmarkDefinitionIntegrityError,
)
from drone3d.datasets import DatasetStore
from drone3d.datasets.reconstruction import (
    ReconstructionAdapterCapabilities,
    ReconstructionAdapterIdentity,
    ReconstructionAdapterInputRequirements,
)
from drone3d.evaluation import ATEMetric, MetricEngine, RPEMetric


def _fact(field, value, availability=ProvenanceAvailability.AVAILABLE, reason=None):
    return BenchmarkProvenanceFact(
        field=field,
        availability=availability,
        value=value,
        reason=reason,
    )


def _variant(
    *,
    variant_id="variant-a",
    dataset_id="dataset-a",
    schema_version="1.0",
    import_id="import-a",
    adapter_id="adapter-a",
    adapter_version="2.0",
    checkpoint_sha256="a" * 64,
    provenance=None,
):
    model_identity = ReconstructionAlgorithmIdentity(
        algorithm_name="algorithm-a",
        algorithm_version="1.0",
        model_name="model-a",
        model_version="1.1",
        checkpoint_sha256=checkpoint_sha256,
        effective_config={"iterations": 10},
    )
    if provenance is None:
        provenance = BenchmarkProvenance(facts=(
            _fact(BenchmarkProvenanceField.DATASET_SCHEMA_VERSION, schema_version),
            _fact(
                BenchmarkProvenanceField.DATASET_IMPORT_ID,
                import_id,
                ProvenanceAvailability.AVAILABLE if import_id is not None else ProvenanceAvailability.NOT_CAPTURED,
                None if import_id is not None else "Import identity was not captured in the experiment definition.",
            ),
            _fact(
                BenchmarkProvenanceField.ADAPTER_VERSION,
                adapter_version,
                ProvenanceAvailability.AVAILABLE if adapter_version is not None else ProvenanceAvailability.UNAVAILABLE,
                None if adapter_version is not None else "Adapter version is not reported.",
            ),
            _fact(BenchmarkProvenanceField.ALGORITHM_VERSION, "1.0"),
            _fact(BenchmarkProvenanceField.MODEL_NAME, "model-a"),
            _fact(BenchmarkProvenanceField.MODEL_VERSION, "1.1"),
            _fact(
                BenchmarkProvenanceField.CHECKPOINT_SHA256,
                checkpoint_sha256,
                ProvenanceAvailability.AVAILABLE if checkpoint_sha256 is not None else ProvenanceAvailability.NOT_CAPTURED,
                None if checkpoint_sha256 is not None else "Checkpoint digest was not captured.",
            ),
        ))
    return BenchmarkVariant(
        variant_id=variant_id,
        dataset=BenchmarkDatasetReference(
            dataset_id=dataset_id,
            schema_version=schema_version,
            import_id=import_id,
        ),
        adapter_id=adapter_id,
        adapter_version=adapter_version,
        model_identity=model_identity,
        provenance=provenance,
    )


def _definition(**updates):
    values = {
        "benchmark_id": "planning-benchmark",
        "version": "1.0.0",
        "name": "Planning compatibility test",
        "dataset_requirements": BenchmarkDatasetRequirements(
            selection_mode=DatasetSelectionMode.EXPLICIT,
            dataset_ids=("dataset-a",),
            schema_versions=("1.0",),
            minimum_observation_count=2,
        ),
        "adapter_requirements": BenchmarkAdapterRequirements(
            selection_mode=AdapterSelectionMode.EXPLICIT,
            adapter_ids=("adapter-a",),
            required_geometry_representations=(
                ReconstructionGeometryRepresentation.CAMERA_TRAJECTORY,
            ),
            required_artifact_kinds=(ReconstructionArtifactKind.MANIFEST,),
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
                    alignment_mode=AlignmentMode.NONE,
                    frame_interval=RPEFrameInterval.CONSECUTIVE_CORRESPONDENCES,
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
            MinimumFrameCoverageCriterion(
                kind="minimum_frame_coverage",
                minimum_fraction=0.9,
            ),
            RequiredSuccessfulMetricsCriterion(
                kind="required_successful_metrics",
                metric_ids=("rpe",),
            ),
            MaximumFailedTrialsCriterion(kind="maximum_failed_trials", maximum=1),
            RequiredProvenanceCriterion(
                kind="required_provenance_fields",
                fields=(BenchmarkProvenanceField.CHECKPOINT_SHA256,),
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
    }
    values.update(updates)
    return BenchmarkDefinition(**values)


def _dataset_snapshot(
    *,
    dataset_id="dataset-a",
    schema_version="1.0",
    import_id="import-a",
    validation_status="valid",
    dataset_status="active",
    image_counts=(("rgb8", 2),),
    calibration_count=1,
):
    from drone3d.contracts import BenchmarkDatasetSnapshot, BenchmarkImageFormatCount

    counts = tuple(
        BenchmarkImageFormatCount(image_format=image_format, count=count)
        for image_format, count in image_counts
    )
    image_count = sum(count for _, count in image_counts)
    return BenchmarkDatasetSnapshot(
        dataset_id=dataset_id,
        schema_version=schema_version,
        import_id=import_id,
        total_observation_count=image_count + calibration_count,
        image_count=image_count,
        image_formats=tuple(image_format for image_format, _ in image_counts),
        image_format_counts=counts,
        calibration_count=calibration_count,
        dataset_status=dataset_status,
        validation_status=validation_status,
    )


@dataclass(frozen=True)
class _Adapter:
    adapter_identity: ReconstructionAdapterIdentity
    adapter_capabilities: ReconstructionAdapterCapabilities
    adapter_input_requirements: ReconstructionAdapterInputRequirements

    def execute(self, *_args, **_kwargs):
        raise AssertionError("experiment planning must never execute an adapter")


def _adapter(
    *,
    adapter_id="adapter-a",
    version="2.0",
    geometry=(ReconstructionGeometryRepresentation.CAMERA_TRAJECTORY,),
    artifacts=(ReconstructionArtifactKind.MANIFEST,),
    scales=(ScaleStatus.METRIC,),
    formats=("rgb8",),
    minimum_images=2,
    maximum_images=3,
    requires_calibration=True,
    supports_calibration=True,
    multiple=True,
):
    return _Adapter(
        adapter_identity=ReconstructionAdapterIdentity(adapter_id, "Test adapter", version),
        adapter_capabilities=ReconstructionAdapterCapabilities(
            supports_calibration=supports_calibration,
            supports_sparse_geometry=True,
            supports_dense_geometry=False,
            supports_depth_maps=False,
            supports_camera_poses=True,
            supports_multiple_images=multiple,
            geometry_representations=geometry,
            output_artifact_kinds=artifacts,
            supported_scale_statuses=scales,
        ),
        adapter_input_requirements=ReconstructionAdapterInputRequirements(
            minimum_images=minimum_images,
            maximum_images=maximum_images,
            requires_calibration=requires_calibration,
            supported_image_formats=formats,
        ),
    )


class _DefinitionRegistry:
    def __init__(self, definitions):
        self.definitions = {
            (definition.benchmark_id, definition.version): definition
            for definition in definitions
        }

    def resolve_benchmark_definition(self, reference):
        definition = self.definitions.get((reference.benchmark_id, reference.version))
        if definition is None or definition.reference() != reference:
            return None
        return definition


class _DatasetResolver:
    def __init__(self, snapshots):
        self.snapshots = snapshots

    def resolve_dataset(self, reference):
        snapshot = self.snapshots.get(reference.dataset_id)
        if snapshot is None:
            raise DatasetPlanningResolutionError("dataset_missing", "Dataset does not exist.")
        if reference.schema_version is not None and snapshot.schema_version != reference.schema_version:
            raise DatasetPlanningResolutionError("dataset_schema_mismatch", "Schema mismatch.")
        if reference.import_id is not None and snapshot.import_id != reference.import_id:
            raise DatasetPlanningResolutionError("dataset_import_mismatch", "Import mismatch.")
        return snapshot


def _experiment(definition, variants=None, overrides=(), *, experiment_id="experiment-a", provenance=None):
    if variants is None:
        variants = (_variant(),)
    if provenance is None:
        provenance = BenchmarkProvenance(facts=(
            _fact(BenchmarkProvenanceField.SOFTWARE_VERSION, "0.1.0"),
        ))
    return BenchmarkExperiment(
        experiment_id=experiment_id,
        benchmark_definition=definition.reference(),
        created_at=datetime(2026, 12, 7, tzinfo=timezone.utc),
        execution_intent=BenchmarkExecutionIntent.PLAN_ONLY,
        status=BenchmarkExperimentStatus.PLANNED,
        configuration_overrides=tuple(overrides),
        variants=tuple(variants),
        trial_ids=tuple(f"trial-{index}" for index, _ in enumerate(variants)),
        provenance=provenance,
    )


def _planner(definition, *, snapshots=None, adapters=None, metrics=None):
    return BenchmarkExperimentPlanner(
        definition_registry=_DefinitionRegistry(() if definition is None else (definition,)),
        dataset_resolver=_DatasetResolver(snapshots or {"dataset-a": _dataset_snapshot()}),
        adapter_catalog=ReconstructionAdapterCatalog((_adapter(),) if adapters is None else adapters),
        metric_engine=MetricEngine() if metrics is None else metrics,
    )


def test_planner_resolves_exact_identities_and_produces_deterministic_nonexecution_plan(tmp_path):
    definition = _definition()
    store = ApplicationResultStore(tmp_path / "state.sqlite3")
    store.register_benchmark_definition(definition)
    adapter = _adapter()

    class NonExecutableRPE:
        capability = RPEMetric().capability

        def execute(self, *_args, **_kwargs):
            raise AssertionError("experiment planning must never execute a metric")

    planner = BenchmarkExperimentPlanner(
        definition_registry=store,
        dataset_resolver=_DatasetResolver({"dataset-a": _dataset_snapshot()}),
        adapter_catalog=ReconstructionAdapterCatalog((adapter,)),
        metric_engine=MetricEngine((NonExecutableRPE(),)),
    )
    experiment = _experiment(definition)

    first = planner.plan(experiment)
    second = planner.plan(experiment)

    assert first.status is BenchmarkPlanningStatus.VALID
    assert first == second
    assert first.plan_sha256 == second.plan_sha256
    assert first.definition_reference == definition.reference()
    assert first.variants[0].adapter.version == "2.0"
    assert first.variants[0].resolved_dataset.import_id == "import-a"
    assert first.metrics[0].effective_configuration.frame_interval is RPEFrameInterval.CONSECUTIVE_CORRESPONDENCES
    assert first.acceptance_criteria == definition.acceptance_criteria
    reconstruction_row = (
        "source-run",
        "dataset-a",
        "2026-12-07T00:00:00+00:00",
        "succeeded",
        "adapter-a",
        '{"source":"unchanged"}',
    )
    evaluation_row = (
        "source-evaluation",
        "dataset-a",
        "2026-12-07T00:00:00+00:00",
        "succeeded",
        '{"report":"unchanged"}',
    )
    with sqlite3.connect(store.path) as connection:
        connection.execute(
            "INSERT INTO reconstruction_runs VALUES (?, ?, ?, ?, ?, ?)",
            reconstruction_row,
        )
        connection.execute(
            "INSERT INTO evaluation_runs VALUES (?, ?, ?, ?, ?)",
            evaluation_row,
        )
    plan_id = store.record_benchmark_plan(first)
    assert store.get_benchmark_plan(plan_id) == first
    assert store.list_benchmark_plans_for_experiment("experiment-a") == (first,)
    second = planner.plan(_experiment(definition, experiment_id="experiment-b"))
    store.record_benchmark_plan(second)
    assert store.list_benchmark_plans() == (first, second)
    assert store.list_benchmark_plans() == store.list_benchmark_plans()
    with pytest.raises(ApplicationStateError, match="already persisted"):
        store.record_benchmark_plan(first)
    with sqlite3.connect(store.path) as connection:
        connection.execute(
            "UPDATE benchmark_plans SET plan_json=? WHERE plan_sha256=?",
            (" " + canonical_benchmark_json(first), plan_id),
        )
    with pytest.raises(BenchmarkDefinitionIntegrityError, match="not canonical"):
        store.get_benchmark_plan(plan_id)
    with sqlite3.connect(store.path) as connection:
        connection.execute(
            "UPDATE benchmark_plans SET plan_json=? WHERE plan_sha256=?",
            ("{broken", plan_id),
        )
    with pytest.raises(BenchmarkDefinitionIntegrityError, match="malformed"):
        store.get_benchmark_plan(plan_id)
    with sqlite3.connect(store.path) as connection:
        assert connection.execute(
            "SELECT * FROM reconstruction_runs WHERE run_id='source-run'"
        ).fetchone() == reconstruction_row
        assert connection.execute(
            "SELECT * FROM evaluation_runs WHERE evaluation_id='source-evaluation'"
        ).fetchone() == evaluation_row


def test_planner_resolves_an_unambiguous_import_revision_and_reports_catalog_state(tmp_path):
    empty_store = DatasetStore(tmp_path / "empty-catalog")
    empty_store.create_dataset("No import", dataset_id="dataset-empty")
    with pytest.raises(DatasetPlanningResolutionError, match="no registered import"):
        CatalogDatasetResolver(empty_store).resolve_dataset(
            BenchmarkDatasetReference(dataset_id="dataset-empty")
        )

    store = DatasetStore(tmp_path / "catalog")
    store.create_dataset("Planning dataset", dataset_id="dataset-a")
    with sqlite3.connect(store.database_path) as connection:
        connection.execute(
            "INSERT INTO imports "
            "(dataset_id, import_id, format_version, observation_count, payload_count, source_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("dataset-a", "import-a", "1.0", 2, 0, None, "2026-12-07T00:00:00+00:00"),
        )

    resolved = CatalogDatasetResolver(store).resolve_dataset(
        BenchmarkDatasetReference(dataset_id="dataset-a")
    )
    assert resolved.import_id == "import-a"
    assert resolved.validation_status == "not_validated"
    assert resolved.image_count == 0

    with sqlite3.connect(store.database_path) as connection:
        connection.execute(
            "INSERT INTO imports "
            "(dataset_id, import_id, format_version, observation_count, payload_count, source_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("dataset-a", "import-b", "1.0", 2, 0, None, "2026-12-08T00:00:00+00:00"),
        )
    with pytest.raises(DatasetPlanningResolutionError, match="multiple import revisions"):
        CatalogDatasetResolver(store).resolve_dataset(
            BenchmarkDatasetReference(dataset_id="dataset-a")
        )
    exact = CatalogDatasetResolver(store).resolve_dataset(
        BenchmarkDatasetReference(dataset_id="dataset-a", import_id="import-b")
    )
    assert exact.import_id == "import-b"


def test_planner_resolves_a_unique_import_even_when_variant_did_not_pin_one():
    definition = _definition()
    variant = _variant(import_id=None)
    planner = _planner(definition)

    plan = planner.plan(_experiment(definition, variants=(variant,)))

    assert plan.status is BenchmarkPlanningStatus.VALID
    assert plan.variants[0].resolved_dataset.import_id == "import-a"


def test_planner_resolved_adapter_version_satisfies_declared_provenance():
    definition = _definition(
        provenance_requirements=(
            BenchmarkProvenanceField.ADAPTER_VERSION,
            BenchmarkProvenanceField.DATASET_IMPORT_ID,
        ),
    )
    variant = _variant(adapter_version=None)
    planner = _planner(definition, adapters=(_adapter(version="2.0"),))

    plan = planner.plan(_experiment(definition, variants=(variant,)))

    assert plan.status is BenchmarkPlanningStatus.VALID
    assert plan.variants[0].adapter.version == "2.0"


def test_planner_reports_not_validated_dataset_as_warning(tmp_path):
    definition = _definition()
    planner = _planner(
        definition,
        snapshots={"dataset-a": _dataset_snapshot(validation_status="not_validated")},
    )

    plan = planner.plan(_experiment(definition))

    assert plan.status is BenchmarkPlanningStatus.VALID_WITH_WARNINGS
    assert {issue.code for issue in plan.validation.issues} == {"dataset_not_validated"}


def test_planner_warns_when_adapter_maximum_requires_a_dataset_subset():
    definition = _definition()
    planner = _planner(
        definition,
        snapshots={"dataset-a": _dataset_snapshot(image_counts=(("rgb8", 5),))},
        adapters=(_adapter(maximum_images=3),),
    )

    plan = planner.plan(_experiment(definition))

    assert plan.status is BenchmarkPlanningStatus.VALID_WITH_WARNINGS
    assert "adapter_image_subset_required" in {issue.code for issue in plan.validation.issues}


@pytest.mark.parametrize(
    ("variant", "snapshot", "code"),
    [
        (
            _variant(dataset_id="dataset-b", import_id="import-b"),
            _dataset_snapshot(dataset_id="dataset-b", import_id="import-b"),
            "dataset_not_allowed",
        ),
        (
            _variant(schema_version="2.0"),
            _dataset_snapshot(schema_version="2.0"),
            "dataset_schema_not_allowed",
        ),
        (
            _variant(),
            _dataset_snapshot(image_counts=(("rgb8", 1),), calibration_count=0),
            "dataset_observation_count_too_low",
        ),
    ],
)
def test_planner_rejects_dataset_selection_and_revision_incompatibilities(variant, snapshot, code):
    definition = _definition()
    planner = _planner(definition, snapshots={snapshot.dataset_id: snapshot})

    plan = planner.plan(_experiment(definition, variants=(variant,)))

    assert plan.status is BenchmarkPlanningStatus.INVALID
    assert code in {issue.code for issue in plan.validation.issues}


@pytest.mark.parametrize(
    ("adapter", "snapshot", "expected_status", "expected_code"),
    [
        (_adapter(geometry=()), _dataset_snapshot(), BenchmarkPlanningStatus.NOT_SUPPORTED, "geometry_not_supported"),
        (_adapter(artifacts=()), _dataset_snapshot(), BenchmarkPlanningStatus.NOT_SUPPORTED, "artifact_kind_not_supported"),
        (_adapter(scales=(ScaleStatus.UNKNOWN,)), _dataset_snapshot(), BenchmarkPlanningStatus.NOT_SUPPORTED, "scale_not_supported"),
        (_adapter(supports_calibration=False), _dataset_snapshot(), BenchmarkPlanningStatus.NOT_SUPPORTED, "calibration_not_supported"),
        (_adapter(formats=("mono8",)), _dataset_snapshot(), BenchmarkPlanningStatus.INVALID, "insufficient_supported_images"),
        (_adapter(multiple=False), _dataset_snapshot(), BenchmarkPlanningStatus.NOT_SUPPORTED, "multiple_images_not_supported"),
        (_adapter(), _dataset_snapshot(calibration_count=0), BenchmarkPlanningStatus.INVALID, "calibration_missing"),
    ],
)
def test_planner_validates_dataset_adapter_capability_combinations(
    adapter,
    snapshot,
    expected_status,
    expected_code,
):
    definition = _definition()
    planner = _planner(definition, snapshots={"dataset-a": snapshot}, adapters=(adapter,))

    plan = planner.plan(_experiment(definition))

    assert plan.status is expected_status
    assert expected_code in {issue.code for issue in plan.validation.issues}


def test_planner_rejects_missing_or_ambiguous_adapters_and_unregistered_metrics():
    definition = _definition()
    missing_adapter = _planner(definition, adapters=()).plan(_experiment(definition))
    assert missing_adapter.status is BenchmarkPlanningStatus.NOT_SUPPORTED
    assert "adapter_not_found" in {issue.code for issue in missing_adapter.validation.issues}

    ambiguous = _planner(definition, adapters=(_adapter(version="1.0"), _adapter(version="2.0")))
    unpinned_experiment = _experiment(
        definition,
        variants=(_variant(adapter_version=None),),
    )
    ambiguous_plan = ambiguous.plan(unpinned_experiment)
    assert ambiguous_plan.status is BenchmarkPlanningStatus.NOT_SUPPORTED
    assert "adapter_version_ambiguous" in {issue.code for issue in ambiguous_plan.validation.issues}
    unavailable_version = _planner(definition, adapters=(_adapter(version="2.0"),)).plan(
        _experiment(definition, variants=(_variant(adapter_version="3.0"),))
    )
    assert unavailable_version.status is BenchmarkPlanningStatus.NOT_SUPPORTED
    assert "adapter_version_not_found" in {
        issue.code for issue in unavailable_version.validation.issues
    }
    exact_version = ambiguous.plan(
        _experiment(definition, variants=(_variant(adapter_version="1.0"),))
    )
    assert exact_version.variants[0].adapter.version == "1.0"

    metric_limited = _planner(definition, metrics=MetricEngine((ATEMetric(),)))
    metric_plan = metric_limited.plan(_experiment(definition))
    assert metric_plan.status is BenchmarkPlanningStatus.NOT_SUPPORTED
    assert "metric_not_supported" in {issue.code for issue in metric_plan.validation.issues}


def test_planner_checks_metric_version_configuration_and_acceptance_units():
    definition = _definition(
        metrics=(
            BenchmarkMetricSpecification(
                metric_id="rpe",
                definition_version="2.0",
                configuration=BenchmarkMetricConfiguration(
                    alignment_mode=AlignmentMode.NONE,
                    frame_interval=RPEFrameInterval.CONSECUTIVE_CORRESPONDENCES,
                ),
                required=True,
            ),
        ),
    )
    plan = _planner(definition).plan(_experiment(definition))
    assert plan.status is BenchmarkPlanningStatus.NOT_SUPPORTED
    assert "metric_version_not_supported" in {issue.code for issue in plan.validation.issues}

    wrong_unit_definition = _definition(
        acceptance_criteria=(
            BenchmarkAcceptanceCriterion(
                metric_id="rpe",
                operator=AcceptanceOperator.LESS_THAN,
                threshold=1.0,
                unit="seconds",
            ),
        ),
    )
    wrong_unit_plan = _planner(wrong_unit_definition).plan(_experiment(wrong_unit_definition))
    assert wrong_unit_plan.status is BenchmarkPlanningStatus.NOT_SUPPORTED
    assert "acceptance_unit_unsupported" in {issue.code for issue in wrong_unit_plan.validation.issues}

    ambiguous_output_definition = _definition(
        acceptance_criteria=(
            BenchmarkAcceptanceCriterion(
                metric_id="rpe",
                operator=AcceptanceOperator.LESS_THAN,
                threshold=0.25,
                unit="m",
            ),
        ),
    )
    ambiguous_plan = _planner(ambiguous_output_definition).plan(
        _experiment(ambiguous_output_definition)
    )
    assert ambiguous_plan.status is BenchmarkPlanningStatus.NOT_SUPPORTED
    assert "acceptance_output_ambiguous" in {
        issue.code for issue in ambiguous_plan.validation.issues
    }


def test_planner_checks_metric_minimum_valid_samples():
    definition = _definition(
        metrics=(
            BenchmarkMetricSpecification(
                metric_id="ate",
                definition_version="1.0",
                configuration=BenchmarkMetricConfiguration(alignment_mode=AlignmentMode.SE3),
                required=True,
            ),
        ),
        acceptance_criteria=(),
    )

    plan = _planner(definition).plan(_experiment(definition))

    assert plan.status is BenchmarkPlanningStatus.INVALID
    assert "evaluation_sample_minimum_too_low" in {issue.code for issue in plan.validation.issues}


def test_planner_marks_missing_required_provenance_and_unresolved_definition_invalid():
    definition = _definition()
    unavailable = BenchmarkProvenance(facts=(
        _fact(BenchmarkProvenanceField.DATASET_SCHEMA_VERSION, "1.0"),
        _fact(BenchmarkProvenanceField.DATASET_IMPORT_ID, "import-a"),
        _fact(BenchmarkProvenanceField.ADAPTER_VERSION, "2.0"),
        _fact(BenchmarkProvenanceField.ALGORITHM_VERSION, "1.0"),
        _fact(BenchmarkProvenanceField.MODEL_NAME, "model-a"),
        _fact(BenchmarkProvenanceField.MODEL_VERSION, "1.1"),
        _fact(BenchmarkProvenanceField.CHECKPOINT_SHA256, None, ProvenanceAvailability.NOT_CAPTURED, "Not captured."),
    ))
    planner = _planner(definition)
    missing_provenance = planner.plan(_experiment(definition, variants=(
        _variant(checkpoint_sha256=None, provenance=unavailable),
    )))
    assert missing_provenance.status is BenchmarkPlanningStatus.INVALID
    assert "required_provenance_missing" in {issue.code for issue in missing_provenance.validation.issues}

    unresolved = _planner(None).plan(_experiment(definition))
    assert unresolved.status is BenchmarkPlanningStatus.INVALID
    assert unresolved.effective_evaluation_configuration is None
    assert "definition_not_registered" in {issue.code for issue in unresolved.validation.issues}


def test_planner_applies_valid_overrides_and_rejects_unknown_metric_override():
    definition = _definition()
    evaluation_override = BenchmarkConfigurationOverride(
        scope=BenchmarkOverrideScope.EVALUATION,
        target_id=None,
        configuration=BenchmarkEvaluationConfiguration(
            require_exact_frame_coverage=True,
            minimum_correspondence_count=3,
        ),
        reason="Explicitly use a three-frame protocol.",
    )
    valid_plan = _planner(definition).plan(
        _experiment(definition, overrides=(evaluation_override,))
    )
    assert valid_plan.status is BenchmarkPlanningStatus.VALID
    assert valid_plan.effective_evaluation_configuration.minimum_correspondence_count == 3

    weakening_override = BenchmarkConfigurationOverride(
        scope=BenchmarkOverrideScope.EVALUATION,
        target_id=None,
        configuration=BenchmarkEvaluationConfiguration(
            require_exact_frame_coverage=False,
            minimum_correspondence_count=1,
        ),
        reason="This explicit override still cannot weaken the benchmark definition.",
    )
    weakened = _planner(definition).plan(
        _experiment(definition, overrides=(weakening_override,))
    )
    assert weakened.status is BenchmarkPlanningStatus.INVALID
    assert "evaluation_override_weakens_definition" in {
        issue.code for issue in weakened.validation.issues
    }

    unknown_override = BenchmarkConfigurationOverride(
        scope=BenchmarkOverrideScope.METRIC,
        target_id="missing-metric",
        configuration=BenchmarkMetricConfiguration(alignment_mode=AlignmentMode.NONE),
        reason="Invalid target for this definition.",
    )
    invalid_plan = _planner(definition).plan(
        _experiment(definition, overrides=(unknown_override,))
    )
    assert invalid_plan.status is BenchmarkPlanningStatus.INVALID
    assert "unknown_metric_override" in {issue.code for issue in invalid_plan.validation.issues}


def test_planner_import_does_not_load_optional_numeric_frameworks():
    repository_root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(repository_root / "src")
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys; import drone3d.benchmarking; "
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