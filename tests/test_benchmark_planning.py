from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import os
import math
import sqlite3
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from drone3d.datasets import (
    DatasetInterchangeManifest,
    DatasetSource,
    ImageImport,
)
from drone3d.benchmarking import (
    BenchmarkAggregationService,
    BenchmarkExecutionError,
    BenchmarkExperimentPlanner,
    BenchmarkPlanRevalidator,
    BenchmarkTrialExecutionService,
    BenchmarkTrialMaterializer,
    CatalogDatasetResolver,
    CatalogReconstructionExecutionFactory,
    ReconstructionAdapterCatalog,
    benchmark_trial_identity,
)
from drone3d.benchmarking.planning import DatasetPlanningResolutionError
from drone3d.contracts import (
    AcceptanceOutcomeStatus,
    AcceptanceSummaryStatus,
    AcceptanceOperator,
    AdapterSelectionMode,
    AlignmentMode,
    BenchmarkAcceptanceCriterion,
    BenchmarkAggregationConfiguration,
    BenchmarkAggregationRequest,
    BenchmarkAggregationScope,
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
    ReconstructionFailureReason,
    ReconstructionGeometryRepresentation,
    RequiredCalibrationCriterion,
    RequiredGeometryCriterion,
    RequiredProvenanceCriterion,
    RequiredScaleCriterion,
    RequiredSuccessfulMetricsCriterion,
    RPEFrameInterval,
    ScaleStatus,
    CoordinateFrame,
    ChannelLayout,
    ClockDomain,
    ColorSpace,
    CameraCalibration,
    DataProvenance,
    DistortionModel,
    LensDistortion,
    RigidTransform,
    EvaluationConfiguration,
    EvaluationInputValidationReport,
    EvaluationPoseDirection,
    EvaluationReport,
    EvaluationReportStatus,
    EvaluationRequest,
    EvaluationRequestStatus,
    EvaluationTrajectorySource,
    EvaluationTranslationUnit,
    GroundTruthReference,
    ImageFrameMetadata,
    ImageResolution,
    MetricAggregateReport,
    MetricResult,
    MetricStatus,
    PixelFormat,
    QuantileValue,
    PredictionReference,
    ReconstructionInputSelection,
    ReconstructionStatus,
    Timestamp,
    TimestampAssociation,
    TimestampSemantics,
    canonical_benchmark_json,
    BenchmarkTrialStatus,
    AggregationComparabilityStatus,
    AggregationStatus,
    FrameCorrespondence,
    FrameCorrespondenceReport,
    MetricAlignment,
    MinimumSuccessfulTrialsCriterion,
    MetricComparabilityMetadata,
    BenchmarkOutputUnit,
    MetricTrialEligibilityStatus,
    TrialAggregationClassification,
    BenchmarkAggregationResult,
    benchmark_aggregation_result_sha256,
    validate_benchmark_trial_transition,
)
from drone3d.api.state import (
    ApplicationResultStore,
    ApplicationStateError,
    BenchmarkAggregationConflictError,
    BenchmarkAggregationIntegrityError,
    BenchmarkDefinitionIntegrityError,
)
from drone3d.datasets import DatasetStore
from drone3d.datasets.models import ObservationKind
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
    package = tmp_path / "package-a"
    package.mkdir()
    (package / "media").mkdir()
    (package / "media" / "frame-a.rgb").write_bytes(b"frame-a-pixels")
    frame = ImageFrameMetadata(
        frame_id="frame-a",
        sequence_number=0,
        capture_timestamp=TimestampAssociation(source_timestamp=Timestamp(
            value_ns=1_000_000_000,
            clock_domain=ClockDomain.DEVICE,
            semantics=TimestampSemantics.CAPTURE,
            clock_id="camera-clock",
        ),),
        resolution=ImageResolution(width=64, height=48),
        pixel_format=PixelFormat.RGB8,
        color_space=ColorSpace.SRGB,
        channel_layout=ChannelLayout.RGB,
        camera_id="camera-a",
    )
    manifest = DatasetInterchangeManifest(
        source=DatasetSource(source_id="capture-a", source_type="local"),
        images=(ImageImport(metadata=frame, payload_path="media/frame-a.rgb"),),
    )
    (package / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
    imported = store.import_package("dataset-a", package)

    resolved = CatalogDatasetResolver(store).resolve_dataset(
        BenchmarkDatasetReference(dataset_id="dataset-a")
    )
    assert resolved.import_id == imported.import_id
    assert resolved.validation_status == "valid"
    assert resolved.image_count == 1

    package_b = tmp_path / "package-b"
    package_b.mkdir()
    (package_b / "media").mkdir()
    (package_b / "media" / "frame-b.rgb").write_bytes(b"frame-b-pixels")
    frame_b = frame.model_copy(update={"frame_id": "frame-b"})
    manifest_b = manifest.model_copy(update={
        "source": DatasetSource(source_id="capture-b", source_type="local"),
        "images": (ImageImport(metadata=frame_b, payload_path="media/frame-b.rgb"),),
    })
    (package_b / "manifest.json").write_text(manifest_b.model_dump_json(), encoding="utf-8")
    imported_b = store.import_package("dataset-a", package_b)
    with pytest.raises(DatasetPlanningResolutionError, match="multiple import revisions"):
        CatalogDatasetResolver(store).resolve_dataset(
            BenchmarkDatasetReference(dataset_id="dataset-a")
        )
    exact = CatalogDatasetResolver(store).resolve_dataset(
        BenchmarkDatasetReference(dataset_id="dataset-a", import_id=imported_b.import_id)
    )
    assert exact.import_id == imported_b.import_id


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


def test_execution_api_exports_trial_lifecycle_and_deterministic_identity():
    plan_digest = "a" * 64
    trial_id, attempt_id = benchmark_trial_identity(plan_digest, "variant-a")

    assert trial_id == benchmark_trial_identity(plan_digest, "variant-a")[0]
    assert attempt_id == f"{trial_id}.attempt-1"
    assert all((
        BenchmarkExecutionError,
        BenchmarkPlanRevalidator,
        BenchmarkTrialExecutionService,
        BenchmarkTrialMaterializer,
        CatalogReconstructionExecutionFactory,
    ))
    validate_benchmark_trial_transition(BenchmarkTrialStatus.PENDING, BenchmarkTrialStatus.RUNNING)
    with pytest.raises(ValueError, match="cannot transition"):
        validate_benchmark_trial_transition(BenchmarkTrialStatus.SUCCEEDED, BenchmarkTrialStatus.RUNNING)


def _materialization_fixture(
    tmp_path,
    *,
    metric_required=False,
    acceptance_criteria=(),
    variant_ids=("variant-a",),
    checkpoint_by_variant=None,
):
    definition = _definition(
        metrics=(BenchmarkMetricSpecification(
            metric_id="rpe",
            definition_version="1.0",
            configuration=BenchmarkMetricConfiguration(
                alignment_mode=AlignmentMode.NONE,
                frame_interval=RPEFrameInterval.CONSECUTIVE_CORRESPONDENCES,
            ),
            required=metric_required,
        ),),
        acceptance_criteria=acceptance_criteria,
    )
    store = ApplicationResultStore(tmp_path / "benchmark-state.sqlite3")
    store.register_benchmark_definition(definition)

    class Reader:
        def __init__(self):
            self.observations = {}
            self.calibration = CameraCalibration(
                calibration_id="calibration-a",
                camera_id="camera-a",
                resolution=ImageResolution(width=64, height=48),
                intrinsic_matrix=((50.0, 0.0, 32.0), (0.0, 50.0, 24.0), (0.0, 0.0, 1.0)),
                distortion=LensDistortion(model=DistortionModel.NONE, coefficients=()),
                camera_to_body=RigidTransform(
                    source_frame=CoordinateFrame.CAMERA_OPTICAL,
                    destination_frame=CoordinateFrame.DRONE_BODY_FLU,
                    matrix=(
                        (1.0, 0.0, 0.0, 0.0),
                        (0.0, 1.0, 0.0, 0.0),
                        (0.0, 0.0, 1.0, 0.0),
                        (0.0, 0.0, 0.0, 1.0),
                    ),
                ),
                provenance=DataProvenance.DIRECTLY_MEASURED,
            )
            for index, frame_id in enumerate(("frame-a", "frame-b")):
                metadata = ImageFrameMetadata(
                    frame_id=frame_id,
                    sequence_number=index,
                    capture_timestamp=TimestampAssociation(source_timestamp=Timestamp(
                        value_ns=index + 1,
                        clock_domain=ClockDomain.DEVICE,
                        semantics=TimestampSemantics.CAPTURE,
                        clock_id="camera-clock",
                    )),
                    resolution=ImageResolution(width=64, height=48),
                    pixel_format=PixelFormat.RGB8,
                    color_space=ColorSpace.SRGB,
                    channel_layout=ChannelLayout.RGB,
                    camera_id="camera-a",
                )
                self.observations[frame_id] = SimpleNamespace(
                    dataset_id="dataset-a",
                    import_id="import-a",
                    observation_id=frame_id,
                    record=metadata,
                    payload=SimpleNamespace(
                        source_path=f"payloads/{frame_id}.png",
                        sha256=("a" if index == 0 else "b") * 64,
                    ),
                )

        def get_observation(self, kind, observation_id):
            if kind is ObservationKind.CAMERA_CALIBRATION:
                assert observation_id == "calibration-a"
                return SimpleNamespace(record=self.calibration)
            assert kind is ObservationKind.IMAGE_FRAME
            return self.observations[observation_id]

    reader = Reader()

    class Resolver(_DatasetResolver):
        def reader_for(self, dataset_id, import_id=None):
            assert dataset_id == "dataset-a"
            assert import_id == "import-a"
            return reader

    resolver = Resolver({"dataset-a": _dataset_snapshot(calibration_count=1)})
    planner = BenchmarkExperimentPlanner(
        definition_registry=store,
        dataset_resolver=resolver,
        adapter_catalog=ReconstructionAdapterCatalog((
            _adapter(supports_calibration=True, requires_calibration=False),
        )),
        metric_engine=MetricEngine(),
    )
    experiment = _experiment(
        definition,
        variants=tuple(
            _variant(
                variant_id=variant_id,
                checkpoint_sha256=(checkpoint_by_variant or {}).get(variant_id, "a" * 64),
            )
            for variant_id in variant_ids
        ),
    ).model_copy(update={
        "execution_intent": BenchmarkExecutionIntent.EXECUTE,
    })
    plan = planner.plan(experiment)
    assert plan.status is BenchmarkPlanningStatus.VALID
    store.record_benchmark_plan(plan)
    selection = ReconstructionInputSelection(
        dataset_id="dataset-a",
        import_id="import-a",
        image_observation_ids=("frame-a", "frame-b"),
        calibration_observation_id="calibration-a",
    )
    materializer = BenchmarkTrialMaterializer(
        state_store=store,
        planner=planner,
        dataset_resolver=resolver,
    )
    return store, experiment, plan, selection, materializer


def test_trial_materialization_persists_exact_sources_and_prevents_duplicates(tmp_path):
    store, experiment, plan, selection, materializer = _materialization_fixture(tmp_path)

    trials = materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection},
    )

    trial = trials[0]
    expected_trial_id, expected_attempt_id = benchmark_trial_identity(
        plan.plan_sha256,
        "variant-a",
    )
    assert trial.trial_id == expected_trial_id
    assert trial.attempt_id == expected_attempt_id
    assert trial.status is BenchmarkTrialStatus.PENDING
    assert trial.evaluation_required is False
    assert tuple(item.observation_id for item in trial.source_references) == selection.image_observation_ids
    assert trial.dataset.import_id == plan.variants[0].resolved_dataset.import_id
    assert store.get_benchmark_trial(trial.trial_id) == trial
    with pytest.raises(ApplicationStateError, match="already exists"):
        materializer.materialize(
            plan.plan_sha256,
            experiment,
            {"variant-a": selection},
        )


def test_interrupted_trial_recovery_distinguishes_pending_and_unknown_and_freezes_terminal(tmp_path):
    store, experiment, plan, selection, materializer = _materialization_fixture(tmp_path)
    trial = materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection},
    )[0]

    running = trial.model_copy(update={
        "status": BenchmarkTrialStatus.RUNNING,
        "started_at": datetime.now(timezone.utc),
    })
    store.update_benchmark_trial(
        trial.trial_id,
        running,
        expected_status=BenchmarkTrialStatus.PENDING,
    )
    recovery = store.recover_interrupted_benchmark_trials()
    recovered = store.get_benchmark_trial(trial.trial_id)

    assert recovery.recoverable_pending_trial_ids == ()
    assert recovery.outcome_unknown_trial_ids == (trial.trial_id,)
    assert recovered.status is BenchmarkTrialStatus.OUTCOME_UNKNOWN
    assert recovered.reconstruction_run_id is None
    with pytest.raises(ApplicationStateError, match="terminal benchmark trials are immutable"):
        store.update_benchmark_trial(
            trial.trial_id,
            recovered.model_copy(update={"status": BenchmarkTrialStatus.RUNNING}),
        )


def test_schema_v6_to_v7_preserves_persisted_trial_records(tmp_path):
    store, experiment, plan, selection, materializer = _materialization_fixture(tmp_path)
    trial = materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection},
    )[0]
    with sqlite3.connect(store.path) as connection:
        stored_trial_json = connection.execute(
            "SELECT trial_json FROM benchmark_trials WHERE trial_id=?",
            (trial.trial_id,),
        ).fetchone()[0]
        connection.execute("DROP TABLE benchmark_aggregates")
        connection.execute("PRAGMA user_version = 6")

    migrated = ApplicationResultStore(store.path)

    assert migrated.get_benchmark_trial(trial.trial_id) == trial
    with sqlite3.connect(store.path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 8
        assert connection.execute(
            "SELECT trial_json FROM benchmark_trials WHERE trial_id=?",
            (trial.trial_id,),
        ).fetchone()[0] == stored_trial_json
        assert connection.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='benchmark_aggregates'"
        ).fetchone()[0] == 1


class _MemoryTrialStore:
    def __init__(self, trial, plan):
        self.trial = trial
        self.plan = plan

    def get_benchmark_trial(self, trial_id):
        return self.trial if trial_id == self.trial.trial_id else None

    def get_benchmark_plan(self, plan_sha256):
        return self.plan if plan_sha256 == self.plan.plan_sha256 else None

    def update_benchmark_trial(self, trial_id, updated, *, expected_status=None):
        if expected_status is not None and self.trial.status is not expected_status:
            raise AssertionError("unexpected trial state during execution")
        self.trial = updated

    def record_evaluation(self, report):
        return report.evaluation_id


def _execute_materialized_trial(
    store,
    plan,
    trial,
    reconstruction_result,
    *,
    evaluation_service=None,
    evaluation_request_factory=None,
):
    memory_store = _MemoryTrialStore(trial, plan)

    class ReconstructionService:
        def execute(self, _selection):
            return "reconstruction-run-a", reconstruction_result

    service = BenchmarkTrialExecutionService(
        state_store=memory_store,
        plan_store=store,
        plan_validator=SimpleNamespace(validate=lambda current_plan: current_plan.validation),
        reconstruction_service_factory=lambda _trial: ReconstructionService(),
        evaluation_service=evaluation_service,
        evaluation_request_factory=evaluation_request_factory or (
            lambda current_trial, run_id, _result: SimpleNamespace(
                dataset_id=current_trial.dataset.dataset_id,
                dataset_import_id=current_trial.dataset.import_id,
                reconstruction_run_id=run_id,
                prediction=SimpleNamespace(dataset_import_id=current_trial.dataset.import_id),
                ground_truth=SimpleNamespace(dataset_import_id=current_trial.dataset.import_id),
            )
        ) if evaluation_service is not None else None,
    )
    return service.execute_trial(trial.trial_id)


def test_trial_materialization_rejects_selection_from_another_import(tmp_path):
    store, experiment, plan, selection, materializer = _materialization_fixture(tmp_path)
    mismatched = selection.model_copy(update={"import_id": "import-b"})

    with pytest.raises(BenchmarkExecutionError) as error:
        materializer.materialize(
            plan.plan_sha256,
            experiment,
            {"variant-a": mismatched},
        )
    assert error.value.code == "selection_import_mismatch"


def test_trial_rejects_evaluation_request_without_exact_dataset_revision(tmp_path):
    store, experiment, plan, selection, materializer = _materialization_fixture(tmp_path)
    trial = materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection},
    )[0]
    succeeded = SimpleNamespace(
        status=ReconstructionStatus.SUCCEEDED,
        issues=(),
        metadata=None,
        artifacts=(),
    )

    class EvaluationService:
        def execute(self, *_args, **_kwargs):
            raise AssertionError("evaluation must not execute without exact revision provenance")

    completed = _execute_materialized_trial(
        store,
        plan,
        trial,
        succeeded,
        evaluation_service=EvaluationService(),
        evaluation_request_factory=lambda current_trial, run_id, _result: SimpleNamespace(
            dataset_id=current_trial.dataset.dataset_id,
            reconstruction_run_id=run_id,
            dataset_import_id=None,
            prediction=SimpleNamespace(dataset_import_id=None),
            ground_truth=SimpleNamespace(dataset_import_id=None),
        ),
    )

    assert completed.status is BenchmarkTrialStatus.INVALID
    assert completed.failures[-1].code == "evaluation_request_identity_mismatch"


def test_execution_reports_reconstruction_only_success_and_preserves_failed_run_reference(tmp_path):
    store, experiment, plan, selection, materializer = _materialization_fixture(tmp_path)
    trial = materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection},
    )[0]
    succeeded = SimpleNamespace(
        status=ReconstructionStatus.SUCCEEDED,
        issues=(),
        metadata=SimpleNamespace(execution_environment=SimpleNamespace(
            backend="cpu",
            dependency_versions={"synthetic-backend": "1.0"},
        )),
        artifacts=(),
    )

    completed = _execute_materialized_trial(store, plan, trial, succeeded)

    assert completed.status is BenchmarkTrialStatus.SUCCEEDED
    assert completed.reconstruction_run_id == "reconstruction-run-a"
    assert completed.evaluation_run_id is None
    assert any(item.code == "evaluation_not_required" for item in completed.warnings)
    execution_facts = {fact.field: fact for fact in completed.execution_provenance.facts}
    assert execution_facts[BenchmarkProvenanceField.BACKEND].value == "cpu"
    assert execution_facts[BenchmarkProvenanceField.DEPENDENCY_VERSIONS].value == (
        '{"synthetic-backend":"1.0"}'
    )

    store, experiment, plan, selection, materializer = _materialization_fixture(tmp_path / "failed")
    trial = materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection},
    )[0]
    failed = SimpleNamespace(
        status=ReconstructionStatus.FAILED,
        issues=(SimpleNamespace(
            reason=ReconstructionFailureReason.POSE_RECOVERY_FAILED,
            message="Synthetic reconstruction failure.",
        ),),
        metadata=None,
        artifacts=(),
    )

    completed = _execute_materialized_trial(store, plan, trial, failed)

    assert completed.status is BenchmarkTrialStatus.FAILED
    assert completed.reconstruction_run_id == "reconstruction-run-a"
    assert completed.failures[0].code == "pose_recovery_failed"


def test_required_evaluation_failure_cannot_report_success(tmp_path):
    store, experiment, plan, selection, materializer = _materialization_fixture(
        tmp_path,
        metric_required=True,
    )
    trial = materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection},
    )[0]
    succeeded = SimpleNamespace(
        status=ReconstructionStatus.SUCCEEDED,
        issues=(),
        metadata=None,
        artifacts=(),
    )

    class FailedEvaluationService:
        def execute(self, *_args, **_kwargs):
            raise RuntimeError("Synthetic metric execution failure.")

    completed = _execute_materialized_trial(
        store,
        plan,
        trial,
        succeeded,
        evaluation_service=FailedEvaluationService(),
    )

    assert completed.status is BenchmarkTrialStatus.FAILED
    assert completed.reconstruction_run_id == "reconstruction-run-a"
    assert completed.evaluation_run_id is None
    assert completed.failures[0].code == "evaluation_execution_or_persistence_failed"


def test_full_trial_captures_successful_evaluation_report_and_metric_configuration(tmp_path):
    store, experiment, plan, selection, materializer = _materialization_fixture(
        tmp_path,
        metric_required=True,
    )
    trial = materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection},
    )[0]
    reconstruction = SimpleNamespace(
        status=ReconstructionStatus.SUCCEEDED,
        issues=(),
        metadata=None,
        artifacts=(),
    )

    class EvaluationService:
        def execute(self, request, *, metric_ids, metric_configuration):
            self.call = (request, tuple(metric_ids), metric_configuration)
            result = MetricResult(
                metric_id="rpe",
                metric_name="Relative Pose Error",
                metric_version="1.0",
                evaluation_id=request.evaluation_id,
                status=MetricStatus.SUCCESS,
                numeric_result={"rpe_translation_mean_m": 0.1},
                output_unit="m",
                valid_sample_count=2,
            )
            return EvaluationReport(
                evaluation_id=request.evaluation_id,
                created_at="2026-12-07T00:00:00+00:00",
                request=request,
                status=EvaluationReportStatus.SUCCEEDED,
                validation=EvaluationInputValidationReport(status=EvaluationRequestStatus.VALID),
                metric_report=MetricAggregateReport(
                    evaluation_id=request.evaluation_id,
                    results=(result,),
                ),
            )

    evaluation_service = EvaluationService()

    def evaluation_request(current_trial, run_id, _result):
        dataset_id = current_trial.dataset.dataset_id
        return EvaluationRequest(
            evaluation_id="evaluation-run-a",
            dataset_id=dataset_id,
            dataset_import_id=current_trial.dataset.import_id,
            reconstruction_run_id=run_id,
            ground_truth=GroundTruthReference(
                ground_truth_id="truth-a",
                dataset_id=dataset_id,
                dataset_import_id=current_trial.dataset.import_id,
                frame_ids=("frame-a", "frame-b"),
                coordinate_frame=CoordinateFrame.WORLD_ENU,
                pose_direction=EvaluationPoseDirection.CAMERA_TO_WORLD,
                translation_unit=EvaluationTranslationUnit.METER,
                scale_status=ScaleStatus.METRIC,
            ),
            prediction=PredictionReference(
                reconstruction_run_id=run_id,
                dataset_id=dataset_id,
                dataset_import_id=current_trial.dataset.import_id,
                frame_ids=("frame-a", "frame-b"),
                trajectory_source=EvaluationTrajectorySource.RECONSTRUCTION_ARTIFACT,
                coordinate_frame=CoordinateFrame.WORLD_ENU,
                pose_direction=EvaluationPoseDirection.CAMERA_TO_WORLD,
                translation_unit=EvaluationTranslationUnit.METER,
                scale_status=ScaleStatus.METRIC,
            ),
            configuration=EvaluationConfiguration(
                require_exact_frame_coverage=True,
                minimum_correspondence_count=2,
            ),
        )

    completed = _execute_materialized_trial(
        store,
        plan,
        trial,
        reconstruction,
        evaluation_service=evaluation_service,
        evaluation_request_factory=evaluation_request,
    )

    request, metric_ids, configuration = evaluation_service.call
    assert completed.status is BenchmarkTrialStatus.SUCCEEDED
    assert completed.reconstruction_run_id == "reconstruction-run-a"
    assert completed.evaluation_run_id == "evaluation-run-a"
    assert completed.evaluation_report_sha256 is not None
    assert metric_ids == ("rpe",)
    assert configuration["rpe"]["alignment"] == "none"
    assert configuration["rpe"]["frame_interval"] == "consecutive_correspondences"
    assert request.reconstruction_run_id == completed.reconstruction_run_id


def _successful_evaluation_report(plan, evaluation_id, reconstruction_run_id, *, frames=("frame-a", "frame-b"), value=1.0):
    dataset_id = plan.variants[0].resolved_dataset.dataset_id
    request = EvaluationRequest(
        evaluation_id=evaluation_id,
        dataset_id=dataset_id,
        dataset_import_id=plan.variants[0].resolved_dataset.import_id,
        reconstruction_run_id=reconstruction_run_id,
        ground_truth=GroundTruthReference(
            ground_truth_id="truth-a",
            dataset_id=dataset_id,
            dataset_import_id=plan.variants[0].resolved_dataset.import_id,
            frame_ids=frames,
            coordinate_frame=CoordinateFrame.WORLD_ENU,
            pose_direction=EvaluationPoseDirection.CAMERA_TO_WORLD,
            translation_unit=EvaluationTranslationUnit.METER,
            scale_status=ScaleStatus.METRIC,
        ),
        prediction=PredictionReference(
            reconstruction_run_id=reconstruction_run_id,
            dataset_id=dataset_id,
            dataset_import_id=plan.variants[0].resolved_dataset.import_id,
            frame_ids=frames,
            trajectory_source=EvaluationTrajectorySource.RECONSTRUCTION_ARTIFACT,
            coordinate_frame=CoordinateFrame.WORLD_ENU,
            pose_direction=EvaluationPoseDirection.CAMERA_TO_WORLD,
            translation_unit=EvaluationTranslationUnit.METER,
            scale_status=ScaleStatus.METRIC,
        ),
        configuration=plan.effective_evaluation_configuration,
    )
    configuration = BenchmarkTrialExecutionService._metric_configuration(
        plan.metrics[0].effective_configuration
    )
    result = MetricResult(
        metric_id="rpe",
        metric_name="Relative Pose Error",
        metric_version="1.0",
        evaluation_id=evaluation_id,
        status=MetricStatus.SUCCESS,
        numeric_result={
            "rpe_translation_mean_m": value,
            "rpe_translation_rmse_m": value,
            "rpe_rotation_mean_deg": value / 2,
            "rpe_rotation_rmse_deg": value / 2,
        },
        output_unit="m_and_deg",
        valid_sample_count=2,
        alignment=MetricAlignment(mode=AlignmentMode.NONE),
        configuration=configuration,
    )
    return EvaluationReport(
        evaluation_id=evaluation_id,
        created_at="2026-12-07T00:00:00+00:00",
        request=request,
        status=EvaluationReportStatus.SUCCEEDED,
        validation=EvaluationInputValidationReport(
            status=EvaluationRequestStatus.VALID,
            correspondence=FrameCorrespondenceReport(correspondences=tuple(
                FrameCorrespondence(
                    frame_id=frame_id,
                    prediction_source_index=index,
                    ground_truth_source_index=index,
                )
                for index, frame_id in enumerate(frames)
            )),
        ),
        metric_report=MetricAggregateReport(evaluation_id=evaluation_id, results=(result,)),
    )


class _AggregationMemoryStore:
    def __init__(self, state_store, plan, trials, values=()):
        self.state_store = state_store
        self.plan = plan
        self.trials = tuple(trials)
        self.reports = {}
        self.reconstructions = {}
        self.aggregates = {}
        for index, trial in enumerate(self.trials):
            if index >= len(values):
                continue
            value = values[index]
            evaluation_id = f"aggregation-evaluation-{index}"
            reconstruction_id = f"aggregation-reconstruction-{index}"
            completed = trial.model_copy(update={
                "status": BenchmarkTrialStatus.SUCCEEDED,
                "started_at": trial.created_at,
                "completed_at": trial.created_at,
                "reconstruction_run_id": reconstruction_id,
                "evaluation_run_id": evaluation_id,
                "evaluation_report_sha256": None,
            })
            report = _successful_evaluation_report(
                plan,
                evaluation_id,
                reconstruction_id,
                value=value,
            )
            completed = completed.model_copy(update={
                "evaluation_report_sha256": sha256(
                    canonical_benchmark_json(report).encode("utf-8")
                ).hexdigest(),
            })
            self.trials = tuple(
                completed if existing.trial_id == trial.trial_id else existing
                for existing in self.trials
            )
            self.reports[evaluation_id] = report
            self.reconstructions[reconstruction_id] = SimpleNamespace(
                status=ReconstructionStatus.SUCCEEDED,
                metadata=SimpleNamespace(
                    scale_status=ScaleStatus.METRIC,
                    geometry_representations=(ReconstructionGeometryRepresentation.CAMERA_TRAJECTORY,),
                ),
            )

    def get_benchmark_plan(self, plan_sha256):
        return self.plan if self.plan.plan_sha256 == plan_sha256 else None

    def resolve_benchmark_definition(self, reference):
        return self.state_store.resolve_benchmark_definition(reference)

    def list_benchmark_trials_for_experiment(self, _experiment_id):
        return self.trials

    def get_evaluation_report(self, evaluation_id):
        return self.reports.get(evaluation_id)

    def get_reconstruction_result(self, run_id):
        return self.reconstructions.get(run_id)

    def record_benchmark_aggregate(self, result):
        previous = self.aggregates.get(result.aggregation_id)
        if previous is not None and previous.result_sha256 != result.result_sha256:
            raise AssertionError("aggregate identity changed its content")
        self.aggregates[result.aggregation_id] = result
        return result.aggregation_id


def test_aggregation_statistics_are_deterministic_and_group_only_compatible_trials(tmp_path):
    store, experiment, plan, selection, materializer = _materialization_fixture(
        tmp_path,
        metric_required=True,
        variant_ids=("variant-a", "variant-b"),
    )
    trials = materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection, "variant-b": selection},
    )
    memory = _AggregationMemoryStore(store, plan, trials, values=(1.0, 3.0))
    service = BenchmarkAggregationService(memory)
    request = BenchmarkAggregationRequest(
        plan_sha256=plan.plan_sha256,
        scope=BenchmarkAggregationScope.ALL_PLAN_TRIALS,
        configuration=BenchmarkAggregationConfiguration(
            quantile_probabilities=(0.25, 0.5, 0.75),
        ),
    )

    result = service.aggregate(request)
    repeated = service.aggregate(request)

    assert result.result_sha256 == repeated.result_sha256
    assert result.aggregation_id == repeated.aggregation_id
    assert result.aggregation_status is AggregationStatus.COMPLETE, [
        (item.status, item.reason) for item in result.metric_eligibility
    ]
    group = result.metric_groups[0]
    assert group.comparability is AggregationComparabilityStatus.DIRECTLY_COMPARABLE
    assert tuple(item.trial_id for item in group.sources) == tuple(sorted(item.trial_id for item in trials))
    translation = next(item for item in group.distributions if item.value_id == "rpe_translation_mean_m")
    assert (translation.count, translation.mean, translation.median, translation.minimum, translation.maximum) == (2, 2.0, 2.0, 1.0, 3.0)
    assert translation.standard_deviation == 1.0
    assert tuple((item.probability, item.value) for item in translation.quantiles) == (
        (0.25, 1.5),
        (0.5, 2.0),
        (0.75, 2.5),
    )


def test_different_model_identities_remain_separate_comparable_subgroups(tmp_path):
    store, experiment, plan, selection, materializer = _materialization_fixture(
        tmp_path,
        metric_required=True,
        variant_ids=("variant-a", "variant-b"),
        checkpoint_by_variant={"variant-b": "b" * 64},
    )
    trials = materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection, "variant-b": selection},
    )
    result = BenchmarkAggregationService(
        _AggregationMemoryStore(store, plan, trials, values=(1.0, 3.0))
    ).aggregate(BenchmarkAggregationRequest(
        plan_sha256=plan.plan_sha256,
        scope=BenchmarkAggregationScope.ALL_PLAN_TRIALS,
    ))

    assert len(result.metric_groups) == 2
    assert all(
        group.comparability is AggregationComparabilityStatus.COMPARABLE_WITHIN_SUBGROUP
        for group in result.metric_groups
    )
    assert all(len(group.sources) == 1 for group in result.metric_groups)
    assert any(
        decision.status is AggregationComparabilityStatus.COMPARABLE_WITHIN_SUBGROUP
        for decision in result.comparability.decisions
    )


def test_aggregation_acceptance_uses_available_evidence_and_keeps_unknown_trials_distinct(tmp_path):
    acceptance = (
        MinimumSuccessfulTrialsCriterion(kind="minimum_successful_trials", minimum=2),
        RequiredSuccessfulMetricsCriterion(kind="required_successful_metrics", metric_ids=("rpe",)),
        BenchmarkAcceptanceCriterion(
            metric_id="rpe",
            value_id="rpe_translation_mean_m",
            operator=AcceptanceOperator.LESS_THAN,
            threshold=2.0,
            unit="m",
        ),
    )
    store, experiment, plan, selection, materializer = _materialization_fixture(
        tmp_path,
        metric_required=True,
        acceptance_criteria=acceptance,
        variant_ids=("variant-a", "variant-b"),
    )
    trials = materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection, "variant-b": selection},
    )
    memory = _AggregationMemoryStore(store, plan, trials, values=(1.0, 3.0))
    result = BenchmarkAggregationService(memory).aggregate(BenchmarkAggregationRequest(
        plan_sha256=plan.plan_sha256,
        scope=BenchmarkAggregationScope.ALL_PLAN_TRIALS,
    ))

    assert result.acceptance_status is AcceptanceSummaryStatus.FAILED
    assert result.acceptance_outcomes[0].status is AcceptanceOutcomeStatus.PASSED
    assert result.acceptance_outcomes[1].status is AcceptanceOutcomeStatus.PASSED
    assert result.acceptance_outcomes[2].status is AcceptanceOutcomeStatus.FAILED

    unknown_trials = tuple(trial.model_copy(update={"status": BenchmarkTrialStatus.OUTCOME_UNKNOWN}) for trial in trials)
    unknown_store = _AggregationMemoryStore(store, plan, unknown_trials)
    unknown_result = BenchmarkAggregationService(unknown_store).aggregate(BenchmarkAggregationRequest(
        plan_sha256=plan.plan_sha256,
        scope=BenchmarkAggregationScope.ALL_PLAN_TRIALS,
    ))
    assert all(item.classification is TrialAggregationClassification.OUTCOME_UNKNOWN for item in unknown_result.trial_eligibility)
    assert all(item.status is MetricTrialEligibilityStatus.INCOMPLETE for item in unknown_result.metric_eligibility)
    assert unknown_result.metric_groups[0].distributions == ()
    assert unknown_result.acceptance_status is AcceptanceSummaryStatus.INDETERMINATE


def test_aggregate_evaluates_coverage_geometry_scale_and_provenance_criteria(tmp_path):
    acceptance = (
        MinimumFrameCoverageCriterion(kind="minimum_frame_coverage", minimum_fraction=1.0),
        RequiredGeometryCriterion(
            kind="required_geometry",
            representations=(ReconstructionGeometryRepresentation.CAMERA_TRAJECTORY,),
        ),
        RequiredScaleCriterion(kind="required_scale_status", statuses=(ScaleStatus.METRIC,)),
        RequiredProvenanceCriterion(
            kind="required_provenance_fields",
            fields=(BenchmarkProvenanceField.CHECKPOINT_SHA256,),
        ),
        RequiredCalibrationCriterion(kind="required_calibration"),
    )
    store, experiment, plan, selection, materializer = _materialization_fixture(
        tmp_path,
        metric_required=True,
        acceptance_criteria=acceptance,
    )
    trial = materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection},
    )[0]
    memory = _AggregationMemoryStore(store, plan, (trial,), values=(2.0,))

    result = BenchmarkAggregationService(memory).aggregate(BenchmarkAggregationRequest(
        plan_sha256=plan.plan_sha256,
        scope=BenchmarkAggregationScope.ALL_PLAN_TRIALS,
    ))

    assert tuple(item.status for item in result.acceptance_outcomes) == (
        AcceptanceOutcomeStatus.PASSED,
        AcceptanceOutcomeStatus.PASSED,
        AcceptanceOutcomeStatus.PASSED,
        AcceptanceOutcomeStatus.PASSED,
        AcceptanceOutcomeStatus.PASSED,
    )


def test_single_observation_statistics_define_zero_deviation_and_configured_quantiles(tmp_path):
    store, experiment, plan, selection, materializer = _materialization_fixture(
        tmp_path,
        metric_required=True,
    )
    trial = materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection},
    )[0]
    result = BenchmarkAggregationService(
        _AggregationMemoryStore(store, plan, (trial,), values=(2.0,))
    ).aggregate(BenchmarkAggregationRequest(
        plan_sha256=plan.plan_sha256,
        scope=BenchmarkAggregationScope.ALL_PLAN_TRIALS,
        configuration=BenchmarkAggregationConfiguration(quantile_probabilities=(0.5,)),
    ))

    translation = next(
        item for item in result.metric_groups[0].distributions
        if item.value_id == "rpe_translation_mean_m"
    )
    assert translation.count == 1
    assert translation.standard_deviation == 0.0
    assert translation.quantiles == (QuantileValue(probability=0.5, value=2.0),)


@pytest.mark.parametrize(
    ("metric_status", "expected_status", "numeric_result"),
    [
        (MetricStatus.PARTIAL, MetricTrialEligibilityStatus.PARTIAL, {"rpe_translation_mean_m": 1.0}),
        (MetricStatus.INVALID_INPUT, MetricTrialEligibilityStatus.INVALID, {}),
        (MetricStatus.NOT_SUPPORTED, MetricTrialEligibilityStatus.UNSUPPORTED, {}),
        (MetricStatus.SUCCESS, MetricTrialEligibilityStatus.INVALID, {"rpe_translation_mean_m": float("nan")}),
    ],
)
def test_incomplete_metric_values_are_never_pooled(
    tmp_path,
    metric_status,
    expected_status,
    numeric_result,
):
    store, experiment, plan, selection, materializer = _materialization_fixture(
        tmp_path,
        metric_required=True,
    )
    trial = materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection},
    )[0]
    memory = _AggregationMemoryStore(store, plan, (trial,), values=(2.0,))
    report = next(iter(memory.reports.values()))
    metric_result = report.metric_report.results[0].model_copy(update={
        "status": metric_status,
        "numeric_result": numeric_result,
    })
    changed_report = report.model_copy(update={
        "metric_report": report.metric_report.model_copy(update={"results": (metric_result,)}),
    })
    memory.reports[report.evaluation_id] = changed_report
    memory.trials = (memory.trials[0].model_copy(update={
        "evaluation_report_sha256": (
            None
            if any(not math.isfinite(value) for value in numeric_result.values())
            else sha256(canonical_benchmark_json(changed_report).encode("utf-8")).hexdigest()
        ),
    }),)

    result = BenchmarkAggregationService(memory).aggregate(BenchmarkAggregationRequest(
        plan_sha256=plan.plan_sha256,
        scope=BenchmarkAggregationScope.ALL_PLAN_TRIALS,
    ))

    assert result.metric_eligibility[0].status is expected_status
    assert result.metric_groups[0].distributions == ()


def test_missing_evaluation_report_is_explicit_and_never_aggregated(tmp_path):
    store, experiment, plan, selection, materializer = _materialization_fixture(
        tmp_path,
        metric_required=True,
    )
    trial = materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection},
    )[0]
    memory = _AggregationMemoryStore(store, plan, (trial,), values=(2.0,))
    memory.reports.clear()

    result = BenchmarkAggregationService(memory).aggregate(BenchmarkAggregationRequest(
        plan_sha256=plan.plan_sha256,
        scope=BenchmarkAggregationScope.ALL_PLAN_TRIALS,
    ))

    assert result.metric_eligibility[0].status is MetricTrialEligibilityStatus.MISSING
    assert result.metric_eligibility[0].reason
    assert result.metric_groups[0].distributions == ()


def test_reconstruction_only_trial_does_not_infer_optional_metric_values(tmp_path):
    store, experiment, plan, selection, materializer = _materialization_fixture(tmp_path)
    trial = materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection},
    )[0]
    memory = _AggregationMemoryStore(store, plan, (trial,))
    completed = trial.model_copy(update={
        "status": BenchmarkTrialStatus.SUCCEEDED,
        "started_at": trial.created_at,
        "completed_at": trial.created_at,
        "reconstruction_run_id": "reconstruction-only-run",
    })
    memory.trials = (completed,)
    memory.reconstructions["reconstruction-only-run"] = SimpleNamespace(
        status=ReconstructionStatus.SUCCEEDED,
        metadata=SimpleNamespace(
            scale_status=ScaleStatus.UNKNOWN,
            geometry_representations=(ReconstructionGeometryRepresentation.CAMERA_TRAJECTORY,),
        ),
    )

    result = BenchmarkAggregationService(memory).aggregate(BenchmarkAggregationRequest(
        plan_sha256=plan.plan_sha256,
        scope=BenchmarkAggregationScope.ALL_PLAN_TRIALS,
    ))

    assert result.trial_eligibility[0].classification is TrialAggregationClassification.SUCCEEDED_ELIGIBLE
    assert result.metric_eligibility[0].status is MetricTrialEligibilityStatus.MISSING
    assert result.metric_groups[0].distributions == ()


def test_partial_evaluation_keeps_trial_incomplete_but_classifies_metrics_individually(tmp_path):
    store, experiment, plan, selection, materializer = _materialization_fixture(
        tmp_path,
        metric_required=True,
        acceptance_criteria=(
            MinimumSuccessfulTrialsCriterion(kind="minimum_successful_trials", minimum=1),
        ),
    )
    trial = materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection},
    )[0]
    memory = _AggregationMemoryStore(store, plan, (trial,), values=(2.0,))
    report = next(iter(memory.reports.values()))
    partial_report = report.model_copy(update={"status": EvaluationReportStatus.PARTIAL})
    memory.reports[report.evaluation_id] = partial_report
    memory.trials = (memory.trials[0].model_copy(update={
        "evaluation_report_sha256": sha256(
            canonical_benchmark_json(partial_report).encode("utf-8")
        ).hexdigest(),
    }),)

    result = BenchmarkAggregationService(memory).aggregate(BenchmarkAggregationRequest(
        plan_sha256=plan.plan_sha256,
        scope=BenchmarkAggregationScope.ALL_PLAN_TRIALS,
    ))

    assert result.trial_eligibility[0].classification is TrialAggregationClassification.INCOMPLETE
    assert result.metric_eligibility[0].status is MetricTrialEligibilityStatus.ELIGIBLE
    assert result.acceptance_outcomes[0].status is AcceptanceOutcomeStatus.INDETERMINATE
    assert result.aggregation_status is AggregationStatus.PARTIAL


@pytest.mark.parametrize(
    ("status", "classification"),
    [
        (BenchmarkTrialStatus.FAILED, TrialAggregationClassification.FAILED),
        (BenchmarkTrialStatus.INVALID, TrialAggregationClassification.INVALID),
        (BenchmarkTrialStatus.CANCELLED, TrialAggregationClassification.CANCELLED),
        (BenchmarkTrialStatus.NOT_SUPPORTED, TrialAggregationClassification.UNSUPPORTED),
        (BenchmarkTrialStatus.OUTCOME_UNKNOWN, TrialAggregationClassification.OUTCOME_UNKNOWN),
    ],
)
def test_non_successful_trial_lifecycles_remain_explicit_exclusions(tmp_path, status, classification):
    store, experiment, plan, selection, materializer = _materialization_fixture(tmp_path)
    trial = materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection},
    )[0].model_copy(update={"status": status})
    memory = _AggregationMemoryStore(store, plan, (trial,))
    memory.trials = (trial,)

    result = BenchmarkAggregationService(memory).aggregate(BenchmarkAggregationRequest(
        plan_sha256=plan.plan_sha256,
        scope=BenchmarkAggregationScope.ALL_PLAN_TRIALS,
    ))

    assert result.trial_eligibility[0].classification is classification
    assert result.trial_eligibility[0].reason
    assert result.metric_eligibility[0].status is MetricTrialEligibilityStatus.INCOMPLETE
    assert result.metric_groups[0].distributions == ()


def test_distribution_statistics_remain_finite_for_large_finite_samples(tmp_path):
    store, experiment, plan, selection, materializer = _materialization_fixture(
        tmp_path,
        metric_required=True,
        variant_ids=("variant-a", "variant-b"),
    )
    trials = materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection, "variant-b": selection},
    )
    result = BenchmarkAggregationService(
        _AggregationMemoryStore(store, plan, trials, values=(1e308, 1e308))
    ).aggregate(BenchmarkAggregationRequest(
        plan_sha256=plan.plan_sha256,
        scope=BenchmarkAggregationScope.ALL_PLAN_TRIALS,
    ))

    translation = next(
        item for item in result.metric_groups[0].distributions
        if item.value_id == "rpe_translation_mean_m"
    )
    assert translation.mean == 1e308
    assert translation.standard_deviation == 0.0
    assert math.isfinite(translation.median)


def test_aggregate_snapshot_tampering_and_missing_snapshot_fail_verification(tmp_path):
    store, experiment, plan, selection, materializer = _materialization_fixture(tmp_path)
    materializer.materialize(plan.plan_sha256, experiment, {"variant-a": selection})
    request = BenchmarkAggregationRequest(
        plan_sha256=plan.plan_sha256,
        scope=BenchmarkAggregationScope.ALL_PLAN_TRIALS,
    )
    result = BenchmarkAggregationService(store).aggregate(request)

    database = store.database_path if hasattr(store, "database_path") else store.path
    with sqlite3.connect(database) as connection:
        row = connection.execute(
            "SELECT snapshot_json, snapshot_sha256 FROM benchmark_aggregates WHERE aggregation_id=?",
            (result.aggregation_id,),
        ).fetchone()
        assert row is not None
        connection.execute(
            "UPDATE benchmark_aggregates SET snapshot_json=? WHERE aggregation_id=?",
            (row[0].replace("snapshot_version", "tampered_snapshot", 1), result.aggregation_id),
        )
    with pytest.raises(BenchmarkAggregationIntegrityError, match="snapshot digest"):
        store.get_benchmark_aggregate(result.aggregation_id)

    with sqlite3.connect(database) as connection:
        connection.execute(
            "UPDATE benchmark_aggregates SET snapshot_json=NULL, snapshot_sha256=NULL WHERE aggregation_id=?",
            (result.aggregation_id,),
        )
    assert store.get_benchmark_aggregate(result.aggregation_id) is not None


def test_empty_aggregate_persists_idempotently_and_rejects_tampered_payload(tmp_path):
    store, experiment, plan, selection, materializer = _materialization_fixture(tmp_path)
    materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection},
    )
    request = BenchmarkAggregationRequest(
        plan_sha256=plan.plan_sha256,
        scope=BenchmarkAggregationScope.ALL_PLAN_TRIALS,
    )
    service = BenchmarkAggregationService(store)

    result = service.aggregate(request)
    repeated = service.aggregate(request)

    assert result.aggregation_status is AggregationStatus.EMPTY
    assert result.acceptance_status is AcceptanceSummaryStatus.NOT_APPLICABLE
    assert result.aggregation_id == repeated.aggregation_id
    assert store.get_benchmark_aggregate(result.aggregation_id) == result
    assert store.list_benchmark_aggregates_for_experiment(plan.experiment_id) == (result,)
    changed_provenance = BenchmarkProvenance(facts=tuple(
        _fact(
            fact.field,
            "different-runtime" if fact.field is BenchmarkProvenanceField.RUNTIME_VERSION else fact.value,
            fact.availability,
            fact.reason,
        )
        for fact in result.provenance.facts
    ))
    changed = result.model_copy(update={"provenance": changed_provenance})
    conflicting = BenchmarkAggregationResult.model_validate({
        **changed.model_dump(mode="python"),
        "result_sha256": benchmark_aggregation_result_sha256(changed),
    })
    with pytest.raises(BenchmarkAggregationConflictError, match="different content"):
        store.record_benchmark_aggregate(conflicting)
    with sqlite3.connect(store.path) as connection:
        connection.execute(
            "UPDATE benchmark_aggregates SET aggregate_json='{}' WHERE aggregation_id=?",
            (result.aggregation_id,),
        )
    with pytest.raises(BenchmarkAggregationIntegrityError, match="payload digest"):
        store.get_benchmark_aggregate(result.aggregation_id)


def test_changed_trial_snapshot_creates_a_distinct_immutable_aggregate(tmp_path):
    store, experiment, plan, selection, materializer = _materialization_fixture(tmp_path)
    trial = materializer.materialize(
        plan.plan_sha256,
        experiment,
        {"variant-a": selection},
    )[0]
    request = BenchmarkAggregationRequest(
        plan_sha256=plan.plan_sha256,
        scope=BenchmarkAggregationScope.ALL_PLAN_TRIALS,
    )
    service = BenchmarkAggregationService(store)
    pending_snapshot = service.aggregate(request)
    running = trial.model_copy(update={
        "status": BenchmarkTrialStatus.RUNNING,
        "started_at": datetime.now(timezone.utc),
    })
    store.update_benchmark_trial(
        trial.trial_id,
        running,
        expected_status=BenchmarkTrialStatus.PENDING,
    )
    store.recover_interrupted_benchmark_trials()

    unknown_snapshot = service.aggregate(request)

    assert unknown_snapshot.aggregation_id != pending_snapshot.aggregation_id
    assert store.list_benchmark_aggregates_for_experiment(plan.experiment_id) == (
        pending_snapshot,
        unknown_snapshot,
    )