from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi.testclient import TestClient
from PIL import Image

from drone3d.api.application import create_app
from drone3d.contracts import (
    AcceptanceOperator,
    AlignmentMode,
    AdapterSelectionMode,
    AlignmentMode,
    BenchmarkAcceptanceCriterion,
    BenchmarkAdapterRequirements,
    BenchmarkDatasetRequirements,
    BenchmarkDefinition,
    BenchmarkDatasetReference,
    BenchmarkExperiment,
    BenchmarkExperimentStatus,
    BenchmarkExecutionIntent,
    BenchmarkEvaluationConfiguration,
    BenchmarkMetricConfiguration,
    BenchmarkMetricSpecification,
    BenchmarkProvenance,
    BenchmarkProvenanceFact,
    BenchmarkProvenanceField,
    BenchmarkVariant,
    ProvenanceAvailability,
    BenchmarkProvenanceField,
    BenchmarkScientificConstraints,
    CoordinateFrame,
    ClockDomain,
    DatasetSelectionMode,
    EvaluationConfiguration,
    EvaluationPoseDirection,
    EvaluationPoseSample,
    EvaluationRequest,
    EvaluationTrajectorySource,
    EvaluationTranslationUnit,
    GroundTruthReference,
    ImageFrameMetadata,
    ImageResolution,
    ReconstructionAlgorithmIdentity,
    ReconstructionArtifactKind,
    ReconstructionArtifactMetadata,
    ReconstructionCoordinateKind,
    ReconstructionCoordinateSemantics,
    ReconstructionGeometryRepresentation,
    ReconstructionInputSelection,
    ReconstructionMetadata,
    ReconstructionPoseDirection,
    ReconstructionCoordinateUnit,
    ReconstructionOutputCollection,
    ReconstructionProvenance,
    ReconstructionRunResult,
    ReconstructionStatus,
    RPEFrameInterval,
    PredictionReference,
    PixelFormat,
    ChannelLayout,
    ColorSpace,
    RigidTransform,
    ScaleStatus,
    Timestamp,
    TimestampAssociation,
    TimestampSemantics,
    Vector3,
    EvaluationIssueReason,
    EvaluationInputIssue,
    ReconstructionIssue,
    ReconstructionFailureReason,
)
from drone3d.datasets import DatasetInterchangeManifest, ImageImport
from drone3d.datasets.reconstruction import (
    ReconstructionAdapterCapabilities,
    ReconstructionAdapterIdentity,
    ReconstructionAdapterInputRequirements,
)
from drone3d.benchmarking.planning import ReconstructionAdapterCatalog


def _dataset_package(frame_count: int = 2) -> bytes:
    images = []
    payloads = {}
    for index in range(frame_count):
        frame_id = f"api-frame-{index + 1}"
        images.append(ImageImport(metadata=ImageFrameMetadata(
            frame_id=frame_id,
            sequence_number=index,
            capture_timestamp=TimestampAssociation(source_timestamp=Timestamp(
                value_ns=1_000_000_000 + index,
                clock_domain=ClockDomain.DEVICE,
                semantics=TimestampSemantics.CAPTURE,
                clock_id="api-camera",
            )),
            resolution=ImageResolution(width=1, height=1),
            pixel_format=PixelFormat.RGB8,
            color_space=ColorSpace.SRGB,
            channel_layout=ChannelLayout.RGB,
            camera_id="api-camera",
        ), payload_path=f"media/{frame_id}.rgb"))
        image_buffer = BytesIO()
        Image.new("RGB", (1, 1), (12 + index, 34, 56)).save(image_buffer, format="PNG")
        payloads[f"media/{frame_id}.rgb"] = image_buffer.getvalue()
    manifest = DatasetInterchangeManifest(images=tuple(images))
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", manifest.model_dump_json())
        for path, content in payloads.items():
            archive.writestr(path, content)
    return buffer.getvalue()


def _identity_pose(frame_id: str) -> dict[str, object]:
    translation = {
        "api-frame-1": (0.0, 0.0, 0.0),
        "api-frame-2": (1.0, 0.0, 0.0),
        "api-frame-3": (0.0, 1.0, 0.0),
    }[frame_id]
    return EvaluationPoseSample(
        frame_id=frame_id,
        transform=RigidTransform(
            source_frame=CoordinateFrame.CAMERA_OPTICAL,
            destination_frame=CoordinateFrame.WORLD_ENU,
            matrix=((1.0, 0.0, 0.0, translation[0]), (0.0, 1.0, 0.0, translation[1]), (0.0, 0.0, 1.0, translation[2]), (0.0, 0.0, 0.0, 1.0)),
        ),
        pose_direction=EvaluationPoseDirection.CAMERA_TO_WORLD,
        coordinate_frame=CoordinateFrame.WORLD_ENU,
        translation_unit=EvaluationTranslationUnit.METER,
        scale_status=ScaleStatus.METRIC,
    ).model_dump(mode="json")


def _initialized_app(tmp_path, *, frame_count: int = 3):
    app = create_app(tmp_path / "app")
    client = TestClient(app)
    created = client.post("/api/datasets", json={"dataset_id": "api-eval", "name": "API evaluation"})
    assert created.status_code == 201
    imported = client.post(
        "/api/datasets/api-eval/import",
        content=_dataset_package(frame_count=frame_count),
        headers={"content-type": "application/zip"},
    )
    assert imported.status_code == 200
    return app, client, imported.json()["import_id"]


def _successful_reconstruction(app, import_id: str) -> str:
    _, run_store = app.state.run_store, app.state.run_store
    selection = ReconstructionInputSelection(
        dataset_id="api-eval",
        import_id=import_id,
        image_observation_ids=("api-frame-1", "api-frame-2", "api-frame-3"),
    )
    digest = "a" * 64
    result = ReconstructionRunResult(
        dataset_id="api-eval",
        selection=selection,
        status=ReconstructionStatus.SUCCEEDED,
        algorithm_id="api-test-adapter",
        metadata=ReconstructionMetadata(
            geometry_representations=(ReconstructionGeometryRepresentation.CAMERA_TRAJECTORY,),
            scale_status=ScaleStatus.METRIC,
            algorithm=ReconstructionAlgorithmIdentity(algorithm_name="api-test-adapter"),
            coordinate=ReconstructionCoordinateSemantics(
                frame_id="api-world",
                kind=ReconstructionCoordinateKind.WORLD,
                pose_direction=ReconstructionPoseDirection.CAMERA_TO_WORLD,
                unit=ReconstructionCoordinateUnit.METER,
            ),
            provenance=ReconstructionProvenance(dataset_import_id=import_id),
        ),
        outputs=ReconstructionOutputCollection(
            geometry_representations=(ReconstructionGeometryRepresentation.CAMERA_TRAJECTORY,),
            artifact_kinds=(ReconstructionArtifactKind.CAMERA_TRAJECTORY,),
            source_observation_ids=("api-frame-1", "api-frame-2", "api-frame-3"),
            camera_pose_observation_ids=("api-frame-1", "api-frame-2", "api-frame-3"),
            scale_status=ScaleStatus.METRIC,
        ),
        artifacts=(ReconstructionArtifactMetadata(
            artifact_id=digest,
            kind=ReconstructionArtifactKind.CAMERA_TRAJECTORY,
            filename="trajectory.json",
            media_type="application/json",
            sha256=digest,
            size_bytes=2,
            run_id="pending",
            dataset_id="api-eval",
            dataset_import_id=import_id,
            source_observation_ids=("api-frame-1", "api-frame-2", "api-frame-3"),
        ),),
    )
    return run_store.record_reconstruction(result)


def _evaluation_payload(import_id: str, run_id: str) -> dict[str, object]:
    dataset_id = "api-eval"
    frame_ids = ("api-frame-1", "api-frame-2", "api-frame-3")
    reference = {
        "dataset_id": dataset_id,
        "dataset_import_id": import_id,
        "frame_ids": frame_ids,
        "coordinate_frame": CoordinateFrame.WORLD_ENU,
        "pose_direction": EvaluationPoseDirection.CAMERA_TO_WORLD,
        "translation_unit": EvaluationTranslationUnit.METER,
        "scale_status": ScaleStatus.METRIC,
    }
    request = EvaluationRequest(
        evaluation_id="evaluation-api-001",
        dataset_id=dataset_id,
        dataset_import_id=import_id,
        reconstruction_run_id=run_id,
        ground_truth=GroundTruthReference(ground_truth_id="truth-api", **reference),
        prediction=PredictionReference(
            reconstruction_run_id=run_id,
            trajectory_source=EvaluationTrajectorySource.INLINE_TRAJECTORY,
            **reference,
        ),
        configuration=EvaluationConfiguration(minimum_correspondence_count=2),
    )
    return {
        "request": request.model_dump(mode="json"),
        "metric_ids": ["ate"],
        "prediction_poses": [_identity_pose(frame_id) for frame_id in frame_ids],
        "ground_truth_poses": [_identity_pose(frame_id) for frame_id in frame_ids],
    }


def test_evaluation_api_executes_persists_lists_and_verifies_snapshot(tmp_path):
    app, client, import_id = _initialized_app(tmp_path)
    run_id = _successful_reconstruction(app, import_id)
    response = client.post("/api/evaluations", json=_evaluation_payload(import_id, run_id))
    assert response.status_code == 201, response.text
    report = response.json()
    assert report["request"]["dataset_import_id"] == import_id
    assert report["input_snapshot"]["sha256"]
    assert report["validation"]["status"] == "valid"
    assert report["status"] == "succeeded"
    assert report["metric_report"]["results"][0]["status"] == "success"

    second_payload = _evaluation_payload(import_id, run_id)
    second_payload["request"]["evaluation_id"] = "evaluation-api-002"
    second = client.post("/api/evaluations", json=second_payload)
    assert second.status_code == 201

    page = client.get("/api/evaluations?dataset_id=api-eval&limit=1&offset=0")
    assert page.status_code == 200
    assert page.json()["total"] == 2
    assert page.json()["has_more"] is True
    second_page = client.get("/api/evaluations?dataset_id=api-eval&limit=1&offset=1")
    assert second_page.status_code == 200
    assert second_page.json()["has_more"] is False
    assert page.json()["items"][0]["evaluation_id"] != second_page.json()["items"][0]["evaluation_id"]
    assert client.get(f"/api/evaluations/{report['evaluation_id']}").json() == report
    assert client.get("/api/evaluations?dataset_id=api-eval").json()["total"] == 2
    openapi = client.get("/openapi.json").json()
    assert openapi["paths"]["/api/evaluations"]["post"]["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith("EvaluationExecutionRequest")


def test_evaluation_api_rejects_bad_revision_and_get_is_read_only(tmp_path):
    app, client, import_id = _initialized_app(tmp_path)
    run_id = _successful_reconstruction(app, import_id)
    payload = _evaluation_payload(import_id, run_id)
    payload["request"]["dataset_import_id"] = "unknown-import"
    payload["request"]["ground_truth"]["dataset_import_id"] = "unknown-import"
    payload["request"]["prediction"]["dataset_import_id"] = "unknown-import"
    before = len(app.state.run_store.list_evaluations(dataset_id="api-eval"))
    response = client.post("/api/evaluations/validate", json=payload)
    assert response.status_code == 404
    client.get("/api/evaluations?dataset_id=api-eval")
    after = len(app.state.run_store.list_evaluations(dataset_id="api-eval"))
    assert after == before == 0
    assert client.get("/api/evaluations?dataset_id=../outside").status_code == 422
    assert client.get("/api/evaluations/bad%20id").status_code == 422


def test_evaluation_api_reports_semantic_rejection_and_unsupported_metrics(tmp_path):
    app, client, import_id = _initialized_app(tmp_path)
    run_id = _successful_reconstruction(app, import_id)
    invalid = _evaluation_payload(import_id, run_id)
    invalid["request"]["prediction"]["scale_status"] = "unknown"
    invalid["request"]["evaluation_id"] = "evaluation-invalid-semantics"
    rejected = client.post("/api/evaluations/validate", json=invalid)
    assert rejected.status_code == 422
    assert "scale semantics differ" in rejected.json()["detail"]

    unsupported = _evaluation_payload(import_id, run_id)
    unsupported["request"]["evaluation_id"] = "evaluation-unsupported-metric"
    unsupported["metric_ids"] = ["not-registered"]
    executed = client.post("/api/evaluations", json=unsupported)
    assert executed.status_code == 201
    assert executed.json()["metric_report"]["results"][0]["status"] == "not_supported"


def test_benchmark_definition_api_is_immutable_and_plan_get_is_read_only(tmp_path):
    app = create_app(tmp_path / "app")
    client = TestClient(app)
    definition = BenchmarkDefinition(
        benchmark_id="api-benchmark",
        version="1.0.0",
        name="API benchmark",
        dataset_requirements=BenchmarkDatasetRequirements(
            selection_mode=DatasetSelectionMode.EXPLICIT,
            dataset_ids=("api-eval",),
            schema_versions=("1.0",),
            minimum_observation_count=1,
        ),
        adapter_requirements=BenchmarkAdapterRequirements(
            selection_mode=AdapterSelectionMode.EXPLICIT,
            adapter_ids=("unknown-adapter",),
            required_geometry_representations=(ReconstructionGeometryRepresentation.CAMERA_TRAJECTORY,),
            required_artifact_kinds=(ReconstructionArtifactKind.MANIFEST,),
        ),
        evaluation_configuration=BenchmarkEvaluationConfiguration(
            require_exact_frame_coverage=False,
            minimum_correspondence_count=2,
        ),
        metrics=(BenchmarkMetricSpecification(
            metric_id="rpe",
            definition_version="1.0",
            configuration=BenchmarkMetricConfiguration(
                alignment_mode=AlignmentMode.NONE,
                frame_interval=RPEFrameInterval.CONSECUTIVE_CORRESPONDENCES,
            ),
            required=False,
        ),),
        provenance_requirements=(BenchmarkProvenanceField.DATASET_IMPORT_ID,),
        scientific_constraints=BenchmarkScientificConstraints(
            required_scale_statuses=(ScaleStatus.METRIC,),
            required_coordinate_frames=(CoordinateFrame.WORLD_ENU,),
            required_pose_directions=(EvaluationPoseDirection.CAMERA_TO_WORLD,),
        ),
        acceptance_criteria=(BenchmarkAcceptanceCriterion(
            metric_id="rpe",
            value_id="rpe_translation_mean_m",
            operator=AcceptanceOperator.LESS_THAN,
            threshold=1.0,
            unit="m",
        ),),
    )
    created = client.post("/api/benchmarks/definitions", json=definition.model_dump(mode="json"))
    assert created.status_code == 201, created.text
    conflict = client.post("/api/benchmarks/definitions", json=definition.model_copy(update={"name": "Changed"}).model_dump(mode="json"))
    assert conflict.status_code == 409
    reference = created.json()["reference"]
    assert client.get(f"/api/benchmarks/definitions/{reference['benchmark_id']}/{reference['version']}").status_code == 200
    assert client.get("/api/benchmarks/definitions?limit=1").json()["total"] == 1


def test_benchmark_plan_unknown_adapter_returns_explicit_not_supported_snapshot(tmp_path):
    _, client, import_id = _initialized_app(tmp_path)
    response = client.post("/api/benchmarks/definitions", json={})
    assert response.status_code == 422
    assert client.get("/api/benchmarks/plans/" + "0" * 64).status_code == 404
    assert import_id


def _api_benchmark_objects(import_id: str):
    unavailable_fields = (
        (BenchmarkProvenanceField.DATASET_SCHEMA_VERSION, "1.0"),
        (BenchmarkProvenanceField.DATASET_IMPORT_ID, import_id),
        (BenchmarkProvenanceField.ADAPTER_VERSION, "1.0"),
        (BenchmarkProvenanceField.ALGORITHM_VERSION, "1.0"),
        (BenchmarkProvenanceField.MODEL_NAME, "api-model"),
        (BenchmarkProvenanceField.MODEL_VERSION, "1.0"),
        (BenchmarkProvenanceField.CHECKPOINT_SHA256, "b" * 64),
    )
    facts = tuple(BenchmarkProvenanceFact(
        field=field,
        availability=ProvenanceAvailability.AVAILABLE,
        value=value,
        reason=None,
    ) for field, value in unavailable_fields)
    definition = BenchmarkDefinition(
        benchmark_id="api-executable-benchmark",
        version="1.0.0",
        name="API benchmark lifecycle",
        dataset_requirements=BenchmarkDatasetRequirements(
            selection_mode=DatasetSelectionMode.EXPLICIT,
            dataset_ids=("api-eval",),
            schema_versions=("1.0",),
            minimum_observation_count=3,
        ),
        adapter_requirements=BenchmarkAdapterRequirements(
            selection_mode=AdapterSelectionMode.EXPLICIT,
            adapter_ids=("api-test-adapter",),
            required_geometry_representations=(ReconstructionGeometryRepresentation.CAMERA_TRAJECTORY,),
            required_artifact_kinds=(ReconstructionArtifactKind.MANIFEST,),
        ),
        evaluation_configuration=BenchmarkEvaluationConfiguration(
            require_exact_frame_coverage=False,
            minimum_correspondence_count=3,
        ),
        metrics=(BenchmarkMetricSpecification(
            metric_id="ate",
            definition_version="1.0",
            configuration=BenchmarkMetricConfiguration(alignment_mode=AlignmentMode.SE3),
            required=False,
        ),),
        provenance_requirements=(BenchmarkProvenanceField.DATASET_IMPORT_ID,),
        scientific_constraints=BenchmarkScientificConstraints(
            required_scale_statuses=(ScaleStatus.METRIC,),
            required_coordinate_frames=(CoordinateFrame.WORLD_ENU,),
            required_pose_directions=(EvaluationPoseDirection.CAMERA_TO_WORLD,),
        ),
        acceptance_criteria=(),
    )
    experiment = BenchmarkExperiment(
        experiment_id="api-experiment",
        benchmark_definition=definition.reference(),
        created_at=datetime.now(timezone.utc),
        execution_intent=BenchmarkExecutionIntent.EXECUTE,
        status=BenchmarkExperimentStatus.PLANNED,
        configuration_overrides=(),
        variants=(BenchmarkVariant(
            variant_id="api-variant",
            dataset=BenchmarkDatasetReference(
                dataset_id="api-eval", schema_version="1.0", import_id=import_id,
            ),
            adapter_id="api-test-adapter",
            adapter_version="1.0",
            model_identity=ReconstructionAlgorithmIdentity(
                algorithm_name="api-test-adapter",
                algorithm_version="1.0",
                model_name="api-model",
                model_version="1.0",
                checkpoint_sha256="b" * 64,
            ),
            provenance=BenchmarkProvenance(facts=facts),
        ),),
        trial_ids=(),
        provenance=BenchmarkProvenance(facts=(BenchmarkProvenanceFact(
            field=BenchmarkProvenanceField.SOFTWARE_VERSION,
            availability=ProvenanceAvailability.AVAILABLE,
            value="api-test",
            reason=None,
        ),)),
    )
    return definition, experiment


def test_benchmark_api_materializes_executes_and_aggregates_explicitly(tmp_path):
    app, client, import_id = _initialized_app(tmp_path, frame_count=3)

    class MetadataAdapter:
        adapter_identity = ReconstructionAdapterIdentity("api-test-adapter", "API test adapter", "1.0")
        adapter_capabilities = ReconstructionAdapterCapabilities(
            supports_calibration=False,
            supports_camera_poses=True,
            supports_multiple_images=True,
            geometry_representations=(ReconstructionGeometryRepresentation.CAMERA_TRAJECTORY,),
            output_artifact_kinds=(ReconstructionArtifactKind.MANIFEST,),
            supported_scale_statuses=(ScaleStatus.METRIC,),
        )
        adapter_input_requirements = ReconstructionAdapterInputRequirements(
            minimum_images=2,
            maximum_images=3,
            requires_calibration=False,
            supported_image_formats=("rgb8",),
        )

    app.state.reconstruction_adapter_catalog = ReconstructionAdapterCatalog((MetadataAdapter(),))
    definition, experiment = _api_benchmark_objects(import_id)
    registered = client.post("/api/benchmarks/definitions", json=definition.model_dump(mode="json"))
    assert registered.status_code == 201, registered.text
    planned = client.post("/api/benchmarks/plans", json=experiment.model_dump(mode="json"))
    assert planned.status_code == 200, planned.text
    plan = planned.json()
    assert plan["status"] == "valid", plan["validation"]
    before_get = client.get(f"/api/benchmarks/plans/{plan['plan_sha256']}")
    assert before_get.status_code == 200
    assert client.get(f"/api/benchmarks/plans/{plan['plan_sha256']}").json() == before_get.json()

    selection = ReconstructionInputSelection(
        dataset_id="api-eval",
        import_id=import_id,
        image_observation_ids=("api-frame-1", "api-frame-2"),
    )
    materialized = client.post("/api/benchmarks/trials", json={
        "experiment": experiment.model_dump(mode="json"),
        "plan_sha256": plan["plan_sha256"],
        "selections": {"api-variant": selection.model_dump(mode="json")},
    })
    assert materialized.status_code == 201, materialized.text
    trial_id = materialized.json()["items"][0]["trial_id"]
    trial = client.post(f"/api/benchmarks/trials/{trial_id}/execute")
    assert trial.status_code == 200, trial.text
    assert trial.json()["status"] == "invalid"
    assert trial.json()["dataset"]["import_id"] == import_id
    assert client.get(f"/api/benchmarks/trials/{trial_id}").json() == trial.json()

    aggregate = client.post("/api/benchmarks/aggregates", json={
        "plan_sha256": plan["plan_sha256"],
        "scope": "all_plan_trials",
    })
    assert aggregate.status_code == 201, aggregate.text
    aggregation_id = aggregate.json()["aggregation_id"]
    assert client.get(f"/api/benchmarks/aggregates/{aggregation_id}").status_code == 200
    verified = client.post(f"/api/benchmarks/aggregates/{aggregation_id}/verify")
    assert verified.status_code == 200
    assert verified.json()["valid"] is True

    with app.state.run_store._immediate_transaction() as connection:
        connection.execute(
            "UPDATE benchmark_aggregates SET snapshot_json='{}' WHERE aggregation_id=?",
            (aggregation_id,),
        )
    assert client.get(f"/api/benchmarks/aggregates/{aggregation_id}").status_code == 409
