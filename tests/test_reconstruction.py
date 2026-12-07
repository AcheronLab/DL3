import os
import sqlite3
import subprocess
import sys
from types import SimpleNamespace
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from drone3d.api.state import ApplicationResultStore
from drone3d.contracts import (
    ReconstructionAlgorithmIdentity,
    ReconstructionArtifactKind,
    ReconstructionArtifactMetadata,
    ReconstructionCoordinateKind,
    ReconstructionCoordinateSemantics,
    ReconstructionCoordinateUnit,
    ReconstructionExecutionEnvironment,
    ReconstructionFailureReason,
    ReconstructionGeometryRepresentation,
    ReconstructionMetadata,
    ReconstructionInputCollection,
    ReconstructionObservationReference,
    ReconstructionOutputCollection,
    ReconstructionInputSelection,
    ReconstructionIssue,
    ReconstructionPoseDirection,
    ReconstructionProvenance,
    ReconstructionRunResult,
    ReconstructionStatus,
    ScaleStatus,
    validate_reconstruction_transition,
)
from drone3d.datasets.reconstruction import (
    ReconstructionAdapterCapabilities,
    ReconstructionAdapterIdentity,
    ReconstructionAdapterInputRequirements,
    ReconstructionAdapterRequest,
    ReconstructionService,
)
from drone3d.datasets.reconstruction import NotImplementedReconstructionAlgorithm


def test_canonical_reconstruction_metadata_round_trip_and_missing_provenance():
    metadata = ReconstructionMetadata(
        geometry_representations=(
            ReconstructionGeometryRepresentation.SPARSE_POINT_CLOUD,
            ReconstructionGeometryRepresentation.CAMERA_TRAJECTORY,
        ),
        scale_status=ScaleStatus.UNKNOWN,
        algorithm=ReconstructionAlgorithmIdentity(
            algorithm_name="two_view_orb_sfm",
            algorithm_version="numpy=2.2.6;opencv=4.12.0",
            effective_config={"maximum_features": 1200},
        ),
        coordinate=ReconstructionCoordinateSemantics(
            frame_id="dataset:frame-1:local_camera",
            kind=ReconstructionCoordinateKind.LOCAL_RECONSTRUCTION,
            pose_direction=ReconstructionPoseDirection.LOCAL_CAMERA_TRANSFORM,
            unit=ReconstructionCoordinateUnit.RELATIVE_UNKNOWN,
        ),
        execution_environment=ReconstructionExecutionEnvironment(
            runtime_name="cpython",
            runtime_version="3.12.3",
            backend="cpu",
            dependency_versions={"numpy": "2.2.6", "opencv-python-headless": "4.12.0.88"},
        ),
    )

    restored = ReconstructionMetadata.model_validate_json(metadata.model_dump_json())
    assert restored == metadata
    assert restored.provenance is None
    assert restored.algorithm.model_name is None
    assert restored.algorithm.checkpoint_sha256 is None


def test_model_identity_and_sparse_dense_depth_representations_are_explicit():
    model_metadata = ReconstructionMetadata(
        geometry_representations=(
            ReconstructionGeometryRepresentation.DENSE_POINT_CLOUD,
            ReconstructionGeometryRepresentation.DEPTH_MAP,
        ),
        scale_status=ScaleStatus.METRIC,
        algorithm=ReconstructionAlgorithmIdentity(
            algorithm_name="example_learned_adapter",
            model_name="example-model",
            model_version="1",
            checkpoint_sha256="1" * 64,
        ),
        provenance=ReconstructionProvenance(
            dataset_schema_version=1,
            dataset_import_id="import-1",
        ),
    )

    assert model_metadata.scale_status is ScaleStatus.METRIC
    assert model_metadata.algorithm.checkpoint_sha256 == "1" * 64
    assert ReconstructionGeometryRepresentation.DENSE_POINT_CLOUD in model_metadata.geometry_representations
    assert ReconstructionGeometryRepresentation.DEPTH_MAP in model_metadata.geometry_representations


def test_empty_geometry_representations_and_world_relative_units_are_invalid():
    with pytest.raises(ValidationError):
        ReconstructionMetadata(
            geometry_representations=(),
            scale_status=ScaleStatus.UNKNOWN,
            algorithm=ReconstructionAlgorithmIdentity(algorithm_name="adapter"),
        )

    with pytest.raises(ValidationError):
        ReconstructionCoordinateSemantics(
            frame_id="world",
            kind=ReconstructionCoordinateKind.WORLD,
            pose_direction=ReconstructionPoseDirection.LOCAL_CAMERA_TRANSFORM,
            unit=ReconstructionCoordinateUnit.METER,
        )


def test_legacy_persisted_reconstruction_run_has_no_fabricated_metadata():
    selection = ReconstructionInputSelection(
        dataset_id="dataset",
        image_observation_ids=("frame-1", "frame-2"),
    )
    legacy = ReconstructionRunResult(
        dataset_id="dataset",
        selection=selection,
        status=ReconstructionStatus.NOT_IMPLEMENTED,
        algorithm_id="unconfigured",
        issues=(
            ReconstructionIssue(
                reason=ReconstructionFailureReason.ALGORITHM_NOT_CONFIGURED,
                message="No reconstruction algorithm is configured for this run.",
            ),
        ),
    )

    restored = ReconstructionRunResult.model_validate_json(legacy.model_dump_json())
    assert restored.metadata is None


def test_reconstruction_preflight_rejects_revision_mismatch_before_adapter_execution():
    class TrackingAlgorithm:
        algorithm_id = "tracking"
        algorithm_version = "1"
        adapter_identity = ReconstructionAdapterIdentity("tracking", "Tracking")
        adapter_capabilities = ReconstructionAdapterCapabilities()
        adapter_input_requirements = ReconstructionAdapterInputRequirements(
            minimum_images=2,
            maximum_images=2,
            requires_calibration=False,
        )

        def __init__(self):
            self.executed = False

        def execute(self, _request):
            self.executed = True
            raise AssertionError("adapter must not execute for revision mismatch")

    reader = SimpleNamespace(import_id="import-a")
    algorithm = TrackingAlgorithm()
    selection = ReconstructionInputSelection(
        dataset_id="dataset",
        import_id="import-b",
        image_observation_ids=("frame-1", "frame-2"),
    )

    preflight, result = ReconstructionService(reader, algorithm=algorithm).run(selection)

    assert preflight.status.value == "failed"
    assert preflight.issues[0].reason is ReconstructionFailureReason.DATASET_IMPORT_MISMATCH
    assert result.status is ReconstructionStatus.FAILED
    assert algorithm.executed is False


def test_reconstruction_selection_supports_variable_images_but_requires_distinct_ids():
    one_image = ReconstructionInputSelection(
        dataset_id="dataset",
        image_observation_ids=("frame-1",),
    )
    assert one_image.image_observation_ids == ("frame-1",)
    with pytest.raises(ValidationError, match="distinct"):
        ReconstructionInputSelection(
            dataset_id="dataset",
            image_observation_ids=("frame-1", "frame-1"),
        )


def test_generalized_input_collection_accepts_multi_view_observation_references():
    collection = ReconstructionInputCollection(
        dataset_id="dataset",
        import_id="import-a",
        observations=tuple(
            ReconstructionObservationReference(
                dataset_id="dataset",
                import_id="import-a",
                observation_kind="image_frame",
                observation_id=f"frame-{index}",
            )
            for index in range(3)
        ),
    )
    assert len(collection.observations) == 3


def test_generalized_output_declarations_cover_pose_dense_depth_mesh_and_mixed_results():
    representations = (
        ReconstructionGeometryRepresentation.POSE_ONLY,
        ReconstructionGeometryRepresentation.DENSE_POINT_CLOUD,
        ReconstructionGeometryRepresentation.DEPTH_MAP,
        ReconstructionGeometryRepresentation.MESH,
        ReconstructionGeometryRepresentation.CONFIDENCE_MAP,
        ReconstructionGeometryRepresentation.MIXED,
    )
    outputs = ReconstructionOutputCollection(
        geometry_representations=representations,
        artifact_kinds=(
            ReconstructionArtifactKind.POSE_GRAPH,
            ReconstructionArtifactKind.DENSE_POINT_CLOUD,
            ReconstructionArtifactKind.DEPTH_MAP,
            ReconstructionArtifactKind.MESH,
            ReconstructionArtifactKind.CONFIDENCE_MAP,
        ),
        source_observation_ids=("frame-1", "frame-2", "frame-3"),
        camera_pose_observation_ids=("frame-1", "frame-2", "frame-3"),
        scale_status=ScaleStatus.METRIC,
    )
    assert outputs.geometry_representations == representations


def test_generalized_success_result_does_not_require_two_poses_or_sparse_points():
    selection = ReconstructionInputSelection(
        dataset_id="dataset",
        import_id="import-a",
        image_observation_ids=("frame-1", "frame-2", "frame-3"),
    )
    outputs = ReconstructionOutputCollection(
        geometry_representations=(ReconstructionGeometryRepresentation.POSE_ONLY,),
        artifact_kinds=(ReconstructionArtifactKind.POSE_GRAPH,),
        source_observation_ids=("frame-1", "frame-2", "frame-3"),
        camera_pose_observation_ids=("frame-1", "frame-2", "frame-3"),
        scale_status=ScaleStatus.METRIC,
    )
    metadata = ReconstructionMetadata(
        geometry_representations=(ReconstructionGeometryRepresentation.POSE_ONLY,),
        scale_status=ScaleStatus.METRIC,
        algorithm=ReconstructionAlgorithmIdentity(
            algorithm_name="test_pose_adapter",
            algorithm_version="contract-only",
        ),
    )
    artifact = ReconstructionArtifactMetadata(
        artifact_id="pose-graph",
        kind=ReconstructionArtifactKind.POSE_GRAPH,
        filename="poses.json",
        media_type="application/json",
        sha256="a" * 64,
        size_bytes=1,
    )

    result = ReconstructionRunResult(
        dataset_id="dataset",
        selection=selection,
        status=ReconstructionStatus.SUCCEEDED,
        algorithm_id="test_pose_adapter",
        metadata=metadata,
        outputs=outputs,
        artifacts=(artifact,),
    )
    assert result.status is ReconstructionStatus.SUCCEEDED


def test_unconfigured_algorithm_never_returns_success():
    pair = SimpleNamespace(
        first=SimpleNamespace(dataset_id="dataset", observation_id="frame-1"),
        second=SimpleNamespace(dataset_id="dataset", observation_id="frame-2"),
        calibration_observation_id="calibration-1",
    )

    result = NotImplementedReconstructionAlgorithm().run(pair)

    assert result.status is ReconstructionStatus.NOT_IMPLEMENTED
    assert result.algorithm_id == "unconfigured"
    assert result.issues == (
        ReconstructionIssue(
            reason=ReconstructionFailureReason.ALGORITHM_NOT_CONFIGURED,
            message="No reconstruction algorithm is configured for this run.",
        ),
    )


def test_execution_service_persists_terminal_persistence_failure(tmp_path, monkeypatch):
    from drone3d.datasets.reconstruction import ReconstructionExecutionService

    class Store:
        def __init__(self):
            self.results = []
        def record_reconstruction(self, result):
            self.results.append(result)
            return "run-1"
        def update_reconstruction(self, run_id, result):
            self.results.append(result)
            if result.status is ReconstructionStatus.RUNNING:
                return
            raise RuntimeError("forced terminal persistence failure")

    store = Store()
    selection = ReconstructionInputSelection(
        dataset_id="dataset",
        image_observation_ids=("frame-1", "frame-2"),
    )

    class Reader:
        pass

    run_id, result = ReconstructionExecutionService(
        Reader(),
        store,
        adapter_id="not-installed",
        artifact_root=tmp_path,
    ).execute(selection)
    assert run_id == "run-1"
    assert result.status is ReconstructionStatus.FAILED
    assert result.completed_at
    assert result.issues[0].reason is ReconstructionFailureReason.TERMINAL_STATE_PERSISTENCE_FAILED


def test_valid_and_invalid_reconstruction_state_transitions():
    validate_reconstruction_transition(
        ReconstructionStatus.PENDING,
        ReconstructionStatus.RUNNING,
    )
    validate_reconstruction_transition(
        ReconstructionStatus.RUNNING,
        ReconstructionStatus.SUCCEEDED,
    )
    with pytest.raises(ValueError, match="invalid reconstruction state transition"):
        validate_reconstruction_transition(
            ReconstructionStatus.PENDING,
            ReconstructionStatus.SUCCEEDED,
        )
    with pytest.raises(ValueError, match="terminal reconstruction state"):
        validate_reconstruction_transition(
            ReconstructionStatus.SUCCEEDED,
            ReconstructionStatus.FAILED,
        )


def test_running_run_persists_timestamps_and_recovers_as_interrupted(tmp_path):
    database_path = tmp_path / "application-state.sqlite3"
    store = ApplicationResultStore(database_path)
    selection = ReconstructionInputSelection(
        dataset_id="dataset",
        image_observation_ids=("frame-1", "frame-2"),
    )
    pending = ReconstructionRunResult(
        dataset_id="dataset",
        selection=selection,
        status=ReconstructionStatus.PENDING,
        algorithm_id="two_view_orb_sfm",
    )
    run_id = store.record_reconstruction(pending)
    running = pending.model_copy(update={
        "status": ReconstructionStatus.RUNNING,
        "started_at": "2026-12-06T00:00:00+00:00",
    })
    store.update_reconstruction(run_id, running)

    history = store.list_reconstruction_for_dataset("dataset")
    assert history[0]["result"]["status"] == "running"

    with sqlite3.connect(database_path) as connection:
        old_time = (datetime.now(timezone.utc) - timedelta(minutes=20)).isoformat()
        connection.execute(
            "UPDATE reconstruction_runs SET created_at=? WHERE run_id=?",
            (old_time, run_id),
        )

    recovered = store.list_reconstruction_for_dataset("dataset")
    assert recovered[0]["result"]["status"] == "failed"
    assert recovered[0]["result"]["completed_at"]
    assert recovered[0]["result"]["issues"][0]["reason"] == "interrupted_run"


def test_metadata_round_trips_through_sqlite_and_metric_relative_coordinate_is_invalid(tmp_path):
    database_path = tmp_path / "application-state.sqlite3"
    store = ApplicationResultStore(database_path)
    selection = ReconstructionInputSelection(
        dataset_id="dataset",
        image_observation_ids=("frame-1", "frame-2"),
    )
    metadata = ReconstructionMetadata(
        geometry_representations=(ReconstructionGeometryRepresentation.SPARSE_POINT_CLOUD,),
        scale_status=ScaleStatus.UNKNOWN,
        algorithm=ReconstructionAlgorithmIdentity(algorithm_name="classical_adapter"),
    )
    pending = ReconstructionRunResult(
        dataset_id="dataset",
        selection=selection,
        status=ReconstructionStatus.PENDING,
        algorithm_id="classical_adapter",
        metadata=metadata,
    )

    run_id = store.record_reconstruction(pending)
    history = store.list_reconstruction_for_dataset("dataset")
    assert history[0]["run_id"] == run_id
    restored = ReconstructionRunResult.model_validate_json(
        __import__("json").dumps(history[0]["result"])
    )
    assert restored.metadata == metadata

    contradictory = ReconstructionMetadata(
        geometry_representations=(ReconstructionGeometryRepresentation.SPARSE_POINT_CLOUD,),
        scale_status=ScaleStatus.METRIC,
        algorithm=ReconstructionAlgorithmIdentity(algorithm_name="classical_adapter"),
        coordinate=ReconstructionCoordinateSemantics(
            frame_id="local",
            kind=ReconstructionCoordinateKind.LOCAL_RECONSTRUCTION,
            unit=ReconstructionCoordinateUnit.RELATIVE_UNKNOWN,
        ),
    )
    with pytest.raises(ValidationError, match="metric reconstruction metadata"):
        ReconstructionRunResult(
            dataset_id="dataset",
            selection=selection,
            status=ReconstructionStatus.PENDING,
            algorithm_id="classical_adapter",
            metadata=contradictory,
        )


def test_generic_artifact_store_supports_types_hashes_references_and_cleanup(tmp_path):
    from drone3d.datasets.artifacts import ArtifactWriteRequest, ReconstructionArtifactStore

    store = ReconstructionArtifactStore(tmp_path / "artifacts")
    dense = store.persist(
        dataset_id="dataset",
        run_id="run-1",
        source_observation_ids=("frame-1", "frame-2"),
        request=ArtifactWriteRequest(
            kind=ReconstructionArtifactKind.DENSE_POINT_CLOUD,
            filename="dense.bin",
            media_type="application/octet-stream",
            payload=b"dense-payload",
        ),
    )
    depth = store.persist(
        dataset_id="dataset",
        run_id="run-1",
        request=ArtifactWriteRequest(
            kind=ReconstructionArtifactKind.DEPTH_MAP,
            filename="depth.tiff",
            media_type="image/tiff",
            payload=b"depth-payload",
        ),
    )

    assert dense.kind is ReconstructionArtifactKind.DENSE_POINT_CLOUD
    assert dense.media_type == "application/octet-stream"
    assert dense.run_id == "run-1"
    assert dense.source_observation_ids == ("frame-1", "frame-2")
    assert dense.storage_reference == f"dataset/{dense.sha256[:2]}/{dense.sha256}"
    assert store.retrieve(dataset_id="dataset", sha256=dense.sha256) == b"dense-payload"
    assert store.retrieve(dataset_id="dataset", sha256=depth.sha256) == b"depth-payload"

    shared = store.persist(
        dataset_id="dataset",
        run_id="run-2",
        request=ArtifactWriteRequest(
            kind=ReconstructionArtifactKind.DENSE_POINT_CLOUD,
            filename="dense.bin",
            media_type="application/octet-stream",
            payload=b"dense-payload",
        ),
    )
    assert shared.sha256 == dense.sha256

    orphan = store.persist(
        dataset_id="dataset",
        run_id="run-2",
        request=ArtifactWriteRequest(
            kind=ReconstructionArtifactKind.MESH,
            filename="mesh.obj",
            media_type="text/plain",
            payload=b"orphan-payload",
        ),
    )
    removed = store.cleanup_unreferenced(
        dataset_id="dataset",
        referenced_sha256={dense.sha256, depth.sha256},
    )
    assert removed == 1
    with pytest.raises(FileNotFoundError):
        store.retrieve(dataset_id="dataset", sha256=orphan.sha256)


def test_failed_artifact_write_cleans_temporary_and_legacy_metadata_is_compatible(tmp_path, monkeypatch):
    from pathlib import Path
    from drone3d.datasets.artifacts import ArtifactWriteRequest, ReconstructionArtifactStore

    store = ReconstructionArtifactStore(tmp_path / "artifacts")
    original_write_bytes = Path.write_bytes

    def fail_temporary(path, payload):
        if path.suffix == ".tmp":
            raise OSError("forced write failure")
        return original_write_bytes(path, payload)

    monkeypatch.setattr(Path, "write_bytes", fail_temporary)
    with pytest.raises(OSError, match="forced write failure"):
        store.persist(
            dataset_id="dataset",
            request=ArtifactWriteRequest(
                kind=ReconstructionArtifactKind.MANIFEST,
                filename="manifest.json",
                media_type="application/json",
                payload=b"{}",
            ),
        )

    temporary_files = list((tmp_path / "artifacts" / "dataset").glob("**/*.tmp"))
    assert temporary_files == []

    legacy = ReconstructionArtifactMetadata.model_validate_json(
        '{"artifact_id":"legacy","kind":"manifest","filename":"manifest.json",'
        '"media_type":"application/json","sha256":"' + "1" * 64 + '","size_bytes":2}'
    )
    assert legacy.run_id is None
    assert legacy.dataset_id is None
    assert legacy.source_observation_ids == ()


def test_artifact_store_integrity_size_and_symlink_safety(tmp_path):
    from drone3d.datasets.artifacts import ArtifactWriteRequest, ReconstructionArtifactStore

    store = ReconstructionArtifactStore(tmp_path / "artifacts")
    artifact = store.persist(
        dataset_id="dataset",
        request=ArtifactWriteRequest(
            kind=ReconstructionArtifactKind.CONFIDENCE_MAP,
            filename="confidence.bin",
            media_type="application/octet-stream",
            payload=b"confidence",
        ),
    )
    assert artifact.size_bytes == len(b"confidence")

    path = store.path_for(dataset_id="dataset", sha256=artifact.sha256)
    path.write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="integrity verification"):
        store.retrieve(dataset_id="dataset", sha256=artifact.sha256)


def test_artifact_store_rejects_traversal_absolute_paths_and_symlinks(tmp_path):
    from drone3d.datasets.artifacts import (
        ArtifactIntegrityError,
        ArtifactWriteRequest,
        ReconstructionArtifactStore,
        UnsafeArtifactPathError,
    )

    store = ReconstructionArtifactStore(tmp_path / "artifacts")
    with pytest.raises(UnsafeArtifactPathError):
        store.persist(
            dataset_id="../outside",
            request=ArtifactWriteRequest(
                kind=ReconstructionArtifactKind.MANIFEST,
                filename="manifest.json",
                media_type="application/json",
                payload=b"{}",
            ),
        )
    with pytest.raises(ArtifactIntegrityError):
        store.path_for(dataset_id="dataset", sha256="/" * 64)

    artifact = store.persist(
        dataset_id="dataset",
        request=ArtifactWriteRequest(
            kind=ReconstructionArtifactKind.MANIFEST,
            filename="manifest.json",
            media_type="application/json",
            payload=b"{}",
        ),
    )
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside")
    path = store.path_for(dataset_id="dataset", sha256=artifact.sha256)
    path.unlink()
    path.symlink_to(outside)
    with pytest.raises(UnsafeArtifactPathError):
        store.retrieve(dataset_id="dataset", sha256=artifact.sha256)


def test_artifact_store_rejects_missing_and_wrong_size(tmp_path):
    from drone3d.datasets.artifacts import ArtifactIntegrityError, ArtifactWriteRequest, ReconstructionArtifactStore

    store = ReconstructionArtifactStore(tmp_path / "artifacts")
    artifact = store.persist(
        dataset_id="dataset",
        request=ArtifactWriteRequest(
            kind=ReconstructionArtifactKind.DEPTH_MAP,
            filename="depth.bin",
            media_type="application/octet-stream",
            payload=b"depth",
        ),
    )
    with pytest.raises(FileNotFoundError):
        store.retrieve(dataset_id="missing", sha256=artifact.sha256)
    with pytest.raises(ArtifactIntegrityError, match="size verification"):
        store.retrieve(dataset_id="dataset", sha256=artifact.sha256, expected_size_bytes=99)


def test_shared_storage_import_does_not_load_numpy_or_opencv():
    repository_root = os.path.dirname(os.path.dirname(__file__))
    source_root = os.path.join(repository_root, "src")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = source_root
    completed = subprocess.run(
        [sys.executable, "-B", "-c", "import sys; import drone3d.datasets.artifacts; assert 'numpy' not in sys.modules; assert 'cv2' not in sys.modules"],
        cwd=repository_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_lightweight_adapter_profile_is_represented_without_orb_fields():
    identity = ReconstructionAdapterIdentity(
        adapter_id="pose_only_example",
        name="Pose-only example",
        version="test",
    )
    capabilities = ReconstructionAdapterCapabilities(
        supports_calibration=False,
        supports_sparse_geometry=False,
        supports_dense_geometry=False,
        supports_depth_maps=False,
        supports_camera_poses=True,
        supports_multiple_images=True,
        geometry_representations=(ReconstructionGeometryRepresentation.CAMERA_TRAJECTORY,),
    )
    requirements = ReconstructionAdapterInputRequirements(
        minimum_images=3,
        maximum_images=12,
        requires_calibration=False,
        supported_image_formats=("rgb8",),
    )

    assert identity.adapter_id == "pose_only_example"
    assert capabilities.supports_camera_poses
    assert not capabilities.supports_sparse_geometry
    assert requirements.minimum_images == 3
    assert requirements.maximum_images == 12


def test_shared_reconstruction_import_does_not_load_optional_numpy_or_opencv():
    repository_root = os.path.dirname(os.path.dirname(__file__))
    source_root = os.path.join(repository_root, "src")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = source_root
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys; import drone3d.datasets.reconstruction; "
            "assert 'numpy' not in sys.modules; assert 'cv2' not in sys.modules",
        ],
        cwd=repository_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_normal_application_import_does_not_load_optional_numpy_or_opencv():
    repository_root = os.path.dirname(os.path.dirname(__file__))
    source_root = os.path.join(repository_root, "src")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = source_root
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys; import drone3d.api.application; "
            "assert 'numpy' not in sys.modules; assert 'cv2' not in sys.modules",
        ],
        cwd=repository_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_reconstruction_run_migrates_application_schema_v2_and_persists(tmp_path):
    database_path = tmp_path / "application-state.sqlite3"
    connection = sqlite3.connect(database_path)
    connection.execute(
        "CREATE TABLE media_runs ("
        "run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
        "observation_id TEXT NOT NULL, source_payload_sha256 TEXT NOT NULL, "
        "created_at TEXT NOT NULL, result_json TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE TABLE quality_reports ("
        "report_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
        "profile TEXT NOT NULL, created_at TEXT NOT NULL, report_json TEXT NOT NULL)"
    )
    connection.execute("PRAGMA user_version = 2")
    connection.commit()
    connection.close()
    store = ApplicationResultStore(database_path)
    selection = ReconstructionInputSelection(
        dataset_id="dataset",
        image_observation_ids=("frame-1", "frame-2"),
    )
    result = ReconstructionRunResult(
        dataset_id="dataset",
        selection=selection,
        status=ReconstructionStatus.NOT_IMPLEMENTED,
        algorithm_id="unconfigured",
        issues=(
            ReconstructionIssue(
                reason=ReconstructionFailureReason.ALGORITHM_NOT_CONFIGURED,
                message="No reconstruction algorithm is configured for this run.",
            ),
        ),
    )

    run_id = store.record_reconstruction(result)
    history = store.list_reconstruction_for_dataset("dataset")

    assert run_id
    assert len(history) == 1
    assert history[0]["status"] == "not_implemented"
    assert history[0]["algorithm_id"] == "unconfigured"
    assert history[0]["result"]["status"] == "not_implemented"

    connection = sqlite3.connect(database_path)
    assert connection.execute("PRAGMA user_version").fetchone()[0] == 8
    connection.close()


def test_stale_pending_reconstruction_is_recovered_as_interrupted_failure(tmp_path):
    database_path = tmp_path / "application-state.sqlite3"
    store = ApplicationResultStore(database_path)
    selection = ReconstructionInputSelection(
        dataset_id="dataset",
        image_observation_ids=("frame-1", "frame-2"),
    )
    pending = ReconstructionRunResult(
        dataset_id="dataset",
        selection=selection,
        status=ReconstructionStatus.PENDING,
        algorithm_id="two_view_orb_sfm",
    )
    run_id = store.record_reconstruction(pending)
    with sqlite3.connect(database_path) as connection:
        old_time = (datetime.now(timezone.utc) - timedelta(minutes=20)).isoformat()
        connection.execute(
            "UPDATE reconstruction_runs SET created_at=? WHERE run_id=?",
            (old_time, run_id),
        )

    history = store.list_reconstruction_for_dataset("dataset")
    assert history[0]["status"] == "failed"
    assert history[0]["result"]["issues"][0]["reason"] == "interrupted_run"
