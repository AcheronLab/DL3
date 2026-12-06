from io import BytesIO
import sqlite3
from zipfile import ZipFile

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from drone3d.api.application import app, create_app
from drone3d.api.state import ApplicationResultStore
from drone3d.contracts import (
    ChannelLayout,
    ClockDomain,
    ColorSpace,
    ImageFrameMetadata,
    ImageResolution,
    PixelFormat,
    Timestamp,
    TimestampAssociation,
    TimestampSemantics,
    CameraCalibration,
    CoordinateFrame,
    DataProvenance,
    DistortionModel,
    LensDistortion,
    RigidTransform,
)
from drone3d.datasets.interchange import DatasetInterchangeManifest, ImageImport
from drone3d.datasets.synthetic_reconstruction import (
    generate_synthetic_scene,
    render_synthetic_scene_bytes,
)


client = TestClient(app)


def _image_package_bytes(*, image_count: int = 1, image_payload: bytes | None = None) -> bytes:
    image_buffer = BytesIO()
    Image.new("RGB", (2, 2), (25, 100, 220)).save(image_buffer, format="PNG")
    payload = image_payload if image_payload is not None else image_buffer.getvalue()
    frames = [
        ImageFrameMetadata(
            frame_id=f"frame-{index + 1}",
            sequence_number=index,
            capture_timestamp=TimestampAssociation(
                source_timestamp=Timestamp(
                    value_ns=1_000_000_000 + index,
                    clock_domain=ClockDomain.DEVICE,
                    clock_id="camera-clock",
                    semantics=TimestampSemantics.CAPTURE,
                )
            ),
            resolution=ImageResolution(width=2, height=2),
            pixel_format=PixelFormat.RGB8,
            color_space=ColorSpace.SRGB,
            channel_layout=ChannelLayout.RGB,
            camera_id="camera-1",
        )
        for index in range(image_count)
    ]
    manifest = DatasetInterchangeManifest(
        images=tuple(
            ImageImport(
                metadata=frame,
                payload_path=f"media/{frame.frame_id}.png",
            )
            for frame in frames
        )
    )
    archive_buffer = BytesIO()
    with ZipFile(archive_buffer, "w") as archive:
        archive.writestr("manifest.json", manifest.model_dump_json())
        for frame in frames:
            archive.writestr(f"media/{frame.frame_id}.png", payload)
    return archive_buffer.getvalue()


def _synthetic_reconstruction_package_bytes(
    *,
    seed: int = 314159,
    spatially_concentrated: bool = False,
) -> bytes:
    scene = generate_synthetic_scene(seed=seed)
    image_payloads = {
        index: render_synthetic_scene_bytes(scene, index)
        for index in (1, 2)
    }
    if spatially_concentrated:
        import numpy as np

        for index, payload in image_payloads.items():
            with Image.open(BytesIO(payload)) as source_image:
                pixels = np.asarray(source_image.convert("RGB"), dtype=np.uint8).copy()
            fill = np.median(pixels[:250, :350], axis=(0, 1)).astype(np.uint8)
            pixels[250:, :, :] = fill
            pixels[:, 350:, :] = fill
            image_buffer = BytesIO()
            Image.fromarray(pixels).save(image_buffer, format="PNG")
            image_payloads[index] = image_buffer.getvalue()
    frames = tuple(
        ImageFrameMetadata(
            frame_id=f"frame-{index}",
            sequence_number=index - 1,
            capture_timestamp=TimestampAssociation(
                source_timestamp=Timestamp(
                    value_ns=index * 1_000_000_000,
                    clock_domain=ClockDomain.DEVICE,
                    clock_id="camera-synthetic-clock",
                    semantics=TimestampSemantics.CAPTURE,
                )
            ),
            resolution=ImageResolution(width=640, height=480),
            pixel_format=PixelFormat.RGB8,
            color_space=ColorSpace.SRGB,
            channel_layout=ChannelLayout.RGB,
            camera_id="camera-synthetic",
        )
        for index in (1, 2)
    )
    calibration = CameraCalibration(
        calibration_id="calibration-synthetic",
        camera_id="camera-synthetic",
        resolution=ImageResolution(width=640, height=480),
        intrinsic_matrix=scene.camera.intrinsics(),
        distortion=LensDistortion(model=DistortionModel.NONE, coefficients=()),
        camera_to_body=RigidTransform(
            matrix=((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
            source_frame=CoordinateFrame.CAMERA_OPTICAL,
            destination_frame=CoordinateFrame.DRONE_BODY_FLU,
        ),
        provenance=DataProvenance.CALCULATED,
    )
    manifest = DatasetInterchangeManifest(
        images=tuple(
            ImageImport(metadata=frame, payload_path=f"media/{frame.frame_id}.png")
            for frame in frames
        ),
        calibrations=(calibration,),
    )
    archive_buffer = BytesIO()
    with ZipFile(archive_buffer, "w") as archive:
        archive.writestr("manifest.json", manifest.model_dump_json())
        archive.writestr("media/frame-1.png", image_payloads[1])
        archive.writestr("media/frame-2.png", image_payloads[2])
    return archive_buffer.getvalue()


def test_health_returns_http_200():
    response = client.get("/health")

    assert response.status_code == 200


def test_unknown_api_route_remains_a_json_404_with_built_frontend(tmp_path):
    response = TestClient(create_app(tmp_path / "application")).get("/api/not-a-route")

    assert response.status_code == 404
    assert response.json()["detail"] == "unknown API route: /api/not-a-route"


def test_health_returns_application_identity_and_status():
    response = client.get("/health")

    assert response.json() == {
        "application_name": "DRONE LAB 3.0",
        "application_version": "0.1.0",
        "status": "ok",
    }

@pytest.mark.parametrize(
    "body",
    [
        {"name": "   "},
        {"name": "Invalid ID", "dataset_id": "../outside"},
    ],
)
def test_dataset_creation_returns_validation_feedback(body):
    response = client.post("/api/datasets", json=body)

    assert response.status_code == 422


def test_hardware_returns_http_200():
    response = client.get("/hardware")

    assert response.status_code == 200


def test_hardware_identifies_cpu_as_guaranteed_baseline():
    response = client.get("/hardware")

    cpu = response.json()["supported"]["cpu_execution"]
    assert cpu["guaranteed_baseline"] is True
    assert cpu["backend"] == "cpu"


def test_hardware_does_not_claim_verified_cuda_or_rocm_support():
    response = client.get("/hardware")

    data = response.json()
    unverified = data["unverified_or_experimental"]
    assert unverified["amd_rocm_pytorch"]["verified"] is False
    assert unverified["cuda"]["verified"] is False
    assert unverified["tensorrt"]["verified"] is False


def test_hardware_reports_gpu_detection_as_not_checked():
    response = client.get("/hardware")

    gpu = response.json()["detected"]["gpu"]
    assert gpu["verified_gpu_detected"] is None
    assert gpu["detection_status"] == "not_checked"


def test_application_factory_creates_independent_app():
    first_app = create_app()
    second_app = create_app()

    assert first_app is not second_app
    assert first_app.title == "DRONE LAB 3.0"


def test_offline_dataset_import_quality_and_persistent_image_processing(tmp_path):
    storage_root = tmp_path / "application"
    client = TestClient(create_app(storage_root))

    created = client.post(
        "/api/datasets",
        json={"dataset_id": "field-test", "name": "Field test", "description": "offline"},
    )
    assert created.status_code == 201
    dataset_id = created.json()["dataset_id"]

    imported = client.post(
        f"/api/datasets/{dataset_id}/import",
        content=_image_package_bytes(),
        headers={"content-type": "application/zip"},
    )
    assert imported.status_code == 200
    assert imported.json()["added_observations"] == 1

    detail = client.get(f"/api/datasets/{dataset_id}")
    assert detail.status_code == 200
    assert detail.json()["stats"]["observation_counts"] == {"image_frame": 1}

    observations = client.get(f"/api/datasets/{dataset_id}/observations")
    assert observations.status_code == 200
    image_observation = observations.json()["items"][0]
    assert image_observation["record"]["capture_timestamp"]["source_timestamp"]["value_ns"] == "1000000000"

    quality_url = f"/api/datasets/{dataset_id}/quality"
    assert client.get(quality_url).status_code == 404
    assert client.get(f"/api/datasets/{dataset_id}/quality/history").json() == []
    quality = client.post(quality_url)
    assert quality.status_code == 200
    assert quality.json()["observation_counts"]["image_frame"] == 1

    media_url = (
        f"/api/datasets/{dataset_id}/observations/frame-1/media?kind=image_frame"
    )
    media_response = client.get(media_url)
    assert media_response.status_code == 200
    assert media_response.headers["content-type"] == "image/png"

    process_url = (
        f"/api/datasets/{dataset_id}/observations/frame-1/process?kind=image_frame"
    )
    processed = client.post(process_url)
    assert processed.status_code == 200
    assert processed.json()["result"]["status"] == "succeeded"
    assert processed.json()["result"]["pixels_decoded"] is True

    reopened_client = TestClient(create_app(storage_root))
    runs = reopened_client.get(f"/api/datasets/{dataset_id}/runs")
    assert runs.status_code == 200
    assert len(runs.json()) == 1
    assert runs.json()[0]["result"]["source"]["observation_id"] == "frame-1"
    saved_quality = reopened_client.get(
        f"/api/datasets/{dataset_id}/quality/history"
    )
    assert saved_quality.status_code == 200
    assert len(saved_quality.json()) == 1
    assert saved_quality.json()[0]["report"]["observation_counts"]["image_frame"] == 1


def test_dataset_api_surfaces_invalid_zip_and_unknown_observation(tmp_path):
    client = TestClient(create_app(tmp_path / "application"))
    created = client.post("/api/datasets", json={"name": "Empty"})
    dataset_id = created.json()["dataset_id"]

    invalid_import = client.post(
        f"/api/datasets/{dataset_id}/import",
        content=b"not a zip",
        headers={"content-type": "application/zip"},
    )
    assert invalid_import.status_code == 422

    missing = client.post(
        f"/api/datasets/{dataset_id}/observations/missing/process?kind=image_frame"
    )
    assert missing.status_code == 404

    assert client.get(f"/api/datasets/{dataset_id}/runs").json() == []

    client.app.state.dataset_store.delete_dataset(dataset_id, confirm=True)
    deleted_observations = client.get(
        f"/api/datasets/{dataset_id}/observations"
    )
    assert deleted_observations.status_code == 409


def test_import_rejects_archive_path_traversal_without_writing_outside_package(tmp_path):
    storage_root = tmp_path / "application"
    client = TestClient(create_app(storage_root))
    dataset_id = client.post(
        "/api/datasets", json={"name": "Path validation"}
    ).json()["dataset_id"]
    archive_buffer = BytesIO()
    with ZipFile(archive_buffer, "w") as archive:
        archive.writestr("../escaped.txt", "not allowed")

    response = client.post(
        f"/api/datasets/{dataset_id}/import",
        content=archive_buffer.getvalue(),
        headers={"content-type": "application/zip"},
    )

    assert response.status_code == 422
    assert not (tmp_path / "escaped.txt").exists()


def test_observation_pagination_reports_lookahead_correctly(tmp_path):
    client = TestClient(create_app(tmp_path / "application"))
    dataset_id = client.post(
        "/api/datasets", json={"name": "Pagination"}
    ).json()["dataset_id"]
    response = client.post(
        f"/api/datasets/{dataset_id}/import",
        content=_image_package_bytes(image_count=2),
        headers={"content-type": "application/zip"},
    )
    assert response.status_code == 200

    first_page = client.get(
        f"/api/datasets/{dataset_id}/observations?limit=1"
    )
    second_page = client.get(
        f"/api/datasets/{dataset_id}/observations?limit=1&offset=1"
    )

    assert [item["observation_id"] for item in first_page.json()["items"]] == ["frame-1"]
    assert first_page.json()["has_more"] is True
    assert [item["observation_id"] for item in second_page.json()["items"]] == ["frame-2"]
    assert second_page.json()["has_more"] is False


def test_corrupt_image_returns_decode_error_and_persists_failed_run(tmp_path):
    client = TestClient(create_app(tmp_path / "application"))
    dataset_id = client.post(
        "/api/datasets", json={"name": "Corrupt media"}
    ).json()["dataset_id"]
    imported = client.post(
        f"/api/datasets/{dataset_id}/import",
        content=_image_package_bytes(image_payload=b"not an image"),
        headers={"content-type": "application/zip"},
    )
    assert imported.status_code == 200

    preview = client.get(
        f"/api/datasets/{dataset_id}/observations/frame-1/media?kind=image_frame"
    )
    processed = client.post(
        f"/api/datasets/{dataset_id}/observations/frame-1/process?kind=image_frame"
    )

    assert preview.status_code == 415
    assert "corrupt" in preview.json()["detail"]
    assert processed.status_code == 200
    assert processed.json()["result"]["status"] == "failed"
    assert processed.json()["result"]["errors"][0]["code"] == "decode_failure"
    runs = client.get(f"/api/datasets/{dataset_id}/runs").json()
    assert len(runs) == 1
    assert runs[0]["result"]["status"] == "failed"


def test_import_rejects_zip_file_directory_collision(tmp_path):
    client = TestClient(create_app(tmp_path / "application"))
    dataset_id = client.post(
        "/api/datasets", json={"name": "Collision"}
    ).json()["dataset_id"]
    archive_buffer = BytesIO()
    with ZipFile(archive_buffer, "w") as archive:
        archive.writestr("nested", "file")
        archive.writestr("nested/child", "child")

    response = client.post(
        f"/api/datasets/{dataset_id}/import",
        content=archive_buffer.getvalue(),
        headers={"content-type": "application/zip"},
    )

    assert response.status_code == 422
    assert "conflicts with a file" in response.json()["detail"]


def test_application_result_store_adds_quality_history_to_schema_version_one(tmp_path):
    database_path = tmp_path / "application-state.sqlite3"
    connection = sqlite3.connect(database_path)
    connection.execute(
        "CREATE TABLE media_runs ("
        "run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
        "observation_id TEXT NOT NULL, source_payload_sha256 TEXT NOT NULL, "
        "created_at TEXT NOT NULL, result_json TEXT NOT NULL)"
    )
    connection.execute("PRAGMA user_version = 1")
    connection.commit()
    connection.close()

    store = ApplicationResultStore(database_path)

    assert store.list_quality_for_dataset("any-dataset") == []


def test_reconstruction_preflight_and_run_persist_failure_history(tmp_path):
    storage_root = tmp_path / "application"
    client = TestClient(create_app(storage_root))
    dataset_id = client.post(
        "/api/datasets",
        json={"dataset_id": "reconstruction-test", "name": "Reconstruction test"},
    ).json()["dataset_id"]
    assert client.post(
        f"/api/datasets/{dataset_id}/import",
        content=_image_package_bytes(),
        headers={"content-type": "application/zip"},
    ).status_code == 200

    selection = {
        "dataset_id": dataset_id,
        "image_observation_ids": ["frame-1", "frame-missing"],
    }
    preflight = client.post(
        f"/api/datasets/{dataset_id}/reconstruction/preflight",
        json=selection,
    )
    assert preflight.status_code == 200
    assert preflight.json()["status"] == "insufficient_data"
    assert preflight.json()["issues"][0]["reason"] == "missing_image"

    run = client.post(
        f"/api/datasets/{dataset_id}/reconstruction/run",
        json=selection,
    )
    assert run.status_code == 200
    assert run.json()["result"]["status"] == "insufficient_data"

    history = client.get(f"/api/datasets/{dataset_id}/reconstruction/runs")
    assert history.status_code == 200
    assert len(history.json()) == 1
    assert history.json()[0]["result"]["status"] == "insufficient_data"

    reopened = TestClient(create_app(storage_root))
    assert len(reopened.get(
        f"/api/datasets/{dataset_id}/reconstruction/history"
    ).json()) == 1


def test_corrupt_reconstruction_payload_returns_failed_not_insufficient_data(tmp_path):
    storage_root = tmp_path / "application"
    client = TestClient(create_app(storage_root))
    dataset_id = client.post(
        "/api/datasets",
        json={"dataset_id": "corrupt-reconstruction", "name": "Corrupt reconstruction"},
    ).json()["dataset_id"]
    assert client.post(
        f"/api/datasets/{dataset_id}/import",
        content=_image_package_bytes(
            image_count=2,
            image_payload=b"not an image",
        ),
        headers={"content-type": "application/zip"},
    ).status_code == 200

    selection = {
        "dataset_id": dataset_id,
        "image_observation_ids": ["frame-1", "frame-2"],
    }
    preflight = client.post(
        f"/api/datasets/{dataset_id}/reconstruction/preflight",
        json=selection,
    )
    assert preflight.status_code == 200
    assert preflight.json()["status"] == "failed"
    issue_reasons = {issue["reason"] for issue in preflight.json()["issues"]}
    assert "decode_failure" in issue_reasons
    assert "missing_calibration" in issue_reasons

    run = client.post(
        f"/api/datasets/{dataset_id}/reconstruction/run",
        json=selection,
    )
    assert run.status_code == 200
    assert run.json()["result"]["status"] == "failed"
    assert run.json()["result"]["issues"][0]["reason"] == "decode_failure"


def test_successful_reconstruction_artifacts_download_and_reject_failed_runs(tmp_path):
    storage_root = tmp_path / "application"
    client = TestClient(create_app(storage_root))
    dataset_id = client.post(
        "/api/datasets",
        json={"dataset_id": "artifact-test", "name": "Artifact test"},
    ).json()["dataset_id"]

    imported = client.post(
        f"/api/datasets/{dataset_id}/import",
        content=_synthetic_reconstruction_package_bytes(),
        headers={"content-type": "application/zip"},
    )
    assert imported.status_code == 200

    selection = {
        "dataset_id": dataset_id,
        "image_observation_ids": ["frame-1", "frame-2"],
        "calibration_observation_id": "calibration-synthetic",
    }
    preflight = client.post(
        f"/api/datasets/{dataset_id}/reconstruction/preflight",
        json=selection,
    )
    assert preflight.status_code == 200
    assert preflight.json()["status"] == "ready"
    response = client.post(
        f"/api/datasets/{dataset_id}/reconstruction/run",
        json=selection,
    )
    assert response.status_code == 200
    successful_run = response.json()
    assert successful_run["result"]["status"] == "succeeded"
    assert len(successful_run["result"]["artifacts"]) == 2
    quality = successful_run["result"]["quality"]
    assert quality["essential_matrix_inlier_count"] >= quality["geometric_inlier_count"]
    assert quality["pose_support_ratio"] >= 0.60
    assert quality["positive_depth_support_ratio"] >= 0.60
    assert quality["first_inlier_spatial_bin_count"] >= 6
    assert quality["second_inlier_spatial_bin_count"] >= 6
    assert quality["first_inlier_hull_area_ratio"] >= 0.25
    assert quality["second_inlier_hull_area_ratio"] >= 0.25
    metadata = successful_run["result"]["metadata"]
    assert metadata["scale_status"] == "unknown"
    assert metadata["geometry_representations"] == [
        "sparse_point_cloud",
        "camera_trajectory",
    ]
    assert metadata["algorithm"]["algorithm_name"] == "two_view_orb_sfm"
    assert metadata["coordinate"]["kind"] == "local_reconstruction"
    assert metadata["coordinate"]["unit"] == "relative_unknown"
    assert metadata["execution_environment"]["backend"] == "cpu"
    run_id = successful_run["run_id"]
    assert all(artifact["run_id"] == run_id for artifact in successful_run["result"]["artifacts"])
    assert all(artifact["dataset_id"] == dataset_id for artifact in successful_run["result"]["artifacts"])
    saved_runs = client.get(
        f"/api/datasets/{dataset_id}/reconstruction/runs"
    ).json()
    saved_run = next(item for item in saved_runs if item["run_id"] == run_id)
    assert saved_run["status"] == "succeeded"
    assert saved_run["result"]["quality"] == quality
    reopened_client = TestClient(create_app(storage_root))
    reloaded = reopened_client.get(
        f"/api/datasets/{dataset_id}/reconstruction/runs"
    ).json()
    reloaded_run = next(item for item in reloaded if item["run_id"] == run_id)
    assert reloaded_run["result"]["quality"] == quality
    artifact_store = tmp_path / "application" / "reconstruction-artifacts" / dataset_id

    import hashlib
    for artifact in successful_run["result"]["artifacts"]:
        download = client.get(
            f"/api/datasets/{dataset_id}/reconstruction/runs/{run_id}/artifacts/{artifact['sha256']}"
        )
        assert download.status_code == 200
        assert len(download.content) == artifact["size_bytes"]
        assert hashlib.sha256(download.content).hexdigest() == artifact["sha256"]

        stored_path = artifact_store / artifact["sha256"][:2] / artifact["sha256"]
        original_bytes = stored_path.read_bytes()
        if artifact["kind"] == "sparse_point_cloud":
            stored_path.unlink()
            missing = client.get(
                f"/api/datasets/{dataset_id}/reconstruction/runs/{run_id}/artifacts/{artifact['sha256']}"
            )
            assert missing.status_code == 404
            stored_path.write_bytes(original_bytes)
        else:
            stored_path.write_bytes(b"corrupt artifact payload")
            corrupt = client.get(
                f"/api/datasets/{dataset_id}/reconstruction/runs/{run_id}/artifacts/{artifact['sha256']}"
            )
            assert corrupt.status_code == 409
            stored_path.write_bytes(original_bytes)

    traversal = client.get(
        f"/api/datasets/{dataset_id}/reconstruction/runs/{run_id}/artifacts/../{'0' * 64}"
    )
    assert traversal.status_code in {404, 422}

    failed_selection = {
        "dataset_id": dataset_id,
        "image_observation_ids": ["frame-1", "frame-missing"],
    }
    failed_run = client.post(
        f"/api/datasets/{dataset_id}/reconstruction/run",
        json=failed_selection,
    )
    assert failed_run.status_code == 200
    failed = failed_run.json()
    failed_id = failed["run_id"]
    assert failed["result"]["status"] == "insufficient_data"
    assert failed["result"]["artifacts"] == []
    denied = client.get(
        f"/api/datasets/{dataset_id}/reconstruction/runs/{failed_id}/artifacts/{'0' * 64}"
    )
    assert denied.status_code == 409

    missing = client.get(
        f"/api/datasets/{dataset_id}/reconstruction/runs/missing/artifacts/{'0' * 64}"
    )
    assert missing.status_code == 404


def test_unavailable_reconstruction_adapter_is_explicit(tmp_path):
    client = TestClient(create_app(tmp_path / "application"))
    dataset_id = client.post(
        "/api/datasets",
        json={"dataset_id": "adapter-missing", "name": "Missing adapter"},
    ).json()["dataset_id"]
    imported = client.post(
        f"/api/datasets/{dataset_id}/import",
        content=_synthetic_reconstruction_package_bytes(),
        headers={"content-type": "application/zip"},
    )
    assert imported.status_code == 200

    response = client.post(
        f"/api/datasets/{dataset_id}/reconstruction/run",
        json={
            "dataset_id": dataset_id,
            "adapter_id": "not-installed",
            "image_observation_ids": ["frame-1", "frame-2"],
            "calibration_observation_id": "calibration-synthetic",
        },
    )
    assert response.status_code == 200
    run = response.json()
    assert run["result"]["status"] == "not_available"
    assert run["result"]["issues"][0]["reason"] == "algorithm_not_available"


def test_artifact_creation_failure_is_terminal_failed_without_artifacts(tmp_path, monkeypatch):
    client = TestClient(create_app(tmp_path / "application"))
    dataset_id = client.post(
        "/api/datasets",
        json={"dataset_id": "artifact-failure", "name": "Artifact failure"},
    ).json()["dataset_id"]
    imported = client.post(
        f"/api/datasets/{dataset_id}/import",
        content=_synthetic_reconstruction_package_bytes(),
        headers={"content-type": "application/zip"},
    )
    assert imported.status_code == 200

    from drone3d.datasets.sfm import SfmAlgorithm

    def fail_artifacts(self, **kwargs):
        raise OSError("forced artifact creation failure")

    monkeypatch.setattr(SfmAlgorithm, "_write_artifacts", fail_artifacts)
    response = client.post(
        f"/api/datasets/{dataset_id}/reconstruction/run",
        json={
            "dataset_id": dataset_id,
            "image_observation_ids": ["frame-1", "frame-2"],
            "calibration_observation_id": "calibration-synthetic",
        },
    )
    assert response.status_code == 200
    result = response.json()["result"]
    assert result["status"] == "failed"
    assert result["artifacts"] == []
    assert result["points"] == []
    assert result["issues"][0]["reason"] == "artifact_creation_failed"


def test_false_pose_is_quality_rejected_and_diagnostics_survive_sqlite_reload(tmp_path):
    import pytest

    cv2 = pytest.importorskip("cv2")
    cv2.setRNGSeed(123456)
    storage_root = tmp_path / "application"
    client = TestClient(create_app(storage_root))
    dataset_id = client.post(
        "/api/datasets",
        json={"dataset_id": "false-pose", "name": "False pose"},
    ).json()["dataset_id"]
    imported = client.post(
        f"/api/datasets/{dataset_id}/import",
        content=_synthetic_reconstruction_package_bytes(seed=161803),
        headers={"content-type": "application/zip"},
    )
    assert imported.status_code == 200
    selection = {
        "dataset_id": dataset_id,
        "image_observation_ids": ["frame-1", "frame-2"],
        "calibration_observation_id": "calibration-synthetic",
    }

    response = client.post(
        f"/api/datasets/{dataset_id}/reconstruction/run",
        json=selection,
    )
    assert response.status_code == 200
    run = response.json()
    result = run["result"]
    assert result["status"] == "quality_rejected"
    assert run["run_id"]
    assert result["points"] == []
    assert result["artifacts"] == []
    assert result["quality"]["essential_matrix_inlier_count"] == 263
    assert result["quality"]["pose_support_ratio"] == pytest.approx(123 / 263)
    assert result["quality"]["positive_depth_support_ratio"] == pytest.approx(123 / 263)
    assert result["quality"]["first_inlier_spatial_bin_count"] == 10
    assert result["quality"]["second_inlier_spatial_bin_count"] == 10
    assert result["quality"]["first_inlier_hull_area_ratio"] == pytest.approx(0.212, abs=0.001)
    assert result["quality"]["second_inlier_hull_area_ratio"] == pytest.approx(0.219, abs=0.001)
    assert {issue["reason"] for issue in result["issues"]} >= {
        "insufficient_cheirality",
        "degenerate_geometry",
    }

    artifact = client.get(
        f"/api/datasets/{dataset_id}/reconstruction/runs/{run['run_id']}/artifacts/{'0' * 64}"
    )
    assert artifact.status_code == 409

    for api_client in (
        client,
        TestClient(create_app(storage_root)),
    ):
        saved = api_client.get(
            f"/api/datasets/{dataset_id}/reconstruction/runs"
        ).json()
        persisted = next(item for item in saved if item["run_id"] == run["run_id"])
        assert persisted["status"] == "quality_rejected"
        assert persisted["result"]["status"] == "quality_rejected"
        assert persisted["result"]["quality"] == result["quality"]
        assert persisted["result"]["issues"] == result["issues"]
        assert persisted["result"]["artifacts"] == []


def test_spatially_concentrated_reconstruction_is_quality_rejected_at_api(tmp_path):
    import pytest

    cv2 = pytest.importorskip("cv2")
    cv2.setRNGSeed(123456)
    client = TestClient(create_app(tmp_path / "application"))
    dataset_id = client.post(
        "/api/datasets",
        json={"dataset_id": "spatially-concentrated", "name": "Spatially concentrated"},
    ).json()["dataset_id"]
    imported = client.post(
        f"/api/datasets/{dataset_id}/import",
        content=_synthetic_reconstruction_package_bytes(spatially_concentrated=True),
        headers={"content-type": "application/zip"},
    )
    assert imported.status_code == 200

    response = client.post(
        f"/api/datasets/{dataset_id}/reconstruction/run",
        json={
            "dataset_id": dataset_id,
            "image_observation_ids": ["frame-1", "frame-2"],
            "calibration_observation_id": "calibration-synthetic",
        },
    )
    assert response.status_code == 200
    result = response.json()["result"]
    assert result["status"] == "quality_rejected"
    assert result["points"] == []
    assert result["artifacts"] == []
    assert result["quality"]["first_inlier_spatial_bin_count"] < 6
    assert result["quality"]["second_inlier_spatial_bin_count"] < 6
    assert result["quality"]["first_inlier_hull_area_ratio"] < 0.25
    assert result["quality"]["second_inlier_hull_area_ratio"] < 0.25
    assert any(issue["reason"] == "degenerate_geometry" for issue in result["issues"])


def test_reconstruction_artifact_route_rejects_corrupt_payload(tmp_path):
    client = TestClient(create_app(tmp_path / "application"))
    dataset_id = client.post(
        "/api/datasets",
        json={"dataset_id": "corrupt-artifact", "name": "Corrupt artifact"},
    ).json()["dataset_id"]

    artifact_store = tmp_path / "application" / "reconstruction-artifacts" / dataset_id
    artifact_store.mkdir(parents=True)
    digest = "a" * 64
    corrupt_path = artifact_store / digest[:2] / digest
    corrupt_path.parent.mkdir(parents=True)
    corrupt_path.write_bytes(b"tampered")

    missing_run = client.get(
        f"/api/datasets/{dataset_id}/reconstruction/runs/missing-run/artifacts/{digest}"
    )
    assert missing_run.status_code == 404


def test_application_result_store_rejects_unversioned_nonempty_database(tmp_path):
    database_path = tmp_path / "application-state.sqlite3"
    connection = sqlite3.connect(database_path)
    connection.execute("CREATE TABLE unrelated (value TEXT)")
    connection.commit()
    connection.close()

    with pytest.raises(RuntimeError, match="unversioned"):
        ApplicationResultStore(database_path)
