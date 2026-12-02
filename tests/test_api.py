from fastapi.testclient import TestClient

from drone3d.api.application import app, create_app


client = TestClient(app)


def test_health_returns_http_200():
    response = client.get("/health")

    assert response.status_code == 200


def test_health_returns_application_identity_and_status():
    response = client.get("/health")

    assert response.json() == {
        "application_name": "DRONE LAB 3.0",
        "application_version": "0.1.0",
        "status": "ok",
    }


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
