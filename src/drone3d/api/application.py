"""Hardware-independent FastAPI foundation for DRONE LAB 3.0."""

import os
import platform

from fastapi import FastAPI

from drone3d import __version__

APPLICATION_NAME = "DRONE LAB 3.0"


def create_app() -> FastAPI:
    """Create the minimal application without hardware or GPU dependencies."""

    app = FastAPI(title=APPLICATION_NAME, version=__version__)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {
            "application_name": APPLICATION_NAME,
            "application_version": __version__,
            "status": "ok",
        }

    @app.get("/hardware")
    def hardware() -> dict[str, object]:
        return {
            "detected": {
                "cpu_platform": {
                    "system": platform.system() or "unknown",
                    "release": platform.release() or "unknown",
                    "machine": platform.machine() or "unknown",
                    "processor": platform.processor() or "unknown",
                    "logical_cpu_count": os.cpu_count(),
                    "python_implementation": platform.python_implementation(),
                    "python_version": platform.python_version(),
                },
                "gpu": {
                    "verified_gpu_detected": None,
                    "detection_status": "not_checked",
                    "documented_device": "AMD Radeon RX 5700 XT / gfx1010",
                },
            },
            "supported": {
                "cpu_execution": {
                    "guaranteed_baseline": True,
                    "backend": "cpu",
                },
                "gpu_acceleration": {
                    "optional": True,
                    "guaranteed": False,
                },
            },
            "unverified_or_experimental": {
                "amd_rocm_pytorch": {
                    "verified": False,
                    "status": "not_officially_confirmed_for_gfx1010",
                },
                "cuda": {
                    "verified": False,
                    "status": "unavailable_on_documented_hardware",
                },
                "tensorrt": {
                    "verified": False,
                    "status": "unavailable_on_documented_hardware",
                },
            },
            "limitations": (
                "No GPU scientific, ROCm, CUDA, or TensorRT package is imported "
                "or used for detection. A positively verified GPU device is not claimed."
            ),
        }

    return app


app = create_app()
