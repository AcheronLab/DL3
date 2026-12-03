"""Generate real interchange ZIP packages for the browser acceptance suite."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "tests"))

from test_api import _image_package_bytes


def write_package(
    path: Path,
    *,
    image_count: int = 1,
    frame_id: str = "frame-1",
    payload: bytes | None = None,
) -> None:
    source = BytesIO(_image_package_bytes(image_count=image_count))
    with ZipFile(source) as source_archive:
        manifest = json.loads(source_archive.read("manifest.json"))
        for index, image in enumerate(manifest["images"], start=1):
            image["metadata"]["frame_id"] = (
                frame_id if image_count == 1 else f"frame-{index}"
            )
            if image_count == 1:
                image["payload_path"] = f"media/{frame_id}.png"
        image_bytes = (
            payload
            if payload is not None
            else source_archive.read("media/frame-1.png")
        )

    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        if image_count == 1:
            archive.writestr(f"media/{frame_id}.png", image_bytes)
        else:
            for index in range(1, image_count + 1):
                archive.writestr(f"media/frame-{index}.png", image_bytes)


def write_synthetic_reconstruction_package(path: Path, *, seed: int = 314159) -> None:
    from drone3d.datasets.synthetic_reconstruction import generate_synthetic_scene, render_synthetic_scene_bytes

    scene = generate_synthetic_scene(seed=seed)
    manifest = {
        "format": "drone3d.dataset",
        "format_version": "1.0",
        "images": [
            {
                "metadata": {
                    "frame_id": "frame-1",
                    "sequence_number": 0,
                    "capture_timestamp": {
                        "source_timestamp": {
                            "value_ns": "1000000000",
                            "clock_domain": "device",
                            "clock_id": "camera-clock",
                            "semantics": "capture",
                        }
                    },
                    "resolution": {"width": 640, "height": 480},
                    "pixel_format": "rgb8",
                    "color_space": "srgb",
                    "channel_layout": "rgb",
                    "camera_id": "camera-synthetic",
                },
                "payload_path": "media/frame-1.png",
            },
            {
                "metadata": {
                    "frame_id": "frame-2",
                    "sequence_number": 1,
                    "capture_timestamp": {
                        "source_timestamp": {
                            "value_ns": "2000000000",
                            "clock_domain": "device",
                            "clock_id": "camera-clock",
                            "semantics": "capture",
                        }
                    },
                    "resolution": {"width": 640, "height": 480},
                    "pixel_format": "rgb8",
                    "color_space": "srgb",
                    "channel_layout": "rgb",
                    "camera_id": "camera-synthetic",
                },
                "payload_path": "media/frame-2.png",
            },
        ],
        "calibrations": [
            {
                "calibration_id": "calibration-synthetic",
                "camera_id": "camera-synthetic",
                "resolution": {"width": 640, "height": 480},
                "intrinsic_matrix": [list(row) for row in scene.camera.intrinsics()],
                "distortion": {"model": "none", "coefficients": []},
                "camera_to_body": {
                    "matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                    "source_frame": "camera_optical",
                    "destination_frame": "drone_body_flu",
                },
                "provenance": "calculated",
            }
        ],
    }
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr("media/frame-1.png", render_synthetic_scene_bytes(scene, 1))
        archive.writestr("media/frame-2.png", render_synthetic_scene_bytes(scene, 2))


def main(output_directory: Path) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    write_package(output_directory / "valid-image.zip")
    write_package(output_directory / "alternate-image.zip", frame_id="alternate-frame")
    write_package(output_directory / "many-images.zip", image_count=502)
    write_synthetic_reconstruction_package(output_directory / "synthetic-reconstruction.zip")
    write_synthetic_reconstruction_package(
        output_directory / "synthetic-reconstruction-rejected.zip",
        seed=161803,
    )
    write_package(
        output_directory / "corrupt-image.zip",
        frame_id="corrupt-frame",
        payload=b"not an image",
    )
    (output_directory / "invalid-package.zip").write_bytes(b"not a zip archive")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
