"""Repeatable local benchmark for the complete synthetic two-view SFM workflow.

Run with ``poetry run python benchmarks/benchmark_sfm.py --repetitions 7``.
The parent process measures a cold child-process invocation; the child reports
per-stage distributions and steady-state repetitions. Synthetic fixture
rendering is setup, not included in pipeline timing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def percentile(values: list[float], percentile_value: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile_value
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "median_seconds": statistics.median(values),
        "p95_seconds": percentile(values, 0.95),
    }


def cpu_model_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "not exposed by Python"


def run_worker(repetitions: int) -> dict[str, object]:
    import cv2
    import numpy as np
    from drone3d.contracts.calibration import CameraCalibration, DistortionModel, LensDistortion
    from drone3d.contracts.geometry import RigidTransform
    from drone3d.contracts.image import ChannelLayout, ColorSpace, ImageFrameMetadata, ImageResolution, PixelFormat
    from drone3d.contracts.primitives import ClockDomain, CoordinateFrame, DataProvenance, Timestamp, TimestampSemantics
    from drone3d.contracts.reconstruction import ReconstructionImageSource, SelectedImagePair
    from drone3d.contracts.synchronization import TimestampAssociation
    from drone3d.datasets.media import DecodedImage
    from drone3d.datasets.pillow_decoder import PillowImageDecoder
    from drone3d.datasets.sfm import SfmAlgorithm
    from drone3d.datasets.synthetic_reconstruction import generate_synthetic_scene, render_synthetic_scene_bytes

    scene = generate_synthetic_scene(seed=314159)
    payloads = {
        "frame-1": render_synthetic_scene_bytes(scene, 1),
        "frame-2": render_synthetic_scene_bytes(scene, 2),
    }
    calibration = CameraCalibration(
        calibration_id="benchmark-calibration",
        camera_id="benchmark-camera",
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

    def image_metadata(frame_id: str, timestamp: int) -> ImageFrameMetadata:
        return ImageFrameMetadata(
            frame_id=frame_id,
            sequence_number=timestamp,
            capture_timestamp=TimestampAssociation(source_timestamp=Timestamp(
                value_ns=timestamp,
                clock_domain=ClockDomain.DEVICE,
                clock_id="benchmark-clock",
                semantics=TimestampSemantics.CAPTURE,
            )),
            resolution=ImageResolution(width=640, height=480),
            pixel_format=PixelFormat.RGB8,
            color_space=ColorSpace.SRGB,
            channel_layout=ChannelLayout.RGB,
            camera_id="benchmark-camera",
        )

    metadata1 = image_metadata("frame-1", 1_000_000_000)
    metadata2 = image_metadata("frame-2", 2_000_000_000)
    source1 = ReconstructionImageSource(
        dataset_id="benchmark",
        observation_kind="image_frame",
        observation_id="frame-1",
        source_path="media/frame-1.png",
        payload_sha256=hashlib.sha256(payloads["frame-1"]).hexdigest(),
        metadata=metadata1,
    )
    source2 = ReconstructionImageSource(
        dataset_id="benchmark",
        observation_kind="image_frame",
        observation_id="frame-2",
        source_path="media/frame-2.png",
        payload_sha256=hashlib.sha256(payloads["frame-2"]).hexdigest(),
        metadata=metadata2,
    )
    pair = SelectedImagePair(
        first=source1,
        second=source2,
        calibration_observation_id=calibration.calibration_id,
        calibration=calibration,
    )

    class Reader:
        dataset_id = "benchmark"

        def __init__(self, payload_directory: Path):
            payload_directory.mkdir(parents=True, exist_ok=True)
            self.paths = {frame_id: payload_directory / f"{frame_id}.png" for frame_id in payloads}
            self.read_seconds = 0.0
            for frame_id, payload in payloads.items():
                self.paths[frame_id].write_bytes(payload)

        def get_observation(self, kind, observation_id):
            metadata = metadata1 if observation_id == "frame-1" else metadata2
            payload = self.paths[observation_id].read_bytes()
            return SimpleNamespace(
                dataset_id=self.dataset_id,
                kind=kind,
                observation_id=observation_id,
                record=metadata,
                payload=SimpleNamespace(
                    source_path=f"media/{observation_id}.png",
                    sha256=hashlib.sha256(payload).hexdigest(),
                ),
                data=payload,
            )

        def read_payload(self, observation):
            started = time.perf_counter()
            payload = observation.data
            expected = hashlib.sha256(payloads[observation.observation_id]).hexdigest()
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError("benchmark source digest mismatch")
            self.read_seconds += time.perf_counter() - started
            return payload

    class TimedDecoder:
        def __init__(self):
            self.delegate = PillowImageDecoder()
            self.seconds = 0.0

        def decode(self, payload, metadata):
            started = time.perf_counter()
            result = self.delegate.decode(payload, metadata)
            self.seconds += time.perf_counter() - started
            return result

    from drone3d.datasets import sfm as sfm_module

    feature_times: list[float] = []
    geometry_times: list[float] = []
    artifact_times: list[float] = []
    original_features: Callable = sfm_module.detect_and_match
    original_geometry: Callable = sfm_module.run_calibrated_geometry

    def timed_features(*args, **kwargs):
        started = time.perf_counter()
        result = original_features(*args, **kwargs)
        feature_times.append(time.perf_counter() - started)
        return result

    def timed_geometry(*args, **kwargs):
        started = time.perf_counter()
        result = original_geometry(*args, **kwargs)
        geometry_times.append(time.perf_counter() - started)
        return result

    sfm_module.detect_and_match = timed_features
    sfm_module.run_calibrated_geometry = timed_geometry
    decode_times: list[float] = []
    outcomes: list[str] = []
    point_counts: list[int] = []
    feature_counts: list[int] = []
    match_counts: list[int] = []
    totals: list[float] = []
    serialization_times: list[float] = []
    source_read_times: list[float] = []

    try:
        with tempfile.TemporaryDirectory(prefix="drone3d-sfm-benchmark-") as temporary:
            for run_index in range(repetitions):
                decoder = TimedDecoder()
                reader = Reader(Path(temporary) / f"source-{run_index}")
                algorithm = SfmAlgorithm(
                    reader,
                    decoder,
                    artifact_root=Path(temporary) / f"run-{run_index}",
                )
                original_writer = algorithm._write_artifacts

                def timed_writer(**kwargs):
                    started = time.perf_counter()
                    value = original_writer(**kwargs)
                    serialization_times.append(time.perf_counter() - started)
                    return value

                algorithm._write_artifacts = timed_writer
                started = time.perf_counter()
                result = algorithm.run(pair)
                totals.append(time.perf_counter() - started)
                decode_times.append(decoder.seconds)
                source_read_times.append(reader.read_seconds)
                outcomes.append(result.status.value)
                point_counts.append(len(result.points))
                feature_counts.append(result.quality.first_feature_count if result.quality else 0)
                match_counts.append(result.quality.mutual_match_count if result.quality else 0)
    finally:
        sfm_module.detect_and_match = original_features
        sfm_module.run_calibrated_geometry = original_geometry

    return {
        "environment": {
            "os": platform.platform(),
            "cpu_model": cpu_model_name(),
            "logical_cpu_count": os.cpu_count(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "configuration": {
            "seed": 314159,
            "width": 640,
            "height": 480,
            "maximum_features": 1200,
            "ratio_threshold": 0.75,
            "ransac_threshold_px": 1.0,
            "repetitions": repetitions,
        },
        "stages": {
            "source_payload_file_read_and_sha256": summarize(source_read_times),
            "image_decode": summarize(decode_times),
            "orb_detection_and_matching": summarize(feature_times),
            "essential_pose_triangulation_quality": summarize(geometry_times),
            "artifact_serialization_and_persistence": summarize(serialization_times),
            "total_sfm_algorithm": summarize(totals),
        },
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "feature_count_per_image": {
            "median": statistics.median(feature_counts),
            "maximum": max(feature_counts),
        },
        "mutual_match_count": {
            "median": statistics.median(match_counts),
            "maximum": max(match_counts),
        },
        "triangulated_point_count": {
            "median": statistics.median(point_counts),
            "maximum": max(point_counts),
        },
        "success_rate": outcomes.count("succeeded") / len(outcomes),
        "statuses": outcomes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    if args.worker:
        print(json.dumps(run_worker(args.repetitions), sort_keys=True))
        return

    cold_start = time.perf_counter()
    child = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker", "--repetitions", "1"],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    cold_process_seconds = time.perf_counter() - cold_start
    cold_result = json.loads(child.stdout.strip().splitlines()[-1])
    warm_result = run_worker(args.repetitions)
    print(json.dumps({
        "cold_process_wall_seconds": cold_process_seconds,
        "cold_worker_result": cold_result,
        "warm_repeated_result": warm_result,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
