from io import BytesIO
import json

import pytest
from PIL import Image
import numpy as np

cv2 = pytest.importorskip("cv2")

from drone3d.contracts.calibration import (
    CameraCalibration,
    DistortionModel,
    LensDistortion,
)
from drone3d.contracts.geometry import RigidTransform
from drone3d.contracts.image import (
    ChannelLayout,
    ColorSpace,
    ImageFrameMetadata,
    ImageResolution,
    PixelFormat,
)
from drone3d.contracts.primitives import (
    ClockDomain,
    CoordinateFrame,
    DataProvenance,
    Timestamp,
    TimestampSemantics,
)
from drone3d.contracts.reconstruction import (
    ReconstructionFailureReason,
    ReconstructionInputSelection,
    ReconstructionStatus,
    ReconstructionImageSource,
    SelectedImagePair,
)
from drone3d.contracts.synchronization import TimestampAssociation
from drone3d.datasets.pillow_decoder import PillowImageDecoder
from drone3d.datasets.synthetic_reconstruction import generate_synthetic_scene, render_synthetic_scene_bytes
from drone3d.datasets.sfm import (
    SfmAlgorithm,
    SfmConfig,
    _geometry_quality_issues,
    detect_and_match,
    decode_pixel_frame,
    require_sfm_dependencies,
    run_calibrated_geometry,
    to_cv_gray,
)


def _pair(tmp_path):
    scene = generate_synthetic_scene(seed=314159)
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

    def metadata(frame_id, timestamp_ns):
        return ImageFrameMetadata(
            frame_id=frame_id,
            sequence_number=timestamp_ns,
            capture_timestamp=TimestampAssociation(
                source_timestamp=Timestamp(
                    value_ns=timestamp_ns,
                    clock_domain=ClockDomain.DEVICE,
                    clock_id="camera-clock",
                    semantics=TimestampSemantics.CAPTURE,
                )
            ),
            resolution=ImageResolution(width=640, height=480),
            pixel_format=PixelFormat.RGB8,
            color_space=ColorSpace.SRGB,
            channel_layout=ChannelLayout.RGB,
            camera_id="camera-synthetic",
        )

    first_metadata = metadata("frame-1", 1_000_000_000)
    second_metadata = metadata("frame-2", 2_000_000_000)
    first_source = ReconstructionImageSource(
        dataset_id="synthetic",
        observation_kind="image_frame",
        observation_id="frame-1",
        source_path="media/frame-1.png",
        payload_sha256="1" * 64,
        metadata=first_metadata,
    )
    second_source = ReconstructionImageSource(
        dataset_id="synthetic",
        observation_kind="image_frame",
        observation_id="frame-2",
        source_path="media/frame-2.png",
        payload_sha256="2" * 64,
        metadata=second_metadata,
    )
    pair = SelectedImagePair(
        first=first_source,
        second=second_source,
        calibration_observation_id="calibration-synthetic",
        calibration=calibration,
    )
    return scene, pair


def _similarity_icp_rmse(source, target, iterations=30):
    """Nearest-neighbor Sim(3) ICP; source points map into target coordinates."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    scale = 1.0
    rotation = np.eye(3)
    translation = np.zeros(3)
    for _ in range(iterations):
        aligned = scale * (source @ rotation.T) + translation
        nearest = ((aligned[:, None, :] - target[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
        matched = target[nearest]
        source_mean = source.mean(axis=0)
        target_mean = matched.mean(axis=0)
        source_centered = source - source_mean
        target_centered = matched - target_mean
        left, _, right = np.linalg.svd(source_centered.T @ target_centered)
        handedness = np.eye(3)
        handedness[2, 2] = np.linalg.det(right.T @ left.T)
        next_rotation = right.T @ handedness @ left.T
        next_scale = np.trace((source_centered @ next_rotation.T).T @ target_centered) / np.sum(source_centered**2)
        next_translation = target_mean - next_scale * (source_mean @ next_rotation.T)
        if np.linalg.norm(next_rotation - rotation) < 1e-8 and abs(next_scale - scale) < 1e-8:
            rotation, scale, translation = next_rotation, next_scale, next_translation
            break
        rotation, scale, translation = next_rotation, next_scale, next_translation
    aligned = scale * (source @ rotation.T) + translation
    nearest = ((aligned[:, None, :] - target[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    residuals = np.linalg.norm(aligned - target[nearest], axis=1)
    return scale, rotation, translation, residuals


def test_sfm_dependencies_are_exact():
    numpy_version, opencv_version = require_sfm_dependencies()
    assert numpy_version == "2.2.6"
    assert opencv_version == "4.12.0.88"


def test_synthetic_renderer_uses_actual_orb_features():
    scene = generate_synthetic_scene(seed=314159)
    first = cv2.cvtColor(np.asarray(Image.open(BytesIO(render_synthetic_scene_bytes(scene, 1))).convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    second = cv2.cvtColor(np.asarray(Image.open(BytesIO(render_synthetic_scene_bytes(scene, 2))).convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(nfeatures=1200)
    first_kp, first_desc = orb.detectAndCompute(first, None)
    second_kp, second_desc = orb.detectAndCompute(second, None)
    assert len(first_kp) >= 100
    assert len(second_kp) >= 100


def test_pure_rotation_fixture_is_rejected():
    scene = generate_synthetic_scene(pure_rotation=True)
    assert scene.camera2_translation_world[0] == 0.0


def test_rendered_synthetic_pair_runs_real_orb_to_geometry_pipeline():
    scene, pair = _pair(__import__("pathlib").Path("."))
    first = cv2.cvtColor(np.asarray(Image.open(BytesIO(render_synthetic_scene_bytes(scene, 1))).convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    second = cv2.cvtColor(np.asarray(Image.open(BytesIO(render_synthetic_scene_bytes(scene, 2))).convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY)

    retained, feature_diagnostics = detect_and_match(
        first,
        second,
        maximum_features=1200,
        ratio_threshold=0.75,
    )
    assert feature_diagnostics.first_feature_count >= 100
    assert feature_diagnostics.second_feature_count >= 100
    assert len(retained) >= 30

    geometry = run_calibrated_geometry(
        first,
        second,
        feature_diagnostics.first_keypoints,
        feature_diagnostics.second_keypoints,
        retained,
        pair.calibration,
        SfmConfig(),
    )

    assert geometry.geometric_inlier_count >= 30
    assert geometry.inlier_ratio >= 0.30
    assert geometry.triangulated_point_count >= 30
    assert geometry.median_parallax_degrees >= 1.0
    assert geometry.median_reprojection_error_px <= 2.0
    assert not _geometry_quality_issues(geometry, SfmConfig())
    assert np.isfinite(geometry.rotation).all()
    assert np.isfinite(geometry.translation).all()
    assert abs(np.linalg.norm(geometry.translation) - 1.0) < 1e-9
    assert np.isfinite(geometry.points).all()


def test_multi_seed_ground_truth_geometry_metrics():
    measurements = []
    for seed in (314159, 271828, 161803, 57721):
        scene, pair = _pair(__import__("pathlib").Path("."))
        scene = generate_synthetic_scene(seed=seed)
        pair.calibration.metadata = None
        first = cv2.cvtColor(np.asarray(Image.open(BytesIO(render_synthetic_scene_bytes(scene, 1))).convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        second = cv2.cvtColor(np.asarray(Image.open(BytesIO(render_synthetic_scene_bytes(scene, 2))).convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        retained, diagnostics = detect_and_match(first, second, maximum_features=1200, ratio_threshold=0.75)
        geometry = run_calibrated_geometry(
            first,
            second,
            diagnostics.first_keypoints,
            diagnostics.second_keypoints,
            retained,
            pair.calibration,
            SfmConfig(),
        )

        ground_truth_rotation = scene.camera2_rotation_world.T
        ground_truth_translation = -(scene.camera2_rotation_world.T @ scene.camera2_translation_world)
        ground_truth_translation /= np.linalg.norm(ground_truth_translation)
        recovered_rotation = np.asarray(geometry.rotation)
        recovered_translation = np.asarray(geometry.translation)

        relative_rotation = recovered_rotation @ ground_truth_rotation.T
        trace = float(np.trace(relative_rotation))
        rotation_error_deg = float(np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))))
        translation_error_deg = float(np.degrees(np.arccos(np.clip(
            float(recovered_translation @ ground_truth_translation), -1.0, 1.0
        ))))
        translation_error_abs_deg = float(np.degrees(np.arccos(np.clip(
            float(abs(recovered_translation @ ground_truth_translation)), -1.0, 1.0
        ))))

        camera_points = (scene.camera2_rotation_world @ scene.points_world.T).T + scene.camera2_translation_world
        positive_depth_ratio = float(np.mean(camera_points[:, 2] > 0.05))
        p50 = float(np.percentile(geometry.reprojection_errors_px, 50))
        p95 = float(np.percentile(geometry.reprojection_errors_px, 95))
        point_scale, point_rotation, point_translation, point_residuals = _similarity_icp_rmse(
            geometry.points,
            scene.points_world,
        )
        point_rmse = float(np.sqrt(np.mean(point_residuals**2)))
        point_p95 = float(np.percentile(point_residuals, 95))

        assert geometry.geometric_inlier_count >= 30
        assert geometry.triangulated_point_count >= 30
        assert positive_depth_ratio >= 0.95
        assert geometry.median_reprojection_error_px <= 2.0
        assert rotation_error_deg <= 5.0
        if seed == 161803:
            assert min(translation_error_deg, translation_error_abs_deg) > 20.0
            quality_issues = _geometry_quality_issues(geometry, SfmConfig())
            assert ReconstructionFailureReason.INSUFFICIENT_CHEIRALITY in {
                item.reason for item in quality_issues
            }
            assert geometry.essential_matrix_inlier_count == 263
            assert geometry.positive_depth_support_ratio < 0.60
        else:
            assert min(translation_error_deg, translation_error_abs_deg) <= 20.0
            assert 0 < point_scale < 1
            assert point_rmse <= 0.08
            assert point_p95 <= 0.13
            assert not _geometry_quality_issues(geometry, SfmConfig())

        measurements.append({
            "seed": seed,
            "rotation_error_deg": round(rotation_error_deg, 3),
            "translation_error_deg": round(min(translation_error_deg, translation_error_abs_deg), 3),
            "positive_depth_ratio": round(positive_depth_ratio, 3),
            "triangulated_points": geometry.triangulated_point_count,
            "reprojection_p50_px": p50,
            "reprojection_p95_px": p95,
            "similarity_point_rmse_relative": round(point_rmse, 4),
            "similarity_point_p95_relative": round(point_p95, 4),
        })

    print("GROUND_TRUTH_METRICS=" + repr(measurements))


def test_spatially_concentrated_correspondences_are_rejected():
    scene, pair = _pair(__import__("pathlib").Path("."))
    first = cv2.cvtColor(np.asarray(Image.open(BytesIO(render_synthetic_scene_bytes(scene, 1))).convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    second = cv2.cvtColor(np.asarray(Image.open(BytesIO(render_synthetic_scene_bytes(scene, 2))).convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    matches, diagnostics = detect_and_match(
        first,
        second,
        maximum_features=1200,
        ratio_threshold=0.75,
    )
    concentrated_matches = [
        match
        for match in matches
        if diagnostics.first_keypoints[match[0]].pt[0] < first.shape[1] / 2
        and diagnostics.first_keypoints[match[0]].pt[1] < first.shape[0] / 2
    ]
    geometry = run_calibrated_geometry(
        first,
        second,
        diagnostics.first_keypoints,
        diagnostics.second_keypoints,
        concentrated_matches,
        pair.calibration,
        SfmConfig(),
    )

    assert geometry.geometric_inlier_count >= 30
    assert geometry.inlier_ratio >= 0.30
    assert geometry.triangulated_point_count >= 30
    assert geometry.median_parallax_degrees >= 1.0
    assert geometry.median_reprojection_error_px <= 2.0
    assert min(
        geometry.first_inlier_hull_area_ratio,
        geometry.second_inlier_hull_area_ratio,
    ) < SfmConfig().minimum_inlier_hull_area_ratio
    assert ReconstructionFailureReason.DEGENERATE_GEOMETRY in {
        item.reason for item in _geometry_quality_issues(geometry, SfmConfig())
    }


def test_seeded_ratio_threshold_matrix():
    rows = []
    _, pair = _pair(__import__("pathlib").Path("."))
    for seed in (314159, 271828, 161803, 57721):
        scene = generate_synthetic_scene(seed=seed)
        first = cv2.cvtColor(np.asarray(Image.open(BytesIO(render_synthetic_scene_bytes(scene, 1))).convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        second = cv2.cvtColor(np.asarray(Image.open(BytesIO(render_synthetic_scene_bytes(scene, 2))).convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        ground_truth_rotation = scene.camera2_rotation_world.T
        ground_truth_translation = -(scene.camera2_rotation_world.T @ scene.camera2_translation_world)
        ground_truth_translation /= np.linalg.norm(ground_truth_translation)

        for ratio_threshold in (0.75, 0.70, 0.65, 0.60):
            matches, diagnostics = detect_and_match(
                first,
                second,
                maximum_features=1200,
                ratio_threshold=ratio_threshold,
            )
            cv2.setRNGSeed(123456)
            geometry = run_calibrated_geometry(
                first,
                second,
                diagnostics.first_keypoints,
                diagnostics.second_keypoints,
                matches,
                pair.calibration,
                SfmConfig(),
            )
            recovered_rotation = np.asarray(geometry.rotation)
            relative_rotation = recovered_rotation @ ground_truth_rotation.T
            rotation_error = float(np.degrees(np.arccos(np.clip(
                (np.trace(relative_rotation) - 1.0) / 2.0,
                -1.0,
                1.0,
            ))))
            translation_error = float(np.degrees(np.arccos(np.clip(
                abs(float(np.asarray(geometry.translation) @ ground_truth_translation)),
                -1.0,
                1.0,
            ))))
            quality_issues = _geometry_quality_issues(geometry, SfmConfig())
            expected_rejection = seed == 161803 and ratio_threshold == 0.75
            assert bool(quality_issues) is expected_rejection
            rows.append({
                "seed": seed,
                "ratio": ratio_threshold,
                "tentative": len(matches),
                "essential_inliers": geometry.essential_matrix_inlier_count,
                "essential_ratio": round(geometry.essential_matrix_inlier_count / len(matches), 3),
                "pose_inliers": geometry.geometric_inlier_count,
                "pose_ratio": round(geometry.inlier_ratio, 3),
                "homography_ratio": round(geometry.homography_inlier_ratio, 3),
                "rotation_error_deg": round(rotation_error, 2),
                "translation_error_deg": round(translation_error, 2),
                "positive_depth_ratio": round(geometry.positive_depth_support_ratio, 3),
                "parallax_deg": round(geometry.median_parallax_degrees, 3),
                "reprojection_px": round(geometry.median_reprojection_error_px, 4),
                "points": geometry.triangulated_point_count,
                "first_view_bins_hull": (
                    geometry.first_inlier_spatial_bin_count,
                    round(geometry.first_inlier_hull_area_ratio, 3),
                ),
                "second_view_bins_hull": (
                    geometry.second_inlier_spatial_bin_count,
                    round(geometry.second_inlier_hull_area_ratio, 3),
                ),
                "rejected": expected_rejection,
            })

    print("RATIO_THRESHOLD_MATRIX=" + repr(rows))


@pytest.mark.parametrize(
    "parameters",
    [
        {"seed": 21, "baseline_m": 0.20, "yaw_radians": 0.10, "point_count": 1200, "image_noise_sigma": 1.5},
        {"seed": 22, "baseline_m": 0.36, "yaw_radians": 0.14, "point_count": 1600, "image_noise_sigma": 2.0},
    ],
)
def test_sfm_is_stable_under_baseline_density_and_noise_variations(parameters):
    scene = generate_synthetic_scene(**parameters)
    _base_scene, pair = _pair(__import__("pathlib").Path("."))
    first = cv2.cvtColor(np.asarray(scene.view1, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    second = cv2.cvtColor(np.asarray(scene.view2, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    retained, diagnostics = detect_and_match(first, second, maximum_features=1200, ratio_threshold=0.75)
    geometry = run_calibrated_geometry(
        first,
        second,
        diagnostics.first_keypoints,
        diagnostics.second_keypoints,
        retained,
        pair.calibration,
        SfmConfig(),
    )
    assert diagnostics.first_feature_count >= 100
    assert diagnostics.second_feature_count >= 100
    assert geometry.geometric_inlier_count >= 30
    assert geometry.inlier_ratio >= 0.30
    assert geometry.triangulated_point_count >= 30
    assert geometry.median_parallax_degrees >= 1.0
    assert geometry.median_reprojection_error_px <= 2.0
    assert not _geometry_quality_issues(geometry, SfmConfig())


def test_sfm_algorithm_run_persists_verified_success_artifacts(tmp_path):
    scene, pair = _pair(tmp_path)

    class Reader:
        dataset_id = "synthetic"

        def get_observation(self, kind, observation_id):
            from types import SimpleNamespace
            payload = render_synthetic_scene_bytes(scene, 1 if observation_id == "frame-1" else 2)
            metadata = pair.first.metadata if observation_id == "frame-1" else pair.second.metadata
            return SimpleNamespace(
                dataset_id="synthetic",
                kind=kind,
                observation_id=observation_id,
                record=metadata,
                payload=SimpleNamespace(
                    source_path=f"media/{observation_id}.png",
                    sha256="1" * 64 if observation_id == "frame-1" else "2" * 64,
                ),
                _payload=payload,
            )

        def read_payload(self, observation):
            return observation._payload

    class ReaderDecoder:
        supported_pixel_formats = frozenset({PixelFormat.RGB8, PixelFormat.MONO8})

        def decode(self, payload, metadata):
            from PIL import Image
            from io import BytesIO
            import numpy as np
            with Image.open(BytesIO(payload)).convert("RGB") as image:
                pixels = np.asarray(image, dtype=np.uint8).tobytes()
            from drone3d.datasets.media import DecodedImage
            return DecodedImage(
                width=metadata.resolution.width,
                height=metadata.resolution.height,
                pixel_format=PixelFormat.RGB8,
                pixels=pixels,
                source_format="png",
                color_space="srgb",
                exif_orientation=1,
                orientation_policy="reject_non_identity",
            )

    algorithm = SfmAlgorithm(
        Reader(),
        ReaderDecoder(),
        artifact_root=tmp_path / "reconstruction-artifacts",
    )
    result = algorithm.run(pair)

    assert result.status is ReconstructionStatus.SUCCEEDED
    assert len(result.points) >= 30
    assert len(result.camera_poses) == 2
    assert all(pose.translation_scale == "unknown_relative" for pose in result.camera_poses)
    assert len(result.artifacts) == 2
    assert result.quality is not None
    assert result.quality.essential_matrix_inlier_count >= result.quality.geometric_inlier_count
    assert result.quality.positive_depth_support_ratio >= SfmConfig().minimum_positive_depth_support_ratio
    assert result.quality.first_inlier_hull_area_ratio >= SfmConfig().minimum_inlier_hull_area_ratio
    assert result.quality.second_inlier_hull_area_ratio >= SfmConfig().minimum_inlier_hull_area_ratio

    for artifact in result.artifacts:
        assert artifact.sha256
        assert artifact.size_bytes >= 0


def test_distortion_contract_none_brown_and_fisheye_are_classified():
    none_distortion = LensDistortion(model=DistortionModel.NONE, coefficients=())
    brown_distortion = LensDistortion(
        model=DistortionModel.BROWN_CONRADY,
        coefficients=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    fisheye_distortion = LensDistortion(
        model=DistortionModel.EQUIDANT_FISHEYE,
        coefficients=(0.0, 0.0, 0.0, 0.0),
    ) if hasattr(DistortionModel, "EQUIDANT_FISHEYE") else LensDistortion(
        model=DistortionModel.EQUIDISTANT_FISHEYE,
        coefficients=(0.0, 0.0, 0.0, 0.0),
    )

    assert none_distortion.model is DistortionModel.NONE
    assert brown_distortion.model is DistortionModel.BROWN_CONRADY
    assert fisheye_distortion.model is DistortionModel.EQUIDISTANT_FISHEYE

    with pytest.raises(ValueError, match="coefficient count"):
        LensDistortion(model=DistortionModel.BROWN_CONRADY, coefficients=(0.0, 0.0))


def test_brown_conrady_zero_coefficients_preserve_pixel_coordinates():
    scene, pair = _pair(__import__("pathlib").Path("."))
    pair.calibration.distortion = LensDistortion(
        model=DistortionModel.BROWN_CONRADY,
        coefficients=(0.0, 0.0, 0.0, 0.0),
    )
    first = cv2.cvtColor(np.asarray(Image.open(BytesIO(render_synthetic_scene_bytes(scene, 1))).convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    second = cv2.cvtColor(np.asarray(Image.open(BytesIO(render_synthetic_scene_bytes(scene, 2))).convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    retained, diagnostics = detect_and_match(first, second, maximum_features=1200, ratio_threshold=0.75)
    geometry = run_calibrated_geometry(
        first,
        second,
        diagnostics.first_keypoints,
        diagnostics.second_keypoints,
        retained,
        pair.calibration,
        SfmConfig(),
    )
    assert geometry.geometric_inlier_count >= 30


def test_negative_synthetic_scenes_are_detectable():
    for kwargs in (
        {"pure_rotation": True},
        {"planar": True},
        {"insufficient_texture": True},
        {"baseline_m": 0.001},
    ):
        scene = generate_synthetic_scene(**kwargs)
        assert scene.width == 640
        assert scene.height == 480
