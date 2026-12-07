"""CPU-only calibrated two-view ORB sparse reconstruction."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from math import acos, degrees
from typing import Any

from drone3d.contracts.calibration import DistortionModel
from drone3d.contracts.geometry import Matrix3x3, Vector3
from drone3d.contracts.image import PixelFormat
from drone3d.contracts.primitives import ScaleStatus
from drone3d.datasets.artifacts import ArtifactWriteRequest, ReconstructionArtifactStore
from drone3d.datasets.reconstruction import (
    ReconstructionAdapterCapabilities,
    ReconstructionAdapterIdentity,
    ReconstructionAdapterInputRequirements,
    ReconstructionAdapterRequest,
)
from drone3d.contracts.reconstruction import (
    FeatureCorrespondence,
    FeatureObservation,
    ReconstructionArtifactKind,
    ReconstructionArtifactMetadata,
    ReconstructionAlgorithmIdentity,
    ReconstructionCoordinateFrame,
    ReconstructionCoordinateKind,
    ReconstructionCoordinateSemantics,
    ReconstructionCoordinateUnit,
    ReconstructionFailureReason,
    ReconstructionIssue,
    ReconstructionExecutionEnvironment,
    ReconstructionGeometryRepresentation,
    ReconstructionInputSelection,
    ReconstructionMetadata,
    ReconstructionQuality,
    ReconstructionRunResult,
    ReconstructionPoseDirection,
    ReconstructionStatus,
    RelativeCameraPose,
    SelectedImagePair,
    SparseReconstructionPoint,
)


ALGORITHM_ID = "two_view_orb_sfm"


@dataclass(frozen=True)
class SfmConfig:
    maximum_features: int = 1200
    ratio_threshold: float = 0.75
    ransac_threshold_px: float = 1.0
    ransac_confidence: float = 0.999
    ransac_iterations: int = 2000
    minimum_geometric_inliers: int = 30
    minimum_inlier_ratio: float = 0.30
    minimum_triangulated_points: int = 30
    minimum_median_parallax_degrees: float = 1.0
    maximum_median_reprojection_error_px: float = 2.0
    maximum_depth_relative: float = 100.0
    maximum_homography_inlier_ratio: float = 0.45
    minimum_positive_depth_support_ratio: float = 0.60
    minimum_inlier_spatial_bins: int = 6
    minimum_inlier_hull_area_ratio: float = 0.25


@dataclass(frozen=True)
class PixelFrame:
    pixels: object
    width: int
    height: int
    pixel_format: PixelFormat


@dataclass(frozen=True)
class FeatureDiagnostics:
    first_feature_count: int
    second_feature_count: int
    candidate_match_count: int
    ratio_filtered_match_count: int
    mutual_match_count: int
    spatial_bin_count: int
    first_keypoints: object = None
    second_keypoints: object = None


@dataclass(frozen=True)
class GeometryDiagnostics:
    essential_matrix: object
    essential_matrix_inlier_count: int
    geometric_inlier_count: int
    inlier_ratio: float
    pose_support_ratio: float
    positive_depth_support_ratio: float
    first_inlier_spatial_bin_count: int
    second_inlier_spatial_bin_count: int
    first_inlier_hull_area_ratio: float
    second_inlier_hull_area_ratio: float
    triangulated_point_count: int
    rejected_point_count: int
    median_reprojection_error_px: float
    median_parallax_degrees: float
    rotation: object
    translation: object
    points: object
    inlier_mask: object
    point_correspondence_ids: tuple[str, ...]
    reprojection_errors_px: tuple[float, ...]
    homography_inlier_ratio: float


def _dependency_versions() -> tuple[str, str]:
    try:
        numpy_version = version("numpy")
    except PackageNotFoundError as error:
        raise RuntimeError("NumPy is unavailable; install the sfm extra") from error
    try:
        opencv_version = version("opencv-python-headless")
    except PackageNotFoundError as error:
        raise RuntimeError("OpenCV headless is unavailable; install the sfm extra") from error
    return numpy_version, opencv_version


def require_sfm_dependencies() -> tuple[str, str]:
    """Return exact dependency versions only when SfM is invoked."""
    return _dependency_versions()


def decode_pixel_frame(
    decoded: object,
    metadata: object,
    *,
    maximum_pixels: int = 640 * 480,
) -> PixelFrame:
    """Validate and adapt DecodedImage bytes independently of the CV algorithm."""
    import numpy as np

    width = int(decoded.width)
    height = int(decoded.height)
    if width != metadata.resolution.width or height != metadata.resolution.height:
        raise ValueError("decoded dimensions do not match image metadata")
    if width <= 0 or height <= 0 or width * height > maximum_pixels:
        raise ValueError("decoded image exceeds bounded pixel dimensions")
    if decoded.pixel_format not in (PixelFormat.RGB8, PixelFormat.MONO8):
        raise ValueError("SfM supports only RGB8 and MONO8 pixels")

    channels = 3 if decoded.pixel_format is PixelFormat.RGB8 else 1
    pixels = np.frombuffer(decoded.pixels, dtype=np.uint8)
    expected_size = width * height * channels
    if pixels.size != expected_size:
        raise ValueError("decoded pixel buffer size does not match dimensions and format")
    if not np.all(np.isfinite(pixels.astype(np.float32))):
        raise ValueError("decoded pixel values must be finite")

    pixels = pixels.reshape((height, width, channels))
    return PixelFrame(
        pixels=pixels.copy(),
        width=width,
        height=height,
        pixel_format=decoded.pixel_format,
    )


def to_cv_gray(frame: PixelFrame) -> object:
    import cv2

    if frame.pixel_format is PixelFormat.MONO8:
        return frame.pixels.reshape(frame.height, frame.width)
    return cv2.cvtColor(frame.pixels, cv2.COLOR_RGB2GRAY)


def detect_and_match(
    first_gray: object,
    second_gray: object,
    *,
    maximum_features: int = 1200,
    ratio_threshold: float = 0.75,
) -> tuple[list[tuple[int, int, float]], FeatureDiagnostics]:
    """ORB detection, Hamming two-way ratio/mutual matching, and diagnostics."""
    import cv2
    import numpy as np

    detector = cv2.ORB_create(
        nfeatures=maximum_features,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=31,
        patchSize=31,
        fastThreshold=20,
    )
    first_keypoints, first_descriptors = detector.detectAndCompute(first_gray, None)
    second_keypoints, second_descriptors = detector.detectAndCompute(second_gray, None)

    first_count = len(first_keypoints)
    second_count = len(second_keypoints)
    if first_descriptors is None or second_descriptors is None:
        return [], FeatureDiagnostics(first_count, second_count, 0, 0, 0, 0)

    forward_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    reverse_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    forward_knn = forward_matcher.knnMatch(first_descriptors, second_descriptors, k=2)
    reverse_knn = reverse_matcher.knnMatch(second_descriptors, first_descriptors, k=2)

    ratio_matches: list[Any] = []
    candidate_count = 0
    for pair in forward_knn:
        if len(pair) != 2:
            continue
        candidate_count += 1
        if pair[0].distance < ratio_threshold * pair[1].distance:
            ratio_matches.append(pair[0])

    reverse_pairs: dict[tuple[int, int], Any] = {}
    for pair in reverse_knn:
        if len(pair) != 2:
            continue
        if pair[0].distance < ratio_threshold * pair[1].distance:
            reverse_pairs[(pair[0].trainIdx, pair[0].queryIdx)] = pair[0]

    mutual: list[Any] = [
        match
        for match in ratio_matches
        if (match.queryIdx, match.trainIdx) in reverse_pairs
    ]

    retained: list[tuple[int, int, float]] = []
    for match in sorted(mutual, key=lambda item: (
        item.distance,
        item.queryIdx,
        item.trainIdx,
    )):
        retained.append((match.queryIdx, match.trainIdx, float(match.distance)))

    spatial = np.zeros((4, 4), dtype=bool)
    height, width = first_gray.shape[:2]
    for first_index, _second_index, _distance in retained:
        x, y = first_keypoints[first_index].pt
        column = min(3, int(x / max(width, 1) * 4))
        row = min(3, int(y / max(height, 1) * 4))
        spatial[row, column] = True

    diagnostics = FeatureDiagnostics(
        first_feature_count=first_count,
        second_feature_count=second_count,
        candidate_match_count=candidate_count,
        ratio_filtered_match_count=len(ratio_matches),
        mutual_match_count=len(mutual),
        spatial_bin_count=int(spatial.sum()),
        first_keypoints=first_keypoints,
        second_keypoints=second_keypoints,
    )
    return retained, diagnostics


def _matrix3x3(matrix: object) -> Matrix3x3:
    return tuple(tuple(float(value) for value in row) for row in matrix)  # type: ignore[return-value]


def _spatial_coverage(points: object, width: int, height: int) -> tuple[int, float]:
    import cv2
    import numpy as np

    coordinates = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not len(coordinates):
        return 0, 0.0
    columns = np.clip((coordinates[:, 0] / width * 4).astype(int), 0, 3)
    rows = np.clip((coordinates[:, 1] / height * 4).astype(int), 0, 3)
    bins = len(set(zip(columns.tolist(), rows.tolist(), strict=True)))
    if len(coordinates) < 3:
        return bins, 0.0
    hull = cv2.convexHull(coordinates.astype(np.float32))
    area_ratio = float(cv2.contourArea(hull)) / (width * height)
    return bins, area_ratio


def run_calibrated_geometry(
    first_gray: object,
    second_gray: object,
    first_keypoints: object,
    second_keypoints: object,
    retained_matches: list[tuple[int, int, float]],
    calibration: object,
    config: SfmConfig,
) -> GeometryDiagnostics:
    """Essential-matrix, pose, triangulation, and reprojection geometry."""
    import cv2
    import numpy as np

    if len(retained_matches) < 5:
        raise RuntimeError("insufficient correspondences for essential-matrix estimation")

    first_points = np.asarray([first_keypoints[index].pt for index, _, _ in retained_matches], dtype=np.float64)
    second_points = np.asarray([second_keypoints[index].pt for _, index, _ in retained_matches], dtype=np.float64)

    if calibration.distortion.model is DistortionModel.NONE:
        distortion = np.zeros(5, dtype=np.float64)
    elif calibration.distortion.model is DistortionModel.BROWN_CONRADY:
        coefficients = np.asarray(calibration.distortion.coefficients, dtype=np.float64)
        distortion = np.zeros(14, dtype=np.float64)
        distortion[:len(coefficients)] = coefficients
    else:
        raise ValueError(
            f"unsupported camera distortion model: {calibration.distortion.model.value}"
        )

    if (first_gray.shape[1], first_gray.shape[0]) != (
        calibration.resolution.width,
        calibration.resolution.height,
    ) or second_gray.shape != first_gray.shape:
        raise ValueError("image dimensions do not match the calibrated resolution")

    intrinsic = np.asarray(calibration.intrinsic_matrix, dtype=np.float64)
    first_points = cv2.undistortPoints(first_points.reshape(-1, 1, 2), intrinsic, distortion, P=intrinsic).reshape(-1, 2)
    second_points = cv2.undistortPoints(second_points.reshape(-1, 1, 2), intrinsic, distortion, P=intrinsic).reshape(-1, 2)

    homography, homography_mask = cv2.findHomography(
        first_points.astype(np.float32),
        second_points.astype(np.float32),
        method=cv2.RANSAC,
        ransacReprojThreshold=config.ransac_threshold_px,
    )
    homography_ratio = (
        float(np.count_nonzero(homography_mask)) / len(retained_matches)
        if homography is not None and homography_mask is not None and retained_matches
        else 0.0
    )
    if homography_ratio >= config.maximum_homography_inlier_ratio:
        raise RuntimeError(
            f"degenerate geometry: homography support ratio {homography_ratio:.3f} "
            f"meets/exceeds {config.maximum_homography_inlier_ratio:.3f}"
        )

    essential, inlier_mask = cv2.findEssentialMat(
        first_points,
        second_points,
        intrinsic,
        method=cv2.RANSAC,
        prob=config.ransac_confidence,
        threshold=config.ransac_threshold_px,
        maxIters=config.ransac_iterations,
    )
    if essential is None or inlier_mask is None:
        raise RuntimeError("essential-matrix estimation failed")

    recover_mask = inlier_mask.ravel().astype(np.uint8)
    essential_inlier_count = int(np.count_nonzero(recover_mask))
    if essential_inlier_count == 0:
        raise RuntimeError("essential-matrix estimation found no inliers")
    _, rotation, translation, pose_mask = cv2.recoverPose(
        essential,
        first_points,
        second_points,
        intrinsic,
        mask=recover_mask,
    )
    mask = pose_mask.ravel().astype(bool)
    geometric_inliers = int(mask.sum())
    inlier_ratio = geometric_inliers / max(len(retained_matches), 1)
    pose_support_ratio = geometric_inliers / essential_inlier_count
    first_inlier_spatial_bins, first_inlier_hull_area_ratio = _spatial_coverage(
        first_points[mask],
        first_gray.shape[1],
        first_gray.shape[0],
    )
    second_inlier_spatial_bins, second_inlier_hull_area_ratio = _spatial_coverage(
        second_points[mask],
        second_gray.shape[1],
        second_gray.shape[0],
    )

    if not np.all(np.isfinite(rotation)) or not np.all(np.isfinite(translation)):
        raise RuntimeError("pose recovery produced non-finite values")
    norm = float(np.linalg.norm(translation))
    if norm <= 1e-12:
        raise RuntimeError("pose recovery produced a zero baseline")
    translation = translation / norm

    camera2_rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    camera2_translation = np.asarray(translation, dtype=np.float64).reshape(3)

    local_rotation = camera2_rotation.T
    local_translation = -(camera2_rotation.T @ camera2_translation)

    projection1 = intrinsic @ np.column_stack((np.eye(3), np.zeros((3, 1))))
    projection2 = intrinsic @ np.column_stack((camera2_rotation, camera2_translation))

    triangulated = cv2.triangulatePoints(
        projection1,
        projection2,
        first_points[mask].T,
        second_points[mask].T,
    )
    points = (triangulated[:3] / triangulated[3]).T

    valid_indices: list[int] = []
    reprojection_errors: list[float] = []
    parallaxes: list[float] = []
    inlier_indices = np.flatnonzero(mask)
    rejected = 0

    for point_index, point in enumerate(points):
        point = np.asarray(point, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(point)):
            rejected += 1
            continue
        depth1 = float(point[2])
        depth2 = float((camera2_rotation @ point + camera2_translation)[2])
        if depth1 <= 0.05 or depth2 <= 0.05:
            rejected += 1
            continue
        if np.linalg.norm(point) > config.maximum_depth_relative:
            rejected += 1
            continue

        projected1 = intrinsic @ point
        projected1 = projected1[:2] / projected1[2]
        projected2 = intrinsic @ (camera2_rotation @ point + camera2_translation)
        projected2 = projected2[:2] / projected2[2]
        original_index = int(inlier_indices[point_index])
        observed1 = first_points[original_index]
        observed2 = second_points[original_index]
        error = float(np.linalg.norm(projected1 - observed1) + np.linalg.norm(projected2 - observed2)) / 2.0
        reprojection_errors.append(error)

        ray1 = np.array((0.0, 0.0, 1.0), dtype=np.float64)
        direction1 = point / max(np.linalg.norm(point), 1e-12)
        camera2_origin = -(camera2_rotation.T @ camera2_translation)
        direction2 = (point - camera2_origin) / max(np.linalg.norm(point - camera2_origin), 1e-12)
        cosine = float(np.clip(direction1 @ direction2, -1.0, 1.0))
        parallaxes.append(degrees(acos(cosine)))
        valid_indices.append(point_index)

    if reprojection_errors:
        median_error = float(np.median(reprojection_errors))
    else:
        median_error = float("inf")
    if parallaxes:
        median_parallax = float(np.median(parallaxes))
    else:
        median_parallax = 0.0

    valid_points = points[valid_indices] if valid_indices else np.zeros((0, 3), dtype=np.float64)
    point_correspondence_ids = tuple(
        f"correspondence-{int(inlier_indices[index]):06d}"
        for index in valid_indices
    )
    return GeometryDiagnostics(
        essential_matrix=essential,
        essential_matrix_inlier_count=essential_inlier_count,
        geometric_inlier_count=geometric_inliers,
        inlier_ratio=inlier_ratio,
        pose_support_ratio=pose_support_ratio,
        positive_depth_support_ratio=(
            int(valid_points.shape[0]) / essential_inlier_count
        ),
        first_inlier_spatial_bin_count=first_inlier_spatial_bins,
        second_inlier_spatial_bin_count=second_inlier_spatial_bins,
        first_inlier_hull_area_ratio=first_inlier_hull_area_ratio,
        second_inlier_hull_area_ratio=second_inlier_hull_area_ratio,
        triangulated_point_count=int(valid_points.shape[0]),
        rejected_point_count=rejected + int(len(points) - len(valid_indices)),
        median_reprojection_error_px=median_error,
        median_parallax_degrees=median_parallax,
        rotation=local_rotation,
        translation=local_translation,
        points=valid_points,
        inlier_mask=mask,
        point_correspondence_ids=point_correspondence_ids,
        reprojection_errors_px=tuple(reprojection_errors),
        homography_inlier_ratio=homography_ratio,
    )


def issue(reason: ReconstructionFailureReason, message: str) -> ReconstructionIssue:
    return ReconstructionIssue(reason=reason, message=message)


def _geometry_quality_issues(
    geometry: GeometryDiagnostics,
    config: SfmConfig,
) -> list[ReconstructionIssue]:
    import numpy as np

    quality_issues: list[ReconstructionIssue] = []
    if geometry.geometric_inlier_count < config.minimum_geometric_inliers:
        quality_issues.append(issue(
            ReconstructionFailureReason.INSUFFICIENT_INLIERS,
            f"Geometric inlier count {geometry.geometric_inlier_count} is below {config.minimum_geometric_inliers}.",
        ))
    if geometry.inlier_ratio < config.minimum_inlier_ratio:
        quality_issues.append(issue(
            ReconstructionFailureReason.INSUFFICIENT_INLIERS,
            f"Geometric inlier ratio {geometry.inlier_ratio:.3f} is below {config.minimum_inlier_ratio:.3f}.",
        ))
    if geometry.positive_depth_support_ratio < config.minimum_positive_depth_support_ratio:
        quality_issues.append(issue(
            ReconstructionFailureReason.INSUFFICIENT_CHEIRALITY,
            f"Positive-depth triangulation retained {geometry.positive_depth_support_ratio:.3f} "
            f"of essential-matrix inliers; at least "
            f"{config.minimum_positive_depth_support_ratio:.3f} is required.",
        ))
    if geometry.triangulated_point_count < config.minimum_triangulated_points:
        quality_issues.append(issue(
            ReconstructionFailureReason.INSUFFICIENT_CHEIRALITY,
            f"Triangulated point count {geometry.triangulated_point_count} is below {config.minimum_triangulated_points}.",
        ))
    spatial_coverage = (
        ("first", geometry.first_inlier_spatial_bin_count, geometry.first_inlier_hull_area_ratio),
        ("second", geometry.second_inlier_spatial_bin_count, geometry.second_inlier_hull_area_ratio),
    )
    for view, bin_count, hull_area_ratio in spatial_coverage:
        if (
            bin_count < config.minimum_inlier_spatial_bins
            or hull_area_ratio < config.minimum_inlier_hull_area_ratio
        ):
            quality_issues.append(issue(
                ReconstructionFailureReason.DEGENERATE_GEOMETRY,
                f"Geometric inliers are spatially concentrated in the {view} image "
                f"({bin_count} bins, {hull_area_ratio:.3f} image-area coverage).",
            ))
    if geometry.median_parallax_degrees < config.minimum_median_parallax_degrees:
        quality_issues.append(issue(
            ReconstructionFailureReason.INSUFFICIENT_PARALLAX,
            f"Median parallax {geometry.median_parallax_degrees:.3f} degrees is below {config.minimum_median_parallax_degrees:.3f}.",
        ))
    if (
        not np.isfinite(geometry.median_reprojection_error_px)
        or geometry.median_reprojection_error_px > config.maximum_median_reprojection_error_px
    ):
        quality_issues.append(issue(
            ReconstructionFailureReason.EXCESSIVE_REPROJECTION_ERROR,
            f"Median reprojection error {geometry.median_reprojection_error_px:.3f} "
            f"exceeds {config.maximum_median_reprojection_error_px:.3f} pixels.",
        ))
    return quality_issues


class SfmAlgorithm:
    """Real CPU SFM adapter; NumPy/OpenCV imports occur only in this module."""

    algorithm_id = ALGORITHM_ID
    adapter_identity = ReconstructionAdapterIdentity(
        adapter_id=ALGORITHM_ID,
        name="Calibrated two-view ORB/SfM",
    )
    adapter_capabilities = ReconstructionAdapterCapabilities(
        supports_calibration=True,
        supports_sparse_geometry=True,
        supports_dense_geometry=False,
        supports_depth_maps=False,
        supports_camera_poses=True,
        supports_multiple_images=False,
        geometry_representations=(
            ReconstructionGeometryRepresentation.SPARSE_POINT_CLOUD,
            ReconstructionGeometryRepresentation.CAMERA_TRAJECTORY,
        ),
        output_artifact_kinds=(
            ReconstructionArtifactKind.MANIFEST,
            ReconstructionArtifactKind.SPARSE_POINT_CLOUD,
        ),
        supported_scale_statuses=(ScaleStatus.UNKNOWN,),
    )
    adapter_input_requirements = ReconstructionAdapterInputRequirements(
        minimum_images=2,
        maximum_images=2,
        requires_calibration=True,
        supported_image_formats=("rgb8", "mono8"),
    )

    def __init__(
        self,
        reader: object,
        decoder: object,
        *,
        artifact_root: object | None = None,
        config: SfmConfig | None = None,
    ) -> None:
        numpy_version, opencv_version = require_sfm_dependencies()
        self._dependency_versions = {
            "numpy": numpy_version,
            "opencv-python-headless": opencv_version,
        }
        self._reader = reader
        self._decoder = decoder
        self._artifact_root = artifact_root
        self.config = config or SfmConfig()
        self.algorithm_version = f"numpy={numpy_version};opencv={opencv_version}"
        self.adapter_identity = ReconstructionAdapterIdentity(
            adapter_id=ALGORITHM_ID,
            name="Calibrated two-view ORB/SfM",
            version=self.algorithm_version,
        )

    def execute(self, request: ReconstructionAdapterRequest) -> ReconstructionRunResult:
        if request.selected_pair is None:
            raise RuntimeError("ORB/SfM adapter requires a prepared selected image pair")
        return self.run(request.selected_pair, run_id=request.run_id)

    def run(self, pair: SelectedImagePair, *, run_id: str | None = None) -> ReconstructionRunResult:
        import cv2
        import numpy as np

        selection = ReconstructionInputSelection(
            dataset_id=pair.first.dataset_id,
            import_id=pair.first.import_id,
            image_observation_ids=(pair.first.observation_id, pair.second.observation_id),
            calibration_observation_id=pair.calibration_observation_id,
        )

        try:
            first_observation = self._reader.get_observation(
                __import__("drone3d.datasets.models", fromlist=["ObservationKind"]).ObservationKind.IMAGE_FRAME,
                pair.first.observation_id,
            )
            second_observation = self._reader.get_observation(
                __import__("drone3d.datasets.models", fromlist=["ObservationKind"]).ObservationKind.IMAGE_FRAME,
                pair.second.observation_id,
            )
            first_payload = self._reader.read_payload(first_observation)
            second_payload = self._reader.read_payload(second_observation)
            first_decoded = self._decoder.decode(first_payload, pair.first.metadata)
            second_decoded = self._decoder.decode(second_payload, pair.second.metadata)
        except Exception as error:
            return ReconstructionRunResult(
                dataset_id=pair.first.dataset_id,
                selection=selection,
                status=ReconstructionStatus.FAILED,
                sources=(pair.first, pair.second),
                selected_pair=pair,
                algorithm_id=self.algorithm_id,
                algorithm_version=self.algorithm_version,
                issues=(issue(ReconstructionFailureReason.DECODE_FAILURE, str(error)),),
            )

        try:
            first_frame = decode_pixel_frame(first_decoded, pair.first.metadata)
            second_frame = decode_pixel_frame(second_decoded, pair.second.metadata)
            first_gray = to_cv_gray(first_frame)
            second_gray = to_cv_gray(second_frame)
            retained, feature_diagnostics = detect_and_match(
                first_gray,
                second_gray,
                maximum_features=self.config.maximum_features,
                ratio_threshold=self.config.ratio_threshold,
            )

            if feature_diagnostics.first_feature_count < 100 or feature_diagnostics.second_feature_count < 100:
                return self._failure(pair, selection, ReconstructionFailureReason.INSUFFICIENT_FEATURES,
                                     "Both images require at least 100 detected ORB features.")
            if len(retained) < 5:
                return self._failure(pair, selection, ReconstructionFailureReason.INSUFFICIENT_MATCHES,
                                     "Insufficient mutual Hamming matches for essential-matrix estimation.")

            geometry = run_calibrated_geometry(
                first_gray,
                second_gray,
                feature_diagnostics.first_keypoints,
                feature_diagnostics.second_keypoints,
                retained,
                pair.calibration,
                self.config,
            )
        except RuntimeError as error:
            reason = ReconstructionFailureReason.POSE_RECOVERY_FAILED
            message = str(error)
            if "correspondences" in message:
                reason = ReconstructionFailureReason.INSUFFICIENT_MATCHES
            elif "degenerate geometry" in message:
                reason = ReconstructionFailureReason.DEGENERATE_GEOMETRY
            return self._failure(pair, selection, reason, message)
        except (ValueError, cv2.error) as error:
            return self._failure(pair, selection, ReconstructionFailureReason.DEGENERATE_GEOMETRY, str(error))

        quality_issues = _geometry_quality_issues(geometry, self.config)
        if quality_issues:
            return ReconstructionRunResult(
                dataset_id=pair.first.dataset_id,
                selection=selection,
                status=ReconstructionStatus.QUALITY_REJECTED,
                sources=(pair.first, pair.second),
                selected_pair=pair,
                algorithm_id=self.algorithm_id,
                algorithm_version=self.algorithm_version,
                issues=tuple(quality_issues),
                quality=self._quality(feature_diagnostics, geometry),
            )

        rotation = _matrix3x3(geometry.rotation)
        translation = tuple(float(value) for value in geometry.translation.reshape(-1))
        coordinate_frame = ReconstructionCoordinateFrame(
            frame_id=f"{pair.first.dataset_id}:{pair.first.observation_id}:local_camera",
            origin_observation_id=pair.first.observation_id,
        )
        import platform

        metadata = ReconstructionMetadata(
            geometry_representations=(
                ReconstructionGeometryRepresentation.SPARSE_POINT_CLOUD,
                ReconstructionGeometryRepresentation.CAMERA_TRAJECTORY,
            ),
            scale_status=ScaleStatus.UNKNOWN,
            algorithm=ReconstructionAlgorithmIdentity(
                algorithm_name=self.algorithm_id,
                algorithm_version=self.algorithm_version,
                effective_config={
                    "maximum_features": self.config.maximum_features,
                    "ratio_threshold": self.config.ratio_threshold,
                    "minimum_geometric_inliers": self.config.minimum_geometric_inliers,
                    "minimum_inlier_ratio": self.config.minimum_inlier_ratio,
                    "minimum_triangulated_points": self.config.minimum_triangulated_points,
                    "minimum_median_parallax_degrees": self.config.minimum_median_parallax_degrees,
                    "maximum_median_reprojection_error_px": self.config.maximum_median_reprojection_error_px,
                    "minimum_positive_depth_support_ratio": self.config.minimum_positive_depth_support_ratio,
                    "minimum_inlier_spatial_bins": self.config.minimum_inlier_spatial_bins,
                    "minimum_inlier_hull_area_ratio": self.config.minimum_inlier_hull_area_ratio,
                },
            ),
            coordinate=ReconstructionCoordinateSemantics(
                frame_id=coordinate_frame.frame_id,
                kind=ReconstructionCoordinateKind.LOCAL_RECONSTRUCTION,
                pose_direction=ReconstructionPoseDirection.LOCAL_CAMERA_TRANSFORM,
                unit=ReconstructionCoordinateUnit.RELATIVE_UNKNOWN,
            ),
            execution_environment=ReconstructionExecutionEnvironment(
                runtime_name="cpython",
                runtime_version=platform.python_version(),
                backend="cpu",
                dependency_versions=dict(self._dependency_versions),
                execution_config={"device": "cpu"},
            ),
            adapter_diagnostics={
                "orb_sfm": {
                    "effective_feature_count": self.config.maximum_features,
                    "ratio_threshold": self.config.ratio_threshold,
                    "quality": {
                        "first_feature_count": feature_diagnostics.first_feature_count,
                        "second_feature_count": feature_diagnostics.second_feature_count,
                        "candidate_match_count": feature_diagnostics.candidate_match_count,
                        "geometric_inlier_count": geometry.geometric_inlier_count,
                        "positive_depth_support_ratio": geometry.positive_depth_support_ratio,
                    },
                },
            },
        )

        correspondences: list[FeatureCorrespondence] = []
        correspondence_ids: dict[int, str] = {}
        first_keypoints = feature_diagnostics.first_keypoints
        second_keypoints = feature_diagnostics.second_keypoints
        for index, (first_index, second_index, descriptor_distance) in enumerate(retained):
            first_point = first_keypoints[first_index].pt
            second_point = second_keypoints[second_index].pt
            correspondence_id = f"correspondence-{index:06d}"
            correspondence_ids[index] = correspondence_id
            correspondences.append(FeatureCorrespondence(
                correspondence_id=correspondence_id,
                first=FeatureObservation(
                    observation_id=pair.first.observation_id,
                    feature_index=first_index,
                    x_px=float(first_point[0]),
                    y_px=float(first_point[1]),
                ),
                second=FeatureObservation(
                    observation_id=pair.second.observation_id,
                    feature_index=second_index,
                    x_px=float(second_point[0]),
                    y_px=float(second_point[1]),
                ),
                descriptor_distance=descriptor_distance,
                geometric_inlier=bool(geometry.inlier_mask[index]),
            ))

        points: list[SparseReconstructionPoint] = []
        for index, point in enumerate(geometry.points):
            source_match_index = int(geometry.point_correspondence_ids[index].split("-")[-1])
            correspondence_id = correspondence_ids[source_match_index]
            points.append(SparseReconstructionPoint(
                point_id=f"point-{index:06d}",
                coordinates_relative=Vector3(x=float(point[0]), y=float(point[1]), z=float(point[2])),
                correspondence_id=correspondence_id,
            ))

        if self._artifact_root is None:
            return self._failure(
                pair,
                selection,
                ReconstructionFailureReason.INSUFFICIENT_CHEIRALITY,
                "Successful SfM requires an application artifact root.",
            )

        quality = self._quality(feature_diagnostics, geometry)
        try:
            artifact_metadata = self._write_artifacts(
                pair=pair,
                selection=selection,
                algorithm_id=self.algorithm_id,
                algorithm_version=self.algorithm_version,
                coordinate_frame=coordinate_frame,
                camera_poses=(
                    RelativeCameraPose(
                        observation_id=pair.first.observation_id,
                        rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                        translation_relative=Vector3(x=0.0, y=0.0, z=0.0),
                    ),
                    RelativeCameraPose(
                        observation_id=pair.second.observation_id,
                        rotation=rotation,
                        translation_relative=Vector3(x=translation[0], y=translation[1], z=translation[2]),
                    ),
                ),
                points=tuple(points),
                quality=quality,
                metadata=metadata,
                run_id=run_id,
            )
        except Exception as error:
            return self._failure(
                pair,
                selection,
                ReconstructionFailureReason.ARTIFACT_CREATION_FAILED,
                f"Failed to create reconstruction artifacts: {error}",
            )
        result = ReconstructionRunResult(
            dataset_id=pair.first.dataset_id,
            selection=selection,
            status=ReconstructionStatus.SUCCEEDED,
            sources=(pair.first, pair.second),
            selected_pair=pair,
            algorithm_id=self.algorithm_id,
            algorithm_version=self.algorithm_version,
            coordinate_frame=coordinate_frame,
            camera_poses=(
                RelativeCameraPose(
                    observation_id=pair.first.observation_id,
                    rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                    translation_relative=Vector3(x=0.0, y=0.0, z=0.0),
                ),
                RelativeCameraPose(
                    observation_id=pair.second.observation_id,
                    rotation=rotation,
                    translation_relative=Vector3(x=translation[0], y=translation[1], z=translation[2]),
                ),
            ),
            correspondences=tuple(correspondences),
            points=tuple(points),
            quality=quality,
            metadata=metadata,
            artifacts=artifact_metadata,
        )
        return result

    @staticmethod
    def _failure(
        pair: SelectedImagePair,
        selection: ReconstructionInputSelection,
        reason: ReconstructionFailureReason,
        message: str,
    ) -> ReconstructionRunResult:
        failed_reasons = {
            ReconstructionFailureReason.POSE_RECOVERY_FAILED,
            ReconstructionFailureReason.TRIANGULATION_FAILED,
            ReconstructionFailureReason.SOURCE_INTEGRITY_FAILURE,
            ReconstructionFailureReason.DECODE_FAILURE,
            ReconstructionFailureReason.INVALID_SOURCE_REFERENCE,
            ReconstructionFailureReason.ARTIFACT_CREATION_FAILED,
        }
        unavailable_reasons = {
            ReconstructionFailureReason.UNSUPPORTED_IMAGE_FORMAT,
            ReconstructionFailureReason.UNSUPPORTED_DISTORTION,
            ReconstructionFailureReason.INVALID_INTRINSICS,
            ReconstructionFailureReason.INVALID_CALIBRATION,
            ReconstructionFailureReason.DIMENSION_MISMATCH,
        }
        status = (
            ReconstructionStatus.QUALITY_REJECTED
            if reason is ReconstructionFailureReason.DEGENERATE_GEOMETRY
            else ReconstructionStatus.FAILED
            if reason in failed_reasons
            else ReconstructionStatus.NOT_AVAILABLE
            if reason in unavailable_reasons
            else ReconstructionStatus.INSUFFICIENT_DATA
        )
        return ReconstructionRunResult(
            dataset_id=pair.first.dataset_id,
            selection=selection,
            status=status,
            sources=(pair.first, pair.second),
            selected_pair=pair,
            algorithm_id=ALGORITHM_ID,
            algorithm_version=None,
            issues=(issue(reason, message),),
        )

    @staticmethod
    def _quality(feature_diagnostics: FeatureDiagnostics, geometry: GeometryDiagnostics) -> ReconstructionQuality:
        return ReconstructionQuality(
            first_feature_count=feature_diagnostics.first_feature_count,
            second_feature_count=feature_diagnostics.second_feature_count,
            candidate_correspondence_count=feature_diagnostics.candidate_match_count,
            geometric_inlier_count=geometry.geometric_inlier_count,
            triangulated_point_count=geometry.triangulated_point_count,
            rejected_point_count=geometry.rejected_point_count,
            median_reprojection_error_px=geometry.median_reprojection_error_px,
            median_parallax_degrees=geometry.median_parallax_degrees,
            first_feature_count_observed=feature_diagnostics.first_feature_count,
            second_feature_count_observed=feature_diagnostics.second_feature_count,
            ratio_filtered_match_count=feature_diagnostics.ratio_filtered_match_count,
            mutual_match_count=feature_diagnostics.mutual_match_count,
            spatial_distribution_bins=feature_diagnostics.spatial_bin_count,
            homography_inlier_ratio=geometry.homography_inlier_ratio,
            essential_matrix_inlier_count=geometry.essential_matrix_inlier_count,
            pose_support_ratio=geometry.pose_support_ratio,
            positive_depth_support_ratio=geometry.positive_depth_support_ratio,
            first_inlier_spatial_bin_count=geometry.first_inlier_spatial_bin_count,
            second_inlier_spatial_bin_count=geometry.second_inlier_spatial_bin_count,
            first_inlier_hull_area_ratio=geometry.first_inlier_hull_area_ratio,
            second_inlier_hull_area_ratio=geometry.second_inlier_hull_area_ratio,
        )

    def _write_artifacts(
        self,
        *,
        pair: SelectedImagePair,
        selection: ReconstructionInputSelection,
        algorithm_id: str,
        algorithm_version: str,
        coordinate_frame: ReconstructionCoordinateFrame,
        camera_poses: tuple[RelativeCameraPose, ...],
        points: tuple[SparseReconstructionPoint, ...],
        quality: ReconstructionQuality,
        metadata: ReconstructionMetadata,
        run_id: str | None = None,
    ) -> tuple[ReconstructionArtifactMetadata, ...]:
        import hashlib
        import json

        artifact_store = ReconstructionArtifactStore(self._artifact_root)

        manifest = {
            "schema_version": "1.0",
            "dataset_id": pair.first.dataset_id,
            "algorithm_id": algorithm_id,
            "algorithm_version": algorithm_version,
            "coordinate_frame": coordinate_frame.model_dump(mode="json"),
            "camera_poses": [pose.model_dump(mode="json") for pose in camera_poses],
            "quality": quality.model_dump(mode="json"),
            "reconstruction_metadata": metadata.model_dump(mode="json"),
            "sources": [pair.first.model_dump(mode="json"), pair.second.model_dump(mode="json")],
            "selection": selection.model_dump(mode="json"),
            "calibration_observation_id": pair.calibration_observation_id,
            "calibration_sha256": hashlib.sha256(pair.calibration.model_dump_json().encode("utf-8")).hexdigest(),
            "scale": "unknown_relative",
        }
        manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")

        lines = ["ply", "format ascii 1.0", f"element vertex {len(points)}", "property float x", "property float y", "property float z", "end_header"]
        for point in points:
            lines.append(f"{point.coordinates_relative.x:.9g} {point.coordinates_relative.y:.9g} {point.coordinates_relative.z:.9g}")
        ply_bytes = ("\n".join(lines) + "\n").encode("utf-8")

        artifacts: list[ReconstructionArtifactMetadata] = []
        try:
            for kind, filename, media_type, payload in (
                (ReconstructionArtifactKind.MANIFEST, "manifest.json", "application/json", manifest_bytes),
                (ReconstructionArtifactKind.SPARSE_POINT_CLOUD, "point-cloud.ply", "application/ply", ply_bytes),
            ):
                artifact = artifact_store.persist(
                    dataset_id=pair.first.dataset_id,
                    run_id=run_id,
                    request=ArtifactWriteRequest(kind, filename, media_type, payload),
                    source_observation_ids=(pair.first.observation_id, pair.second.observation_id),
                    coordinate_frame_id=coordinate_frame.frame_id,
                    scale_status=ScaleStatus.UNKNOWN,
                    dataset_import_id=pair.first.import_id,
                    algorithm_id=ALGORITHM_ID,
                    algorithm_version=algorithm_version,
                    serializer_format="json" if kind is ReconstructionArtifactKind.MANIFEST else "ply",
                    serializer_version="sfm_manifest_v1" if kind is ReconstructionArtifactKind.MANIFEST else "ascii_ply_1.0",
                    creation_provenance={
                        "algorithm_id": algorithm_id,
                        "algorithm_version": algorithm_version,
                        "serializer": "sfm_manifest_v1" if kind is ReconstructionArtifactKind.MANIFEST else "ascii_ply_1.0",
                    },
                )
                artifacts.append(artifact)
        except Exception:
            raise
        return tuple(artifacts)
