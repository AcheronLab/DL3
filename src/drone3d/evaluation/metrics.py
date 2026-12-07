"""Model-independent metric interface and trajectory metric implementations."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Protocol, Sequence

from drone3d.contracts import (
    AlignmentMode,
    CoordinateFrame,
    EvaluationPoseDirection,
    EvaluationPoseSample,
    EvaluationRequest,
    EvaluationTranslationUnit,
    MetricAggregateReport,
    MetricAlignment,
    MetricDiagnostic,
    MetricResult,
    MetricStatus,
    Position3D,
    RigidTransform,
    RPEFrameInterval,
    ScaleStatus,
    Vector3,
)
from drone3d.evaluation.geometry import evaluate_trajectory


@dataclass(frozen=True)
class MetricCapability:
    metric_id: str
    name: str
    version: str
    required_coordinate_frames: tuple[CoordinateFrame, ...]
    required_scale_statuses: tuple[ScaleStatus, ...]
    supported_alignments: tuple[AlignmentMode, ...]
    minimum_valid_samples: int
    output_units: tuple[tuple[str, str], ...] = ()
    supported_pose_directions: tuple[EvaluationPoseDirection, ...] = ()


class MetricImplementation(Protocol):
    capability: MetricCapability

    def execute(
        self,
        request: EvaluationRequest,
        prediction_poses: Sequence[EvaluationPoseSample],
        ground_truth_poses: Sequence[EvaluationPoseSample],
        configuration: dict[str, object],
    ) -> MetricResult: ...


def _diagnostic(code: str, message: str, frame_id: str | None = None) -> MetricDiagnostic:
    return MetricDiagnostic(code=code, message=message, frame_id=frame_id)


def _common_semantics_valid(
    request: EvaluationRequest,
    prediction_poses: Sequence[EvaluationPoseSample],
    ground_truth_poses: Sequence[EvaluationPoseSample],
) -> tuple[MetricResult | None, dict[str, EvaluationPoseSample], dict[str, EvaluationPoseSample]]:
    prediction_by_id = {pose.frame_id: pose for pose in prediction_poses}
    ground_truth_by_id = {pose.frame_id: pose for pose in ground_truth_poses}

    if len(prediction_by_id) != len(prediction_poses):
        return (
            MetricResult(
                metric_id="invalid",
                metric_name="Invalid",
                metric_version="0",
                evaluation_id=request.evaluation_id,
                status=MetricStatus.INVALID_INPUT,
                rejected_sample_count=len(prediction_poses),
                diagnostics=(_diagnostic("duplicate_prediction_frame_id", "Duplicate prediction frame ID."),),
            ),
            prediction_by_id,
            ground_truth_by_id,
        )
    if len(ground_truth_by_id) != len(ground_truth_poses):
        return (
            MetricResult(
                metric_id="invalid",
                metric_name="Invalid",
                metric_version="0",
                evaluation_id=request.evaluation_id,
                status=MetricStatus.INVALID_INPUT,
                rejected_sample_count=len(ground_truth_poses),
                diagnostics=(_diagnostic("duplicate_ground_truth_frame_id", "Duplicate ground-truth frame ID."),),
            ),
            prediction_by_id,
            ground_truth_by_id,
        )

    for pose in (*prediction_poses, *ground_truth_poses):
        if not all(math.isfinite(value) for row in pose.transform.matrix for value in row):
            return (
                MetricResult(
                    metric_id="invalid",
                    metric_name="Invalid",
                    metric_version="0",
                    evaluation_id=request.evaluation_id,
                    status=MetricStatus.INVALID_INPUT,
                    diagnostics=(_diagnostic("invalid_pose_value", "Pose contains a non-finite value.", pose.frame_id),),
                ),
                prediction_by_id,
                ground_truth_by_id,
            )

    if request.prediction.coordinate_frame != request.ground_truth.coordinate_frame:
        return (
            MetricResult(
                metric_id="invalid",
                metric_name="Invalid",
                metric_version="0",
                evaluation_id=request.evaluation_id,
                status=MetricStatus.INVALID_INPUT,
                diagnostics=(_diagnostic("coordinate_frame_mismatch", "Prediction and ground truth use different coordinate frames."),),
            ),
            prediction_by_id,
            ground_truth_by_id,
        )
    if request.prediction.pose_direction != request.ground_truth.pose_direction:
        return (
            MetricResult(
                metric_id="invalid",
                metric_name="Invalid",
                metric_version="0",
                evaluation_id=request.evaluation_id,
                status=MetricStatus.INVALID_INPUT,
                diagnostics=(_diagnostic("pose_direction_mismatch", "Prediction and ground truth use different pose directions."),),
            ),
            prediction_by_id,
            ground_truth_by_id,
        )
    if request.prediction.translation_unit != request.ground_truth.translation_unit:
        return (
            MetricResult(
                metric_id="invalid",
                metric_name="Invalid",
                metric_version="0",
                evaluation_id=request.evaluation_id,
                status=MetricStatus.INVALID_INPUT,
                diagnostics=(_diagnostic("translation_unit_mismatch", "Prediction and ground truth use different translation units."),),
            ),
            prediction_by_id,
            ground_truth_by_id,
        )
    if request.prediction.scale_status != request.ground_truth.scale_status:
        return (
            MetricResult(
                metric_id="invalid",
                metric_name="Invalid",
                metric_version="0",
                evaluation_id=request.evaluation_id,
                status=MetricStatus.INVALID_INPUT,
                diagnostics=(_diagnostic("scale_mismatch", "Prediction and ground truth use different scale statuses."),),
            ),
            prediction_by_id,
            ground_truth_by_id,
        )

    return None, prediction_by_id, ground_truth_by_id


class ATEMetric:
    metric_id = "ate"
    metric_name = "Absolute Trajectory Error"
    metric_version = "1.0"
    capability = MetricCapability(
        metric_id=metric_id,
        name=metric_name,
        version=metric_version,
        required_coordinate_frames=(CoordinateFrame.WORLD_ENU,),
        required_scale_statuses=(ScaleStatus.METRIC, ScaleStatus.RELATIVE, ScaleStatus.ESTIMATED, ScaleStatus.EXTERNALLY_CALIBRATED),
        supported_alignments=(AlignmentMode.SE3, AlignmentMode.SIM3),
        minimum_valid_samples=3,
        output_units=(
            ("ate_rmse_m", "m"),
            ("ate_mean_m", "m"),
            ("ate_median_m", "m"),
            ("ate_max_m", "m"),
        ),
        supported_pose_directions=(EvaluationPoseDirection.CAMERA_TO_WORLD,),
    )

    def execute(
        self,
        request: EvaluationRequest,
        prediction_poses: Sequence[EvaluationPoseSample],
        ground_truth_poses: Sequence[EvaluationPoseSample],
        configuration: dict[str, object],
    ) -> MetricResult:
        common, prediction_by_id, ground_truth_by_id = _common_semantics_valid(
            request,
            prediction_poses,
            ground_truth_poses,
        )
        if common is not None:
            return common.model_copy(update={
                "metric_id": self.metric_id,
                "metric_name": self.metric_name,
                "metric_version": self.metric_version,
                "evaluation_id": request.evaluation_id,
            })

        alignment_value = configuration.get("alignment", "sim3")
        try:
            alignment = AlignmentMode(alignment_value)
        except ValueError:
            return MetricResult(
                metric_id=self.metric_id,
                metric_name=self.metric_name,
                metric_version=self.metric_version,
                evaluation_id=request.evaluation_id,
                status=MetricStatus.INVALID_INPUT,
                diagnostics=(_diagnostic("invalid_alignment", "ATE alignment must be se3 or sim3."),),
                configuration=configuration,
            )
        if alignment not in self.capability.supported_alignments:
            return MetricResult(
                metric_id=self.metric_id,
                metric_name=self.metric_name,
                metric_version=self.metric_version,
                evaluation_id=request.evaluation_id,
                status=MetricStatus.NOT_SUPPORTED,
                diagnostics=(_diagnostic("alignment_not_supported", "ATE does not support the requested alignment."),),
                configuration=configuration,
            )

        if (
            alignment is AlignmentMode.SE3
            and request.prediction.scale_status not in (
                ScaleStatus.METRIC,
                ScaleStatus.ESTIMATED,
                ScaleStatus.EXTERNALLY_CALIBRATED,
            )
        ):
            return MetricResult(
                metric_id=self.metric_id,
                metric_name=self.metric_name,
                metric_version=self.metric_version,
                evaluation_id=request.evaluation_id,
                status=MetricStatus.INVALID_INPUT,
                diagnostics=(_diagnostic("nonmetric_se3_ate", "SE(3) ATE requires metric or explicitly calibrated scale."),),
                configuration=configuration,
            )
        if request.prediction.scale_status is ScaleStatus.UNKNOWN:
            if alignment is AlignmentMode.SE3:
                return MetricResult(
                    metric_id=self.metric_id,
                    metric_name=self.metric_name,
                    metric_version=self.metric_version,
                    evaluation_id=request.evaluation_id,
                    status=MetricStatus.INVALID_INPUT,
                    diagnostics=(_diagnostic("unknown_scale_metric_ate", "Unknown-relative trajectory cannot support metric SE(3) ATE."),),
                    configuration=configuration,
                )
            if alignment is AlignmentMode.SIM3:
                return MetricResult(
                    metric_id=self.metric_id,
                    metric_name=self.metric_name,
                    metric_version=self.metric_version,
                    evaluation_id=request.evaluation_id,
                    status=MetricStatus.INVALID_INPUT,
                    output_unit="meter",
                    diagnostics=(_diagnostic("unknown_scale_unmodified_metric_result", "Unknown-relative trajectory requires an explicit scale procedure; unmodified metric ATE is unavailable."),),
                    configuration=configuration,
                )

        matched_ids = [
            frame_id
            for frame_id in request.prediction.frame_ids
            if frame_id in prediction_by_id and frame_id in ground_truth_by_id
        ]
        if len(matched_ids) < 3:
            return MetricResult(
                metric_id=self.metric_id,
                metric_name=self.metric_name,
                metric_version=self.metric_version,
                evaluation_id=request.evaluation_id,
                status=MetricStatus.INSUFFICIENT_DATA,
                rejected_sample_count=len(prediction_poses) + len(ground_truth_poses),
                diagnostics=(_diagnostic("insufficient_ate_samples", "ATE requires at least three matched positions."),),
                configuration=configuration,
            )

        ground_truth_positions: list[Position3D] = []
        prediction_positions: list[Position3D] = []
        rejected = 0
        for frame_id in matched_ids:
            ground_truth_pose = ground_truth_by_id[frame_id]
            prediction_pose = prediction_by_id[frame_id]
            ground_truth_translation = ground_truth_pose.transform.matrix
            prediction_translation = prediction_pose.transform.matrix
            ground_truth_positions.append(Position3D(
                coordinates_m=Vector3(
                    x=float(ground_truth_translation[0][3]),
                    y=float(ground_truth_translation[1][3]),
                    z=float(ground_truth_translation[2][3]),
                ),
                frame=ground_truth_pose.coordinate_frame,
            ))
            prediction_positions.append(Position3D(
                coordinates_m=Vector3(
                    x=float(prediction_translation[0][3]),
                    y=float(prediction_translation[1][3]),
                    z=float(prediction_translation[2][3]),
                ),
                frame=prediction_pose.coordinate_frame,
            ))

        try:
            result = evaluate_trajectory(
                ground_truth_positions,
                prediction_positions,
                alignment_mode=alignment.value,
            )
        except Exception as error:
            return MetricResult(
                metric_id=self.metric_id,
                metric_name=self.metric_name,
                metric_version=self.metric_version,
                evaluation_id=request.evaluation_id,
                status=MetricStatus.INVALID_INPUT,
                rejected_sample_count=len(matched_ids) + rejected,
                diagnostics=(_diagnostic("ate_alignment_failed", str(error)),),
                configuration=configuration,
            )

        scale_changed = alignment is AlignmentMode.SIM3
        return MetricResult(
            metric_id=self.metric_id,
            metric_name=self.metric_name,
            metric_version=self.metric_version,
            evaluation_id=request.evaluation_id,
            status=MetricStatus.PARTIAL if rejected else MetricStatus.SUCCESS,
            numeric_result={
                "ate_rmse_m": result.ate_rmse_m,
                "ate_mean_m": result.ate_mean_m,
                "ate_median_m": result.ate_median_m,
                "ate_max_m": result.ate_max_m,
            },
            output_unit="m",
            valid_sample_count=len(matched_ids),
            rejected_sample_count=rejected,
            alignment=MetricAlignment(
                mode=alignment,
                scale_changed_interpretation=scale_changed,
                source_frame=request.prediction.coordinate_frame,
                destination_frame=request.ground_truth.coordinate_frame,
            ),
            configuration=configuration,
        )


def _matrix_multiply(left: tuple, right: tuple) -> tuple:
    return tuple(
        tuple(
            sum(left[row][column] * right[column][other] for column in range(4))
            for other in range(4)
        )
        for row in range(4)
    )


def _matrix_inverse(matrix: tuple) -> tuple:
    rotation = tuple(tuple(matrix[row][column] for column in range(3)) for row in range(3))
    rotation_t = tuple(tuple(rotation[column][row] for column in range(3)) for row in range(3))
    translation = tuple(matrix[row][3] for row in range(3))
    inverse_translation = tuple(
        -sum(rotation_t[row][column] * translation[column] for column in range(3))
        for row in range(3)
    )
    return (
        (*rotation_t[0], inverse_translation[0]),
        (*rotation_t[1], inverse_translation[1]),
        (*rotation_t[2], inverse_translation[2]),
        (0.0, 0.0, 0.0, 1.0),
    )


def _relative_transform(
    first: RigidTransform,
    second: RigidTransform,
    pose_direction: EvaluationPoseDirection,
) -> tuple:
    """Construct relative SE(3) without conversion or pose-direction inference."""

    first_matrix = first.matrix
    second_matrix = second.matrix
    if pose_direction is EvaluationPoseDirection.CAMERA_TO_WORLD:
        return _matrix_multiply(_matrix_inverse(first_matrix), second_matrix)
    return _matrix_multiply(second_matrix, _matrix_inverse(first_matrix))


def _matrix_error(ground_truth_relative: tuple, prediction_relative: tuple) -> tuple:
    return _matrix_multiply(_matrix_inverse(ground_truth_relative), prediction_relative)


def _rotation_angle_degrees(transform: RigidTransform) -> float:
    return _rotation_angle_from_matrix(transform.matrix)


def _rotation_angle_from_matrix(matrix: tuple) -> float:
    cosine = max(-1.0, min(1.0, (matrix[0][0] + matrix[1][1] + matrix[2][2] - 1.0) / 2.0))
    return math.degrees(math.acos(cosine))


class RPEMetric:
    metric_id = "rpe"
    metric_name = "Relative Pose Error"
    metric_version = "1.0"

    capability = MetricCapability(
        metric_id=metric_id,
        name=metric_name,
        version=metric_version,
        required_coordinate_frames=(CoordinateFrame.WORLD_ENU, CoordinateFrame.CAMERA_OPTICAL),
        required_scale_statuses=(ScaleStatus.METRIC, ScaleStatus.ESTIMATED, ScaleStatus.EXTERNALLY_CALIBRATED),
        supported_alignments=(AlignmentMode.NONE,),
        minimum_valid_samples=1,
        output_units=(
            ("rpe_translation_mean_m", "m"),
            ("rpe_translation_rmse_m", "m"),
            ("rpe_rotation_mean_deg", "deg"),
            ("rpe_rotation_rmse_deg", "deg"),
        ),
        supported_pose_directions=(
            EvaluationPoseDirection.CAMERA_TO_WORLD,
            EvaluationPoseDirection.WORLD_TO_CAMERA,
        ),
    )

    def execute(
        self,
        request: EvaluationRequest,
        prediction_poses: Sequence[EvaluationPoseSample],
        ground_truth_poses: Sequence[EvaluationPoseSample],
        configuration: dict[str, object],
    ) -> MetricResult:
        common, prediction_by_id, ground_truth_by_id = _common_semantics_valid(
            request,
            prediction_poses,
            ground_truth_poses,
        )
        if common is not None:
            return common.model_copy(update={
                "metric_id": self.metric_id,
                "metric_name": self.metric_name,
                "metric_version": self.metric_version,
                "evaluation_id": request.evaluation_id,
            })

        interval_value = configuration.get("frame_interval", RPEFrameInterval.CONSECUTIVE_CORRESPONDENCES.value)
        try:
            interval = RPEFrameInterval(interval_value)
        except ValueError:
            return MetricResult(
                metric_id=self.metric_id,
                metric_name=self.metric_name,
                metric_version=self.metric_version,
                evaluation_id=request.evaluation_id,
                status=MetricStatus.NOT_SUPPORTED,
                diagnostics=(_diagnostic("interval_not_supported", "Only consecutive correspondence intervals are supported."),),
                configuration=configuration,
            )

        if request.prediction.scale_status not in (
            ScaleStatus.METRIC,
            ScaleStatus.ESTIMATED,
            ScaleStatus.EXTERNALLY_CALIBRATED,
        ):
            return MetricResult(
                metric_id=self.metric_id,
                metric_name=self.metric_name,
                metric_version=self.metric_version,
                evaluation_id=request.evaluation_id,
                status=MetricStatus.INVALID_INPUT,
                diagnostics=(_diagnostic("unknown_scale_rpe", "Unknown-relative RPE requires a metric scale or an explicit scale procedure."),),
                configuration=configuration,
            )

        matched_ids = [
            frame_id
            for frame_id in request.prediction.frame_ids
            if frame_id in prediction_by_id and frame_id in ground_truth_by_id
        ]
        if len(matched_ids) < 2:
            return MetricResult(
                metric_id=self.metric_id,
                metric_name=self.metric_name,
                metric_version=self.metric_version,
                evaluation_id=request.evaluation_id,
                status=MetricStatus.INSUFFICIENT_DATA,
                diagnostics=(_diagnostic("insufficient_rpe_samples", "RPE requires at least two matched poses."),),
                configuration=configuration,
            )

        translation_errors: list[float] = []
        rotation_errors: list[float] = []
        rejected = 0
        for first_id, second_id in zip(matched_ids[:-1], matched_ids[1:], strict=True):
            prediction_first_index = request.prediction.frame_ids.index(first_id)
            prediction_second_index = request.prediction.frame_ids.index(second_id)
            ground_truth_first_index = request.ground_truth.frame_ids.index(first_id)
            ground_truth_second_index = request.ground_truth.frame_ids.index(second_id)
            if (
                abs(prediction_second_index - prediction_first_index) != 1
                or abs(ground_truth_second_index - ground_truth_first_index) != 1
            ):
                rejected += 1
                continue
            prediction_relative = _relative_transform(
                prediction_by_id[first_id].transform,
                prediction_by_id[second_id].transform,
                request.prediction.pose_direction,
            )
            ground_truth_relative = _relative_transform(
                ground_truth_by_id[first_id].transform,
                ground_truth_by_id[second_id].transform,
                request.ground_truth.pose_direction,
            )

            error_transform = _matrix_error(ground_truth_relative, prediction_relative)
            translation = error_transform
            x, y, z = translation[0][3], translation[1][3], translation[2][3]
            distance = math.sqrt(x * x + y * y + z * z)
            rotation_error = _rotation_angle_from_matrix(error_transform)
            if not math.isfinite(distance) or not math.isfinite(rotation_error):
                rejected += 1
                continue
            translation_errors.append(distance)
            rotation_errors.append(rotation_error)

        if not translation_errors:
            return MetricResult(
                metric_id=self.metric_id,
                metric_name=self.metric_name,
                metric_version=self.metric_version,
                evaluation_id=request.evaluation_id,
                status=MetricStatus.INVALID_INPUT,
                rejected_sample_count=rejected,
                diagnostics=(_diagnostic("no_valid_rpe_samples", "No valid RPE relative-pose samples remain."),),
                configuration=configuration,
            )

        status = MetricStatus.PARTIAL if rejected else MetricStatus.SUCCESS
        return MetricResult(
            metric_id=self.metric_id,
            metric_name=self.metric_name,
            metric_version=self.metric_version,
            evaluation_id=request.evaluation_id,
            status=status,
            numeric_result={
                "rpe_translation_mean_m": sum(translation_errors) / len(translation_errors),
                "rpe_translation_rmse_m": math.sqrt(sum(value * value for value in translation_errors) / len(translation_errors)),
                "rpe_rotation_mean_deg": sum(rotation_errors) / len(rotation_errors),
                "rpe_rotation_rmse_deg": math.sqrt(sum(value * value for value in rotation_errors) / len(rotation_errors)),
            },
            output_unit="m_and_deg",
            valid_sample_count=len(translation_errors),
            rejected_sample_count=rejected,
            alignment=MetricAlignment(
                mode=AlignmentMode.NONE,
                scale_changed_interpretation=False,
                source_frame=request.prediction.coordinate_frame,
                destination_frame=request.ground_truth.coordinate_frame,
            ),
            configuration={**configuration, "frame_interval": interval.value},
        )


class MetricEngine:
    """Resolve and execute independent metric implementations deterministically."""

    def __init__(self, implementations: Iterable[MetricImplementation] | None = None) -> None:
        if implementations is None:
            implementations = (ATEMetric(), RPEMetric())
        self._implementations = {
            implementation.capability.metric_id: implementation
            for implementation in implementations
        }

    @property
    def metric_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._implementations))

    def capability_for(self, metric_id: str) -> MetricCapability | None:
        """Resolve metric requirements without executing the metric."""

        implementation = self._implementations.get(metric_id)
        return None if implementation is None else implementation.capability

    def execute(
        self,
        request: EvaluationRequest,
        prediction_poses: Sequence[EvaluationPoseSample],
        ground_truth_poses: Sequence[EvaluationPoseSample],
        *,
        metric_ids: Sequence[str],
        configuration: dict[str, dict[str, object]] | None = None,
    ) -> MetricAggregateReport:
        configuration = configuration or {}
        results: list[MetricResult] = []
        for metric_id in tuple(dict.fromkeys(metric_ids)):
            implementation = self._implementations.get(metric_id)
            if implementation is None:
                results.append(MetricResult(
                    metric_id=metric_id,
                    metric_name="Unsupported metric",
                    metric_version="0",
                    evaluation_id=request.evaluation_id,
                    status=MetricStatus.NOT_SUPPORTED,
                    diagnostics=(_diagnostic("unsupported_metric", f"Metric is not registered: {metric_id}"),),
                ))
                continue
            metric_configuration = configuration.get(metric_id, {})
            try:
                result = implementation.execute(
                    request,
                    prediction_poses,
                    ground_truth_poses,
                    metric_configuration,
                )
            except Exception as error:
                result = MetricResult(
                    metric_id=metric_id,
                    metric_name=implementation.capability.name,
                    metric_version=implementation.capability.version,
                    evaluation_id=request.evaluation_id,
                    status=MetricStatus.FAILED,
                    diagnostics=(_diagnostic("metric_execution_failed", str(error)),),
                    configuration=metric_configuration,
                )
            results.append(result)
        return MetricAggregateReport(
            evaluation_id=request.evaluation_id,
            results=tuple(results),
        )
