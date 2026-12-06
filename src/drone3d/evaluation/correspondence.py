"""Deterministic, dependency-free frame correspondence for evaluation."""

from __future__ import annotations

from collections import Counter
from math import isclose, isfinite
from typing import Iterable, Sequence

from drone3d.contracts import (
    CoordinateFrame,
    EvaluationInputIssue,
    EvaluationInputValidationReport,
    EvaluationIssueCategory,
    EvaluationIssueReason,
    EvaluationPoseDirection,
    EvaluationPoseSample,
    EvaluationRequest,
    EvaluationRequestStatus,
    FrameCorrespondence,
    FrameCorrespondenceReport,
)


def _duplicates(frame_ids: Sequence[str]) -> tuple[str, ...]:
    counts = Counter(frame_ids)
    return tuple(sorted(frame_id for frame_id, count in counts.items() if count > 1))


def _issue(
    category: EvaluationIssueCategory,
    reason: EvaluationIssueReason,
    message: str,
    frame_id: str | None = None,
) -> EvaluationInputIssue:
    return EvaluationInputIssue(
        category=category,
        reason=reason,
        message=message,
        frame_id=frame_id,
    )


def correspond_frames(
    prediction_frame_ids: Iterable[str],
    ground_truth_frame_ids: Iterable[str],
) -> FrameCorrespondenceReport:
    """Match frame IDs exactly and preserve original source indices."""

    prediction = tuple(prediction_frame_ids)
    ground_truth = tuple(ground_truth_frame_ids)

    duplicate_predictions = _duplicates(prediction)
    duplicate_ground_truth = _duplicates(ground_truth)

    prediction_unique = set(prediction)
    ground_truth_unique = set(ground_truth)

    missing_prediction = tuple(sorted(ground_truth_unique - prediction_unique))
    missing_ground_truth = tuple(sorted(prediction_unique - ground_truth_unique))
    unmatched_prediction = tuple(sorted(prediction_unique - ground_truth_unique))
    unmatched_ground_truth = tuple(sorted(ground_truth_unique - prediction_unique))

    prediction_indices = {
        frame_id: prediction.index(frame_id)
        for frame_id in prediction_unique
        if frame_id not in duplicate_predictions
    }
    ground_truth_indices = {
        frame_id: ground_truth.index(frame_id)
        for frame_id in ground_truth_unique
        if frame_id not in duplicate_ground_truth
    }

    correspondences = tuple(
        FrameCorrespondence(
            frame_id=frame_id,
            prediction_source_index=prediction_indices[frame_id],
            ground_truth_source_index=ground_truth_indices[frame_id],
        )
        for frame_id in prediction
        if frame_id in ground_truth_unique
        and frame_id not in duplicate_predictions
        and frame_id not in duplicate_ground_truth
    )

    return FrameCorrespondenceReport(
        correspondences=correspondences,
        duplicate_prediction_frame_ids=duplicate_predictions,
        duplicate_ground_truth_frame_ids=duplicate_ground_truth,
        missing_prediction_frames=missing_prediction,
        missing_ground_truth_frames=missing_ground_truth,
        unmatched_prediction_frames=unmatched_prediction,
        unmatched_ground_truth_frames=unmatched_ground_truth,
    )


def _valid_rigid_pose(sample: EvaluationPoseSample) -> bool:
    matrix = sample.transform.matrix
    if any(not isfinite(value) for row in matrix for value in row):
        return False
    if any(
        matrix[3][column] != expected
        for column, expected in zip(range(4), (0.0, 0.0, 0.0, 1.0), strict=True)
    ):
        return False

    rotation = tuple(tuple(matrix[row][column] for column in range(3)) for row in range(3))
    for row in range(3):
        for other in range(3):
            dot = sum(rotation[row][axis] * rotation[other][axis] for axis in range(3))
            if not isclose(dot, 1.0 if row == other else 0.0, rel_tol=0.0, abs_tol=1e-6):
                return False
    determinant = (
        rotation[0][0] * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
        - rotation[0][1] * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][1])
        + rotation[0][2] * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0])
    )
    return isclose(determinant, 1.0, rel_tol=0.0, abs_tol=1e-6)


def validate_evaluation_inputs(
    request: EvaluationRequest,
    *,
    prediction_poses: Sequence[EvaluationPoseSample] = (),
    ground_truth_poses: Sequence[EvaluationPoseSample] = (),
) -> EvaluationInputValidationReport:
    """Validate frame correspondence and scientific pose/reference semantics."""

    issues: list[EvaluationInputIssue] = []
    report = correspond_frames(request.prediction.frame_ids, request.ground_truth.frame_ids)

    if not request.prediction.frame_ids and not request.ground_truth.frame_ids:
        issues.append(_issue(
            EvaluationIssueCategory.INVALID_REQUEST,
            EvaluationIssueReason.EMPTY_FRAME_IDS,
            "Prediction and ground-truth frame ID lists are both empty.",
        ))
    elif not request.prediction.frame_ids:
        issues.append(_issue(
            EvaluationIssueCategory.INVALID_REQUEST,
            EvaluationIssueReason.EMPTY_FRAME_IDS,
            "Prediction frame ID list is empty.",
        ))
    elif not request.ground_truth.frame_ids:
        issues.append(_issue(
            EvaluationIssueCategory.INVALID_REQUEST,
            EvaluationIssueReason.EMPTY_FRAME_IDS,
            "Ground-truth frame ID list is empty.",
        ))

    for frame_id in report.duplicate_prediction_frame_ids:
        issues.append(_issue(
            EvaluationIssueCategory.INVALID_PREDICTION_DATA,
            EvaluationIssueReason.DUPLICATE_PREDICTION_FRAME_ID,
            "Prediction data contains duplicate frame ID.",
            frame_id,
        ))
    for frame_id in report.duplicate_ground_truth_frame_ids:
        issues.append(_issue(
            EvaluationIssueCategory.INVALID_GROUND_TRUTH_DATA,
            EvaluationIssueReason.DUPLICATE_GROUND_TRUTH_FRAME_ID,
            "Ground-truth data contains duplicate frame ID.",
            frame_id,
        ))

    for frame_id in report.missing_prediction_frames:
        issues.append(_issue(
            EvaluationIssueCategory.INSUFFICIENT_GROUND_TRUTH_COVERAGE,
            EvaluationIssueReason.MISSING_PREDICTION_FRAME,
            "Ground-truth frame has no prediction frame.",
            frame_id,
        ))
    for frame_id in report.missing_ground_truth_frames:
        issues.append(_issue(
            EvaluationIssueCategory.INVALID_PREDICTION_DATA,
            EvaluationIssueReason.MISSING_GROUND_TRUTH_FRAME,
            "Prediction frame has no ground-truth frame.",
            frame_id,
        ))
    for frame_id in report.unmatched_prediction_frames:
        issues.append(_issue(
            EvaluationIssueCategory.INVALID_PREDICTION_DATA,
            EvaluationIssueReason.UNMATCHED_PREDICTION_FRAME,
            "Prediction frame is unmatched by stable frame ID.",
            frame_id,
        ))
    for frame_id in report.unmatched_ground_truth_frames:
        issues.append(_issue(
            EvaluationIssueCategory.INSUFFICIENT_GROUND_TRUTH_COVERAGE,
            EvaluationIssueReason.UNMATCHED_GROUND_TRUTH_FRAME,
            "Ground-truth frame is unmatched by stable frame ID.",
            frame_id,
        ))

    if request.prediction.coordinate_frame != request.ground_truth.coordinate_frame:
        issues.append(_issue(
            EvaluationIssueCategory.INCOMPATIBLE_COORDINATE_SEMANTICS,
            EvaluationIssueReason.COORDINATE_FRAME_MISMATCH,
            "Prediction and ground-truth coordinate frames differ.",
        ))
    if request.prediction.pose_direction != request.ground_truth.pose_direction:
        issues.append(_issue(
            EvaluationIssueCategory.INCOMPATIBLE_COORDINATE_SEMANTICS,
            EvaluationIssueReason.INVALID_POSE_DIRECTION,
            "Prediction and ground-truth pose directions differ.",
        ))
    if request.prediction.translation_unit != request.ground_truth.translation_unit:
        issues.append(_issue(
            EvaluationIssueCategory.INCOMPATIBLE_COORDINATE_SEMANTICS,
            EvaluationIssueReason.TRANSLATION_UNIT_MISMATCH,
            "Prediction and ground-truth translation units differ.",
        ))
    if request.prediction.scale_status != request.ground_truth.scale_status:
        issues.append(_issue(
            EvaluationIssueCategory.INCOMPATIBLE_COORDINATE_SEMANTICS,
            EvaluationIssueReason.SCALE_MISMATCH,
            "Prediction and ground-truth scale statuses differ.",
        ))

    if len(report.correspondences) < request.configuration.minimum_correspondence_count:
        issues.append(_issue(
            EvaluationIssueCategory.INSUFFICIENT_GROUND_TRUTH_COVERAGE,
            EvaluationIssueReason.MISSING_PREDICTION_FRAME,
            "Accepted correspondence count is below the configured minimum.",
        ))

    if request.configuration.require_exact_frame_coverage:
        if report.missing_prediction_frames or report.missing_ground_truth_frames:
            issues.append(_issue(
                EvaluationIssueCategory.INSUFFICIENT_GROUND_TRUTH_COVERAGE,
                EvaluationIssueReason.MISSING_PREDICTION_FRAME,
                "Exact frame coverage was required but complete coverage was not available.",
            ))

    def validate_pose_samples(
        samples: Sequence[EvaluationPoseSample],
        *,
        category: EvaluationIssueCategory,
        reference_frame: CoordinateFrame,
        reference_direction,
        reference_unit,
        reference_scale,
        frame_ids: tuple[str, ...],
    ) -> None:
        counts = Counter(sample.frame_id for sample in samples)
        for frame_id, count in sorted(counts.items(), key=lambda item: item[0]):
            if count > 1:
                issues.append(_issue(
                    category,
                    EvaluationIssueReason.DUPLICATE_PREDICTION_FRAME_ID
                    if category is EvaluationIssueCategory.INVALID_PREDICTION_DATA
                    else EvaluationIssueReason.DUPLICATE_GROUND_TRUTH_FRAME_ID,
                    "Pose samples contain duplicate frame ID.",
                    frame_id,
                ))
        for sample in samples:
            if sample.frame_id not in frame_ids:
                issues.append(_issue(
                    category,
                    EvaluationIssueReason.INVALID_FRAME_ID,
                    "Pose sample frame ID is absent from the declared reference.",
                    sample.frame_id,
                ))
            if sample.coordinate_frame != reference_frame:
                issues.append(_issue(
                    EvaluationIssueCategory.INCOMPATIBLE_COORDINATE_SEMANTICS,
                    EvaluationIssueReason.COORDINATE_FRAME_MISMATCH,
                    "Pose sample coordinate frame differs from the reference.",
                    sample.frame_id,
                ))
            if sample.pose_direction != reference_direction:
                issues.append(_issue(
                    EvaluationIssueCategory.INCOMPATIBLE_COORDINATE_SEMANTICS,
                    EvaluationIssueReason.INVALID_POSE_DIRECTION,
                    "Pose sample direction differs from the reference.",
                    sample.frame_id,
                ))
            if sample.translation_unit != reference_unit:
                issues.append(_issue(
                    EvaluationIssueCategory.INCOMPATIBLE_COORDINATE_SEMANTICS,
                    EvaluationIssueReason.TRANSLATION_UNIT_MISMATCH,
                    "Pose sample translation unit differs from the reference.",
                    sample.frame_id,
                ))
            if sample.scale_status != reference_scale:
                issues.append(_issue(
                    EvaluationIssueCategory.INCOMPATIBLE_COORDINATE_SEMANTICS,
                    EvaluationIssueReason.SCALE_MISMATCH,
                    "Pose sample scale status differs from the reference.",
                    sample.frame_id,
                ))

            if not _valid_rigid_pose(sample):
                issues.append(_issue(
                    category,
                    EvaluationIssueReason.INVALID_POSE_VALUE,
                    "Pose matrix is non-finite or not a right-handed rigid transform.",
                    sample.frame_id,
                ))

            expected_direction = (
                (CoordinateFrame.CAMERA_OPTICAL, CoordinateFrame.WORLD_ENU)
                if sample.pose_direction is EvaluationPoseDirection.CAMERA_TO_WORLD
                else (CoordinateFrame.WORLD_ENU, CoordinateFrame.CAMERA_OPTICAL)
            )
            transform = sample.transform
            if (transform.source_frame, transform.destination_frame) != expected_direction:
                issues.append(_issue(
                    EvaluationIssueCategory.INCOMPATIBLE_COORDINATE_SEMANTICS,
                    EvaluationIssueReason.INVALID_POSE_DIRECTION,
                    "Pose matrix frame direction contradicts the declared pose direction.",
                    sample.frame_id,
                ))

    validate_pose_samples(
        prediction_poses,
        category=EvaluationIssueCategory.INVALID_PREDICTION_DATA,
        reference_frame=request.prediction.coordinate_frame,
        reference_direction=request.prediction.pose_direction,
        reference_unit=request.prediction.translation_unit,
        reference_scale=request.prediction.scale_status,
        frame_ids=request.prediction.frame_ids,
    )
    validate_pose_samples(
        ground_truth_poses,
        category=EvaluationIssueCategory.INVALID_GROUND_TRUTH_DATA,
        reference_frame=request.ground_truth.coordinate_frame,
        reference_direction=request.ground_truth.pose_direction,
        reference_unit=request.ground_truth.translation_unit,
        reference_scale=request.ground_truth.scale_status,
        frame_ids=request.ground_truth.frame_ids,
    )

    status = EvaluationRequestStatus.REJECTED if issues else EvaluationRequestStatus.VALID
    return EvaluationInputValidationReport(
        status=status,
        issues=tuple(issues),
        correspondence=report,
    )
