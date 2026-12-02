"""Small, deterministic trajectory and depth evaluators using Python math only."""

from __future__ import annotations

from math import copysign, hypot, isfinite, log, sqrt
from statistics import median
from typing import Literal, Sequence

from pydantic import Field, field_validator

from drone3d.contracts import (
    CoordinateFrame,
    Position3D,
    SimilarityTransform,
    Vector3,
)
from drone3d.contracts.base import ContractModel

AlignmentMode = Literal["se3", "sim3"]
_EIGEN_EPSILON = 1e-15
_RANK_TOLERANCE = 1e-10


class TrajectoryEvaluationResult(ContractModel):
    """Absolute trajectory errors after an explicit rigid or similarity fit."""

    frame: CoordinateFrame
    alignment_mode: AlignmentMode
    sample_count: int = Field(ge=3)
    alignment: SimilarityTransform
    ate_rmse_m: float = Field(ge=0)
    ate_mean_m: float = Field(ge=0)
    ate_median_m: float = Field(ge=0)
    ate_max_m: float = Field(ge=0)

    @field_validator("ate_rmse_m", "ate_mean_m", "ate_median_m", "ate_max_m")
    @classmethod
    def finite_metrics(cls, value: float) -> float:
        if not isfinite(value):
            raise ValueError("trajectory evaluation metrics must be finite")
        return value


class DepthEvaluationResult(ContractModel):
    """Common monocular depth metrics over explicitly valid positive samples."""

    valid_pixel_count: int = Field(gt=0)
    ignored_pixel_count: int = Field(ge=0)
    absolute_error_mean: float = Field(ge=0)
    rmse: float = Field(ge=0)
    absolute_relative_error: float = Field(ge=0)
    squared_relative_error: float = Field(ge=0)
    log_rmse: float = Field(ge=0)
    delta_1: float = Field(ge=0, le=1)
    delta_2: float = Field(ge=0, le=1)
    delta_3: float = Field(ge=0, le=1)

    @field_validator(
        "absolute_error_mean",
        "rmse",
        "absolute_relative_error",
        "squared_relative_error",
        "log_rmse",
        "delta_1",
        "delta_2",
        "delta_3",
    )
    @classmethod
    def finite_metrics(cls, value: float) -> float:
        if not isfinite(value):
            raise ValueError("depth evaluation metrics must be finite")
        return value


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _jacobi_largest_eigenvector(
    matrix: list[list[float]],
) -> tuple[float, float, float, float]:
    """Diagonalize a symmetric 4x4 matrix and return its max-eigenvalue vector."""
    values = [row[:] for row in matrix]
    vectors = [[float(row == column) for column in range(4)] for row in range(4)]
    for _ in range(100):
        p, q = max(
            ((p, q) for p in range(4) for q in range(p + 1, 4)),
            key=lambda pair: abs(values[pair[0]][pair[1]]),
        )
        off_diagonal = values[p][q]
        if abs(off_diagonal) <= _EIGEN_EPSILON:
            break
        tau = (values[q][q] - values[p][p]) / (2.0 * off_diagonal)
        tangent = copysign(1.0, tau) / (abs(tau) + hypot(1.0, tau))
        cosine = 1.0 / sqrt(1.0 + tangent * tangent)
        sine = tangent * cosine
        values[p][p] -= tangent * off_diagonal
        values[q][q] += tangent * off_diagonal
        values[p][q] = values[q][p] = 0.0
        for index in range(4):
            if index not in (p, q):
                old_p = values[index][p]
                old_q = values[index][q]
                values[index][p] = values[p][index] = cosine * old_p - sine * old_q
                values[index][q] = values[q][index] = sine * old_p + cosine * old_q
            old_p = vectors[index][p]
            old_q = vectors[index][q]
            vectors[index][p] = cosine * old_p - sine * old_q
            vectors[index][q] = sine * old_p + cosine * old_q
    largest = max(range(4), key=lambda index: values[index][index])
    eigenvector = tuple(vectors[row][largest] for row in range(4))
    norm = sqrt(_dot(eigenvector, eigenvector))
    if norm <= _EIGEN_EPSILON:
        raise ValueError("trajectory alignment is numerically degenerate")
    return tuple(value / norm for value in eigenvector)


def _rotation_from_quaternion(
    quaternion: Sequence[float],
) -> tuple[tuple[float, float, float], ...]:
    w, x, y, z = quaternion
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


def _fit_similarity(
    source: Sequence[Vector3],
    target: Sequence[Vector3],
    *,
    allow_scale: bool,
    frame: CoordinateFrame,
) -> SimilarityTransform:
    if len(source) != len(target) or len(source) < 3:
        raise ValueError("trajectory alignment requires at least three paired positions")
    source_values = [(point.x, point.y, point.z) for point in source]
    target_values = [(point.x, point.y, point.z) for point in target]
    count = len(source_values)
    source_mean = tuple(sum(point[axis] for point in source_values) / count for axis in range(3))
    target_mean = tuple(sum(point[axis] for point in target_values) / count for axis in range(3))
    centered_source = [
        tuple(point[axis] - source_mean[axis] for axis in range(3))
        for point in source_values
    ]
    centered_target = [
        tuple(point[axis] - target_mean[axis] for axis in range(3))
        for point in target_values
    ]
    source_variance = sum(_dot(point, point) for point in centered_source)
    target_variance = sum(_dot(point, point) for point in centered_target)
    if source_variance <= 0.0 or target_variance <= 0.0:
        raise ValueError("trajectory alignment requires nonconstant paired positions")

    def rank_at_least_two(points: Sequence[Sequence[float]]) -> bool:
        maximum_norm = max(sqrt(_dot(point, point)) for point in points)
        if maximum_norm == 0.0:
            return False
        basis: list[tuple[float, float, float]] = []
        for point in points:
            residual = tuple(point)
            for vector in basis:
                projection = _dot(residual, vector)
                residual = tuple(
                    residual[index] - projection * vector[index]
                    for index in range(3)
                )
            residual_norm = sqrt(_dot(residual, residual))
            if residual_norm > maximum_norm * _RANK_TOLERANCE:
                basis.append(tuple(value / residual_norm for value in residual))
                if len(basis) == 2:
                    return True
        return False

    if not rank_at_least_two(centered_source) or not rank_at_least_two(centered_target):
        raise ValueError(
            "trajectory alignment is degenerate; source and target paths must span at least a plane"
        )
    covariance = [
        [
            sum(source[axis] * target[other] for source, target in zip(
                centered_source, centered_target, strict=True
            ))
            for other in range(3)
        ]
        for axis in range(3)
    ]
    covariance_scale = max(abs(value) for row in covariance for value in row)
    if covariance_scale == 0.0 or not isfinite(covariance_scale):
        raise ValueError("trajectory covariance is numerically degenerate")
    covariance = [
        [value / covariance_scale for value in row]
        for row in covariance
    ]
    xx, xy, xz = covariance[0]
    yx, yy, yz = covariance[1]
    zx, zy, zz = covariance[2]
    quaternion_matrix = [
        [xx + yy + zz, yz - zy, zx - xz, xy - yx],
        [yz - zy, xx - yy - zz, xy + yx, zx + xz],
        [zx - xz, xy + yx, -xx + yy - zz, yz + zy],
        [xy - yx, zx + xz, yz + zy, -xx - yy + zz],
    ]
    rotation = _rotation_from_quaternion(
        _jacobi_largest_eigenvector(quaternion_matrix)
    )
    rotated_source = [
        tuple(
            sum(rotation[row][column] * point[column] for column in range(3))
            for row in range(3)
        )
        for point in centered_source
    ]
    scale = (
        sum(
            _dot(target, source)
            for target, source in zip(centered_target, rotated_source, strict=True)
        )
        / source_variance
        if allow_scale
        else 1.0
    )
    if not isfinite(scale) or scale <= 0:
        raise ValueError("trajectory fit produced a nonpositive similarity scale")
    translation_values = tuple(
        target_mean[axis]
        - scale
        * sum(rotation[axis][column] * source_mean[column] for column in range(3))
        for axis in range(3)
    )
    return SimilarityTransform(
        source_frame=frame,
        destination_frame=frame,
        scale=scale,
        rotation=rotation,
        translation_m=Vector3(
            x=translation_values[0],
            y=translation_values[1],
            z=translation_values[2],
        ),
    )


def evaluate_trajectory(
    ground_truth: Sequence[Position3D],
    estimate: Sequence[Position3D],
    *,
    alignment_mode: AlignmentMode = "sim3",
) -> TrajectoryEvaluationResult:
    """Fit estimates to corresponding ground-truth positions and report ATE.

    Samples are paired by their input order; callers must establish temporal
    correspondence and clock compatibility before invoking this evaluator.
    """
    if alignment_mode not in {"se3", "sim3"}:
        raise ValueError("alignment_mode must be 'se3' or 'sim3'")
    if len(ground_truth) != len(estimate) or len(estimate) < 3:
        raise ValueError("trajectory evaluation requires at least three paired positions")
    frames = {position.frame for position in (*ground_truth, *estimate)}
    if len(frames) != 1:
        raise ValueError("trajectory positions must use the same coordinate frame")
    frame = ground_truth[0].frame
    alignment = _fit_similarity(
        [position.coordinates_m for position in estimate],
        [position.coordinates_m for position in ground_truth],
        allow_scale=alignment_mode == "sim3",
        frame=frame,
    )
    errors = []
    for reference, estimated in zip(ground_truth, estimate, strict=True):
        aligned = alignment.apply_to_point(estimated.coordinates_m)
        errors.append(
            sqrt(
                (aligned.x - reference.coordinates_m.x) ** 2
                + (aligned.y - reference.coordinates_m.y) ** 2
                + (aligned.z - reference.coordinates_m.z) ** 2
            )
        )
    return TrajectoryEvaluationResult(
        frame=frame,
        alignment_mode=alignment_mode,
        sample_count=len(errors),
        alignment=alignment,
        ate_rmse_m=sqrt(sum(error * error for error in errors) / len(errors)),
        ate_mean_m=sum(errors) / len(errors),
        ate_median_m=median(errors),
        ate_max_m=max(errors),
    )


def evaluate_depth(
    predicted: Sequence[float],
    reference: Sequence[float],
    *,
    valid_mask: Sequence[bool] | None = None,
) -> DepthEvaluationResult:
    """Evaluate positive metric depths; invalid/nonpositive entries are counted."""
    if len(predicted) != len(reference):
        raise ValueError("predicted and reference depth arrays must have equal length")
    if valid_mask is not None and len(valid_mask) != len(predicted):
        raise ValueError("valid_mask length must match depth arrays")
    valid_pairs: list[tuple[float, float]] = []
    for index, (prediction, target) in enumerate(zip(predicted, reference, strict=True)):
        if valid_mask is not None and not valid_mask[index]:
            continue
        if not isfinite(prediction) or not isfinite(target):
            raise ValueError(f"unmasked depth sample {index} must be finite")
        if prediction <= 0 or target <= 0:
            raise ValueError(f"unmasked depth sample {index} must be positive")
        valid_pairs.append((prediction, target))
    ignored = len(predicted) - len(valid_pairs)
    if not valid_pairs:
        raise ValueError("depth evaluation has no valid positive finite samples")
    differences = [prediction - target for prediction, target in valid_pairs]
    absolute_errors = [abs(error) for error in differences]
    ratios = [
        max(prediction / target, target / prediction)
        for prediction, target in valid_pairs
    ]
    log_errors = [
        log(prediction) - log(target) for prediction, target in valid_pairs
    ]
    count = len(valid_pairs)
    return DepthEvaluationResult(
        valid_pixel_count=count,
        ignored_pixel_count=ignored,
        absolute_error_mean=sum(absolute_errors) / count,
        rmse=sqrt(sum(error * error for error in differences) / count),
        absolute_relative_error=sum(
            error / target
            for error, (_, target) in zip(absolute_errors, valid_pairs, strict=True)
        )
        / count,
        squared_relative_error=sum(
            error * error / target
            for error, (_, target) in zip(absolute_errors, valid_pairs, strict=True)
        )
        / count,
        log_rmse=sqrt(sum(error * error for error in log_errors) / count),
        delta_1=sum(ratio < 1.25 for ratio in ratios) / count,
        delta_2=sum(ratio < 1.25**2 for ratio in ratios) / count,
        delta_3=sum(ratio < 1.25**3 for ratio in ratios) / count,
    )
