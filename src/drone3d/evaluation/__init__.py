"""Dependency-free geometry and dataset evaluation helpers."""

from .geometry import (
    DepthEvaluationResult,
    TrajectoryEvaluationResult,
    evaluate_depth,
    evaluate_trajectory,
)

__all__ = [
    "DepthEvaluationResult",
    "TrajectoryEvaluationResult",
    "evaluate_depth",
    "evaluate_trajectory",
]
