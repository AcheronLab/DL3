# Geometry and Evaluation Baseline

The geometry/evaluation module uses Python's standard library and the existing
strict Pydantic contracts. No NumPy, SciPy, or reconstruction package is
required.

## Transform conventions

`RigidTransform` continues to represent a row-major `T_destination_source`
SE(3) matrix. Its `apply_to_point()` transforms a source-frame point using
`R p + t`; `compose()` and `inverse()` keep their existing frame checks.
`SimilarityTransform` represents positive-scale Sim(3) as
`scale * R * p + translation`. Rotation must be finite, orthonormal, and
right-handed. Translation is in meters. Composition requires matching
intermediate frame identifiers.

Canonical coordinate-frame labels remain `world_enu`, `camera_optical`, and
`drone_body_flu`. No implicit axis conversion is guessed: callers must provide
an explicit correctly directed transform when converting coordinate systems.

## Trajectory evaluation

`evaluate_trajectory(ground_truth, estimate, alignment_mode=...)` accepts
paired `Position3D` sequences in one canonical frame and returns the fitted
alignment with ATE mean, median, maximum, and RMSE in meters.

- `sim3` (default) fits positive uniform scale, proper rotation, and
  translation using a dependency-free quaternion eigensolver.
- `se3` constrains scale to one and fits only rotation and translation.
- At least three paired samples are required; sequence lengths and frame labels
  must match. Both paths must span at least a plane; empty, constant, and
  underconstrained collinear paths are rejected rather than assigned an
  arbitrary orientation.
- Covariance is normalized before the quaternion eigensolve so its convergence
  criterion is scale-independent for small but representable trajectories.
- Samples are paired by input order. The evaluator does not match timestamps,
  resample trajectories, or validate clock-domain compatibility. Callers must
  establish those correspondences before evaluation.
- The result is a research baseline, not a reconstruction-quality guarantee.

## Depth evaluation

`evaluate_depth(predicted, reference, valid_mask=...)` reports mean absolute
error, RMSE, absolute/squared relative error, log RMSE, and the conventional
`delta_1`, `delta_2`, and `delta_3` thresholds. Only positive finite pairs
whose optional mask is true participate. Masked samples are counted as
`ignored_pixel_count`; an unmasked non-finite or nonpositive value raises an
error instead of silently disappearing from the metrics. The result explicitly
reports `valid_pixel_count`, and an all-masked input is rejected.
Depth values are expected to share metric units and scale. The evaluator does
not align scale, decode image/depth files, estimate masks, or establish
correspondence.

## Roadmap boundary

This dependency-free implementation covers transform application, SE(3)/Sim(3)
alignment, and basic trajectory/depth metrics. Zurich-MAV benchmark validation,
COLMAP and learned reconstruction baselines, video/streaming, live hardware,
sensor fusion, spatial mapping, and research model/experiment management
remain separate roadmap work with dataset, dependency, hardware, or licensing
requirements.
