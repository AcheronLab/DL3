import pytest
from pydantic import ValidationError

from drone3d.contracts import (
    CoordinateFrame,
    Position3D,
    RigidTransform,
    SimilarityTransform,
    Vector3,
)
from drone3d.evaluation import evaluate_depth, evaluate_trajectory


def _position(x, y, z, frame=CoordinateFrame.WORLD_ENU):
    return Position3D(coordinates_m=Vector3(x=x, y=y, z=z), frame=frame)


def test_rigid_and_similarity_transforms_apply_compose_and_invert():
    rotation_z_90 = (
        (0.0, -1.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    transform = SimilarityTransform(
        source_frame=CoordinateFrame.CAMERA_OPTICAL,
        destination_frame=CoordinateFrame.WORLD_ENU,
        scale=2.0,
        rotation=rotation_z_90,
        translation_m=Vector3(x=3.0, y=-2.0, z=1.0),
    )
    point = Vector3(x=1.0, y=2.0, z=3.0)
    transformed = transform.apply_to_point(point)
    assert transformed == Vector3(x=-1.0, y=0.0, z=7.0)
    restored = transform.inverse().apply_to_point(transformed)
    assert restored.x == pytest.approx(point.x)
    assert restored.y == pytest.approx(point.y)
    assert restored.z == pytest.approx(point.z)

    identity = transform.compose(transform.inverse())
    assert identity.scale == pytest.approx(1.0)
    assert identity.apply_to_point(point).x == pytest.approx(point.x)
    assert identity.apply_to_point(point).y == pytest.approx(point.y)
    assert identity.apply_to_point(point).z == pytest.approx(point.z)

    rigid = RigidTransform(
        source_frame=CoordinateFrame.CAMERA_OPTICAL,
        destination_frame=CoordinateFrame.WORLD_ENU,
        matrix=(
            (0.0, -1.0, 0.0, 3.0),
            (1.0, 0.0, 0.0, -2.0),
            (0.0, 0.0, 1.0, 1.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
    )
    assert rigid.apply_to_point(point) == Vector3(x=1.0, y=-1.0, z=4.0)


def test_similarity_transform_rejects_nonrigid_rotation_and_invalid_scale():
    with pytest.raises(ValidationError):
        SimilarityTransform(
            source_frame=CoordinateFrame.CAMERA_OPTICAL,
            destination_frame=CoordinateFrame.WORLD_ENU,
            scale=0.0,
            rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            translation_m=Vector3(x=0.0, y=0.0, z=0.0),
        )
    with pytest.raises(ValidationError):
        SimilarityTransform(
            source_frame=CoordinateFrame.CAMERA_OPTICAL,
            destination_frame=CoordinateFrame.WORLD_ENU,
            scale=float("inf"),
            rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            translation_m=Vector3(x=0.0, y=0.0, z=0.0),
        )
    with pytest.raises(ValidationError):
        SimilarityTransform(
            source_frame=CoordinateFrame.CAMERA_OPTICAL,
            destination_frame=CoordinateFrame.WORLD_ENU,
            scale=1.0,
            rotation=((2.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            translation_m=Vector3(x=0.0, y=0.0, z=0.0),
        )


def test_sim3_trajectory_alignment_recovers_scale_rotation_and_translation():
    samples = [
        _position(0, 0, 0),
        _position(1, 0, 0),
        _position(0, 1, 0),
        _position(0, 0, 1),
        _position(1, 2, 1),
    ]
    known_transform = SimilarityTransform(
        source_frame=CoordinateFrame.WORLD_ENU,
        destination_frame=CoordinateFrame.WORLD_ENU,
        scale=2.5,
        rotation=(
            (0.0, -1.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        translation_m=Vector3(x=4.0, y=-3.0, z=2.0),
    )
    truth = [
        _position(
            known_transform.apply_to_point(item.coordinates_m).x,
            known_transform.apply_to_point(item.coordinates_m).y,
            known_transform.apply_to_point(item.coordinates_m).z,
        )
        for item in samples
    ]

    result = evaluate_trajectory(truth, samples)

    assert result.alignment_mode == "sim3"
    assert result.sample_count == len(samples)
    assert result.alignment.scale == pytest.approx(2.5)
    assert result.ate_rmse_m < 1e-10
    assert result.ate_max_m < 1e-10


def test_identity_and_small_scale_trajectories_are_aligned_deterministically():
    points = [
        _position(0, 0, 0),
        _position(1e-8, 0, 0),
        _position(0, 1e-8, 0),
        _position(0, 0, 1e-8),
    ]

    identity_results = [
        evaluate_trajectory(points, points, alignment_mode="se3")
        for _ in range(2)
    ]

    assert identity_results[0] == identity_results[1]
    assert identity_results[0].ate_rmse_m == pytest.approx(0.0, abs=1e-20)
    assert identity_results[0].alignment.scale == 1.0
    assert identity_results[0].alignment.rotation == (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )


def test_se3_trajectory_alignment_does_not_adjust_scale():
    source = [
        _position(0, 0, 0),
        _position(1, 0, 0),
        _position(0, 1, 0),
        _position(0, 0, 1),
    ]
    transform = SimilarityTransform(
        source_frame=CoordinateFrame.WORLD_ENU,
        destination_frame=CoordinateFrame.WORLD_ENU,
        scale=1.0,
        rotation=(
            (1.0, 0.0, 0.0),
            (0.0, 0.0, -1.0),
            (0.0, 1.0, 0.0),
        ),
        translation_m=Vector3(x=2.0, y=3.0, z=-1.0),
    )
    truth = []
    for item in source:
        aligned = transform.apply_to_point(item.coordinates_m)
        truth.append(_position(aligned.x, aligned.y, aligned.z))

    result = evaluate_trajectory(truth, source, alignment_mode="se3")

    assert result.alignment.scale == 1.0
    assert result.ate_rmse_m < 1e-10


def test_trajectory_evaluation_rejects_unpaired_short_or_mixed_frame_inputs():
    with pytest.raises(ValueError, match="three paired"):
        evaluate_trajectory([_position(0, 0, 0)] * 2, [_position(0, 0, 0)] * 2)
    with pytest.raises(ValueError, match="paired positions"):
        evaluate_trajectory(
            [_position(0, 0, 0), _position(1, 0, 0), _position(0, 1, 0)],
            [
                _position(0, 0, 0),
                _position(1, 0, 0),
                _position(0, 1, 0),
                _position(0, 0, 1),
            ],
        )
    with pytest.raises(ValueError, match="same coordinate frame"):
        evaluate_trajectory(
            [_position(0, 0, 0), _position(1, 0, 0), _position(0, 1, 0)],
            [
                _position(0, 0, 0, CoordinateFrame.CAMERA_OPTICAL),
                _position(1, 0, 0, CoordinateFrame.CAMERA_OPTICAL),
                _position(0, 1, 0, CoordinateFrame.CAMERA_OPTICAL),
            ],
        )


def test_trajectory_evaluation_rejects_degenerate_and_empty_paths():
    with pytest.raises(ValueError, match="at least three"):
        evaluate_trajectory([], [])
    collinear = [
        _position(0, 0, 0),
        _position(1, 0, 0),
        _position(2, 0, 0),
        _position(3, 0, 0),
    ]
    with pytest.raises(ValueError, match="degenerate"):
        evaluate_trajectory(collinear, collinear)
    collapsed = [_position(1, 1, 1)] * 4
    with pytest.raises(ValueError, match="nonconstant"):
        evaluate_trajectory(collinear, collapsed)
    zero_length = [_position(0, 0, 0)] * 3
    with pytest.raises(ValueError, match="nonconstant"):
        evaluate_trajectory(zero_length, collinear[:3])


def test_trajectory_positions_reject_nonfinite_coordinates():
    with pytest.raises(ValidationError, match="vector components must be finite"):
        _position(float("nan"), 0, 0)


def test_depth_evaluation_reports_metrics_and_counts_rejected_pixels():
    result = evaluate_depth(
        [2.0, 4.0, 0.0, float("nan"), 9.0],
        [1.0, 4.0, 3.0, 5.0, 10.0],
        valid_mask=[True, True, False, False, False],
    )

    assert result.valid_pixel_count == 2
    assert result.ignored_pixel_count == 3
    assert result.absolute_error_mean == pytest.approx(0.5)
    assert result.rmse == pytest.approx(2**0.5 / 2)
    assert result.absolute_relative_error == pytest.approx(0.5)
    assert result.delta_1 == pytest.approx(0.5)
    assert result.delta_2 == pytest.approx(0.5)
    assert result.delta_3 == pytest.approx(0.5)


def test_depth_evaluation_rejects_mismatched_or_entirely_invalid_samples():
    with pytest.raises(ValueError, match="equal length"):
        evaluate_depth([1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="unmasked depth sample"):
        evaluate_depth([0.0, float("inf")], [-1.0, 2.0])
    with pytest.raises(ValueError, match="must be finite"):
        evaluate_depth([float("nan")], [1.0])
    with pytest.raises(ValueError, match="no valid"):
        evaluate_depth(
            [0.0, float("inf")],
            [-1.0, 2.0],
            valid_mask=[False, False],
        )
    with pytest.raises(ValueError, match="no valid"):
        evaluate_depth([], [])


def test_depth_evaluation_handles_single_exact_sample_and_rejects_overflow():
    exact = evaluate_depth([2.0], [2.0])

    assert exact.valid_pixel_count == 1
    assert exact.ignored_pixel_count == 0
    assert exact.absolute_error_mean == 0.0
    assert exact.rmse == 0.0
    assert exact.log_rmse == 0.0
    assert (exact.delta_1, exact.delta_2, exact.delta_3) == (1.0, 1.0, 1.0)

    with pytest.raises(ValidationError, match="depth evaluation metrics must be finite"):
        evaluate_depth([1e308], [1e-308])
