import os
import subprocess
import sys

import pytest
from pydantic import ValidationError

from drone3d.contracts import (
    AlignmentMode,
    CoordinateFrame,
    EvaluationConfiguration,
    EvaluationIssueCategory,
    EvaluationIssueReason,
    EvaluationPoseDirection,
    EvaluationInputValidationReport,
    EvaluationPoseSample,
    EvaluationRequest,
    EvaluationRequestStatus,
    EvaluationTrajectorySource,
    EvaluationTranslationUnit,
    GroundTruthReference,
    MetricStatus,
    MetricAggregateReport,
    EvaluationReport,
    EvaluationReportStatus,
    PredictionReference,
    ReconstructionInputSelection,
    ReconstructionRunResult,
    ReconstructionStatus,
    RigidTransform,
    ScaleStatus,
)
from drone3d.evaluation import (
    ATEMetric,
    RPEMetric,
    MetricEngine,
    EvaluationOrchestrationService,
    EvaluationOrchestrationService,
    correspond_frames,
    evaluate_depth,
    evaluate_trajectory,
    validate_evaluation_inputs,
)


def _request(
    *,
    prediction_ids=("frame-a", "frame-b", "frame-c"),
    ground_truth_ids=("frame-a", "frame-b", "frame-c"),
    prediction_direction=EvaluationPoseDirection.CAMERA_TO_WORLD,
    ground_truth_direction=EvaluationPoseDirection.CAMERA_TO_WORLD,
    prediction_frame=CoordinateFrame.WORLD_ENU,
    ground_truth_frame=CoordinateFrame.WORLD_ENU,
    prediction_unit=EvaluationTranslationUnit.METER,
    ground_truth_unit=EvaluationTranslationUnit.METER,
    prediction_scale=ScaleStatus.METRIC,
    ground_truth_scale=ScaleStatus.METRIC,
    require_exact=False,
):
    return EvaluationRequest(
        evaluation_id="evaluation-1",
        dataset_id="dataset-1",
        reconstruction_run_id="run-1",
        ground_truth=GroundTruthReference(
            ground_truth_id="ground-truth-1",
            dataset_id="dataset-1",
            frame_ids=ground_truth_ids,
            coordinate_frame=ground_truth_frame,
            pose_direction=ground_truth_direction,
            translation_unit=ground_truth_unit,
            scale_status=ground_truth_scale,
        ),
        prediction=PredictionReference(
            reconstruction_run_id="run-1",
            dataset_id="dataset-1",
            frame_ids=prediction_ids,
            trajectory_source=EvaluationTrajectorySource.RECONSTRUCTION_ARTIFACT,
            coordinate_frame=prediction_frame,
            pose_direction=prediction_direction,
            translation_unit=prediction_unit,
            scale_status=prediction_scale,
        ),
        configuration=EvaluationConfiguration(
            require_exact_frame_coverage=require_exact,
            minimum_correspondence_count=1,
        ),
    )


def _identity_transform(source=CoordinateFrame.CAMERA_OPTICAL, destination=CoordinateFrame.WORLD_ENU):
    return RigidTransform(
        source_frame=source,
        destination_frame=destination,
        matrix=((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
    )


def test_correspondence_matches_stable_ids_across_different_orders():
    report = correspond_frames(
        ("frame-c", "frame-a", "frame-b"),
        ("frame-b", "frame-c", "frame-a"),
    )
    assert [item.frame_id for item in report.correspondences] == ["frame-c", "frame-a", "frame-b"]
    assert [(item.frame_id, item.prediction_source_index, item.ground_truth_source_index) for item in report.correspondences] == [
        ("frame-c", 0, 1),
        ("frame-a", 1, 2),
        ("frame-b", 2, 0),
    ]


def test_duplicate_prediction_and_ground_truth_ids_are_reported():
    report = correspond_frames(
        ("frame-a", "frame-a", "frame-b"),
        ("frame-a", "frame-a", "frame-c"),
    )
    assert report.duplicate_prediction_frame_ids == ("frame-a",)
    assert report.duplicate_ground_truth_frame_ids == ("frame-a",)
    assert report.correspondences == ()
    assert report.missing_prediction_frames == ("frame-c",)
    assert report.missing_ground_truth_frames == ("frame-b",)


def test_missing_and_unmatched_frames_are_reported_separately():
    report = correspond_frames(
        ("frame-a", "frame-pred-only"),
        ("frame-a", "frame-gt-only"),
    )
    assert [item.frame_id for item in report.correspondences] == ["frame-a"]
    assert report.missing_prediction_frames == ("frame-gt-only",)
    assert report.missing_ground_truth_frames == ("frame-pred-only",)
    assert report.unmatched_prediction_frames == ("frame-pred-only",)
    assert report.unmatched_ground_truth_frames == ("frame-gt-only",)


def test_empty_inputs_and_deterministic_ordering():
    empty = correspond_frames((), ())
    assert empty.correspondences == ()

    first = correspond_frames(("z", "a", "m"), ("m", "z", "a"))
    second = correspond_frames(("z", "a", "m"), ("m", "z", "a"))
    assert first == second
    assert [item.frame_id for item in first.correspondences] == ["z", "a", "m"]


def test_invalid_coordinate_semantics_are_structured():
    request = _request(
        prediction_direction=EvaluationPoseDirection.WORLD_TO_CAMERA,
        ground_truth_direction=EvaluationPoseDirection.CAMERA_TO_WORLD,
        ground_truth_frame=CoordinateFrame.CAMERA_OPTICAL,
        prediction_unit=EvaluationTranslationUnit.RELATIVE_UNKNOWN,
        ground_truth_unit=EvaluationTranslationUnit.METER,
        prediction_scale=ScaleStatus.RELATIVE,
        ground_truth_scale=ScaleStatus.METRIC,
    )
    report = validate_evaluation_inputs(request)
    assert report.status is EvaluationRequestStatus.REJECTED
    reasons = {issue.reason for issue in report.issues}
    assert EvaluationIssueReason.INVALID_POSE_DIRECTION in reasons
    assert EvaluationIssueReason.COORDINATE_FRAME_MISMATCH in reasons
    assert EvaluationIssueReason.TRANSLATION_UNIT_MISMATCH in reasons
    assert EvaluationIssueReason.SCALE_MISMATCH in reasons
    assert all(issue.category is EvaluationIssueCategory.INCOMPATIBLE_COORDINATE_SEMANTICS for issue in report.issues if issue.reason in {
        EvaluationIssueReason.INVALID_POSE_DIRECTION,
        EvaluationIssueReason.COORDINATE_FRAME_MISMATCH,
        EvaluationIssueReason.TRANSLATION_UNIT_MISMATCH,
        EvaluationIssueReason.SCALE_MISMATCH,
    })


def test_duplicate_and_unmatched_pose_inputs_are_rejected():
    request = _request(prediction_ids=("frame-a", "frame-a"), ground_truth_ids=("frame-a", "frame-b"), require_exact=True)
    report = validate_evaluation_inputs(request)
    assert EvaluationIssueReason.DUPLICATE_PREDICTION_FRAME_ID in {issue.reason for issue in report.issues}
    assert EvaluationIssueReason.MISSING_PREDICTION_FRAME in {issue.reason for issue in report.issues}


def test_invalid_numeric_pose_value_is_reported():
    request = _request(prediction_ids=("frame-a",), ground_truth_ids=("frame-a",))
    invalid_transform = RigidTransform.model_construct(
        source_frame=CoordinateFrame.CAMERA_OPTICAL,
        destination_frame=CoordinateFrame.WORLD_ENU,
        matrix=((float("nan"), 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
    )
    pose = EvaluationPoseSample.model_construct(
        frame_id="frame-a",
        transform=invalid_transform,
        pose_direction=EvaluationPoseDirection.CAMERA_TO_WORLD,
        coordinate_frame=CoordinateFrame.WORLD_ENU,
        translation_unit=EvaluationTranslationUnit.METER,
        scale_status=ScaleStatus.METRIC,
        timestamp=None,
    )
    report = validate_evaluation_inputs(request, prediction_poses=(pose,), ground_truth_poses=(pose,))
    assert EvaluationIssueReason.INVALID_POSE_VALUE in {issue.reason for issue in report.issues}


def test_valid_pose_samples_pass_scientific_validation():
    request = _request(prediction_ids=("frame-a",), ground_truth_ids=("frame-a",))
    pose = EvaluationPoseSample(
        frame_id="frame-a",
        transform=_identity_transform(),
        pose_direction=EvaluationPoseDirection.CAMERA_TO_WORLD,
        coordinate_frame=CoordinateFrame.WORLD_ENU,
        translation_unit=EvaluationTranslationUnit.METER,
        scale_status=ScaleStatus.METRIC,
    )
    report = validate_evaluation_inputs(request, prediction_poses=(pose,), ground_truth_poses=(pose,))
    assert report.status is EvaluationRequestStatus.VALID


def test_legacy_reconstruction_run_contract_remains_deserializable():
    selection = ReconstructionInputSelection(
        dataset_id="dataset-1",
        image_observation_ids=("frame-a", "frame-b"),
    )
    legacy = ReconstructionRunResult(
        dataset_id="dataset-1",
        selection=selection,
        status=ReconstructionStatus.PENDING,
        algorithm_id="two_view_orb_sfm",
    )
    restored = ReconstructionRunResult.model_validate_json(legacy.model_dump_json())
    assert restored.status is ReconstructionStatus.PENDING
    assert restored.metadata is None


def test_legacy_ate_and_depth_exports_remain_available():
    assert callable(evaluate_depth)
    assert callable(evaluate_trajectory)


def _pose(frame_id, matrix, *, direction=EvaluationPoseDirection.CAMERA_TO_WORLD):
    source, destination = (
        (CoordinateFrame.CAMERA_OPTICAL, CoordinateFrame.WORLD_ENU)
        if direction is EvaluationPoseDirection.CAMERA_TO_WORLD
        else (CoordinateFrame.WORLD_ENU, CoordinateFrame.CAMERA_OPTICAL)
    )
    return EvaluationPoseSample(
        frame_id=frame_id,
        transform=RigidTransform(
            source_frame=source,
            destination_frame=destination,
            matrix=matrix,
        ),
        pose_direction=direction,
        coordinate_frame=CoordinateFrame.WORLD_ENU,
        translation_unit=EvaluationTranslationUnit.METER,
        scale_status=ScaleStatus.METRIC,
    )


def _matrix(tx=0.0, ty=0.0, tz=0.0, rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))):
    return (
        (rotation[0][0], rotation[0][1], rotation[0][2], tx),
        (rotation[1][0], rotation[1][1], rotation[1][2], ty),
        (rotation[2][0], rotation[2][1], rotation[2][2], tz),
        (0.0, 0.0, 0.0, 1.0),
    )


def test_metric_interface_and_ate_regression_fixture():
    request = _request(prediction_ids=("a", "b", "c", "d"), ground_truth_ids=("d", "c", "b", "a"))
    prediction = (
        _pose("a", _matrix()),
        _pose("b", _matrix(tx=1.0)),
        _pose("c", _matrix(tx=1.0, ty=1.0)),
        _pose("d", _matrix(tx=0.0, ty=1.0)),
    )
    ground_truth = (
        _pose("d", _matrix(tx=0.0, ty=1.0)),
        _pose("c", _matrix(tx=1.0, ty=1.0)),
        _pose("b", _matrix(tx=1.0)),
        _pose("a", _matrix()),
    )

    engine = MetricEngine((ATEMetric(),))
    report = engine.execute(
        request,
        prediction,
        ground_truth,
        metric_ids=("ate",),
        configuration={"ate": {"alignment": "se3"}},
    )
    results = report.results
    assert len(results) == 1
    assert results[0].metric_id == "ate"
    assert results[0].status is MetricStatus.SUCCESS
    assert results[0].numeric_result["ate_rmse_m"] == pytest.approx(0.0, abs=1e-10)


def test_rpe_translation_error_is_analytic():
    request = _request(prediction_ids=("a", "b"), ground_truth_ids=("b", "a"))
    prediction = (
        _pose("a", _matrix()),
        _pose("b", _matrix(tx=2.0)),
    )
    ground_truth = (
        _pose("b", _matrix(tx=1.0)),
        _pose("a", _matrix()),
    )
    result = RPEMetric().execute(request, prediction, ground_truth, {"frame_interval": "consecutive_correspondences"})
    assert result.status is MetricStatus.SUCCESS
    assert result.numeric_result["rpe_translation_mean_m"] == pytest.approx(1.0)
    assert result.numeric_result["rpe_translation_rmse_m"] == pytest.approx(1.0)
    assert result.numeric_result["rpe_rotation_mean_deg"] == pytest.approx(0.0)


def test_rpe_is_identical_when_ground_truth_storage_is_reversed():
    prediction = (_pose("a", _matrix()), _pose("b", _matrix(tx=2.0)))
    ground_truth_forward = (_pose("a", _matrix()), _pose("b", _matrix(tx=1.0)))
    ground_truth_reversed = tuple(reversed(ground_truth_forward))

    request_forward = _request(prediction_ids=("a", "b"), ground_truth_ids=("a", "b"))
    request_reversed = _request(prediction_ids=("a", "b"), ground_truth_ids=("b", "a"))

    forward = RPEMetric().execute(request_forward, prediction, ground_truth_forward, {"frame_interval": "consecutive_correspondences"})
    reversed_report = RPEMetric().execute(request_reversed, prediction, ground_truth_reversed, {"frame_interval": "consecutive_correspondences"})
    assert forward.status is MetricStatus.SUCCESS
    assert reversed_report.status is MetricStatus.SUCCESS
    assert forward.numeric_result["rpe_translation_mean_m"] == pytest.approx(1.0)
    assert reversed_report.numeric_result["rpe_translation_mean_m"] == pytest.approx(1.0)


@pytest.mark.parametrize("reverse_ground_truth_storage", [False, True])
def test_rpe_identical_trajectories_keep_prediction_pair_order(
    monkeypatch,
    reverse_ground_truth_storage,
):
    import drone3d.evaluation.metrics as metrics_module

    prediction_ids = ("frame-zeta", "frame-2x", "frame-alpha")
    poses_by_id = {
        "frame-zeta": _pose("frame-zeta", _matrix(tx=2.0)),
        "frame-2x": _pose("frame-2x", _matrix()),
        "frame-alpha": _pose("frame-alpha", _matrix(tx=1.0)),
    }
    prediction = tuple(poses_by_id[frame_id] for frame_id in prediction_ids)
    ground_truth_ids = (
        tuple(reversed(prediction_ids))
        if reverse_ground_truth_storage
        else prediction_ids
    )
    ground_truth = tuple(poses_by_id[frame_id] for frame_id in ground_truth_ids)
    frame_id_by_transform = {
        id(pose.transform): pose.frame_id
        for pose in poses_by_id.values()
    }
    observed_pairs = []
    relative_transform = metrics_module._relative_transform

    def capture_pair(first, second, pose_direction):
        observed_pairs.append((frame_id_by_transform[id(first)], frame_id_by_transform[id(second)]))
        return relative_transform(first, second, pose_direction)

    monkeypatch.setattr(metrics_module, "_relative_transform", capture_pair)
    request = _request(
        prediction_ids=prediction_ids,
        ground_truth_ids=ground_truth_ids,
    )
    result = RPEMetric().execute(
        request,
        prediction,
        ground_truth,
        {"frame_interval": "consecutive_correspondences"},
    )

    assert result.status is MetricStatus.SUCCESS
    assert result.valid_sample_count == 2
    assert result.numeric_result["rpe_translation_mean_m"] == pytest.approx(0.0)
    assert result.numeric_result["rpe_rotation_mean_deg"] == pytest.approx(0.0)
    assert observed_pairs == [
        ("frame-zeta", "frame-2x"),
        ("frame-zeta", "frame-2x"),
        ("frame-2x", "frame-alpha"),
        ("frame-2x", "frame-alpha"),
    ]


def test_rpe_missing_prediction_and_ground_truth_intermediate_frames_reject_pair():
    prediction_request = _request(prediction_ids=("a", "c"), ground_truth_ids=("a", "b", "c"))
    prediction = (_pose("a", _matrix()), _pose("c", _matrix(tx=2.0)))
    ground_truth = (_pose("a", _matrix()), _pose("b", _matrix(tx=1.0)), _pose("c", _matrix(tx=2.0)))
    prediction_result = RPEMetric().execute(prediction_request, prediction, ground_truth, {"frame_interval": "consecutive_correspondences"})
    assert prediction_result.status is not MetricStatus.SUCCESS
    assert prediction_result.rejected_sample_count == 1

    ground_request = _request(prediction_ids=("a", "b", "c"), ground_truth_ids=("a", "c"))
    ground_prediction = (_pose("a", _matrix()), _pose("b", _matrix(tx=1.0)), _pose("c", _matrix(tx=2.0)))
    ground_truth_short = (_pose("a", _matrix()), _pose("c", _matrix(tx=2.0)))
    ground_result = RPEMetric().execute(ground_request, ground_prediction, ground_truth_short, {"frame_interval": "consecutive_correspondences"})
    assert ground_result.status is not MetricStatus.SUCCESS
    assert ground_result.rejected_sample_count == 1


def test_rpe_duplicate_frame_ids_do_not_create_pairs():
    request = _request(prediction_ids=("a", "a", "b"), ground_truth_ids=("a", "b"))
    prediction = (_pose("a", _matrix()), _pose("a", _matrix(tx=1.0)), _pose("b", _matrix(tx=2.0)))
    ground_truth = (_pose("a", _matrix()), _pose("b", _matrix(tx=1.0)))
    result = RPEMetric().execute(request, prediction, ground_truth, {"frame_interval": "consecutive_correspondences"})
    assert result.status is MetricStatus.INVALID_INPUT
    assert result.valid_sample_count == 0


def test_rpe_translation_and_rotation_direction_is_analytical():
    ninety = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    request = _request(prediction_ids=("a", "b"), ground_truth_ids=("a", "b"))
    prediction = (_pose("a", _matrix()), _pose("b", _matrix(tx=2.0, rotation=ninety)))
    ground_truth = (_pose("a", _matrix()), _pose("b", _matrix(tx=1.0)))
    result = RPEMetric().execute(request, prediction, ground_truth, {"frame_interval": "consecutive_correspondences"})
    assert result.status is MetricStatus.SUCCESS
    assert result.numeric_result["rpe_translation_mean_m"] == pytest.approx(1.0)
    assert result.numeric_result["rpe_rotation_mean_deg"] == pytest.approx(90.0)


def test_rpe_rotation_error_is_analytic():
    ninety = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    prediction = (
        _pose("a", _matrix()),
        _pose("b", _matrix(rotation=ninety)),
    )
    ground_truth = (
        _pose("a", _matrix()),
        _pose("b", _matrix()),
    )
    request = _request(prediction_ids=("a", "b"), ground_truth_ids=("a", "b"))
    result = RPEMetric().execute(request, prediction, ground_truth, {"frame_interval": "consecutive_correspondences"})
    assert result.status is MetricStatus.SUCCESS
    assert result.numeric_result["rpe_translation_mean_m"] == pytest.approx(0.0)
    assert result.numeric_result["rpe_rotation_mean_deg"] == pytest.approx(90.0)


def test_unknown_relative_scale_and_unsupported_metric_are_explicit():
    request = _request(
        prediction_ids=("a", "b", "c"),
        ground_truth_ids=("a", "b", "c"),
        prediction_scale=ScaleStatus.UNKNOWN,
        ground_truth_scale=ScaleStatus.UNKNOWN,
    )
    poses = (
        _pose("a", _matrix(), ),
        _pose("b", _matrix(tx=1.0)),
        _pose("c", _matrix(tx=2.0)),
    )
    poses = tuple(pose.model_copy(update={"scale_status": ScaleStatus.UNKNOWN}) for pose in poses)

    ate = ATEMetric().execute(request, poses, poses, {"alignment": "sim3"})
    rpe = RPEMetric().execute(request, poses, poses, {"frame_interval": "consecutive_correspondences"})
    assert ate.status is MetricStatus.INVALID_INPUT
    assert rpe.status is MetricStatus.INVALID_INPUT

    unsupported = MetricEngine().execute(
        request,
        poses,
        poses,
        metric_ids=("missing_metric",),
    )
    assert unsupported.results[0].status is MetricStatus.NOT_SUPPORTED


def test_metric_engine_partial_success_and_source_immutability():
    request = _request(prediction_ids=("a", "b", "c"), ground_truth_ids=("a", "b", "c"))
    prediction = (
        _pose("a", _matrix()),
        _pose("b", _matrix(tx=1.0)),
        _pose("c", _matrix(tx=2.0)),
    )
    ground_truth = (
        _pose("a", _matrix()),
        _pose("b", _matrix(tx=1.0)),
        _pose("c", _matrix(tx=2.0)),
    )
    prediction_before = tuple(pose.model_dump_json() for pose in prediction)

    class FailingMetric:
        capability = type("Capability", (), {"metric_id": "failing", "name": "Failing", "version": "1"})()
        def execute(self, *args, **kwargs):
            raise RuntimeError("synthetic metric failure")

    engine = MetricEngine((ATEMetric(), RPEMetric(), FailingMetric()))
    report = engine.execute(
        request,
        prediction,
        ground_truth,
        metric_ids=("ate", "failing", "rpe"),
        configuration={
            "ate": {"alignment": "se3"},
            "rpe": {"frame_interval": "consecutive_correspondences"},
        },
    )
    statuses = {result.metric_id: result.status for result in report.results}
    assert statuses["ate"] is MetricStatus.INVALID_INPUT
    assert statuses["failing"] is MetricStatus.FAILED
    assert statuses["rpe"] is MetricStatus.SUCCESS
    assert tuple(pose.model_dump_json() for pose in prediction) == prediction_before


def test_rpe_irregular_frame_ids_and_unsupported_interval():
    request = _request(prediction_ids=("frame-30", "frame-10", "frame-20"), ground_truth_ids=("frame-10", "frame-20", "frame-30"))
    prediction = (
        _pose("frame-30", _matrix()),
        _pose("frame-10", _matrix(tx=1.0)),
        _pose("frame-20", _matrix(tx=2.0)),
    )
    ground_truth = (
        _pose("frame-10", _matrix()),
        _pose("frame-20", _matrix(tx=1.0)),
        _pose("frame-30", _matrix(tx=2.0)),
    )
    result = RPEMetric().execute(request, prediction, ground_truth, {"frame_interval": "consecutive_correspondences"})
    assert result.status is MetricStatus.PARTIAL
    assert result.valid_sample_count == 1
    assert result.rejected_sample_count == 1

    unsupported = RPEMetric().execute(request, prediction, ground_truth, {"frame_interval": "timestamp_delta"})
    assert unsupported.status is MetricStatus.NOT_SUPPORTED


def test_evaluation_orchestration_complete_workflow_and_partial_failure():
    request = _request(prediction_ids=("a", "b", "c"), ground_truth_ids=("a", "b", "c"))
    poses = (
        _pose("a", _matrix()),
        _pose("b", _matrix(tx=1.0)),
        _pose("c", _matrix(tx=2.0)),
    )

    class FailingMetric:
        capability = type("Capability", (), {"metric_id": "failing", "name": "Failing", "version": "1"})()
        def execute(self, *args, **kwargs):
            raise RuntimeError("synthetic failure")

    service = EvaluationOrchestrationService(
        prediction_resolver=lambda evaluation_request: poses,
        ground_truth_resolver=lambda evaluation_request: poses,
        metric_engine=MetricEngine((RPEMetric(), FailingMetric())),
        software_version="test-1",
    )
    report = service.execute(
        request,
        metric_ids=("rpe", "failing"),
        metric_configuration={"rpe": {"frame_interval": "consecutive_correspondences"}},
    )
    assert report.status is EvaluationReportStatus.PARTIAL
    assert report.validation.status is EvaluationRequestStatus.VALID
    assert report.provenance.software_version == "test-1"
    assert tuple(result.status for result in report.metric_report.results) == (
        MetricStatus.SUCCESS,
        MetricStatus.FAILED,
    )


def test_evaluation_orchestration_missing_ground_truth_is_explicit():
    request = _request(prediction_ids=("a", "b"), ground_truth_ids=("a", "b"))
    service = EvaluationOrchestrationService(
        prediction_resolver=lambda evaluation_request: None,
        ground_truth_resolver=lambda evaluation_request: None,
    )
    report = service.execute(request, metric_ids=("rpe",))
    assert report.status is EvaluationReportStatus.INVALID
    assert any(warning.code == "missing_prediction_reference" for warning in report.warnings)
    assert any(warning.code == "missing_ground_truth_reference" for warning in report.warnings)


def test_rpe_does_not_bridge_a_missing_original_sequence_frame():
    request = _request(prediction_ids=("a", "c"), ground_truth_ids=("a", "b", "c"))
    prediction = (
        _pose("a", _matrix()),
        _pose("c", _matrix(tx=2.0)),
    )
    ground_truth = (
        _pose("a", _matrix()),
        _pose("b", _matrix(tx=1.0)),
        _pose("c", _matrix(tx=2.0)),
    )
    result = RPEMetric().execute(request, prediction, ground_truth, {"frame_interval": "consecutive_correspondences"})
    assert result.status is MetricStatus.INVALID_INPUT
    assert result.rejected_sample_count == 1


@pytest.mark.parametrize("historical_schema", [1, 2, 3, 4])
def test_evaluation_schema_migrations_preserve_legacy_reconstruction_records(tmp_path, historical_schema):
    import sqlite3
    from drone3d.api.state import ApplicationResultStore

    database_path = tmp_path / f"application-state-v{historical_schema}.sqlite3"
    historical_tables = {
        "media_runs": (
            "CREATE TABLE media_runs (run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
            "observation_id TEXT NOT NULL, source_payload_sha256 TEXT NOT NULL, "
            "created_at TEXT NOT NULL, result_json TEXT NOT NULL)"
        ),
        "quality_reports": (
            "CREATE TABLE quality_reports (report_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
            "profile TEXT NOT NULL, created_at TEXT NOT NULL, report_json TEXT NOT NULL)"
        ),
        "reconstruction_runs": (
            "CREATE TABLE reconstruction_runs (run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
            "created_at TEXT NOT NULL, status TEXT NOT NULL, algorithm_id TEXT NOT NULL, "
            "result_json TEXT NOT NULL, legacy_metadata TEXT NOT NULL DEFAULT 'retained')"
        ),
        "evaluation_runs": (
            "CREATE TABLE evaluation_runs (evaluation_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
            "created_at TEXT NOT NULL, status TEXT NOT NULL, report_json TEXT NOT NULL)"
        ),
    }
    tables_by_version = {
        1: ("media_runs",),
        2: ("media_runs", "quality_reports"),
        3: ("media_runs", "quality_reports", "reconstruction_runs"),
        4: ("media_runs", "quality_reports", "reconstruction_runs", "evaluation_runs"),
    }
    connection = sqlite3.connect(database_path)
    for table in tables_by_version[historical_schema]:
        connection.execute(historical_tables[table])
        connection.execute(
            f"CREATE INDEX {table}_legacy_dataset_idx ON {table}(dataset_id, created_at)"
        )
    connection.execute(
        "INSERT INTO media_runs VALUES (?, ?, ?, ?, ?, ?)",
        ("media-1", "dataset-1", "frame-1", "a" * 64, "2026-12-06T00:00:00+00:00", "{}"),
    )
    if historical_schema >= 2:
        connection.execute(
            "INSERT INTO quality_reports VALUES (?, ?, ?, ?, ?)",
            ("quality-1", "dataset-1", "default", "2026-12-06T00:00:00+00:00", "{}"),
        )
    legacy_json = '{"status":"succeeded","legacy_only":"preserved"}'
    if historical_schema >= 3:
        connection.execute(
            "INSERT INTO reconstruction_runs "
            "(run_id, dataset_id, created_at, status, algorithm_id, result_json) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("legacy-run", "dataset-1", "2026-12-06T00:00:00+00:00", "succeeded", "two_view_orb_sfm", legacy_json),
        )
    if historical_schema == 4:
        connection.execute(
            "INSERT INTO evaluation_runs VALUES (?, ?, ?, ?, ?)",
            ("evaluation-legacy", "dataset-1", "2026-12-06T00:00:00+00:00", "succeeded", "{}"),
        )
    connection.execute(f"PRAGMA user_version = {historical_schema}")
    connection.commit()
    original_schema = connection.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_master "
        "WHERE type IN ('table', 'index') AND name NOT LIKE 'sqlite_%' ORDER BY type, name"
    ).fetchall()
    connection.close()

    store = ApplicationResultStore(database_path)
    ApplicationResultStore(database_path)
    with sqlite3.connect(database_path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 7
        current_schema = connection.execute(
            "SELECT type, name, tbl_name, sql FROM sqlite_master "
            "WHERE type IN ('table', 'index') AND name NOT LIKE 'sqlite_%' ORDER BY type, name"
        ).fetchall()
        original_names = {row[1] for row in original_schema}
        assert [row for row in current_schema if row[1] in original_names] == original_schema
        tables = {
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "evaluation_runs" in tables
        assert sum(name == "evaluation_runs" for name in tables) == 1
        if historical_schema < 4:
            assert connection.execute(
                "SELECT COUNT(*) FROM evaluation_runs"
            ).fetchone()[0] == 0
        else:
            assert connection.execute(
                "SELECT report_json FROM evaluation_runs WHERE evaluation_id='evaluation-legacy'"
            ).fetchone()[0] == "{}"
        if historical_schema >= 3:
            assert connection.execute(
                "SELECT result_json, legacy_metadata FROM reconstruction_runs WHERE run_id='legacy-run'"
            ).fetchone() == (legacy_json, "retained")
    reconstruction_history = store.list_reconstruction_for_dataset("dataset-1")
    if historical_schema >= 3:
        assert reconstruction_history[0]["result"] == {
            "status": "succeeded",
            "legacy_only": "preserved",
        }
    else:
        assert reconstruction_history == []


def test_failed_historical_schema_migration_rolls_back_all_changes(tmp_path):
    import sqlite3
    from drone3d.api.state import ApplicationResultStore, ApplicationStateError

    database_path = tmp_path / "application-state-incomplete-v2.sqlite3"
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            "CREATE TABLE media_runs (run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
            "observation_id TEXT NOT NULL, source_payload_sha256 TEXT NOT NULL, "
            "created_at TEXT NOT NULL, result_json TEXT NOT NULL)"
        )
        connection.execute("PRAGMA user_version = 2")

    with pytest.raises(ApplicationStateError, match="quality_reports"):
        ApplicationResultStore(database_path)

    with sqlite3.connect(database_path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 2
        table_names = {
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        assert table_names == {"media_runs"}


@pytest.mark.parametrize("historical_schema", [1, 2])
def test_early_schema_migrations_preserve_preexisting_reconstruction_records(
    tmp_path,
    historical_schema,
):
    import sqlite3
    from drone3d.api.state import ApplicationResultStore

    database_path = tmp_path / f"application-state-v{historical_schema}-with-reconstruction.sqlite3"
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            "CREATE TABLE media_runs (run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
            "observation_id TEXT NOT NULL, source_payload_sha256 TEXT NOT NULL, "
            "created_at TEXT NOT NULL, result_json TEXT NOT NULL)"
        )
        if historical_schema == 2:
            connection.execute(
                "CREATE TABLE quality_reports (report_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
                "profile TEXT NOT NULL, created_at TEXT NOT NULL, report_json TEXT NOT NULL)"
            )
        connection.execute(
            "CREATE TABLE reconstruction_runs (run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
            "created_at TEXT NOT NULL, status TEXT NOT NULL, algorithm_id TEXT NOT NULL, "
            "result_json TEXT NOT NULL, legacy_metadata TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE INDEX preserved_reconstruction_dataset_idx "
            "ON reconstruction_runs(dataset_id, created_at)"
        )
        legacy_json = '{"status":"succeeded","legacy_only":"early-version"}'
        connection.execute(
            "INSERT INTO reconstruction_runs VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "legacy-early-run",
                "dataset-early",
                "2026-12-06T00:00:00+00:00",
                "succeeded",
                "legacy-algorithm",
                legacy_json,
                "keep-this-column",
            ),
        )
        connection.execute(f"PRAGMA user_version = {historical_schema}")

    store = ApplicationResultStore(database_path)
    assert store.list_reconstruction_for_dataset("dataset-early")[0]["result"] == {
        "status": "succeeded",
        "legacy_only": "early-version",
    }
    with sqlite3.connect(database_path) as connection:
        row = connection.execute(
            "SELECT result_json, legacy_metadata FROM reconstruction_runs "
            "WHERE run_id='legacy-early-run'"
        ).fetchone()
        index_exists = connection.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='index' "
            "AND name='preserved_reconstruction_dataset_idx'"
        ).fetchone()[0]
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(reconstruction_runs)")
        }
    assert row == (legacy_json, "keep-this-column")
    assert index_exists == 1
    assert "legacy_metadata" in columns


def test_evaluation_schema_migration_round_trip_history_and_terminal_immutability(tmp_path):
    import sqlite3
    from drone3d.api.state import ApplicationResultStore, ApplicationStateError

    database_path = tmp_path / "application-state.sqlite3"
    connection = sqlite3.connect(database_path)
    connection.execute(
        "CREATE TABLE media_runs (run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, observation_id TEXT NOT NULL, source_payload_sha256 TEXT NOT NULL, created_at TEXT NOT NULL, result_json TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE TABLE quality_reports (report_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, profile TEXT NOT NULL, created_at TEXT NOT NULL, report_json TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE TABLE reconstruction_runs (run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, created_at TEXT NOT NULL, status TEXT NOT NULL, algorithm_id TEXT NOT NULL, result_json TEXT NOT NULL)"
    )
    connection.execute("PRAGMA user_version = 3")
    connection.commit()
    connection.close()

    store = ApplicationResultStore(database_path)
    assert sqlite3.connect(database_path).execute("PRAGMA user_version").fetchone()[0] == 7

    def report_for(evaluation_id, status):
        request = _request(prediction_ids=("a", "b"), ground_truth_ids=("a", "b")).model_copy(
            update={"evaluation_id": evaluation_id}
        )
        return EvaluationReport(
            evaluation_id=evaluation_id,
            created_at="2026-12-06T00:00:00+00:00",
            request=request,
            status=status,
            validation=EvaluationInputValidationReport(status=EvaluationRequestStatus.VALID),
            metric_report=MetricAggregateReport(evaluation_id=evaluation_id, results=()),
        )

    succeeded = report_for("evaluation-a", EvaluationReportStatus.SUCCEEDED)
    partial = report_for("evaluation-b", EvaluationReportStatus.PARTIAL)
    failed = report_for("evaluation-c", EvaluationReportStatus.FAILED)
    for report in (failed, succeeded, partial):
        store.record_evaluation(report)

    assert store.get_evaluation("evaluation-a")["report"]["evaluation_id"] == "evaluation-a"
    history = store.list_evaluations_for_dataset("dataset-1")
    assert [item["evaluation_id"] for item in history] == [
        "evaluation-a",
        "evaluation-b",
        "evaluation-c",
    ]
    assert [item["status"] for item in history] == ["succeeded", "partial", "failed"]

    with sqlite3.connect(database_path) as connection:
        connection.execute(
            "INSERT INTO reconstruction_runs "
            "(run_id, dataset_id, created_at, status, algorithm_id, result_json) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("source-run", "dataset-1", "2026-12-06T00:00:00+00:00", "succeeded", "legacy", "{\"source\":true}"),
        )
        reconstruction_before = connection.execute(
            "SELECT * FROM reconstruction_runs WHERE run_id='source-run'"
        ).fetchone()

    with pytest.raises(ApplicationStateError, match="already exists"):
        store.record_evaluation(report_for("evaluation-b", EvaluationReportStatus.FAILED))

    with sqlite3.connect(database_path) as connection:
        reconstruction_after = connection.execute(
            "SELECT * FROM reconstruction_runs WHERE run_id='source-run'"
        ).fetchone()
    assert reconstruction_after == reconstruction_before
    assert store.get_evaluation("evaluation-b")["status"] == "partial"


def test_future_state_schema_is_rejected_and_malformed_evaluation_json_is_explicit(tmp_path):
    import sqlite3
    from drone3d.api.state import ApplicationResultStore, ApplicationStateError

    database_path = tmp_path / "application-state-future.sqlite3"
    connection = sqlite3.connect(database_path)
    connection.execute(
        "CREATE TABLE media_runs (run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, observation_id TEXT NOT NULL, source_payload_sha256 TEXT NOT NULL, created_at TEXT NOT NULL, result_json TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE TABLE quality_reports (report_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, profile TEXT NOT NULL, created_at TEXT NOT NULL, report_json TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE TABLE reconstruction_runs (run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, created_at TEXT NOT NULL, status TEXT NOT NULL, algorithm_id TEXT NOT NULL, result_json TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE TABLE evaluation_runs (evaluation_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, created_at TEXT NOT NULL, status TEXT NOT NULL, report_json TEXT NOT NULL)"
    )
    connection.execute("PRAGMA user_version = 999")
    connection.commit()
    connection.close()

    with pytest.raises(ApplicationStateError, match="unsupported application state schema"):
        ApplicationResultStore(database_path)

    valid_path = tmp_path / "application-state-valid.sqlite3"
    store = ApplicationResultStore(valid_path)
    with sqlite3.connect(valid_path) as connection:
        connection.execute(
            "INSERT INTO evaluation_runs VALUES (?, ?, ?, ?, ?)",
            ("malformed", "dataset-1", "2026-12-06T00:00:00+00:00", "succeeded", "{not-json"),
        )
    with pytest.raises(ValidationError):
        store.get_evaluation("malformed")
    with sqlite3.connect(valid_path) as connection:
        connection.execute(
            "INSERT INTO evaluation_runs VALUES (?, ?, ?, ?, ?)",
            ("invalid-contract", "dataset-1", "2026-12-06T00:00:00+00:00", "succeeded", "[]"),
        )
    with pytest.raises(ValidationError):
        store.get_evaluation("invalid-contract")


def test_dependency_free_evaluation_import_does_not_load_optional_numerics():
    repository_root = os.path.dirname(os.path.dirname(__file__))
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.path.join(repository_root, "src")
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys; import drone3d.evaluation; import drone3d.api.state; "
            "assert 'numpy' not in sys.modules; assert 'cv2' not in sys.modules; "
            "assert 'torch' not in sys.modules",
        ],
        cwd=repository_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
