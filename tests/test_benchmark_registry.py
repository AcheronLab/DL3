import json
import sqlite3
import subprocess
import sys

import pytest
from pydantic import ValidationError

from drone3d.api.state import (
    ApplicationResultStore,
    ApplicationStateError,
    BenchmarkDefinitionConflictError,
    BenchmarkDefinitionIntegrityError,
)
from drone3d.contracts import (
    AdapterSelectionMode,
    AlignmentMode,
    BenchmarkAdapterRequirements,
    BenchmarkDatasetRequirements,
    BenchmarkDefinition,
    BenchmarkEvaluationConfiguration,
    BenchmarkMetricConfiguration,
    BenchmarkMetricParameter,
    BenchmarkMetricSpecification,
    BenchmarkPlanningReport,
    BenchmarkPlanningStatus,
    BenchmarkScientificConstraints,
    CoordinateFrame,
    DatasetSelectionMode,
    EvaluationConfiguration,
    EvaluationInputValidationReport,
    EvaluationPoseDirection,
    EvaluationRequest,
    EvaluationRequestStatus,
    EvaluationReport,
    EvaluationReportStatus,
    EvaluationTrajectorySource,
    EvaluationTranslationUnit,
    GroundTruthReference,
    MetricAggregateReport,
    RPEFrameInterval,
    PredictionReference,
    ScaleStatus,
    benchmark_definition_sha256,
    build_benchmark_experiment_plan,
    canonical_benchmark_json,
)


def _definition(benchmark_id="trajectory", version="1.0.0", name="Trajectory benchmark"):
    return BenchmarkDefinition(
        benchmark_id=benchmark_id,
        version=version,
        name=name,
        description="Synthetic stable-frame trajectory evaluation.",
        dataset_requirements=BenchmarkDatasetRequirements(
            selection_mode=DatasetSelectionMode.EXPLICIT,
            dataset_ids=("dataset-a",),
            schema_versions=("1.0",),
            minimum_observation_count=2,
        ),
        adapter_requirements=BenchmarkAdapterRequirements(
            selection_mode=AdapterSelectionMode.EXPLICIT,
            adapter_ids=("adapter-a",),
            required_geometry_representations=(),
        ),
        evaluation_configuration=BenchmarkEvaluationConfiguration(
            require_exact_frame_coverage=True,
            minimum_correspondence_count=2,
        ),
        metrics=(
            BenchmarkMetricSpecification(
                metric_id="rpe",
                definition_version="1.0",
                configuration=BenchmarkMetricConfiguration(
                    alignment_mode=AlignmentMode.NONE,
                    frame_interval=RPEFrameInterval.CONSECUTIVE_CORRESPONDENCES,
                    parameters=(BenchmarkMetricParameter(name="threshold", value=1),),
                ),
                required=True,
            ),
        ),
        provenance_requirements=(),
        scientific_constraints=BenchmarkScientificConstraints(
            required_scale_statuses=(ScaleStatus.METRIC,),
            required_coordinate_frames=(CoordinateFrame.WORLD_ENU,),
            required_pose_directions=(EvaluationPoseDirection.CAMERA_TO_WORLD,),
        ),
        acceptance_criteria=(),
    )


def _evaluation_report():
    request = EvaluationRequest(
        evaluation_id="evaluation-v4",
        dataset_id="dataset-a",
        reconstruction_run_id="legacy-run",
        ground_truth=GroundTruthReference(
            ground_truth_id="truth-a",
            dataset_id="dataset-a",
            frame_ids=("frame-a", "frame-b"),
            coordinate_frame=CoordinateFrame.WORLD_ENU,
            pose_direction=EvaluationPoseDirection.CAMERA_TO_WORLD,
            translation_unit=EvaluationTranslationUnit.METER,
            scale_status=ScaleStatus.METRIC,
        ),
        prediction=PredictionReference(
            reconstruction_run_id="legacy-run",
            dataset_id="dataset-a",
            frame_ids=("frame-a", "frame-b"),
            trajectory_source=EvaluationTrajectorySource.RECONSTRUCTION_ARTIFACT,
            coordinate_frame=CoordinateFrame.WORLD_ENU,
            pose_direction=EvaluationPoseDirection.CAMERA_TO_WORLD,
            translation_unit=EvaluationTranslationUnit.METER,
            scale_status=ScaleStatus.METRIC,
        ),
        configuration=EvaluationConfiguration(minimum_correspondence_count=1),
    )
    return EvaluationReport(
        evaluation_id="evaluation-v4",
        created_at="2026-12-06T00:00:00+00:00",
        request=request,
        status=EvaluationReportStatus.FAILED,
        validation=EvaluationInputValidationReport(status=EvaluationRequestStatus.REJECTED),
        metric_report=MetricAggregateReport(evaluation_id="evaluation-v4", results=()),
    )


def test_schema_v4_to_v6_migration_preserves_reconstruction_and_evaluation_rows(tmp_path):
    database_path = tmp_path / "state-v4.sqlite3"
    legacy_reconstruction_json = '{"status":"succeeded","legacy":true}'
    report_json = _evaluation_report().model_dump_json()
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            "CREATE TABLE media_runs (run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
            "observation_id TEXT NOT NULL, source_payload_sha256 TEXT NOT NULL, "
            "created_at TEXT NOT NULL, result_json TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE quality_reports (report_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
            "profile TEXT NOT NULL, created_at TEXT NOT NULL, report_json TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE reconstruction_runs (run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
            "created_at TEXT NOT NULL, status TEXT NOT NULL, algorithm_id TEXT NOT NULL, "
            "result_json TEXT NOT NULL, legacy_column TEXT NOT NULL DEFAULT 'retained')"
        )
        connection.execute(
            "CREATE INDEX preserved_reconstruction_idx "
            "ON reconstruction_runs(dataset_id, created_at)"
        )
        connection.execute(
            "CREATE TABLE evaluation_runs (evaluation_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
            "created_at TEXT NOT NULL, status TEXT NOT NULL, report_json TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT INTO reconstruction_runs "
            "(run_id, dataset_id, created_at, status, algorithm_id, result_json) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                "legacy-run",
                "dataset-a",
                "2026-12-06T00:00:00+00:00",
                "succeeded",
                "legacy-adapter",
                legacy_reconstruction_json,
            ),
        )
        connection.execute(
            "INSERT INTO evaluation_runs VALUES (?, ?, ?, ?, ?)",
            (
                "evaluation-v4",
                "dataset-a",
                "2026-12-06T00:00:00+00:00",
                "failed",
                report_json,
            ),
        )
        connection.execute("PRAGMA user_version = 4")

    store = ApplicationResultStore(database_path)
    reopened = ApplicationResultStore(database_path)

    assert store.list_reconstruction_for_dataset("dataset-a")[0]["result"] == {
        "status": "succeeded",
        "legacy": True,
    }
    assert reopened.get_evaluation("evaluation-v4")["report"]["evaluation_id"] == "evaluation-v4"
    with sqlite3.connect(database_path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 8
        assert connection.execute(
            "SELECT result_json, legacy_column FROM reconstruction_runs WHERE run_id='legacy-run'"
        ).fetchone() == (legacy_reconstruction_json, "retained")
        assert connection.execute(
            "SELECT report_json FROM evaluation_runs WHERE evaluation_id='evaluation-v4'"
        ).fetchone()[0] == report_json
        assert connection.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='index' "
            "AND name='preserved_reconstruction_idx'"
        ).fetchone()[0] == 1
        table_names = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert {"benchmark_definitions", "benchmark_plans"}.issubset(table_names)
        assert connection.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' "
            "AND name IN ('benchmark_definitions', 'benchmark_plans')"
        ).fetchone()[0] == 2


def test_schema_v5_to_v6_preserves_definition_and_plan_records(tmp_path):
    database_path = tmp_path / "state-v5.sqlite3"
    definition = _definition()
    plan = build_benchmark_experiment_plan(
        definition_reference=definition.reference(),
        experiment_id="migration-experiment",
        status=BenchmarkPlanningStatus.VALID,
        effective_evaluation_configuration=definition.evaluation_configuration,
        variants=(),
        metrics=(),
        required_provenance_fields=definition.provenance_requirements,
        acceptance_criteria=definition.acceptance_criteria,
        validation=BenchmarkPlanningReport(status=BenchmarkPlanningStatus.VALID, issues=()),
    )
    definition_json = canonical_benchmark_json(definition)
    plan_json = canonical_benchmark_json(plan)
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            "CREATE TABLE media_runs (run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
            "observation_id TEXT NOT NULL, source_payload_sha256 TEXT NOT NULL, "
            "created_at TEXT NOT NULL, result_json TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE quality_reports (report_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
            "profile TEXT NOT NULL, created_at TEXT NOT NULL, report_json TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE reconstruction_runs (run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
            "created_at TEXT NOT NULL, status TEXT NOT NULL, algorithm_id TEXT NOT NULL, result_json TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE evaluation_runs (evaluation_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
            "created_at TEXT NOT NULL, status TEXT NOT NULL, report_json TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE benchmark_definitions (benchmark_id TEXT NOT NULL, version TEXT NOT NULL, "
            "definition_sha256 TEXT NOT NULL, created_at TEXT NOT NULL, definition_json TEXT NOT NULL, "
            "PRIMARY KEY(benchmark_id, version))"
        )
        connection.execute(
            "CREATE TABLE benchmark_plans (plan_sha256 TEXT PRIMARY KEY, benchmark_id TEXT NOT NULL, "
            "benchmark_version TEXT NOT NULL, definition_sha256 TEXT NOT NULL, experiment_id TEXT NOT NULL, "
            "created_at TEXT NOT NULL, status TEXT NOT NULL, plan_json TEXT NOT NULL, "
            "FOREIGN KEY(benchmark_id, benchmark_version) REFERENCES benchmark_definitions(benchmark_id, version))"
        )
        connection.execute(
            "INSERT INTO benchmark_definitions VALUES (?, ?, ?, ?, ?)",
            (
                definition.benchmark_id,
                definition.version,
                benchmark_definition_sha256(definition),
                "2026-12-07T00:00:00+00:00",
                definition_json,
            ),
        )
        connection.execute(
            "INSERT INTO benchmark_plans VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                plan.plan_sha256,
                definition.benchmark_id,
                definition.version,
                definition.reference().definition_sha256,
                plan.experiment_id,
                "2026-12-07T00:00:00+00:00",
                plan.status.value,
                plan_json,
            ),
        )
        connection.execute("PRAGMA user_version = 5")

    store = ApplicationResultStore(database_path)

    assert store.get_benchmark_definition("trajectory", "1.0.0") == definition
    assert store.get_benchmark_plan(plan.plan_sha256) == plan
    with sqlite3.connect(database_path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 8
        assert connection.execute(
            "SELECT definition_json FROM benchmark_definitions WHERE benchmark_id='trajectory'"
        ).fetchone()[0] == definition_json
        assert connection.execute(
            "SELECT plan_json FROM benchmark_plans WHERE plan_sha256=?",
            (plan.plan_sha256,),
        ).fetchone()[0] == plan_json
        assert connection.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='benchmark_trials'"
        ).fetchone()[0] == 1


def test_definition_registry_registers_versions_and_rejects_duplicate_or_conflicting_identity(tmp_path):
    store = ApplicationResultStore(tmp_path / "state.sqlite3")
    version_one = _definition()
    version_two = _definition(version="2.0.0", name="Trajectory benchmark v2")

    reference = store.register_benchmark_definition(version_one)
    assert reference == version_one.reference()
    assert store.register_benchmark_definition(version_two) == version_two.reference()
    with pytest.raises(ApplicationStateError, match="already registered"):
        store.register_benchmark_definition(version_one)
    with pytest.raises(BenchmarkDefinitionConflictError, match="different content"):
        store.register_benchmark_definition(_definition(name="Conflicting content"))

    assert store.resolve_benchmark_definition(version_one.reference()) == version_one
    assert store.get_benchmark_definition("trajectory", "missing") is None
    assert [(item.benchmark_id, item.version) for item in store.list_benchmark_definitions()] == [
        ("trajectory", "1.0.0"),
        ("trajectory", "2.0.0"),
    ]


def test_registry_digest_is_stable_across_processes_and_preserves_scalar_types(tmp_path):
    definition = _definition()
    serialized = canonical_benchmark_json(definition)
    script = (
        "import sys; from drone3d.contracts import BenchmarkDefinition, "
        "benchmark_definition_sha256; "
        "print(benchmark_definition_sha256(BenchmarkDefinition.model_validate_json(sys.stdin.read())))"
    )
    completed = subprocess.run(
        [sys.executable, "-B", "-c", script],
        input=serialized,
        text=True,
        check=False,
        capture_output=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == benchmark_definition_sha256(definition)

    float_definition = _definition().model_copy(
        update={
            "metrics": (
                _definition().metrics[0].model_copy(
                    update={
                        "configuration": BenchmarkMetricConfiguration(
                            alignment_mode=AlignmentMode.NONE,
                            frame_interval=RPEFrameInterval.CONSECUTIVE_CORRESPONDENCES,
                            parameters=(BenchmarkMetricParameter(name="threshold", value=1.0),),
                        ),
                    }
                ),
            )
        }
    )
    assert benchmark_definition_sha256(float_definition) != benchmark_definition_sha256(definition)


def test_registry_rejects_tampered_noncanonical_malformed_and_wrong_digest_payloads(tmp_path):
    database_path = tmp_path / "state.sqlite3"
    store = ApplicationResultStore(database_path)
    reference = store.register_benchmark_definition(_definition())

    with sqlite3.connect(database_path) as connection:
        connection.execute(
            "UPDATE benchmark_definitions SET definition_json=? "
            "WHERE benchmark_id=? AND version=?",
            (" " + canonical_benchmark_json(_definition()), "trajectory", "1.0.0"),
        )
    with pytest.raises(BenchmarkDefinitionIntegrityError, match="not canonical"):
        store.resolve_benchmark_definition(reference)

    with sqlite3.connect(database_path) as connection:
        connection.execute(
            "UPDATE benchmark_definitions SET definition_json=? "
            "WHERE benchmark_id=? AND version=?",
            ("{broken", "trajectory", "1.0.0"),
        )
    with pytest.raises(BenchmarkDefinitionIntegrityError, match="malformed"):
        store.get_benchmark_definition("trajectory", "1.0.0")

    with sqlite3.connect(database_path) as connection:
        connection.execute(
            "UPDATE benchmark_definitions SET definition_json=?, definition_sha256=? "
            "WHERE benchmark_id=? AND version=?",
            (canonical_benchmark_json(_definition()), "0" * 64, "trajectory", "1.0.0"),
        )
    with pytest.raises(BenchmarkDefinitionIntegrityError, match="digest"):
        store.get_benchmark_definition("trajectory", "1.0.0")


def test_exact_definition_reference_rejects_another_digest(tmp_path):
    store = ApplicationResultStore(tmp_path / "state.sqlite3")
    definition = _definition()
    store.register_benchmark_definition(definition)
    conflicting_reference = definition.reference().model_copy(
        update={"definition_sha256": "0" * 64}
    )

    with pytest.raises(BenchmarkDefinitionIntegrityError, match="reference digest"):
        store.resolve_benchmark_definition(conflicting_reference)
