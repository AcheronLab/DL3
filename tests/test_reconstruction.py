import sqlite3
from types import SimpleNamespace
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from drone3d.api.state import ApplicationResultStore
from drone3d.contracts import (
    ReconstructionFailureReason,
    ReconstructionInputSelection,
    ReconstructionIssue,
    ReconstructionRunResult,
    ReconstructionStatus,
)
from drone3d.datasets.reconstruction import ReconstructionService
from drone3d.datasets.reconstruction import NotImplementedReconstructionAlgorithm


def test_reconstruction_selection_requires_exactly_two_distinct_images():
    with pytest.raises(ValidationError, match="exactly two"):
        ReconstructionInputSelection(
            dataset_id="dataset",
            image_observation_ids=("frame-1",),
        )
    with pytest.raises(ValidationError, match="distinct"):
        ReconstructionInputSelection(
            dataset_id="dataset",
            image_observation_ids=("frame-1", "frame-1"),
        )


def test_unconfigured_algorithm_never_returns_success():
    pair = SimpleNamespace(
        first=SimpleNamespace(dataset_id="dataset", observation_id="frame-1"),
        second=SimpleNamespace(dataset_id="dataset", observation_id="frame-2"),
        calibration_observation_id="calibration-1",
    )

    result = NotImplementedReconstructionAlgorithm().run(pair)

    assert result.status is ReconstructionStatus.NOT_IMPLEMENTED
    assert result.algorithm_id == "unconfigured"
    assert result.issues == (
        ReconstructionIssue(
            reason=ReconstructionFailureReason.ALGORITHM_NOT_CONFIGURED,
            message="No reconstruction algorithm is configured for this run.",
        ),
    )


def test_reconstruction_run_migrates_application_schema_v2_and_persists(tmp_path):
    database_path = tmp_path / "application-state.sqlite3"
    connection = sqlite3.connect(database_path)
    connection.execute(
        "CREATE TABLE media_runs ("
        "run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
        "observation_id TEXT NOT NULL, source_payload_sha256 TEXT NOT NULL, "
        "created_at TEXT NOT NULL, result_json TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE TABLE quality_reports ("
        "report_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
        "profile TEXT NOT NULL, created_at TEXT NOT NULL, report_json TEXT NOT NULL)"
    )
    connection.execute("PRAGMA user_version = 2")
    connection.commit()
    connection.close()
    store = ApplicationResultStore(database_path)
    selection = ReconstructionInputSelection(
        dataset_id="dataset",
        image_observation_ids=("frame-1", "frame-2"),
    )
    result = ReconstructionRunResult(
        dataset_id="dataset",
        selection=selection,
        status=ReconstructionStatus.NOT_IMPLEMENTED,
        algorithm_id="unconfigured",
        issues=(
            ReconstructionIssue(
                reason=ReconstructionFailureReason.ALGORITHM_NOT_CONFIGURED,
                message="No reconstruction algorithm is configured for this run.",
            ),
        ),
    )

    run_id = store.record_reconstruction(result)
    history = store.list_reconstruction_for_dataset("dataset")

    assert run_id
    assert len(history) == 1
    assert history[0]["status"] == "not_implemented"
    assert history[0]["algorithm_id"] == "unconfigured"
    assert history[0]["result"]["status"] == "not_implemented"

    connection = sqlite3.connect(database_path)
    assert connection.execute("PRAGMA user_version").fetchone()[0] == 3
    connection.close()


def test_stale_pending_reconstruction_is_recovered_as_interrupted_failure(tmp_path):
    database_path = tmp_path / "application-state.sqlite3"
    store = ApplicationResultStore(database_path)
    selection = ReconstructionInputSelection(
        dataset_id="dataset",
        image_observation_ids=("frame-1", "frame-2"),
    )
    pending = ReconstructionRunResult(
        dataset_id="dataset",
        selection=selection,
        status=ReconstructionStatus.PENDING,
        algorithm_id="two_view_orb_sfm",
    )
    run_id = store.record_reconstruction(pending)
    with sqlite3.connect(database_path) as connection:
        old_time = (datetime.now(timezone.utc) - timedelta(minutes=20)).isoformat()
        connection.execute(
            "UPDATE reconstruction_runs SET created_at=? WHERE run_id=?",
            (old_time, run_id),
        )

    history = store.list_reconstruction_for_dataset("dataset")
    assert history[0]["status"] == "failed"
    assert history[0]["result"]["issues"][0]["reason"] == "interrupted_run"
