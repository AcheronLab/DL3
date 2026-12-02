import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_datasets import association, write_package

from drone3d.contracts import (
    CameraPose,
    ClockDomain,
    ClockSynchronization,
    DronePose,
    ScaleStatus,
    Timestamp,
    TimestampAssociation,
    TimestampSemantics,
)
from drone3d.datasets import ClockTimeline, DatasetStore, ObservationKind
from drone3d.datasets.interchange import ImageImport
from drone3d.datasets.quality import (
    AssessmentStatus,
    DatasetQualityReport,
    QualityConfig,
    QualityProfile,
    assess_dataset,
    render_report,
)


@pytest.fixture
def imported_dataset(tmp_path):
    store, package, manifest = _new_dataset(tmp_path)
    store.import_package("quality-fixture", package)
    return store, package, manifest


def _new_dataset(tmp_path):
    store = DatasetStore(tmp_path / "store")
    store.create_dataset("Quality fixture", dataset_id="quality-fixture")
    package = tmp_path / "package"
    manifest = write_package(package)
    return store, package, manifest


def _replace_manifest(package: Path, manifest) -> None:
    (package / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")


def _add_second_image(package: Path, manifest, timestamp_ns: int):
    original = manifest.images[0]
    metadata = original.metadata.model_copy(
        update={
            "frame_id": "frame-002",
            "sequence_number": 2,
            "capture_timestamp": association(
                timestamp_ns, semantics=TimestampSemantics.EXPOSURE_MIDPOINT
            ),
        }
    )
    (package / "media" / "frame-002.rgb").write_bytes(b"second-frame")
    return manifest.model_copy(
        update={
            "images": (
                *manifest.images,
                ImageImport(metadata=metadata, payload_path="media/frame-002.rgb"),
            )
        }
    )


def _check(report, code):
    return next(item for item in report.checks if item.code == code)


def test_report_is_structured_deterministic_and_renderable(imported_dataset):
    store, _, _ = imported_dataset
    first = assess_dataset(store, "quality-fixture")
    second = assess_dataset(store, "quality-fixture")

    assert first.created_at.tzinfo is not None
    assert first.checks == second.checks
    assert first.readiness == second.readiness
    assert DatasetQualityReport.model_validate_json(first.model_dump_json()) == first
    assert [(item.category, item.code) for item in first.checks] == sorted(
        (item.category, item.code) for item in first.checks
    )
    assert set(first.observation_counts) == {kind.value for kind in ObservationKind}
    assert "Dataset quality: quality-fixture" in render_report(first)
    assert _check(first, "payload.integrity").status is AssessmentStatus.PASS
    assert _check(first, "observations.imu_samples").metrics["count"] == 2


def test_empty_dataset_reports_missing_observations_without_claiming_them(tmp_path):
    store = DatasetStore(tmp_path / "empty-store")
    store.create_dataset("Empty", dataset_id="empty-dataset")

    report = assess_dataset(store, "empty-dataset")

    assert _check(report, "observations.nonempty").status is AssessmentStatus.WARNING
    assert _check(report, "temporal.stream_evaluation").status is AssessmentStatus.NOT_EVALUATED
    assert _check(report, "observations.image_frames").metrics["count"] == 0


def test_invalid_dataset_metadata_is_a_failed_report(imported_dataset):
    store, _, _ = imported_dataset
    with store._transaction() as connection:
        connection.execute(
            "UPDATE datasets SET metadata_json='{' WHERE dataset_id=?",
            ("quality-fixture",),
        )

    report = assess_dataset(store, "quality-fixture")

    assert _check(report, "catalog.metadata_valid").status is AssessmentStatus.FAIL
    assert _check(report, "catalog.filesystem_consistency").status is AssessmentStatus.NOT_EVALUATED
    assert report.readiness.status is AssessmentStatus.FAIL


def test_deleted_dataset_is_reported_as_unavailable_for_processing(imported_dataset):
    store, _, _ = imported_dataset
    store.delete_dataset("quality-fixture", confirm=True)

    report = assess_dataset(store, "quality-fixture")

    assert _check(report, "catalog.dataset_state").status is AssessmentStatus.FAIL
    assert report.readiness.status is AssessmentStatus.FAIL


def test_image_sequence_readiness_requires_payload_integrity_and_temporal_evidence(
    tmp_path,
):
    store, package, manifest = _new_dataset(tmp_path)
    manifest = _add_second_image(package, manifest, 1_500_000_000)
    _replace_manifest(package, manifest)
    store.import_package("quality-fixture", package)

    report = assess_dataset(store, "quality-fixture", profile=QualityProfile.IMAGE_SEQUENCE)

    assert report.readiness.status is AssessmentStatus.PASS
    assert _check(report, "readiness.image_payloads").status is AssessmentStatus.PASS
    assert _check(report, "temporal.image_maximum_gap").metrics["largest_image_gap_ns"] == 500_000_000


def test_missing_calibration_is_reported_as_optional_for_image_sequence(tmp_path):
    store, package, manifest = _new_dataset(tmp_path)
    _replace_manifest(package, manifest.model_copy(update={"calibrations": ()}))
    store.import_package("quality-fixture", package)

    report = assess_dataset(
        store, "quality-fixture", profile=QualityProfile.IMAGE_SEQUENCE
    )
    calibration_requirement = next(
        item
        for item in report.readiness.requirements
        if item.code == "observations.calibrations"
    )

    assert _check(report, "observations.calibrations").status is AssessmentStatus.WARNING
    assert calibration_requirement.required is False
    assert report.readiness.status is not AssessmentStatus.FAIL


def test_image_imu_readiness_uses_explicit_clock_mapping(tmp_path):
    store, package, manifest = _new_dataset(tmp_path)
    image = manifest.images[0]
    source_timestamp = image.metadata.capture_timestamp.source_timestamp.model_copy(
        update={
            "clock_domain": ClockDomain.HOST_MONOTONIC,
            "clock_id": "camera-clock",
        }
    )
    mapped_image = image.model_copy(
        update={
            "metadata": image.metadata.model_copy(
                update={
                    "capture_timestamp": association(
                        source_timestamp.value_ns,
                        clock=ClockDomain.HOST_MONOTONIC,
                        clock_id="camera-clock",
                        semantics=source_timestamp.semantics,
                    )
                }
            )
        }
    )
    manifest = manifest.model_copy(update={"images": (mapped_image,)})
    _replace_manifest(package, manifest)
    store.import_package("quality-fixture", package)
    unmapped_report = assess_dataset(
        store,
        "quality-fixture",
        profile=QualityProfile.IMAGE_IMU,
        config=QualityConfig(synchronization_tolerance_ns=1_000_000),
    )
    assert _check(
        unmapped_report, "synchronization.clock_compatibility"
    ).status is AssessmentStatus.NOT_EVALUATED
    assert unmapped_report.readiness.status is not AssessmentStatus.PASS

    mapping = ClockSynchronization(
        source_clock_domain=ClockDomain.HOST_MONOTONIC,
        source_clock_id="camera-clock",
        target_clock_domain=ClockDomain.DEVICE,
        target_clock_id="sensor-clock",
        offset_ns=1_000_000_000,
        uncertainty_ns=2_000_000,
    )

    report = assess_dataset(
        store,
        "quality-fixture",
        profile=QualityProfile.IMAGE_IMU,
        config=QualityConfig(
            timeline=ClockTimeline(
                clock_domain=ClockDomain.DEVICE, clock_id="sensor-clock"
            ),
            clock_mappings=(mapping,),
            synchronization_tolerance_ns=1_000_000,
        ),
    )

    assert _check(report, "synchronization.clock_compatibility").status is AssessmentStatus.PASS
    assert _check(report, "synchronization.matching").metrics["matched_count"] >= 1
    assert (
        _check(report, "synchronization.matching").metrics[
            "maximum_combined_uncertainty_ns"
        ]
        == 2_000_000
    )
    assert report.readiness.status is AssessmentStatus.PASS


def test_image_imu_uses_contract_declared_clock_alignment(tmp_path):
    store, package, manifest = _new_dataset(tmp_path)
    image = manifest.images[0]
    source_timestamp = image.metadata.capture_timestamp.source_timestamp.model_copy(
        update={
            "clock_domain": ClockDomain.HOST_MONOTONIC,
            "clock_id": "camera-clock",
        }
    )
    synchronization = ClockSynchronization(
        source_clock_domain=ClockDomain.HOST_MONOTONIC,
        source_clock_id="camera-clock",
        target_clock_domain=ClockDomain.DEVICE,
        target_clock_id="sensor-clock",
        offset_ns=1_000_000_000,
        uncertainty_ns=2_000_000,
    )
    aligned_timestamp = Timestamp(
        value_ns=source_timestamp.value_ns + synchronization.offset_ns,
        clock_domain=ClockDomain.DEVICE,
        clock_id="sensor-clock",
        semantics=source_timestamp.semantics,
    )
    metadata = image.metadata.model_copy(
        update={
            "capture_timestamp": TimestampAssociation(
                source_timestamp=source_timestamp,
                aligned_timestamp=aligned_timestamp,
                synchronization=synchronization,
            )
        }
    )
    _replace_manifest(
        package,
        manifest.model_copy(
            update={
                "images": (
                    image.model_copy(update={"metadata": metadata}),
                )
            }
        ),
    )
    store.import_package("quality-fixture", package)

    report = assess_dataset(
        store, "quality-fixture", profile=QualityProfile.IMAGE_IMU
    )

    assert _check(report, "synchronization.clock_compatibility").status is AssessmentStatus.PASS
    assert _check(report, "synchronization.matching").metrics["matched_count"] >= 1
    assert _check(report, "synchronization.matching").metrics["clock_mapping_count"] == 1
    assert report.readiness.status is AssessmentStatus.PASS


def test_pose_profile_rejects_unknown_scale(tmp_path):
    store, package, manifest = _new_dataset(tmp_path)
    store.import_package("quality-fixture", package)

    unknown_report = assess_dataset(
        store, "quality-fixture", profile=QualityProfile.POSE_ANALYSIS
    )
    assert _check(
        unknown_report, "poses.scale_semantics"
    ).status is AssessmentStatus.FAIL
    assert unknown_report.readiness.status is AssessmentStatus.FAIL

    with store._transaction() as connection:
        rows = connection.execute(
            "SELECT kind, observation_id, record_json FROM observations "
            "WHERE dataset_id=? AND kind IN (?, ?)",
            (
                "quality-fixture",
                ObservationKind.CAMERA_POSE.value,
                ObservationKind.DRONE_POSE.value,
            ),
        ).fetchall()
        for row in rows:
            model = CameraPose if row["kind"] == ObservationKind.CAMERA_POSE.value else DronePose
            pose = model.model_validate_json(row["record_json"])
            updated = pose.model_copy(update={"scale_status": ScaleStatus.METRIC})
            connection.execute(
                "UPDATE observations SET record_json=? WHERE dataset_id=? AND kind=? AND observation_id=?",
                (
                    updated.model_dump_json(),
                    "quality-fixture",
                    row["kind"],
                    row["observation_id"],
                ),
            )

    report = assess_dataset(
        store, "quality-fixture", profile=QualityProfile.POSE_ANALYSIS
    )

    assert _check(report, "observations.poses").metrics["count"] == 2
    assert _check(report, "poses.scale_semantics").status is AssessmentStatus.PASS
    assert report.readiness.status is AssessmentStatus.PASS


def test_missing_and_corrupted_payloads_fail_integrity_and_readiness(imported_dataset):
    store, _, _ = imported_dataset
    image = store.list_observations(
        "quality-fixture", ObservationKind.IMAGE_FRAME
    )[0]
    payload_path = store.payload_store.blob_path("quality-fixture", image.payload_sha256)
    payload_path.write_bytes(b"corrupted payload")

    report = assess_dataset(store, "quality-fixture", profile=QualityProfile.IMAGE_SEQUENCE)

    assert _check(report, "payload.integrity").status is AssessmentStatus.FAIL
    assert _check(report, "readiness.image_payloads").status is AssessmentStatus.FAIL
    assert report.readiness.status is AssessmentStatus.FAIL
    payload_path.unlink()
    missing_report = assess_dataset(store, "quality-fixture")
    assert _check(missing_report, "payload.integrity").status is AssessmentStatus.FAIL


def test_malformed_observation_and_unknown_kind_are_explicit_failures(imported_dataset):
    store, _, _ = imported_dataset
    with store._transaction() as connection:
        connection.execute(
            "UPDATE observations SET record_json='{\"unexpected\":true}' "
            "WHERE dataset_id=? AND kind=?",
            ("quality-fixture", ObservationKind.TELEMETRY.value),
        )

    report = assess_dataset(store, "quality-fixture")
    contract_check = _check(report, "observations.contract_validation")
    assert contract_check.status is AssessmentStatus.FAIL
    assert contract_check.metrics["invalid_observation_count"] == 1

    with store._transaction() as connection:
        connection.execute(
            "UPDATE observations SET kind='future_kind' "
            "WHERE dataset_id=? AND observation_id='telemetry-001'",
            ("quality-fixture",),
        )
    unsupported_report = assess_dataset(store, "quality-fixture")
    assert _check(
        unsupported_report, "observations.contract_validation"
    ).status is AssessmentStatus.FAIL


def test_missing_required_timestamp_is_a_contract_failure(imported_dataset):
    store, _, _ = imported_dataset
    with store._reader() as connection:
        row = connection.execute(
            "SELECT record_json FROM observations WHERE dataset_id=? AND kind=?",
            ("quality-fixture", ObservationKind.IMAGE_FRAME.value),
        ).fetchone()
    record = json.loads(row["record_json"])
    del record["capture_timestamp"]
    with store._transaction() as connection:
        connection.execute(
            "UPDATE observations SET record_json=? WHERE dataset_id=? AND kind=?",
            (
                json.dumps(record, separators=(",", ":")),
                "quality-fixture",
                ObservationKind.IMAGE_FRAME.value,
            ),
        )

    report = assess_dataset(store, "quality-fixture")

    assert _check(report, "observations.contract_validation").status is AssessmentStatus.FAIL
    assert _check(report, "observations.contract_validation").metrics["invalid_observation_count"] == 1


def test_unregistered_payload_is_reported_as_catalog_filesystem_inconsistency(
    imported_dataset,
):
    store, _, _ = imported_dataset
    (store.datasets_root / "quality-fixture" / "payloads" / "unregistered.bin").write_bytes(
        b"unexpected"
    )

    report = assess_dataset(store, "quality-fixture")

    assert _check(report, "catalog.filesystem_consistency").status is AssessmentStatus.FAIL


def test_missing_timestamp_calibration_and_read_only_behavior(imported_dataset):
    store, _, _ = imported_dataset
    database_before = store.database_path.read_bytes()
    with store._reader() as connection:
        payload_hashes = [
            row["sha256"]
            for row in connection.execute(
                "SELECT sha256 FROM payloads WHERE dataset_id=? ORDER BY sha256",
                ("quality-fixture",),
            )
        ]
    payload_paths = [
        store.payload_store.blob_path("quality-fixture", payload_hash)
        for payload_hash in payload_hashes
    ]
    payload_before = [path.read_bytes() for path in payload_paths]

    report = assess_dataset(store, "quality-fixture")

    assert _check(report, "temporal.untimed_calibrations").status is AssessmentStatus.WARNING
    assert store.database_path.read_bytes() == database_before
    assert [path.read_bytes() for path in payload_paths] == payload_before


def test_temporal_gap_duplicate_and_non_monotonic_image_order(tmp_path):
    store, package, manifest = _new_dataset(tmp_path)
    first = manifest.images[0]
    second_metadata = first.metadata.model_copy(
        update={
            "frame_id": "frame-002",
            "sequence_number": 2,
            "capture_timestamp": association(
                1_000_000_000,
                semantics=TimestampSemantics.EXPOSURE_MIDPOINT,
            ),
        }
    )
    second = ImageImport(metadata=second_metadata, payload_path=first.payload_path)
    third_metadata = first.metadata.model_copy(
        update={
            "frame_id": "frame-003",
            "sequence_number": 3,
            "capture_timestamp": association(
                4_000_000_000,
                semantics=TimestampSemantics.EXPOSURE_MIDPOINT,
            ),
        }
    )
    third = ImageImport(metadata=third_metadata, payload_path=first.payload_path)
    fourth_metadata = first.metadata.model_copy(
        update={
            "frame_id": "frame-004",
            "sequence_number": 4,
            "capture_timestamp": association(
                2_000_000_000,
                semantics=TimestampSemantics.EXPOSURE_MIDPOINT,
            ),
        }
    )
    fourth = ImageImport(metadata=fourth_metadata, payload_path=first.payload_path)
    _replace_manifest(
        package,
        manifest.model_copy(update={"images": (first, second, third, fourth)}),
    )
    store.import_package("quality-fixture", package)

    report = assess_dataset(
        store,
        "quality-fixture",
        config=QualityConfig(maximum_temporal_gap_ns=1_999_999_999),
    )

    assert _check(report, "temporal.monotonicity").status is AssessmentStatus.FAIL
    assert _check(report, "temporal.duplicate_timestamps").status is AssessmentStatus.WARNING
    assert _check(report, "temporal.image_maximum_gap").status is AssessmentStatus.WARNING
    assert _check(report, "temporal.interval_irregularity").status is AssessmentStatus.WARNING


def test_large_metadata_assessment_does_not_load_payloads(imported_dataset, monkeypatch):
    store, _, _ = imported_dataset
    with store._transaction() as connection:
        row = connection.execute(
            "SELECT record_json, payload_sha256, source_path FROM observations "
            "WHERE dataset_id=? AND kind=?",
            ("quality-fixture", ObservationKind.IMAGE_FRAME.value),
        ).fetchone()
        metadata = json.loads(row["record_json"])
        for index in range(500):
            metadata["frame_id"] = f"bulk-frame-{index:04d}"
            metadata["sequence_number"] = index + 2
            connection.execute(
                "INSERT INTO observations "
                "(dataset_id, kind, observation_id, record_json, payload_sha256, source_path, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    "quality-fixture",
                    ObservationKind.IMAGE_FRAME.value,
                    metadata["frame_id"],
                    json.dumps(metadata, separators=(",", ":")),
                    row["payload_sha256"],
                    row["source_path"],
                    store._encode_datetime(store._utc_now()),
                ),
            )

    def forbid_payload_load(*_args, **_kwargs):
        raise AssertionError("quality metadata analysis must not call reader.read_payload")

    monkeypatch.setattr("drone3d.datasets.reader.DatasetReader.read_payload", forbid_payload_load)

    report = assess_dataset(store, "quality-fixture")

    assert _check(report, "observations.image_frames").metrics["count"] == 501
