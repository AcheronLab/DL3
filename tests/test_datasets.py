import hashlib
import json
import sqlite3
from itertools import islice
from pathlib import Path

import pytest
from pydantic import ValidationError

from drone3d.contracts import (
    CameraCalibration,
    CameraPose,
    ChannelLayout,
    ClockDomain,
    ColorSpace,
    CoordinateFrame,
    DataProvenance,
    DistortionModel,
    DronePose,
    FlightState,
    FlightStateMeasurement,
    ImageFrameMetadata,
    ImageResolution,
    IMUSample,
    IMUSampleBatch,
    LensDistortion,
    MeasurementUnit,
    PixelFormat,
    Position3D,
    PositionMeasurement,
    QuaternionWXYZ,
    RigidTransform,
    ScalarMeasurement,
    TelemetryField,
    TelemetrySample,
    Timestamp,
    TimestampAssociation,
    TimestampSemantics,
    Vector3,
    VectorMeasurement,
)
from drone3d.datasets import (
    CATALOG_SCHEMA_VERSION,
    DATASET_SCHEMA_VERSION,
    DatasetConflictError,
    DatasetImportIntegrityError,
    DatasetImportMembershipUnavailableError,
    DatasetImportNotFoundError,
    DatasetNotFoundError,
    DatasetSchemaError,
    DatasetStorageError,
    DatasetSource,
    DatasetStatus,
    DatasetStore,
    DatasetUpdate,
    DatasetReader,
    InvalidReaderQueryError,
    ClockTimeline,
    TemporalQuery,
    iter_frame_sequences,
    ObservationConflictError,
    ObservationKind,
    PayloadIntegrityError,
    ValidationStatus,
)
from drone3d.datasets.interchange import (
    DatasetInterchangeManifest,
    ImageImport,
    IMUBatchImport,
    PoseImport,
    TelemetryImport,
    TransformImport,
)
from drone3d.datasets.ingestion import ImportValidationError
from drone3d.datasets.payloads import UnsafePayloadPathError, resolve_package_file


def timestamp(value_ns=1, *, clock=ClockDomain.DEVICE, clock_id="sensor-clock", semantics=TimestampSemantics.SENSOR_SAMPLE):
    return Timestamp(
        value_ns=value_ns,
        clock_domain=clock,
        clock_id=clock_id,
        semantics=semantics,
    )


def association(value_ns=1, **options):
    return TimestampAssociation(source_timestamp=timestamp(value_ns, **options))


def transform(source, destination, x=0.0, y=0.0, z=0.0):
    return RigidTransform(
        source_frame=source,
        destination_frame=destination,
        matrix=((1.0, 0.0, 0.0, x), (0.0, 1.0, 0.0, y), (0.0, 0.0, 1.0, z), (0.0, 0.0, 0.0, 1.0)),
    )


def write_package(package_root: Path, *, include_payload=True):
    package_root.mkdir(parents=True, exist_ok=True)
    frame = ImageFrameMetadata(
        frame_id="frame-001",
        sequence_number=1,
        capture_timestamp=association(1_000_000_000, semantics=TimestampSemantics.EXPOSURE_MIDPOINT),
        resolution=ImageResolution(width=640, height=480),
        pixel_format=PixelFormat.RGB8,
        color_space=ColorSpace.SRGB,
        channel_layout=ChannelLayout.RGB,
        camera_id="camera-1",
    )
    if include_payload:
        (package_root / "media").mkdir()
        (package_root / "media" / "frame-001.rgb").write_bytes(b"offline-frame-pixels")

    frame_measurement = VectorMeasurement(
        value=Vector3(x=0.0, y=0.0, z=9.81),
        unit=MeasurementUnit.METER_PER_SECOND_SQUARED,
        frame=CoordinateFrame.DRONE_BODY_FLU,
        provenance=DataProvenance.DIRECTLY_MEASURED,
    )
    gyro_measurement = VectorMeasurement(
        value=Vector3(x=0.01, y=0.02, z=0.03),
        unit=MeasurementUnit.RADIAN_PER_SECOND,
        frame=CoordinateFrame.DRONE_BODY_FLU,
        provenance=DataProvenance.DIRECTLY_MEASURED,
    )
    imu_sample = IMUSample(
        sample_id="imu-001",
        sensor_id="imu-1",
        timestamp=association(2_000_000_000),
        coordinate_frame=CoordinateFrame.DRONE_BODY_FLU,
        acceleration=frame_measurement,
        angular_velocity=gyro_measurement,
    )
    imu_batch = IMUSampleBatch(sensor_id="imu-1", samples=(imu_sample,))

    calibration = CameraCalibration(
        calibration_id="calibration-1",
        camera_id="camera-1",
        resolution=ImageResolution(width=640, height=480),
        intrinsic_matrix=((500.0, 0.0, 320.0), (0.0, 500.0, 240.0), (0.0, 0.0, 1.0)),
        distortion=LensDistortion(model=DistortionModel.NONE, coefficients=()),
        camera_to_body=transform(CoordinateFrame.CAMERA_OPTICAL, CoordinateFrame.DRONE_BODY_FLU, x=0.1),
        provenance=DataProvenance.DIRECTLY_MEASURED,
    )
    camera_pose = CameraPose(
        timestamp=association(3_000_000_000, semantics=TimestampSemantics.CAPTURE),
        transform=transform(CoordinateFrame.CAMERA_OPTICAL, CoordinateFrame.WORLD_ENU, z=1.0),
        provenance=DataProvenance.VISUAL_ESTIMATED,
    )
    drone_pose = DronePose(
        timestamp=association(3_000_000_000, semantics=TimestampSemantics.DEVICE_REPORT),
        transform=transform(CoordinateFrame.DRONE_BODY_FLU, CoordinateFrame.WORLD_ENU, z=1.0),
        provenance=DataProvenance.DEVICE_REPORTED,
    )
    telemetry = TelemetrySample(
        device_id="drone-1",
        timestamp=association(4_000_000_000, semantics=TimestampSemantics.DEVICE_REPORT),
        position=PositionMeasurement(
            value=Position3D(coordinates_m=Vector3(x=1.0, y=2.0, z=3.0), frame=CoordinateFrame.WORLD_ENU),
            provenance=DataProvenance.DEVICE_REPORTED,
        ),
        battery_percent=ScalarMeasurement(value=73.0, unit=MeasurementUnit.PERCENT, provenance=DataProvenance.DEVICE_REPORTED),
        flight_state=FlightStateMeasurement(value=FlightState.IN_FLIGHT, provenance=DataProvenance.DEVICE_REPORTED),
    )

    manifest = DatasetInterchangeManifest(
        source=DatasetSource(source_id="offline-camera-1", source_type="local-recording", metadata={"firmware": "fixture"}),
        images=(ImageImport(metadata=frame, payload_path="media/frame-001.rgb"),) if include_payload else (),
        imu_samples=(imu_sample,),
        imu_batches=(IMUBatchImport(observation_id="imu-batch-001", batch=imu_batch),),
        calibrations=(calibration,),
        poses=(
            PoseImport(observation_id="camera-pose-001", pose=camera_pose),
            PoseImport(observation_id="drone-pose-001", pose=drone_pose),
        ),
        transforms=(
            TransformImport(
                observation_id="transform-001",
                timestamp=association(5_000_000_000, semantics=TimestampSemantics.PROCESSING_EVENT),
                transform=transform(CoordinateFrame.CAMERA_OPTICAL, CoordinateFrame.DRONE_BODY_FLU, x=0.1),
                provenance=DataProvenance.CALCULATED,
            ),
        ),
        telemetry=(TelemetryImport(observation_id="telemetry-001", telemetry=telemetry),),
    )
    (package_root / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
    return manifest


def test_import_membership_scopes_readers_and_preserves_shared_payloads(tmp_path):
    store = DatasetStore(tmp_path / "revision-store")
    store.create_dataset("Revision fixture", dataset_id="revision-fixture")

    package_one = tmp_path / "package-one"
    manifest_one = write_package(package_one)
    result_one = store.import_package("revision-fixture", package_one)

    package_two = tmp_path / "package-two"
    manifest_two = write_package(package_two)
    manifest_two = manifest_two.model_copy(update={
        "source": DatasetSource(source_id="capture-two", source_type="local"),
    })
    (package_two / "manifest.json").write_text(manifest_two.model_dump_json(), encoding="utf-8")
    result_two = store.import_package("revision-fixture", package_two)

    package_three = tmp_path / "package-three"
    package_three.mkdir()
    (package_three / "media").mkdir()
    (package_three / "media" / "frame-002.rgb").write_bytes(b"offline-frame-pixels")
    image_two = manifest_one.images[0].model_copy(update={
        "metadata": manifest_one.images[0].metadata.model_copy(update={"frame_id": "frame-002"}),
        "payload_path": "media/frame-002.rgb",
    })
    manifest_three = manifest_one.model_copy(update={
        "source": DatasetSource(source_id="capture-three", source_type="local"),
        "images": (image_two,),
        "imu_samples": (),
        "imu_batches": (),
        "calibrations": (),
        "poses": (),
        "transforms": (),
        "telemetry": (),
    })
    (package_three / "manifest.json").write_text(manifest_three.model_dump_json(), encoding="utf-8")
    result_three = store.import_package("revision-fixture", package_three)

    assert len({result_one.import_id, result_two.import_id, result_three.import_id}) == 3
    revision_one = DatasetReader(store, "revision-fixture", import_id=result_one.import_id)
    revision_two = DatasetReader(store, "revision-fixture", import_id=result_two.import_id)
    revision_three = DatasetReader(store, "revision-fixture", import_id=result_three.import_id)
    assert tuple(item.observation_id for item in revision_one.iter_observations(ObservationKind.IMAGE_FRAME)) == ("frame-001",)
    assert tuple(item.observation_id for item in islice(revision_one.iter_observations(ObservationKind.IMAGE_FRAME), 0, 1)) == ("frame-001",)
    assert tuple(islice(revision_three.iter_observations(ObservationKind.IMAGE_FRAME), 1, 2)) == ()
    assert tuple(item.observation_id for item in revision_two.iter_observations(ObservationKind.IMAGE_FRAME)) == ("frame-001",)
    assert tuple(item.observation_id for item in revision_three.iter_observations(ObservationKind.IMAGE_FRAME)) == ("frame-002",)
    with pytest.raises(InvalidReaderQueryError, match="observation not found"):
        revision_one.get_observation(ObservationKind.IMAGE_FRAME, "frame-002")
    with pytest.raises(InvalidReaderQueryError, match="observation not found"):
        revision_three.get_observation(ObservationKind.IMAGE_FRAME, "frame-001")

    timeline = ClockTimeline(clock_domain=ClockDomain.DEVICE, clock_id="sensor-clock")
    revision_one_frames = tuple(revision_one.query(TemporalQuery(
        timeline=timeline,
        kinds=(ObservationKind.IMAGE_FRAME,),
    )))
    revision_three_frames = tuple(revision_three.query(TemporalQuery(
        timeline=timeline,
        kinds=(ObservationKind.IMAGE_FRAME,),
    )))
    assert tuple(item.observation.observation_id for item in revision_three_frames) == ("frame-002",)
    with pytest.raises(InvalidReaderQueryError, match="cannot cross dataset import revisions"):
        tuple(iter_frame_sequences(
            (revision_one_frames[0], revision_three_frames[0]),
            sequence_length=2,
        ))

    shared_one = revision_one.get_observation(ObservationKind.IMAGE_FRAME, "frame-001")
    shared_three = revision_three.get_observation(ObservationKind.IMAGE_FRAME, "frame-002")
    assert shared_one.payload.sha256 == shared_three.payload.sha256
    assert revision_one.read_payload(shared_one) == revision_three.read_payload(shared_three)
    assert store.validate_import_revision("revision-fixture", result_one.import_id).observation_count == result_one.added_observations + result_one.duplicate_observations
    assert store.import_package("revision-fixture", package_two).idempotent is True

    with store._reader() as connection:
        shared_memberships = connection.execute(
            "SELECT COUNT(*) FROM import_observations WHERE dataset_id=? AND kind=? AND observation_id=?",
            ("revision-fixture", ObservationKind.IMAGE_FRAME.value, "frame-001"),
        ).fetchone()[0]
        shared_payloads = connection.execute(
            "SELECT COUNT(*) FROM payloads WHERE dataset_id=?",
            ("revision-fixture",),
        ).fetchone()[0]
    assert shared_memberships == 2
    assert shared_payloads == 1


def test_exact_revision_rejects_unknown_missing_membership_and_fingerprint_changes(tmp_path):
    store = DatasetStore(tmp_path / "integrity-store")
    store.create_dataset("Integrity", dataset_id="integrity-001")
    package = tmp_path / "integrity-package"
    write_package(package)
    imported = store.import_package("integrity-001", package)

    with pytest.raises(DatasetImportNotFoundError):
        DatasetReader(store, "integrity-001", import_id="unknown-revision")

    with store._transaction() as connection:
        connection.execute(
            "DELETE FROM import_observations WHERE dataset_id=? AND import_id=?",
            ("integrity-001", imported.import_id),
        )
    with pytest.raises(DatasetImportMembershipUnavailableError):
        store.validate_import_revision("integrity-001", imported.import_id)

    package_two = tmp_path / "integrity-package-two"
    manifest_two = write_package(package_two)
    manifest_two = manifest_two.model_copy(update={
        "source": DatasetSource(source_id="integrity-capture-two", source_type="local"),
    })
    (package_two / "manifest.json").write_text(manifest_two.model_dump_json(), encoding="utf-8")
    imported_two = store.import_package("integrity-001", package_two)
    with store._transaction() as connection:
        connection.execute(
            "UPDATE observations SET record_json='{}' WHERE dataset_id=? AND kind=? AND observation_id=?",
            ("integrity-001", ObservationKind.IMAGE_FRAME.value, "frame-001"),
        )
    with pytest.raises(DatasetImportIntegrityError):
        store.validate_import_revision("integrity-001", imported_two.import_id)


def test_legacy_observations_remain_unscoped_after_catalog_migration(tmp_path):
    store = DatasetStore(tmp_path / "legacy-membership-store")
    store.create_dataset("Legacy fixture", dataset_id="legacy-membership")
    package = tmp_path / "legacy-package"
    write_package(package)
    imported = store.import_package("legacy-membership", package)
    with store._transaction() as connection:
        connection.execute("DROP TABLE import_observations")
        connection.execute("PRAGMA user_version = 1")

    migrated = DatasetStore(store.root)

    assert tuple(migrated.list_observations("legacy-membership"))
    with pytest.raises(DatasetImportMembershipUnavailableError):
        DatasetReader(migrated, "legacy-membership", import_id=imported.import_id)
    assert tuple(DatasetReader(migrated, "legacy-membership").iter_observations())


def test_catalog_initialization_creation_retrieval_update_and_statistics(tmp_path):
    store = DatasetStore(tmp_path / "storage")

    created = store.create_dataset(
        "Offline drive",
        description="First local fixture",
        dataset_id="offline-001",
        source=DatasetSource(source_id="capture-1", source_type="directory", metadata={"format": "json"}),
        metadata={"project": "validation", "sequence": 1},
    )
    assert created.dataset_id == "offline-001"
    assert created.schema_version == DATASET_SCHEMA_VERSION
    assert store.database_path.exists()
    assert (store.datasets_root / "offline-001" / "payloads").is_dir()

    reopened = DatasetStore(tmp_path / "storage")
    assert reopened.get_dataset("offline-001") == created
    with reopened._reader() as connection:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
    assert version == CATALOG_SCHEMA_VERSION

    updated = reopened.update_dataset(
        "offline-001",
        DatasetUpdate(name="Renamed drive", description=None, metadata={"project": "validation"}),
    )
    assert updated.name == "Renamed drive"
    assert updated.description is None
    assert updated.metadata == {"project": "validation"}

    archived = reopened.set_dataset_status("offline-001", DatasetStatus.ARCHIVED)
    assert archived.status is DatasetStatus.ARCHIVED
    active = reopened.set_dataset_status("offline-001", DatasetStatus.ACTIVE)
    assert active.status is DatasetStatus.ACTIVE

    deleted = reopened.delete_dataset("offline-001", confirm=True)
    assert deleted.status is DatasetStatus.DELETED
    assert reopened.delete_dataset("offline-001", confirm=True) == deleted
    with pytest.raises(DatasetNotFoundError):
        reopened.get_dataset("offline-001")
    assert reopened.restore_dataset("offline-001").status is DatasetStatus.ACTIVE

    stats = reopened.get_dataset_statistics("offline-001")
    assert stats.payload_count == 0
    assert stats.payload_bytes == 0
    assert reopened.get_catalog_statistics().dataset_count == 1


def test_catalog_rejects_future_schema_and_unversioned_tables(tmp_path):
    future_root = tmp_path / "future"
    future_root.mkdir()
    database = future_root / "catalog.sqlite3"
    connection = sqlite3.connect(database)
    connection.execute("PRAGMA user_version = 999")
    connection.execute("CREATE TABLE unrelated (id INTEGER)")
    connection.commit()
    connection.close()
    with pytest.raises(DatasetSchemaError):
        DatasetStore(future_root)

    unversioned_root = tmp_path / "unversioned"
    unversioned_root.mkdir()
    connection = sqlite3.connect(unversioned_root / "catalog.sqlite3")
    connection.execute("CREATE TABLE unrelated (id INTEGER)")
    connection.commit()
    connection.close()
    with pytest.raises(DatasetSchemaError):
        DatasetStore(unversioned_root)

    malformed_root = tmp_path / "malformed"
    malformed = DatasetStore(malformed_root)
    with malformed._transaction() as connection:
        connection.execute("DROP TABLE imports")
    with pytest.raises(DatasetSchemaError):
        DatasetStore(malformed_root)

    incompatible_root = tmp_path / "incompatible"
    incompatible_root.mkdir()
    connection = sqlite3.connect(incompatible_root / "catalog.sqlite3")
    connection.execute("PRAGMA user_version = 1")
    for table in ("datasets", "payloads", "observations", "imports"):
        connection.execute(f"CREATE TABLE {table} (wrong_column INTEGER)")
    connection.commit()
    connection.close()
    with pytest.raises(DatasetSchemaError):
        DatasetStore(incompatible_root)


def test_failed_dataset_registration_removes_its_directory(tmp_path):
    store = DatasetStore(tmp_path / "storage")
    with store._transaction() as connection:
        connection.execute(
            "CREATE TRIGGER reject_dataset BEFORE INSERT ON datasets "
            "BEGIN SELECT RAISE(ABORT, 'injected dataset insert failure'); END"
        )

    with pytest.raises(DatasetStorageError):
        store.create_dataset("Failed registration", dataset_id="failed-registration")

    assert not (store.datasets_root / "failed-registration").exists()
    assert store.list_datasets() == ()


def test_successful_mixed_import_is_idempotent_and_preserves_payload(tmp_path):
    store = DatasetStore(tmp_path / "storage")
    store.create_dataset("Mixed", dataset_id="mixed-001")
    package = tmp_path / "package"
    write_package(package)
    original = (package / "media" / "frame-001.rgb").read_bytes()
    original_mtime = (package / "media" / "frame-001.rgb").stat().st_mtime_ns

    first = store.import_package("mixed-001", package)
    assert first.added_observations == 8
    assert first.duplicate_observations == 0
    assert first.payload_count == 1
    assert first.idempotent is False
    assert {
        observation.kind
        for observation in store.list_observations("mixed-001")
    } == set(ObservationKind)

    payload_rows = store.list_observations("mixed-001", ObservationKind.IMAGE_FRAME)
    assert len(payload_rows) == 1
    payload_sha = payload_rows[0].payload_sha256
    assert payload_sha is not None
    assert len(payload_sha) == 64

    payload = store.payload_store.blob_path("mixed-001", payload_sha)
    assert payload.read_bytes() == original
    assert (package / "media" / "frame-001.rgb").read_bytes() == original
    assert (package / "media" / "frame-001.rgb").stat().st_mtime_ns == original_mtime

    second = store.import_package("mixed-001", package)
    assert second.added_observations == 0
    assert second.duplicate_observations == 8
    assert second.payload_count == 0
    assert second.idempotent is True

    stats = store.get_dataset_statistics("mixed-001")
    assert stats.payload_count == 1
    assert stats.payload_bytes == len(original)
    assert sum(stats.observation_counts.values()) == 8


def test_import_preserves_timestamp_precision_and_observation_provenance(tmp_path):
    store = DatasetStore(tmp_path / "storage")
    store.create_dataset("Precise", dataset_id="precise-001")
    package = tmp_path / "package"
    manifest = write_package(package)
    precise_ns = 9_007_199_254_740_993
    image = manifest.images[0].model_copy(
        update={
            "metadata": manifest.images[0].metadata.model_copy(
                update={
                    "capture_timestamp": association(
                        precise_ns,
                        semantics=TimestampSemantics.EXPOSURE_MIDPOINT,
                    )
                }
            )
        }
    )
    manifest = manifest.model_copy(update={"images": (image,)})
    (package / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")

    store.import_package("precise-001", package)

    image_record = store.list_observations("precise-001", ObservationKind.IMAGE_FRAME)[0].record
    timestamp = image_record["capture_timestamp"]["source_timestamp"]
    assert timestamp["value_ns"] == str(precise_ns)
    assert timestamp["clock_id"] == "sensor-clock"
    assert timestamp["semantics"] == "exposure_midpoint"

    imu_record = store.list_observations("precise-001", ObservationKind.IMU_SAMPLE)[0].record
    assert imu_record["acceleration"]["unit"] == "m/s^2"
    assert imu_record["acceleration"]["frame"] == "drone_body_flu"
    assert imu_record["acceleration"]["provenance"] == "directly_measured"


def test_dataset_deletion_preserves_catalog_and_payloads_until_restore(tmp_path):
    store = DatasetStore(tmp_path / "storage")
    store.create_dataset("Retained", dataset_id="retained-001")
    package = tmp_path / "package"
    write_package(package)
    store.import_package("retained-001", package)
    observation = store.list_observations("retained-001", ObservationKind.IMAGE_FRAME)[0]
    payload = store.payload_store.blob_path("retained-001", observation.payload_sha256)
    original = payload.read_bytes()

    with pytest.raises(ValueError):
        store.delete_dataset("retained-001", confirm=False)
    deleted = store.delete_dataset("retained-001", confirm=True)

    assert deleted.status is DatasetStatus.DELETED
    assert store.list_datasets() == ()
    assert store.get_dataset("retained-001", include_deleted=True) == deleted
    assert store.get_dataset_statistics("retained-001").payload_count == 1
    assert payload.read_bytes() == original
    assert store.restore_dataset("retained-001").status is DatasetStatus.ACTIVE
    assert store.list_observations("retained-001", ObservationKind.IMAGE_FRAME) == (observation,)


def test_duplicate_import_rejects_different_observation_content(tmp_path):
    store = DatasetStore(tmp_path / "storage")
    store.create_dataset("Conflict", dataset_id="conflict-001")
    package = tmp_path / "package"
    write_package(package)
    store.import_package("conflict-001", package)

    changed = package / "manifest.json"
    manifest = json.loads(changed.read_text(encoding="utf-8"))
    manifest["telemetry"][0]["telemetry"]["device_id"] = "different-device"
    changed.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ObservationConflictError) as error:
        store.import_package("conflict-001", package)
    assert "already has different content" in str(error.value)


def test_idempotent_import_does_not_hide_corrupt_payload(tmp_path):
    store = DatasetStore(tmp_path / "storage")
    store.create_dataset("Corrupt duplicate", dataset_id="corrupt-duplicate-001")
    package = tmp_path / "package"
    write_package(package)
    store.import_package("corrupt-duplicate-001", package)
    observation = store.list_observations(
        "corrupt-duplicate-001", ObservationKind.IMAGE_FRAME
    )[0]
    payload = store.payload_store.blob_path(
        "corrupt-duplicate-001", observation.payload_sha256
    )
    payload.write_bytes(b"corrupt")

    with pytest.raises(PayloadIntegrityError):
        store.import_package("corrupt-duplicate-001", package)


def test_dataset_import_revisions_are_listed_deterministically_and_resolved_exactly(tmp_path):
    store = DatasetStore(tmp_path / "storage")
    store.create_dataset("Import revisions", dataset_id="import-revisions-001")
    with sqlite3.connect(store.database_path) as connection:
        connection.executemany(
            "INSERT INTO imports "
            "(dataset_id, import_id, format_version, observation_count, payload_count, source_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                ("import-revisions-001", "import-b", "1.0", 2, 1, None, "2026-01-02T00:00:00+00:00"),
                ("import-revisions-001", "import-a", "1.0", 3, 2, None, "2026-01-01T00:00:00+00:00"),
            ),
        )

    records = store.list_imports_for_dataset("import-revisions-001")

    assert [record.import_id for record in records] == ["import-a", "import-b"]
    assert store.get_import("import-revisions-001", "import-b") == records[1]
    assert store.get_import("import-revisions-001", "missing") is None


def test_invalid_contract_manifest_payload_and_json_are_rejected(tmp_path):
    store = DatasetStore(tmp_path / "storage")
    store.create_dataset("Invalid", dataset_id="invalid-001")

    package = tmp_path / "missing-manifest"
    package.mkdir()
    with pytest.raises(ImportValidationError):
        store.import_package("invalid-001", package)

    package = tmp_path / "noncanonical-path"
    package.mkdir()
    metadata = write_package(package).images[0].metadata
    with pytest.raises(ValidationError):
        ImageImport(metadata=metadata, payload_path="media//frame.rgb")

    package = tmp_path / "unsupported-version"
    package.mkdir()
    (package / "manifest.json").write_text(
        '{"format":"drone3d.dataset","format_version":"99.0"}', encoding="utf-8"
    )
    with pytest.raises(ImportValidationError):
        store.import_package("invalid-001", package)

    package = tmp_path / "bad-contract"
    package.mkdir()
    (package / "manifest.json").write_text('{"format":"drone3d.dataset","format_version":"1.0","unexpected":true}', encoding="utf-8")
    with pytest.raises(ImportValidationError):
        store.import_package("invalid-001", package)

    package = tmp_path / "traversal"
    package.mkdir()
    manifest = {
        "format": "drone3d.dataset",
        "format_version": "1.0",
        "images": [{
            "payload_path": "../../outside.rgb",
            "metadata": {
                "frame_id": "frame-x",
                "sequence_number": 0,
                "capture_timestamp": timestamp(1, semantics=TimestampSemantics.CAPTURE).model_dump(mode="json"),
                "resolution": {"width": 1, "height": 1},
                "pixel_format": "rgb8",
                "color_space": "srgb",
                "channel_layout": "rgb",
                "camera_id": "camera-x",
            },
        }],
    }
    (package / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ImportValidationError):
        store.import_package("invalid-001", package)


def test_path_traversal_symlink_and_missing_payload_are_safe(tmp_path):
    with pytest.raises(UnsafePayloadPathError):
        resolve_package_file(tmp_path, "../outside.bin")

    package = tmp_path / "package"
    package.mkdir()
    (package / "manifest.json").write_text('{"format":"drone3d.dataset","format_version":"1.0"}', encoding="utf-8")
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside")
    (package / "linked.bin").symlink_to(outside)

    manifest = DatasetInterchangeManifest(
        images=(ImageImport(
            payload_path="linked.bin",
            metadata=ImageFrameMetadata(
                frame_id="frame-link",
                sequence_number=0,
                capture_timestamp=association(1, semantics=TimestampSemantics.CAPTURE),
                resolution=ImageResolution(width=1, height=1),
                pixel_format=PixelFormat.RGB8,
                color_space=ColorSpace.SRGB,
                channel_layout=ChannelLayout.RGB,
                camera_id="camera-x",
            ),
        ),),
    )
    (package / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")

    store = DatasetStore(tmp_path / "storage")
    store.create_dataset("Traversal", dataset_id="traversal-001")
    with pytest.raises(ImportValidationError):
        store.import_package("traversal-001", package)

    missing_package = tmp_path / "missing-payload"
    write_package(missing_package)
    (missing_package / "media" / "frame-001.rgb").unlink()
    with pytest.raises(ImportValidationError, match="invalid payload reference"):
        store.import_package("traversal-001", missing_package)


def test_storage_symlinks_cannot_escape_dataset_or_staging_roots(tmp_path):
    store = DatasetStore(tmp_path / "storage")
    store.create_dataset("Safe", dataset_id="safe-001")
    payload = b"existing bytes"
    digest = hashlib.sha256(payload).hexdigest()
    outside_file = tmp_path / "outside.bin"
    outside_file.write_bytes(payload)
    link_path = (
        store.datasets_root
        / "safe-001"
        / "payloads"
        / "sha256"
        / digest[:2]
        / digest
    )
    link_path.parent.mkdir(parents=True)
    link_path.symlink_to(outside_file)
    with pytest.raises(UnsafePayloadPathError):
        store.payload_store.blob_path("safe-001", digest)
    assert outside_file.read_bytes() == payload

    outside_staging = tmp_path / "outside-staging"
    outside_staging.mkdir()
    marker = outside_staging / "interrupted"
    marker.mkdir()
    (marker / "keep.txt").write_text("keep", encoding="utf-8")
    store.staging_root.rmdir()
    store.staging_root.symlink_to(outside_staging, target_is_directory=True)
    with pytest.raises(UnsafePayloadPathError):
        store.recover()
    assert (marker / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_datasets_root_symlink_cannot_redirect_payload_storage(tmp_path):
    store = DatasetStore(tmp_path / "storage")
    store.create_dataset("Redirected", dataset_id="redirected-001")
    outside = tmp_path / "outside"
    outside.mkdir()
    original_root = tmp_path / "storage" / "datasets"
    original_root.rename(tmp_path / "storage" / "datasets-original")
    original_root.symlink_to(outside, target_is_directory=True)

    with pytest.raises(UnsafePayloadPathError):
        store.payload_store.blob_path("redirected-001", "a" * 64)


def test_recovery_rejects_payload_root_symlink_without_touching_target(tmp_path):
    store = DatasetStore(tmp_path / "storage")
    store.create_dataset("Symlink", dataset_id="symlink-001")
    outside = tmp_path / "outside-payloads"
    outside.mkdir()
    marker = outside / "keep.bin"
    marker.write_bytes(b"keep")
    payload_root = store.datasets_root / "symlink-001" / "payloads"
    payload_root.rename(store.datasets_root / "symlink-001" / "payloads-original")
    payload_root.symlink_to(outside, target_is_directory=True)

    with pytest.raises(UnsafePayloadPathError):
        store.recover()
    assert marker.read_bytes() == b"keep"


def test_recovery_does_not_follow_nested_payload_symlinks(tmp_path):
    store = DatasetStore(tmp_path / "storage")
    store.create_dataset("Nested symlink", dataset_id="nested-symlink-001")
    outside = tmp_path / "outside-shard"
    outside.mkdir()
    marker = outside / ("a" * 64)
    marker.write_bytes(b"keep")
    shard = store.datasets_root / "nested-symlink-001" / "payloads" / "sha256" / "aa"
    shard.parent.mkdir()
    shard.symlink_to(outside, target_is_directory=True)

    with pytest.raises(UnsafePayloadPathError):
        store.recover()
    assert marker.read_bytes() == b"keep"


@pytest.mark.parametrize("failure_table", ["payloads", "imports"])
def test_failed_catalog_insert_rolls_back_observations_payloads_and_files(
    tmp_path, failure_table
):
    store = DatasetStore(tmp_path / "storage")
    store.create_dataset("Rollback", dataset_id="rollback-001")
    package = tmp_path / "package"
    write_package(package)
    with store._transaction() as connection:
        connection.execute(
            f"CREATE TRIGGER reject_insert BEFORE INSERT ON {failure_table} "
            "BEGIN SELECT RAISE(ABORT, 'injected catalog insert failure'); END"
        )

    with pytest.raises(DatasetStorageError):
        store.import_package("rollback-001", package)

    with store._reader() as connection:
        assert connection.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM payloads").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM imports").fetchone()[0] == 0
    assert not [
        path
        for path in (store.datasets_root / "rollback-001" / "payloads").rglob("*")
        if path.is_file()
    ]
    assert list(store.staging_root.iterdir()) == []


def test_integrity_consistency_and_recovery(tmp_path):
    store = DatasetStore(tmp_path / "storage")
    store.create_dataset("Integrity", dataset_id="integrity-001")
    package = tmp_path / "package"
    write_package(package)
    store.import_package("integrity-001", package)

    assert store.verify_integrity("integrity-001").valid
    report = store.check_consistency("integrity-001")
    assert report.valid

    frame = store.list_observations("integrity-001", ObservationKind.IMAGE_FRAME)[0]
    payload = store.payload_store.blob_path("integrity-001", frame.payload_sha256)
    payload.write_bytes(b"corrupt")

    integrity = store.verify_integrity("integrity-001")
    assert not integrity.valid
    consistency = store.check_consistency("integrity-001")
    assert not consistency.valid

    payload.write_bytes((package / "media" / "frame-001.rgb").read_bytes())
    assert store.verify_integrity("integrity-001").valid


def test_interrupted_staging_and_orphan_payload_recovery(tmp_path):
    store = DatasetStore(tmp_path / "storage")
    interrupted = store.staging_root / "interrupted"
    interrupted.mkdir()
    (interrupted / "partial.bin").write_bytes(b"partial")
    store.recover()
    assert not interrupted.exists()
    store.recover()
    assert not interrupted.exists()

    store.create_dataset("Recovery", dataset_id="recovery-001")
    orphan_directory = store.datasets_root / "recovery-001" / "payloads" / "sha256" / "ff"
    orphan_directory.mkdir(parents=True)
    orphan = orphan_directory / ("f" * 64)
    orphan.write_bytes(b"orphan")
    consistency = store.check_consistency("recovery-001")
    assert not consistency.valid
    assert any("unregistered payload file" in issue for issue in consistency.issues)
    store.recover()
    assert not orphan.exists()
    store.recover()
    assert not orphan.exists()
    assert store.check_consistency("recovery-001").valid


def test_recovery_preserves_unrelated_files_in_payload_storage(tmp_path):
    store = DatasetStore(tmp_path / "storage")
    store.create_dataset("Retain", dataset_id="retain-001")
    payload_root = store.datasets_root / "retain-001" / "payloads"
    unrelated_directory = payload_root / "notes"
    unrelated_directory.mkdir()
    unrelated_file = unrelated_directory / "keep.txt"
    unrelated_file.write_text("keep", encoding="utf-8")

    store.recover()

    assert unrelated_file.read_text(encoding="utf-8") == "keep"
    store.recover()
    assert unrelated_file.read_text(encoding="utf-8") == "keep"


def test_failed_import_does_not_create_dataset_or_observation(tmp_path):
    store = DatasetStore(tmp_path / "storage")
    package = tmp_path / "package"
    write_package(package)

    with pytest.raises(DatasetNotFoundError):
        store.import_package("does-not-exist", package)
    assert store.list_datasets() == ()

    store.create_dataset("Failed", dataset_id="failed-001")
    manifest = DatasetInterchangeManifest.model_validate_json((package / "manifest.json").read_bytes())
    (package / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
    result = store.import_package("failed-001", package)
    assert result.added_observations == 8

    store.delete_dataset("failed-001", confirm=True)
    with pytest.raises(DatasetNotFoundError):
        store.import_package("failed-001", package)
    assert store.get_dataset("failed-001", include_deleted=True).validation_status is ValidationStatus.VALID


def test_duplicate_dataset_identifier_is_conflict(tmp_path):
    store = DatasetStore(tmp_path / "storage")
    store.create_dataset("One", dataset_id="same-id")
    with pytest.raises(DatasetConflictError):
        store.create_dataset("Two", dataset_id="same-id")
