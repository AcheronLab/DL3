import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from drone3d.contracts import (
    ClockDomain,
    ClockSynchronization,
    Timestamp,
    TimestampSemantics,
)
from drone3d.datasets import (
    ClockTimeline,
    DatasetNotFound,
    DatasetReader,
    DatasetStatus,
    DatasetStore,
    IncompatibleClockDomainError,
    IntegrityFailureError,
    InvalidDatasetStateError,
    InvalidObservationError,
    InvalidReaderQueryError,
    MatchKind,
    MissingPayloadError,
    ObservationKind,
    SynchronizedGroup,
    TemporalOrder,
    TemporalQuery,
    UnsupportedObservationTypeError,
    iter_frame_sequences,
    iter_synchronized_groups,
)

sys.path.insert(0, str(Path(__file__).parent))
from test_datasets import association, write_package


def _timestamp(value: int, domain=ClockDomain.DEVICE, clock_id="sensor-clock"):
    return Timestamp(
        value_ns=value,
        clock_domain=domain,
        clock_id=clock_id,
        semantics=TimestampSemantics.SENSOR_SAMPLE,
    )


def _query(**options):
    defaults = {
        "timeline": ClockTimeline(
            clock_domain=ClockDomain.DEVICE,
            clock_id="sensor-clock",
        )
    }
    defaults.update(options)
    return TemporalQuery(**defaults)


@pytest.fixture
def imported_dataset(tmp_path):
    store = DatasetStore(tmp_path / "store")
    store.create_dataset("Reader fixture", dataset_id="reader-fixture")
    package = tmp_path / "package"
    write_package(package)
    store.import_package("reader-fixture", package)
    return store, package


def test_reader_enumerates_and_validates_every_existing_observation_type(imported_dataset):
    store, _ = imported_dataset
    reader = DatasetReader(store, "reader-fixture")

    observations = tuple(reader.iter_observations())

    assert reader.dataset.dataset_id == "reader-fixture"
    assert sum(reader.inventory.observation_counts.values()) == 8
    assert {observation.kind for observation in observations} == set(ObservationKind)
    assert tuple(
        (item.kind.value, item.observation_id) for item in observations
    ) == tuple(
        sorted((item.kind.value, item.observation_id) for item in observations)
    )
    assert len(tuple(reader.iter_observations(ObservationKind.IMAGE_FRAME))) == 1


def test_reader_handles_missing_deleted_and_unsupported_records(imported_dataset):
    store, _ = imported_dataset
    with pytest.raises(DatasetNotFound):
        DatasetReader(store, "missing")

    store.delete_dataset("reader-fixture", confirm=True)
    with pytest.raises(InvalidDatasetStateError):
        DatasetReader(store, "reader-fixture")
    store.restore_dataset("reader-fixture")

    with store._transaction() as connection:
        connection.execute(
            "UPDATE observations SET kind='future_kind' "
            "WHERE dataset_id='reader-fixture' AND kind='telemetry'"
        )
    with pytest.raises(UnsupportedObservationTypeError):
        tuple(DatasetReader(store, "reader-fixture").iter_observations())


def test_reader_rejects_malformed_serialized_contract(imported_dataset):
    store, _ = imported_dataset
    with store._transaction() as connection:
        connection.execute(
            "UPDATE observations SET record_json='{\"unexpected\":true}' "
            "WHERE dataset_id='reader-fixture' AND kind='telemetry'"
        )
    with pytest.raises(InvalidObservationError):
        tuple(
            DatasetReader(store, "reader-fixture").iter_observations(
                ObservationKind.TELEMETRY
            )
        )


def test_reader_payload_load_is_explicit_verified_and_read_only(imported_dataset):
    store, package = imported_dataset
    reader = DatasetReader(store, "reader-fixture")
    observation = next(reader.iter_observations(ObservationKind.IMAGE_FRAME))
    payload_path = store.payload_store.blob_path(
        "reader-fixture", observation.payload.sha256
    )
    original = (package / "media" / "frame-001.rgb").read_bytes()
    catalog_before = store.database_path.read_bytes()
    payload_before = payload_path.read_bytes()

    assert reader.read_payload(observation) == original
    assert tuple(reader.iter_observations())
    assert store.database_path.read_bytes() == catalog_before
    assert payload_path.read_bytes() == payload_before
    assert (package / "media" / "frame-001.rgb").read_bytes() == original


def test_reader_reports_missing_and_corrupted_payloads(imported_dataset):
    store, _package = imported_dataset
    reader = DatasetReader(store, "reader-fixture")
    observation = next(reader.iter_observations(ObservationKind.IMAGE_FRAME))
    payload_path = store.payload_store.blob_path(
        "reader-fixture", observation.payload.sha256
    )

    payload_path.unlink()
    with pytest.raises(MissingPayloadError):
        reader.read_payload(observation)
    payload_path.write_bytes(b"corrupted")
    with pytest.raises(IntegrityFailureError):
        reader.read_payload(observation)


def test_temporal_query_bounds_order_and_stable_tie_breaking(imported_dataset):
    store, _ = imported_dataset
    reader = DatasetReader(store, "reader-fixture")
    query = _query(
        start=_timestamp(2_000_000_000),
        end=_timestamp(3_000_000_000),
    )

    ascending = list(reader.query(query))
    assert ascending == list(reader.query(query))
    assert [item.timeline_timestamp.value_ns for item in ascending] == [
        2_000_000_000,
        2_000_000_000,
        3_000_000_000,
        3_000_000_000,
    ]
    assert [item.observation.kind for item in ascending[:2]] == [
        ObservationKind.IMU_BATCH,
        ObservationKind.IMU_SAMPLE,
    ]
    assert [item.observation.kind for item in ascending[2:]] == [
        ObservationKind.CAMERA_POSE,
        ObservationKind.DRONE_POSE,
    ]

    descending = list(reader.query(query.model_copy(update={"order": TemporalOrder.DESCENDING})))
    assert [item.timeline_timestamp.value_ns for item in descending] == [
        3_000_000_000,
        3_000_000_000,
        2_000_000_000,
        2_000_000_000,
    ]
    assert [item.observation.kind for item in descending[:2]] == [
        ObservationKind.CAMERA_POSE,
        ObservationKind.DRONE_POSE,
    ]

    exclusive = list(
        reader.query(
            query.model_copy(
                update={
                    "start_inclusive": False,
                    "end_inclusive": False,
                }
            )
        )
    )
    assert exclusive == []
    with pytest.raises(ValidationError):
        _query(start=_timestamp(5, ClockDomain.HOST_MONOTONIC, "host-clock"))


def test_temporal_order_preserves_javascript_unsafe_nanosecond_precision(tmp_path):
    store = DatasetStore(tmp_path / "store")
    store.create_dataset("Precise ordering", dataset_id="precise-ordering")
    package = tmp_path / "package"
    manifest = write_package(package)
    base = manifest.images[0]
    image_values = (9_007_199_254_740_993, 9_007_199_254_740_992)
    images = tuple(
        base.model_copy(
            update={
                "metadata": base.metadata.model_copy(
                    update={
                        "frame_id": f"precise-{index}",
                        "sequence_number": index,
                        "capture_timestamp": association(
                            value,
                            semantics=TimestampSemantics.EXPOSURE_MIDPOINT,
                        ),
                    }
                )
            }
        )
        for index, value in enumerate(image_values)
    )
    (package / "manifest.json").write_text(
        manifest.model_copy(update={"images": images}).model_dump_json(),
        encoding="utf-8",
    )
    store.import_package("precise-ordering", package)
    reader = DatasetReader(store, "precise-ordering")

    ordered = list(
        reader.query(_query(kinds=(ObservationKind.IMAGE_FRAME,)))
    )

    assert [item.timeline_timestamp.value_ns for item in ordered] == list(reversed(image_values))
    assert [item.timeline_timestamp.model_dump(mode="json")["value_ns"] for item in ordered] == [
        "9007199254740992",
        "9007199254740993",
    ]


def test_temporal_query_requires_explicit_clock_mapping_and_preserves_source(imported_dataset):
    store, _ = imported_dataset
    reader = DatasetReader(store, "reader-fixture")
    host_timeline = ClockTimeline(
        clock_domain=ClockDomain.HOST_MONOTONIC,
        clock_id="host-clock",
    )
    with pytest.raises(IncompatibleClockDomainError):
        list(
            reader.query(
                TemporalQuery(
                    timeline=host_timeline,
                    kinds=(ObservationKind.IMAGE_FRAME,),
                )
            )
        )

    mapping = ClockSynchronization(
        source_clock_domain=ClockDomain.DEVICE,
        source_clock_id="sensor-clock",
        target_clock_domain=ClockDomain.HOST_MONOTONIC,
        target_clock_id="host-clock",
        offset_ns="100",
        uncertainty_ns="7",
    )
    result = list(
        reader.query(
            TemporalQuery(
                timeline=host_timeline,
                kinds=(ObservationKind.IMAGE_FRAME,),
                mappings=(mapping,),
            )
        )
    )[0]
    assert result.original_timestamp.value_ns == 1_000_000_000
    assert result.original_timestamp.clock_id == "sensor-clock"
    assert result.timeline_timestamp.value_ns == 1_000_000_100
    assert result.alignment.value == "explicit_mapping"
    assert result.uncertainty_ns == 7

    mapped_images = list(
        reader.query(
            TemporalQuery(
                timeline=host_timeline,
                kinds=(ObservationKind.IMAGE_FRAME,),
                mappings=(mapping,),
            )
        )
    )
    mapped_imu = list(
        reader.query(
            TemporalQuery(
                timeline=host_timeline,
                kinds=(ObservationKind.IMU_SAMPLE,),
                mappings=(mapping,),
            )
        )
    )
    mapped_groups = list(
        iter_synchronized_groups(
            mapped_images,
            mapped_imu,
            maximum_temporal_distance_ns=1_000_000_000,
        )
    )
    matched = next(group for group in mapped_groups if group.image is not None)
    assert matched.uncertainty_ns == 14
    assert matched.image.original_timestamp.clock_id == "sensor-clock"


def test_synchronization_reports_nearest_exact_and_unmatched_records(imported_dataset):
    store, _ = imported_dataset
    reader = DatasetReader(store, "reader-fixture")
    images = list(
        reader.query(_query(kinds=(ObservationKind.IMAGE_FRAME,)))
    )
    imu = list(
        reader.query(_query(kinds=(ObservationKind.IMU_SAMPLE,)))
    )
    imu += list(
        reader.query(_query(kinds=(ObservationKind.IMU_BATCH,)))
    )
    imu.sort(key=lambda item: (item.timeline_timestamp.value_ns, item.observation.observation_id))

    groups = list(
        iter_synchronized_groups(
            images,
            imu,
            maximum_temporal_distance_ns=1_000_000_000,
        )
    )
    image_group = next(group for group in groups if group.image is not None)
    assert image_group.match_kind is MatchKind.NEAREST
    assert image_group.temporal_distance_ns == 1_000_000_000
    assert image_group.imu.original_timestamp.value_ns == 2_000_000_000
    assert any(group.match_kind is MatchKind.UNMATCHED_IMU for group in groups)
    batch_only = list(
        iter_synchronized_groups(
            images,
            list(reader.query(_query(kinds=(ObservationKind.IMU_BATCH,)))),
            maximum_temporal_distance_ns=1_000_000_000,
        )
    )
    batch_match = next(group for group in batch_only if group.image is not None)
    assert batch_match.imu.observation.kind is ObservationKind.IMU_BATCH
    assert batch_match.imu.sample_id == "imu-001"

    exact_package = store.root.parent / "exact-package"
    manifest = write_package(exact_package)
    image = manifest.images[0].model_copy(
        update={
            "metadata": manifest.images[0].metadata.model_copy(
                update={
                    "capture_timestamp": association(
                        2_000_000_000,
                        semantics=TimestampSemantics.EXPOSURE_MIDPOINT,
                    )
                }
            )
        }
    )
    (exact_package / "manifest.json").write_text(
        manifest.model_copy(update={"images": (image,)}).model_dump_json(),
        encoding="utf-8",
    )
    store.create_dataset("Exact", dataset_id="exact")
    store.import_package("exact", exact_package)
    exact_reader = DatasetReader(store, "exact")
    exact_images = list(
        exact_reader.query(_query(kinds=(ObservationKind.IMAGE_FRAME,)))
    )
    exact_imu = list(exact_reader.query(_query(kinds=(ObservationKind.IMU_SAMPLE,))))
    exact = list(
        iter_synchronized_groups(
            exact_images,
            exact_imu,
            maximum_temporal_distance_ns=0,
        )
    )
    assert next(group for group in exact if group.image is not None).match_kind is MatchKind.EXACT


def test_frame_sequence_windows_stride_gaps_and_unmatched_imu(imported_dataset):
    store, _ = imported_dataset
    package = store.root.parent / "sequence-package"
    manifest = write_package(package)
    base = manifest.images[0]
    images = tuple(
        base.model_copy(
            update={
                "metadata": base.metadata.model_copy(
                    update={
                        "frame_id": f"frame-{index:03d}",
                        "sequence_number": index,
                        "capture_timestamp": association(
                            index * 1_000_000_000,
                            semantics=TimestampSemantics.EXPOSURE_MIDPOINT,
                        ),
                    }
                )
            }
        )
        for index in range(1, 5)
    )
    manifest = manifest.model_copy(update={"images": images})
    (package / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
    store.create_dataset("Sequences", dataset_id="sequences")
    store.import_package("sequences", package)
    reader = DatasetReader(store, "sequences")
    image_records = list(
        reader.query(_query(kinds=(ObservationKind.IMAGE_FRAME,)))
    )
    no_imu = [
        SynchronizedGroup(
            image=item,
            imu=None,
            match_kind=MatchKind.UNMATCHED_IMAGE,
            temporal_distance_ns=None,
            uncertainty_ns=0,
        )
        for item in image_records
    ]
    unmatched_imu = next(
        reader.query(_query(kinds=(ObservationKind.IMU_SAMPLE,)))
    )
    unmatched_group = SynchronizedGroup(
        image=None,
        imu=unmatched_imu,
        match_kind=MatchKind.UNMATCHED_IMU,
        temporal_distance_ns=None,
        uncertainty_ns=unmatched_imu.uncertainty_ns,
    )

    sequences = list(
        iter_frame_sequences(
            image_records,
            sequence_length=2,
            stride=2,
            window_ns=1_000_000_000,
            maximum_gap_ns=500_000_000,
            imu_groups=[unmatched_group, *no_imu, unmatched_group],
        )
    )
    assert len(sequences) == 2
    assert [len(sequence.frames) for sequence in sequences] == [2, 2]
    assert [sequence.temporal_gaps_ns for sequence in sequences] == [
        (1_000_000_000,),
        (1_000_000_000,),
    ]
    assert all(
        group.match_kind is MatchKind.UNMATCHED_IMAGE
        for sequence in sequences
        for group in sequence.imu_associations
    )
    assert sequences[0].unmatched_imu_observations == (unmatched_imu,)
    assert sequences[-1].unmatched_imu_observations == (unmatched_imu,)
    assert len(
        list(
            iter_frame_sequences(
                image_records,
                sequence_length=3,
                window_ns=1,
            )
        )
    ) == 0
    temporal_stride = list(
        iter_frame_sequences(
            image_records,
            sequence_length=2,
            temporal_stride_ns=2_000_000_000,
        )
    )
    assert [sequence.start_timestamp.value_ns for sequence in temporal_stride] == [
        1_000_000_000,
        3_000_000_000,
    ]
    with pytest.raises(InvalidReaderQueryError):
        list(iter_frame_sequences(image_records, sequence_length=0))


def test_large_metadata_enumeration_does_not_load_payloads(tmp_path, monkeypatch):
    from drone3d.contracts import TelemetrySample
    from drone3d.datasets.interchange import DatasetInterchangeManifest, TelemetryImport

    store = DatasetStore(tmp_path / "store")
    store.create_dataset("Large metadata", dataset_id="large-metadata")
    observations = tuple(
        TelemetryImport(
            observation_id=f"telemetry-{index:04d}",
            telemetry=TelemetrySample(
                device_id="device-a",
                timestamp=association(
                    index,
                    semantics=TimestampSemantics.DEVICE_REPORT,
                ),
            ),
        )
        for index in range(300)
    )
    package = tmp_path / "sequence-package"
    package.mkdir()
    (package / "manifest.json").write_text(
        DatasetInterchangeManifest(telemetry=observations).model_dump_json(),
        encoding="utf-8",
    )
    store.import_package("large-metadata", package)
    reader = DatasetReader(store, "large-metadata")

    def unexpected_payload_load(_observation):
        raise AssertionError("metadata iteration must not load payload bytes")

    monkeypatch.setattr(reader, "read_payload", unexpected_payload_load)
    assert len(tuple(reader.iter_observations(ObservationKind.TELEMETRY))) == 300


def test_reader_never_modifies_catalog_metadata(tmp_path):
    store = DatasetStore(tmp_path / "store")
    dataset = store.create_dataset("Read-only", dataset_id="read-only")
    before = store.database_path.read_bytes()

    reader = DatasetReader(store, dataset.dataset_id)
    assert reader.dataset.status is DatasetStatus.ACTIVE
    assert list(reader.query(_query())) == []
    assert store.database_path.read_bytes() == before
