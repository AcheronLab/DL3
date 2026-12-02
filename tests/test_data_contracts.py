import json

import pytest
from pydantic import ValidationError

from drone3d.contracts import (
    CameraCalibration,
    CameraPose,
    ChannelLayout,
    ClockDomain,
    ClockSynchronization,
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
    OrientationMeasurement,
    PixelFormat,
    Position3D,
    PositionMeasurement,
    QuaternionWXYZ,
    RigidTransform,
    ScaleStatus,
    ScalarMeasurement,
    TelemetryField,
    TelemetrySample,
    Timestamp,
    TimestampAssociation,
    TimestampSemantics,
    Vector3,
    VectorMeasurement,
)


def make_timestamp(
    value_ns=1,
    *,
    clock_domain=ClockDomain.DEVICE,
    clock_id="device-a-clock",
    semantics=TimestampSemantics.DEVICE_REPORT,
):
    return Timestamp(
        value_ns=value_ns,
        clock_domain=clock_domain,
        clock_id=clock_id,
        semantics=semantics,
    )


def make_association(value_ns=1, **timestamp_options):
    return TimestampAssociation(
        source_timestamp=make_timestamp(value_ns, **timestamp_options)
    )


def make_transform(source, destination, x=0.0, y=0.0, z=0.0):
    return RigidTransform(
        source_frame=source,
        destination_frame=destination,
        matrix=(
            (1.0, 0.0, 0.0, x),
            (0.0, 1.0, 0.0, y),
            (0.0, 0.0, 1.0, z),
            (0.0, 0.0, 0.0, 1.0),
        ),
    )


def make_image_metadata(**overrides):
    values = {
        "frame_id": "camera-1-frame-7",
        "sequence_number": 7,
        "capture_timestamp": make_association(
            semantics=TimestampSemantics.EXPOSURE_MIDPOINT
        ),
        "receive_timestamp": make_timestamp(
            2,
            clock_domain=ClockDomain.HOST_MONOTONIC,
            clock_id="host-a-monotonic",
            semantics=TimestampSemantics.HOST_RECEIVE,
        ),
        "resolution": ImageResolution(width=640, height=480),
        "pixel_format": PixelFormat.RGB8,
        "color_space": ColorSpace.SRGB,
        "channel_layout": ChannelLayout.RGB,
        "camera_id": "camera-1",
        "camera_metadata": {"gain": 1.25, "sensor_mode": "full"},
    }
    values.update(overrides)
    return ImageFrameMetadata(**values)


def make_imu_sample(sample_id="imu-1", value_ns=1, **overrides):
    frame = CoordinateFrame.DRONE_BODY_FLU
    values = {
        "sample_id": sample_id,
        "sensor_id": "imu-1",
        "timestamp": make_association(
            value_ns, semantics=TimestampSemantics.SENSOR_SAMPLE
        ),
        "coordinate_frame": frame,
        "acceleration": VectorMeasurement(
            value=Vector3(x=0.0, y=0.0, z=9.81),
            unit=MeasurementUnit.METER_PER_SECOND_SQUARED,
            frame=frame,
            provenance=DataProvenance.DIRECTLY_MEASURED,
        ),
        "angular_velocity": VectorMeasurement(
            value=Vector3(x=0.01, y=0.02, z=0.03),
            unit=MeasurementUnit.RADIAN_PER_SECOND,
            frame=frame,
            provenance=DataProvenance.DIRECTLY_MEASURED,
        ),
    }
    values.update(overrides)
    return IMUSample(**values)


def make_calibration(**overrides):
    values = {
        "calibration_id": "cal-1",
        "camera_id": "camera-1",
        "resolution": ImageResolution(width=640, height=480),
        "intrinsic_matrix": (
            (500.0, 0.0, 320.0),
            (0.0, 500.0, 240.0),
            (0.0, 0.0, 1.0),
        ),
        "distortion": LensDistortion(
            model=DistortionModel.BROWN_CONRADY,
            coefficients=(0.1, -0.02, 0.001, 0.002, 0.0),
        ),
        "camera_to_body": make_transform(
            CoordinateFrame.CAMERA_OPTICAL,
            CoordinateFrame.DRONE_BODY_FLU,
            x=0.1,
        ),
        "provenance": DataProvenance.DIRECTLY_MEASURED,
        "calibrated_at": make_timestamp(
            clock_domain=ClockDomain.UNIX_EPOCH,
            clock_id="host-a-realtime",
            semantics=TimestampSemantics.PROCESSING_EVENT,
        ),
        "metadata": {"method": "checkerboard", "views": 18},
    }
    values.update(overrides)
    return CameraCalibration(**values)


def test_clock_alignment_preserves_source_and_serializes_nanoseconds_as_strings():
    source = make_timestamp(value_ns=9_007_199_254_740_993)
    synchronization = ClockSynchronization(
        source_clock_domain=source.clock_domain,
        source_clock_id=source.clock_id,
        target_clock_domain=ClockDomain.HOST_MONOTONIC,
        target_clock_id="host-a-monotonic",
        offset_ns="-1",
        uncertainty_ns="9007199254740993",
    )
    association = TimestampAssociation(
        source_timestamp=source,
        aligned_timestamp=make_timestamp(
            value_ns=9_007_199_254_740_992,
            clock_domain=ClockDomain.HOST_MONOTONIC,
            clock_id="host-a-monotonic",
        ),
        synchronization=synchronization,
    )

    payload = json.loads(association.model_dump_json())
    assert payload["source_timestamp"]["value_ns"] == "9007199254740993"
    assert payload["synchronization"]["offset_ns"] == "-1"
    assert payload["synchronization"]["uncertainty_ns"] == "9007199254740993"
    restored = TimestampAssociation.model_validate_json(association.model_dump_json())
    assert restored.source_timestamp == source
    assert restored.is_synchronized


def test_unsynchronized_timestamp_is_explicit_and_never_rewritten():
    association = make_association(value_ns=42)

    assert association.is_synchronized is False
    assert association.source_timestamp.value_ns == 42
    assert association.aligned_timestamp is None


def test_clock_alignment_rejects_mismatched_clocks_and_negative_uncertainty():
    source = make_timestamp()
    alignment = ClockSynchronization(
        source_clock_domain=source.clock_domain,
        source_clock_id="different-clock",
        target_clock_domain=ClockDomain.HOST_MONOTONIC,
        target_clock_id="host-a-monotonic",
        offset_ns=0,
        uncertainty_ns=0,
    )
    aligned = make_timestamp(
        clock_domain=ClockDomain.HOST_MONOTONIC,
        clock_id="host-a-monotonic",
    )
    with pytest.raises(ValidationError):
        TimestampAssociation(
            source_timestamp=source,
            aligned_timestamp=aligned,
            synchronization=alignment,
        )
    with pytest.raises(ValidationError):
        ClockSynchronization(
            source_clock_domain=ClockDomain.DEVICE,
            source_clock_id="device-a-clock",
            target_clock_domain=ClockDomain.HOST_MONOTONIC,
            target_clock_id="host-a-monotonic",
            offset_ns=0,
            uncertainty_ns=-1,
        )
    with pytest.raises(ValidationError):
        TimestampAssociation(source_timestamp=source, synchronization=alignment)
    with pytest.raises(ValidationError):
        TimestampAssociation(
            source_timestamp=source,
            aligned_timestamp=aligned,
            synchronization=ClockSynchronization(
                source_clock_domain=source.clock_domain,
                source_clock_id=source.clock_id,
                target_clock_domain=aligned.clock_domain,
                target_clock_id=aligned.clock_id,
                offset_ns=2,
                uncertainty_ns=0,
            ),
        )


def test_image_metadata_validates_capture_encoding_and_json_round_trip():
    metadata = make_image_metadata(color_space=ColorSpace.UNKNOWN)

    restored = ImageFrameMetadata.model_validate_json(metadata.model_dump_json())
    assert restored == metadata
    assert "image_bytes" not in metadata.model_dump()

    with pytest.raises(ValidationError):
        make_image_metadata(resolution=ImageResolution(width=0, height=480))
    with pytest.raises(ValidationError):
        make_image_metadata(channel_layout=ChannelLayout.BGR)
    with pytest.raises(ValidationError):
        make_image_metadata(
            capture_timestamp=make_association(semantics=TimestampSemantics.DEVICE_REPORT)
        )
    with pytest.raises(ValidationError):
        make_image_metadata(
            receive_timestamp=make_timestamp(semantics=TimestampSemantics.HOST_RECEIVE)
        )
    with pytest.raises(ValidationError):
        ImageFrameMetadata.model_validate(metadata.model_dump() | {"raw_bytes": b"image"})


def test_imu_units_finite_values_and_sample_batch_order_are_validated():
    sample = make_imu_sample(magnetic_field=VectorMeasurement(
        value=Vector3(x=0.0, y=0.0, z=0.00005),
        unit=MeasurementUnit.TESLA,
        frame=CoordinateFrame.DRONE_BODY_FLU,
        provenance=DataProvenance.DIRECTLY_MEASURED,
    ))
    assert IMUSample.model_validate_json(sample.model_dump_json()) == sample
    batch = IMUSampleBatch(
        sensor_id="imu-1",
        samples=(sample, make_imu_sample(sample_id="imu-2", value_ns=2)),
    )
    assert len(batch.samples) == 2

    with pytest.raises(ValidationError):
        make_imu_sample(
            acceleration=VectorMeasurement(
                value=Vector3(x=0.0, y=0.0, z=9.81),
                unit=MeasurementUnit.METER,
                frame=CoordinateFrame.DRONE_BODY_FLU,
                provenance=DataProvenance.DIRECTLY_MEASURED,
            )
        )
    with pytest.raises(ValidationError):
        Vector3(x=float("nan"), y=0.0, z=0.0)
    with pytest.raises(ValidationError):
        IMUSampleBatch(
            sensor_id="imu-1",
            samples=(make_imu_sample(value_ns=2), make_imu_sample("imu-2", value_ns=1)),
        )
    with pytest.raises(ValidationError):
        IMUSampleBatch(
            sensor_id="imu-1",
            samples=(
                make_imu_sample(),
                make_imu_sample(
                    "imu-2",
                    value_ns=2,
                    coordinate_frame=CoordinateFrame.CAMERA_OPTICAL,
                    acceleration=VectorMeasurement(
                        value=Vector3(x=0.0, y=0.0, z=9.81),
                        unit=MeasurementUnit.METER_PER_SECOND_SQUARED,
                        frame=CoordinateFrame.CAMERA_OPTICAL,
                        provenance=DataProvenance.DIRECTLY_MEASURED,
                    ),
                    angular_velocity=VectorMeasurement(
                        value=Vector3(x=0.0, y=0.0, z=0.0),
                        unit=MeasurementUnit.RADIAN_PER_SECOND,
                        frame=CoordinateFrame.CAMERA_OPTICAL,
                        provenance=DataProvenance.DIRECTLY_MEASURED,
                    ),
                ),
            ),
        )


def test_calibration_validates_intrinsics_distortion_and_extrinsic_direction():
    calibration = make_calibration()

    assert CameraCalibration.model_validate_json(calibration.model_dump_json()) == calibration
    with pytest.raises(ValidationError):
        make_calibration(
            intrinsic_matrix=(
                (0.0, 0.0, 320.0),
                (0.0, 500.0, 240.0),
                (0.0, 0.0, 1.0),
            )
        )
    with pytest.raises(ValidationError):
        LensDistortion(
            model=DistortionModel.EQUIDISTANT_FISHEYE,
            coefficients=(0.1, 0.2),
        )
    with pytest.raises(ValidationError):
        make_calibration(
            camera_to_body=make_transform(
                CoordinateFrame.DRONE_BODY_FLU,
                CoordinateFrame.CAMERA_OPTICAL,
            )
        )


def test_quaternion_and_rigid_transform_invariants_and_composition_direction():
    identity = QuaternionWXYZ(w=1.0, x=0.0, y=0.0, z=0.0)
    assert QuaternionWXYZ.model_validate_json(identity.model_dump_json()) == identity
    negative_identity = QuaternionWXYZ(w=-1.0, x=0.0, y=0.0, z=0.0)
    assert negative_identity.w == -identity.w
    with pytest.raises(ValidationError):
        QuaternionWXYZ(w=2.0, x=0.0, y=0.0, z=0.0)
    with pytest.raises(ValidationError):
        QuaternionWXYZ(w=0.0, x=0.0, y=0.0, z=0.0)

    world_from_body = make_transform(
        CoordinateFrame.DRONE_BODY_FLU,
        CoordinateFrame.WORLD_ENU,
        x=1.0,
    )
    body_from_camera = make_transform(
        CoordinateFrame.CAMERA_OPTICAL,
        CoordinateFrame.DRONE_BODY_FLU,
        y=2.0,
    )
    world_from_camera = world_from_body.compose(body_from_camera)
    assert world_from_camera.source_frame is CoordinateFrame.CAMERA_OPTICAL
    assert world_from_camera.destination_frame is CoordinateFrame.WORLD_ENU
    assert world_from_camera.matrix[0][3] == 1.0
    assert world_from_camera.matrix[1][3] == 2.0
    assert world_from_camera.compose(world_from_camera.inverse()).matrix == make_transform(
        CoordinateFrame.CAMERA_OPTICAL,
        CoordinateFrame.CAMERA_OPTICAL,
    ).matrix

    with pytest.raises(ValidationError):
        RigidTransform(
            source_frame=CoordinateFrame.CAMERA_OPTICAL,
            destination_frame=CoordinateFrame.WORLD_ENU,
            matrix=((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)),
        )
    with pytest.raises(ValidationError):
        RigidTransform(
            source_frame=CoordinateFrame.CAMERA_OPTICAL,
            destination_frame=CoordinateFrame.WORLD_ENU,
            matrix=(
                (2.0, 0.0, 0.0, 0.0),
                (0.0, 1.0, 0.0, 0.0),
                (0.0, 0.0, 1.0, 0.0),
                (0.0, 0.0, 0.0, 1.0),
            ),
        )
    with pytest.raises(ValidationError):
        RigidTransform(
            source_frame=CoordinateFrame.CAMERA_OPTICAL,
            destination_frame=CoordinateFrame.WORLD_ENU,
            matrix=(
                (-1.0, 0.0, 0.0, 0.0),
                (0.0, 1.0, 0.0, 0.0),
                (0.0, 0.0, 1.0, 0.0),
                (0.0, 0.0, 0.0, 1.0),
            ),
        )
    with pytest.raises(ValueError):
        world_from_body.compose(
            make_transform(CoordinateFrame.CAMERA_OPTICAL, CoordinateFrame.WORLD_ENU)
        )


def test_camera_and_drone_poses_enforce_t_world_object_direction():
    camera_transform = make_transform(
        CoordinateFrame.CAMERA_OPTICAL,
        CoordinateFrame.WORLD_ENU,
    )
    camera_pose = CameraPose(
        timestamp=make_association(),
        transform=camera_transform,
        provenance=DataProvenance.VISUAL_ESTIMATED,
    )
    assert CameraPose.model_validate_json(camera_pose.model_dump_json()) == camera_pose
    drone_pose = DronePose(
        timestamp=make_association(),
        transform=make_transform(CoordinateFrame.DRONE_BODY_FLU, CoordinateFrame.WORLD_ENU),
        provenance=DataProvenance.DEVICE_REPORTED,
    )
    assert drone_pose.transform.source_frame is CoordinateFrame.DRONE_BODY_FLU
    assert drone_pose.scale_status is ScaleStatus.UNKNOWN
    with pytest.raises(ValidationError):
        CameraPose(
            timestamp=make_association(),
            transform=drone_pose.transform,
            provenance=DataProvenance.CALCULATED,
        )


def test_telemetry_values_require_units_provenance_and_explicit_availability():
    sample = TelemetrySample(
        device_id="drone-1",
        timestamp=make_association(),
        position=PositionMeasurement(
            value=Position3D(
                coordinates_m=Vector3(x=1.0, y=2.0, z=3.0),
                frame=CoordinateFrame.WORLD_ENU,
            ),
            provenance=DataProvenance.VISUAL_ESTIMATED,
        ),
        linear_velocity=VectorMeasurement(
            value=Vector3(x=0.1, y=0.0, z=0.0),
            unit=MeasurementUnit.METER_PER_SECOND,
            frame=CoordinateFrame.WORLD_ENU,
            provenance=DataProvenance.CALCULATED,
        ),
        battery_percent=ScalarMeasurement(
            value=75.0,
            unit=MeasurementUnit.PERCENT,
            provenance=DataProvenance.DEVICE_REPORTED,
        ),
        flight_state=FlightStateMeasurement(
            value=FlightState.IN_FLIGHT,
            provenance=DataProvenance.DEVICE_REPORTED,
        ),
    )
    assert TelemetrySample.model_validate_json(sample.model_dump_json()) == sample
    assert sample.orientation is None

    unsupported = TelemetrySample(
        device_id="drone-1",
        timestamp=make_association(),
        unsupported_fields=(TelemetryField.ORIENTATION, TelemetryField.ALTITUDE),
    )
    assert TelemetrySample.model_validate_json(unsupported.model_dump_json()) == unsupported
    with pytest.raises(ValidationError):
        TelemetrySample(
            device_id="drone-1",
            timestamp=make_association(),
            battery_percent=ScalarMeasurement(
                value=101.0,
                unit=MeasurementUnit.PERCENT,
                provenance=DataProvenance.DEVICE_REPORTED,
            ),
        )
    with pytest.raises(ValidationError):
        TelemetrySample(
            device_id="drone-1",
            timestamp=make_association(),
            battery_percent=ScalarMeasurement(
                value=75.0,
                unit=MeasurementUnit.METER,
                provenance=DataProvenance.DEVICE_REPORTED,
            ),
            unsupported_fields=(TelemetryField.BATTERY_PERCENT,),
        )
    with pytest.raises(ValidationError):
        TelemetrySample.model_validate(
            TelemetrySample(device_id="drone-1", timestamp=make_association()).model_dump()
            | {"unexpected": True}
        )
