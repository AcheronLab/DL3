import json

import pytest
from pydantic import ValidationError

from drone3d.contracts import (
    ClockDomain,
    CoordinateFrame,
    DataProvenance,
    MeasurementUnit,
    Timestamp,
    TimestampSemantics,
)


def test_timestamp_json_preserves_javascript_unsafe_nanoseconds():
    value_ns = 9_007_199_254_740_993
    timestamp = Timestamp(
        value_ns=value_ns,
        clock_domain=ClockDomain.UNIX_EPOCH,
        semantics=TimestampSemantics.EXPOSURE_MIDPOINT,
        clock_id="system-realtime",
    )

    payload = json.loads(timestamp.model_dump_json())
    assert payload["value_ns"] == "9007199254740993"
    assert isinstance(payload["value_ns"], str)

    restored = Timestamp.model_validate_json(timestamp.model_dump_json())
    assert restored.value_ns == value_ns
    assert isinstance(restored.value_ns, int)


def test_timestamp_accepts_signed_64_bit_boundaries():
    for value_ns in (-(2**63), 2**63 - 1):
        timestamp = Timestamp(
            value_ns=value_ns,
            clock_domain=ClockDomain.HOST_MONOTONIC,
            semantics=TimestampSemantics.SENSOR_SAMPLE,
            clock_id="host-a-monotonic",
        )
        assert timestamp.value_ns == value_ns


def test_timestamp_rejects_values_outside_signed_64_bit_range():
    with pytest.raises(ValidationError):
        Timestamp(
            value_ns=2**63,
            clock_domain=ClockDomain.UNIX_EPOCH,
            semantics=TimestampSemantics.PROCESSING_EVENT,
            clock_id="system-realtime",
        )


def test_timestamp_rejects_noncanonical_decimal_strings():
    for value_ns in ("+1", "01", "1.0", " 1"):
        with pytest.raises(ValidationError):
            Timestamp.model_validate(
                {
                    "value_ns": value_ns,
                    "clock_domain": "unix_epoch",
                    "semantics": "sensor_sample",
                    "clock_id": "system-realtime",
                }
            )


def test_timestamp_requires_a_clock_identity_for_every_domain():
    with pytest.raises(ValidationError):
        Timestamp(
            value_ns=1,
            clock_domain=ClockDomain.UNIX_EPOCH,
            semantics=TimestampSemantics.CAPTURE,
        )


def test_device_clock_requires_a_clock_id():
    with pytest.raises(ValidationError):
        Timestamp(
            value_ns=1,
            clock_domain=ClockDomain.DEVICE,
            semantics=TimestampSemantics.DEVICE_REPORT,
        )

    timestamp = Timestamp(
        value_ns=1,
        clock_domain=ClockDomain.DEVICE,
        semantics=TimestampSemantics.DEVICE_REPORT,
        clock_id="tello-state-clock",
    )
    assert timestamp.clock_id == "tello-state-clock"


def test_canonical_coordinate_frames_and_measurement_units():
    assert {frame.value for frame in CoordinateFrame} == {
        "world_enu",
        "camera_optical",
        "drone_body_flu",
    }
    assert MeasurementUnit.METER.value == "m"
    assert MeasurementUnit.RADIAN_PER_SECOND.value == "rad/s"
    assert MeasurementUnit.METER_PER_SECOND_SQUARED.value == "m/s^2"
    assert MeasurementUnit.PIXEL.value == "px"
    assert MeasurementUnit.PERCENT.value == "%"


def test_data_provenance_categories_are_distinct():
    assert {source.value for source in DataProvenance} == {
        "directly_measured",
        "device_reported",
        "calculated",
        "visual_estimated",
        "ai_estimated",
    }
