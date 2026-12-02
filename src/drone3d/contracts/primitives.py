"""Core reusable values shared by future DRONE LAB 3.0 data contracts."""

import re
from typing import Annotated
from enum import Enum

from pydantic import AfterValidator, BeforeValidator, PlainSerializer, field_validator

from .base import ContractModel

_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1
_DECIMAL_INTEGER = re.compile(r"-?(?:0|[1-9][0-9]*)\Z")


def _parse_nanoseconds(value: object) -> object:
    if isinstance(value, str):
        if not _DECIMAL_INTEGER.fullmatch(value):
            raise ValueError("nanoseconds must be a canonical decimal integer")
        return int(value)
    return value


def _validate_nanoseconds(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("nanoseconds must be an integer")
    if not _INT64_MIN <= value <= _INT64_MAX:
        raise ValueError("nanoseconds must fit in a signed 64-bit integer")
    return value


Nanoseconds = Annotated[
    int,
    BeforeValidator(_parse_nanoseconds),
    AfterValidator(_validate_nanoseconds),
    PlainSerializer(str, return_type=str, when_used="json"),
]


class ClockDomain(str, Enum):
    """Clock basis used to produce a timestamp."""

    UNIX_EPOCH = "unix_epoch"
    HOST_MONOTONIC = "host_monotonic"
    DEVICE = "device"


class TimestampSemantics(str, Enum):
    """Event represented by a timestamp, not merely when it was received."""

    CAPTURE = "capture"
    EXPOSURE_START = "exposure_start"
    EXPOSURE_MIDPOINT = "exposure_midpoint"
    EXPOSURE_END = "exposure_end"
    SENSOR_SAMPLE = "sensor_sample"
    DEVICE_SAMPLE = "device_sample"
    DEVICE_REPORT = "device_report"
    HOST_RECEIVE = "host_receive"
    PROCESSING_EVENT = "processing_event"


class Timestamp(ContractModel):
    """Nanosecond timestamp with explicit clock domain and event semantics.

    JSON uses a decimal string for ``value_ns`` so JavaScript consumers retain
    exact precision beyond the IEEE-754 safe integer range.
    """

    value_ns: Nanoseconds
    clock_domain: ClockDomain
    semantics: TimestampSemantics
    clock_id: str

    @field_validator("clock_id")
    @classmethod
    def validate_clock_id_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("clock_id cannot be blank")
        return value


class CoordinateFrame(str, Enum):
    """Canonical coordinate frames defined by the project convention."""

    WORLD_ENU = "world_enu"
    CAMERA_OPTICAL = "camera_optical"
    DRONE_BODY_FLU = "drone_body_flu"


class ScaleStatus(str, Enum):
    METRIC = "metric"
    RELATIVE = "relative"
    UNKNOWN = "unknown"
    ESTIMATED = "estimated"
    EXTERNALLY_CALIBRATED = "externally_calibrated"


class MeasurementUnit(str, Enum):
    """Units required by planned image, IMU, pose, and telemetry contracts."""

    NANOSECOND = "ns"
    PIXEL = "px"
    METER = "m"
    RADIAN = "rad"
    METER_PER_SECOND = "m/s"
    RADIAN_PER_SECOND = "rad/s"
    METER_PER_SECOND_SQUARED = "m/s^2"
    PERCENT = "%"
    VOLT = "V"
    DEGREE_CELSIUS = "Cel"
    TESLA = "T"


class DataProvenance(str, Enum):
    """Origin category for a value in a future measurement contract."""

    DIRECTLY_MEASURED = "directly_measured"
    DEVICE_REPORTED = "device_reported"
    CALCULATED = "calculated"
    VISUAL_ESTIMATED = "visual_estimated"
    AI_ESTIMATED = "ai_estimated"
