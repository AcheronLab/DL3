"""Core reusable values shared by future DRONE LAB 3.0 data contracts."""

import re
from enum import Enum

from pydantic import field_serializer, field_validator, model_validator

from .base import ContractModel

_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1
_DECIMAL_INTEGER = re.compile(r"-?(?:0|[1-9][0-9]*)\Z")


class ClockDomain(str, Enum):
    """Clock basis used to produce a timestamp."""

    UNIX_EPOCH = "unix_epoch"
    HOST_MONOTONIC = "host_monotonic"
    DEVICE = "device"


class TimestampSemantics(str, Enum):
    """Event represented by a timestamp, not merely when it was received."""

    EXPOSURE_START = "exposure_start"
    EXPOSURE_MIDPOINT = "exposure_midpoint"
    EXPOSURE_END = "exposure_end"
    SENSOR_SAMPLE = "sensor_sample"
    DEVICE_REPORT = "device_report"
    HOST_RECEIVE = "host_receive"
    PROCESSING_EVENT = "processing_event"


class Timestamp(ContractModel):
    """Nanosecond timestamp with explicit clock domain and event semantics.

    JSON uses a decimal string for ``value_ns`` so JavaScript consumers retain
    exact precision beyond the IEEE-754 safe integer range.
    """

    value_ns: int
    clock_domain: ClockDomain
    semantics: TimestampSemantics
    clock_id: str | None = None

    @field_validator("value_ns", mode="before")
    @classmethod
    def parse_decimal_string(cls, value: object) -> object:
        if isinstance(value, str):
            if not _DECIMAL_INTEGER.fullmatch(value):
                raise ValueError("value_ns must be a canonical decimal integer")
            return int(value)
        return value

    @field_validator("value_ns")
    @classmethod
    def validate_signed_64_bit_range(cls, value: int) -> int:
        if not _INT64_MIN <= value <= _INT64_MAX:
            raise ValueError("value_ns must fit in a signed 64-bit integer")
        return value

    @field_validator("clock_id")
    @classmethod
    def validate_clock_id_not_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("clock_id cannot be blank")
        return value

    @model_validator(mode="after")
    def require_device_clock_id(self) -> "Timestamp":
        if self.clock_domain is ClockDomain.DEVICE and self.clock_id is None:
            raise ValueError("clock_id is required for device clock domains")
        return self

    @field_serializer("value_ns", when_used="json")
    def serialize_value_ns(self, value: int) -> str:
        return str(value)


class CoordinateFrame(str, Enum):
    """Canonical coordinate frames defined by the project convention."""

    WORLD_ENU = "world_enu"
    CAMERA_OPTICAL = "camera_optical"
    DRONE_BODY_FLU = "drone_body_flu"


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


class DataProvenance(str, Enum):
    """Origin category for a value in a future measurement contract."""

    DIRECTLY_MEASURED = "directly_measured"
    DEVICE_REPORTED = "device_reported"
    CALCULATED = "calculated"
    VISUAL_ESTIMATED = "visual_estimated"
    AI_ESTIMATED = "ai_estimated"
