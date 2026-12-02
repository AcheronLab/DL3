"""Optional device telemetry values with explicit provenance."""

from enum import Enum

from pydantic import field_validator, model_validator

from .base import ContractModel
from .geometry import (
    OrientationMeasurement,
    PositionMeasurement,
    ScalarMeasurement,
    VectorMeasurement,
)
from .primitives import (
    CoordinateFrame,
    DataProvenance,
    MeasurementUnit,
    TimestampSemantics,
)
from .synchronization import TimestampAssociation


class FlightState(str, Enum):
    UNKNOWN = "unknown"
    ON_GROUND = "on_ground"
    TAKING_OFF = "taking_off"
    IN_FLIGHT = "in_flight"
    LANDING = "landing"
    EMERGENCY = "emergency"


class FlightStateMeasurement(ContractModel):
    value: FlightState
    provenance: DataProvenance


class TelemetryField(str, Enum):
    POSITION = "position"
    ORIENTATION = "orientation"
    LINEAR_VELOCITY = "linear_velocity"
    ANGULAR_VELOCITY = "angular_velocity"
    BATTERY_PERCENT = "battery_percent"
    BATTERY_VOLTAGE = "battery_voltage"
    FLIGHT_STATE = "flight_state"
    ALTITUDE = "altitude"
    TEMPERATURE = "temperature"


class TelemetrySample(ContractModel):
    """One device report; absent fields make no capability assertion."""

    device_id: str
    timestamp: TimestampAssociation
    position: PositionMeasurement | None = None
    orientation: OrientationMeasurement | None = None
    linear_velocity: VectorMeasurement | None = None
    angular_velocity: VectorMeasurement | None = None
    battery_percent: ScalarMeasurement | None = None
    battery_voltage: ScalarMeasurement | None = None
    flight_state: FlightStateMeasurement | None = None
    altitude: ScalarMeasurement | None = None
    temperature: ScalarMeasurement | None = None
    unsupported_fields: tuple[TelemetryField, ...] = ()

    @field_validator("device_id")
    @classmethod
    def validate_device_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("device identifier cannot be blank")
        return value

    @model_validator(mode="after")
    def validate_report_values(self) -> "TelemetrySample":
        if self.timestamp.source_timestamp.semantics not in {
            TimestampSemantics.DEVICE_REPORT,
            TimestampSemantics.DEVICE_SAMPLE,
            TimestampSemantics.SENSOR_SAMPLE,
        }:
            raise ValueError("telemetry source timestamp must denote a device report or sample")

        if self.position is not None and self.position.value.frame is not CoordinateFrame.WORLD_ENU:
            raise ValueError("telemetry position must be expressed in world_enu")
        if self.orientation is not None and (
            self.orientation.source_frame is not CoordinateFrame.DRONE_BODY_FLU
            or self.orientation.destination_frame is not CoordinateFrame.WORLD_ENU
        ):
            raise ValueError("telemetry orientation must map drone_body_flu into world_enu")

        expected = {
            "linear_velocity": MeasurementUnit.METER_PER_SECOND,
            "angular_velocity": MeasurementUnit.RADIAN_PER_SECOND,
        }
        for name, unit in expected.items():
            measurement = getattr(self, name)
            if measurement is not None and measurement.unit is not unit:
                raise ValueError(f"{name} must use {unit.value}")

        scalar_units = {
            "battery_percent": MeasurementUnit.PERCENT,
            "battery_voltage": MeasurementUnit.VOLT,
            "altitude": MeasurementUnit.METER,
            "temperature": MeasurementUnit.DEGREE_CELSIUS,
        }
        for name, unit in scalar_units.items():
            measurement = getattr(self, name)
            if measurement is not None and measurement.unit is not unit:
                raise ValueError(f"{name} must use {unit.value}")
        if self.battery_percent is not None and not 0.0 <= self.battery_percent.value <= 100.0:
            raise ValueError("battery_percent must be between 0 and 100")

        populated = {
            TelemetryField.POSITION: self.position,
            TelemetryField.ORIENTATION: self.orientation,
            TelemetryField.LINEAR_VELOCITY: self.linear_velocity,
            TelemetryField.ANGULAR_VELOCITY: self.angular_velocity,
            TelemetryField.BATTERY_PERCENT: self.battery_percent,
            TelemetryField.BATTERY_VOLTAGE: self.battery_voltage,
            TelemetryField.FLIGHT_STATE: self.flight_state,
            TelemetryField.ALTITUDE: self.altitude,
            TelemetryField.TEMPERATURE: self.temperature,
        }
        if len(set(self.unsupported_fields)) != len(self.unsupported_fields):
            raise ValueError("unsupported_fields cannot contain duplicates")
        if any(populated[field] is not None for field in self.unsupported_fields):
            raise ValueError("a telemetry field cannot be populated and marked unsupported")
        return self