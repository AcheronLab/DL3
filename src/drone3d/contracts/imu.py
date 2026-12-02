"""IMU sample and ordered-batch contracts."""

from pydantic import field_validator, model_validator

from .base import ContractModel
from .geometry import VectorMeasurement
from .primitives import CoordinateFrame, MeasurementUnit, TimestampSemantics
from .synchronization import TimestampAssociation


class IMUSample(ContractModel):
    sample_id: str
    sensor_id: str
    timestamp: TimestampAssociation
    coordinate_frame: CoordinateFrame
    acceleration: VectorMeasurement
    angular_velocity: VectorMeasurement
    magnetic_field: VectorMeasurement | None = None

    @field_validator("sample_id", "sensor_id")
    @classmethod
    def validate_identifiers(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("sample and sensor identifiers cannot be blank")
        return value

    @model_validator(mode="after")
    def validate_sensor_values(self) -> "IMUSample":
        if self.timestamp.source_timestamp.semantics not in {
            TimestampSemantics.SENSOR_SAMPLE,
            TimestampSemantics.DEVICE_SAMPLE,
        }:
            raise ValueError("IMU timestamp must denote a sensor or device sample")
        expected_units = {
            "acceleration": MeasurementUnit.METER_PER_SECOND_SQUARED,
            "angular_velocity": MeasurementUnit.RADIAN_PER_SECOND,
            "magnetic_field": MeasurementUnit.TESLA,
        }
        for field_name, expected_unit in expected_units.items():
            measurement = getattr(self, field_name)
            if measurement is None:
                continue
            if measurement.unit is not expected_unit:
                raise ValueError(f"{field_name} must use {expected_unit.value}")
            if measurement.frame is not self.coordinate_frame:
                raise ValueError(f"{field_name} must use the sample coordinate frame")
        return self


class IMUSampleBatch(ContractModel):
    sensor_id: str
    samples: tuple[IMUSample, ...]

    @model_validator(mode="after")
    def validate_batch_order_and_clock(self) -> "IMUSampleBatch":
        if not self.sensor_id.strip() or not self.samples:
            raise ValueError("batch requires a sensor identifier and at least one sample")
        if len({sample.sample_id for sample in self.samples}) != len(self.samples):
            raise ValueError("sample identifiers must be unique within a batch")
        first_timestamp = self.samples[0].timestamp.source_timestamp
        first_frame = self.samples[0].coordinate_frame
        previous_value = first_timestamp.value_ns
        for sample in self.samples:
            source = sample.timestamp.source_timestamp
            if sample.sensor_id != self.sensor_id:
                raise ValueError("all batch samples must belong to sensor_id")
            if sample.coordinate_frame is not first_frame:
                raise ValueError("batch samples must use one sensor coordinate frame")
            if (source.clock_domain, source.clock_id) != (
                first_timestamp.clock_domain,
                first_timestamp.clock_id,
            ):
                raise ValueError("batch source timestamps must share one clock identity")
            if source.value_ns < previous_value:
                raise ValueError("batch samples must be ordered by source timestamp")
            previous_value = source.value_ns
        return self