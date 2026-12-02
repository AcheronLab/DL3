"""Clock identity and explicit timestamp alignment contracts."""

from pydantic import field_validator, model_validator

from .base import ContractModel
from .primitives import ClockDomain, Nanoseconds, Timestamp


class ClockSynchronization(ContractModel):
    """Mapping from a source clock to a target clock.

    The conversion is ``target_ns = source_ns + offset_ns``. Uncertainty is
    represented in nanoseconds and is never applied as an implicit correction.
    """

    source_clock_domain: ClockDomain
    source_clock_id: str
    target_clock_domain: ClockDomain
    target_clock_id: str
    offset_ns: Nanoseconds
    uncertainty_ns: Nanoseconds

    @field_validator("source_clock_id", "target_clock_id")
    @classmethod
    def validate_clock_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("clock identifiers cannot be blank")
        return value

    @field_validator("uncertainty_ns")
    @classmethod
    def validate_uncertainty(cls, value: int) -> int:
        if value < 0:
            raise ValueError("synchronization uncertainty cannot be negative")
        return value


class TimestampAssociation(ContractModel):
    """Original timestamp and optional explicit conversion to another clock."""

    source_timestamp: Timestamp
    aligned_timestamp: Timestamp | None = None
    synchronization: ClockSynchronization | None = None

    @model_validator(mode="after")
    def validate_alignment(self) -> "TimestampAssociation":
        if (self.aligned_timestamp is None) != (self.synchronization is None):
            raise ValueError(
                "aligned_timestamp and synchronization must be supplied together"
            )
        if self.synchronization is None or self.aligned_timestamp is None:
            return self

        synchronization = self.synchronization
        source = self.source_timestamp
        aligned = self.aligned_timestamp
        if (
            synchronization.source_clock_domain is not source.clock_domain
            or synchronization.source_clock_id != source.clock_id
        ):
            raise ValueError("synchronization source does not match source_timestamp")
        if (
            synchronization.target_clock_domain is not aligned.clock_domain
            or synchronization.target_clock_id != aligned.clock_id
        ):
            raise ValueError("synchronization target does not match aligned_timestamp")
        if aligned.semantics is not source.semantics:
            raise ValueError("aligned timestamp must retain source event semantics")
        if aligned.value_ns != source.value_ns + synchronization.offset_ns:
            raise ValueError("aligned timestamp does not match the declared clock offset")
        return self

    @property
    def is_synchronized(self) -> bool:
        return self.synchronization is not None