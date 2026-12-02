"""Base model for reusable DRONE LAB 3.0 data contracts."""

from pydantic import BaseModel, ConfigDict


class ContractModel(BaseModel):
    """Strict Pydantic v2 base model for future versioned data contracts.

    Subclasses reject unknown fields and coerce neither values nor types unless
    they explicitly override the model configuration.
    """

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        validate_assignment=True,
    )
