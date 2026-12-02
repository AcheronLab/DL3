"""Camera intrinsic and extrinsic calibration contracts."""

from enum import Enum
from math import isclose, isfinite

from pydantic import field_validator, model_validator

from .base import ContractModel
from .geometry import Matrix3x3, RigidTransform
from .image import ImageResolution
from .primitives import CoordinateFrame, DataProvenance, Timestamp


class DistortionModel(str, Enum):
    NONE = "none"
    BROWN_CONRADY = "brown_conrady"
    EQUIDISTANT_FISHEYE = "equidistant_fisheye"


class LensDistortion(ContractModel):
    model: DistortionModel
    coefficients: tuple[float, ...]

    @field_validator("coefficients")
    @classmethod
    def validate_finite_coefficients(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if any(not isfinite(coefficient) for coefficient in value):
            raise ValueError("distortion coefficients must be finite")
        return value

    @model_validator(mode="after")
    def validate_coefficient_count(self) -> "LensDistortion":
        valid_counts = {
            DistortionModel.NONE: {0},
            DistortionModel.BROWN_CONRADY: {4, 5, 8, 12, 14},
            DistortionModel.EQUIDISTANT_FISHEYE: {4},
        }
        if len(self.coefficients) not in valid_counts[self.model]:
            raise ValueError("distortion coefficient count is invalid for the selected model")
        return self


class CameraCalibration(ContractModel):
    calibration_id: str
    camera_id: str
    resolution: ImageResolution
    intrinsic_matrix: Matrix3x3
    distortion: LensDistortion
    camera_to_body: RigidTransform
    provenance: DataProvenance
    calibrated_at: Timestamp | None = None
    metadata: dict[str, str | int | float | bool] | None = None

    @field_validator("calibration_id", "camera_id")
    @classmethod
    def validate_identifiers(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("calibration and camera identifiers cannot be blank")
        return value

    @field_validator("intrinsic_matrix")
    @classmethod
    def validate_intrinsic_matrix(cls, value: Matrix3x3) -> Matrix3x3:
        if any(not isfinite(component) for row in value for component in row):
            raise ValueError("intrinsic matrix values must be finite")
        if value[0][0] <= 0 or value[1][1] <= 0:
            raise ValueError("focal lengths must be positive")
        if any(
            not isclose(component, expected, rel_tol=0.0, abs_tol=1e-9)
            for component, expected in zip(value[2], (0.0, 0.0, 1.0), strict=True)
        ):
            raise ValueError("intrinsic matrix last row must be (0, 0, 1)")
        return value

    @field_validator("metadata")
    @classmethod
    def validate_metadata(
        cls, value: dict[str, str | int | float | bool] | None
    ) -> dict[str, str | int | float | bool] | None:
        if value is not None:
            if any(not key.strip() for key in value):
                raise ValueError("calibration metadata keys cannot be blank")
            if any(isinstance(item, float) and not isfinite(item) for item in value.values()):
                raise ValueError("calibration metadata numbers must be finite")
        return value

    @model_validator(mode="after")
    def validate_extrinsic_direction(self) -> "CameraCalibration":
        if (
            self.camera_to_body.source_frame is not CoordinateFrame.CAMERA_OPTICAL
            or self.camera_to_body.destination_frame is not CoordinateFrame.DRONE_BODY_FLU
        ):
            raise ValueError("camera_to_body must be T_body_camera")
        return self