"""Dependency-free geometry and measured-value contracts."""

from math import isclose, isfinite, sqrt

from pydantic import Field, field_validator, model_validator

from .base import ContractModel
from .primitives import CoordinateFrame, DataProvenance, MeasurementUnit, ScaleStatus
from .synchronization import TimestampAssociation

Matrix3x3 = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]
Matrix4x4 = tuple[
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
]

_GEOMETRY_TOLERANCE = 1e-6


class Vector3(ContractModel):
    """Finite three-dimensional vector; units and frame live with its use."""

    x: float
    y: float
    z: float

    @field_validator("x", "y", "z")
    @classmethod
    def validate_finite(cls, value: float) -> float:
        if not isfinite(value):
            raise ValueError("vector components must be finite")
        return value


class Position3D(ContractModel):
    """Position in a named frame, expressed in meters."""

    coordinates_m: Vector3
    frame: CoordinateFrame


class QuaternionWXYZ(ContractModel):
    """Unit quaternion in the canonical ``(w, x, y, z)`` order."""

    w: float
    x: float
    y: float
    z: float

    @field_validator("w", "x", "y", "z")
    @classmethod
    def validate_finite(cls, value: float) -> float:
        if not isfinite(value):
            raise ValueError("quaternion components must be finite")
        return value

    @model_validator(mode="after")
    def require_normalized_rotation(self) -> "QuaternionWXYZ":
        norm = sqrt(self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z)
        if not isclose(norm, 1.0, rel_tol=0.0, abs_tol=_GEOMETRY_TOLERANCE):
            raise ValueError("quaternion must be normalized; values are not auto-normalized")
        return self


class ScalarMeasurement(ContractModel):
    """Scalar value with explicit unit and origin."""

    value: float
    unit: MeasurementUnit
    provenance: DataProvenance

    @field_validator("value")
    @classmethod
    def validate_finite(cls, value: float) -> float:
        if not isfinite(value):
            raise ValueError("measurement values must be finite")
        return value


class VectorMeasurement(ContractModel):
    """Vector value with explicit component frame, unit, and origin."""

    value: Vector3
    unit: MeasurementUnit
    frame: CoordinateFrame
    provenance: DataProvenance


class PositionMeasurement(ContractModel):
    """Position value with explicit origin category."""

    value: Position3D
    provenance: DataProvenance


class OrientationMeasurement(ContractModel):
    """Rotation mapping source-frame coordinates into destination-frame coordinates."""

    value: QuaternionWXYZ
    source_frame: CoordinateFrame
    destination_frame: CoordinateFrame
    provenance: DataProvenance


def _validate_rigid_matrix(matrix: Matrix4x4) -> Matrix4x4:
    if any(not isfinite(value) for row in matrix for value in row):
        raise ValueError("transform matrix values must be finite")
    if any(
        not isclose(value, expected, rel_tol=0.0, abs_tol=_GEOMETRY_TOLERANCE)
        for value, expected in zip(matrix[3], (0.0, 0.0, 0.0, 1.0), strict=True)
    ):
        raise ValueError("rigid transform last row must be (0, 0, 0, 1)")

    rotation = tuple(tuple(matrix[row][column] for column in range(3)) for row in range(3))
    for row in range(3):
        for other_row in range(3):
            dot = sum(rotation[row][column] * rotation[other_row][column] for column in range(3))
            expected = 1.0 if row == other_row else 0.0
            if not isclose(dot, expected, rel_tol=0.0, abs_tol=_GEOMETRY_TOLERANCE):
                raise ValueError("transform rotation must be orthonormal")

    determinant = (
        rotation[0][0] * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
        - rotation[0][1] * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0])
        + rotation[0][2] * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0])
    )
    if not isclose(determinant, 1.0, rel_tol=0.0, abs_tol=_GEOMETRY_TOLERANCE):
        raise ValueError("transform rotation must have determinant +1")
    return matrix


class RigidTransform(ContractModel):
    """Homogeneous row-major ``T_destination_source`` rigid transform."""

    source_frame: CoordinateFrame
    destination_frame: CoordinateFrame
    matrix: Matrix4x4

    @field_validator("matrix")
    @classmethod
    def validate_matrix(cls, value: Matrix4x4) -> Matrix4x4:
        return _validate_rigid_matrix(value)

    def compose(self, other: "RigidTransform") -> "RigidTransform":
        """Return ``self @ other``; ``other`` is applied first."""
        if other.destination_frame is not self.source_frame:
            raise ValueError("transform frames do not compose: expected T_B_C then T_A_B")
        matrix = tuple(
            tuple(
                sum(self.matrix[row][index] * other.matrix[index][column] for index in range(4))
                for column in range(4)
            )
            for row in range(4)
        )
        return RigidTransform(
            source_frame=other.source_frame,
            destination_frame=self.destination_frame,
            matrix=matrix,
        )

    def inverse(self) -> "RigidTransform":
        """Return the inverse rigid transform without a geometry dependency."""
        rotation_transpose = tuple(
            tuple(self.matrix[column][row] for column in range(3)) for row in range(3)
        )
        translation = tuple(self.matrix[row][3] for row in range(3))
        inverse_translation = tuple(
            -sum(rotation_transpose[row][column] * translation[column] for column in range(3))
            for row in range(3)
        )
        matrix: Matrix4x4 = (
            (*rotation_transpose[0], inverse_translation[0]),
            (*rotation_transpose[1], inverse_translation[1]),
            (*rotation_transpose[2], inverse_translation[2]),
            (0.0, 0.0, 0.0, 1.0),
        )
        return RigidTransform(
            source_frame=self.destination_frame,
            destination_frame=self.source_frame,
            matrix=matrix,
        )

    def apply_to_point(self, point: Vector3) -> Vector3:
        """Transform a point from ``source_frame`` into ``destination_frame``."""
        values = (point.x, point.y, point.z, 1.0)
        transformed = tuple(
            sum(self.matrix[row][column] * values[column] for column in range(4))
            for row in range(3)
        )
        return Vector3(x=transformed[0], y=transformed[1], z=transformed[2])


class SimilarityTransform(ContractModel):
    """Positive-scale Sim(3), with row-major rotation and metric translation."""

    source_frame: CoordinateFrame
    destination_frame: CoordinateFrame
    scale: float = Field(gt=0)
    rotation: Matrix3x3
    translation_m: Vector3

    @field_validator("scale")
    @classmethod
    def require_finite_scale(cls, value: float) -> float:
        if not isfinite(value):
            raise ValueError("similarity scale must be finite")
        return value

    @field_validator("rotation")
    @classmethod
    def validate_rotation(cls, value: Matrix3x3) -> Matrix3x3:
        _validate_rigid_matrix(
            (
                (*value[0], 0.0),
                (*value[1], 0.0),
                (*value[2], 0.0),
                (0.0, 0.0, 0.0, 1.0),
            )
        )
        return value

    def apply_to_point(self, point: Vector3) -> Vector3:
        coordinates = (point.x, point.y, point.z)
        rotated = tuple(
            sum(self.rotation[row][column] * coordinates[column] for column in range(3))
            for row in range(3)
        )
        return Vector3(
            x=self.scale * rotated[0] + self.translation_m.x,
            y=self.scale * rotated[1] + self.translation_m.y,
            z=self.scale * rotated[2] + self.translation_m.z,
        )

    def inverse(self) -> "SimilarityTransform":
        rotation_transpose: Matrix3x3 = tuple(
            tuple(self.rotation[column][row] for column in range(3))
            for row in range(3)
        )
        translation = (
            self.translation_m.x,
            self.translation_m.y,
            self.translation_m.z,
        )
        inverse_translation = tuple(
            -sum(
                rotation_transpose[row][column] * translation[column]
                for column in range(3)
            )
            / self.scale
            for row in range(3)
        )
        return SimilarityTransform(
            source_frame=self.destination_frame,
            destination_frame=self.source_frame,
            scale=1.0 / self.scale,
            rotation=rotation_transpose,
            translation_m=Vector3(
                x=inverse_translation[0],
                y=inverse_translation[1],
                z=inverse_translation[2],
            ),
        )

    def compose(self, other: "SimilarityTransform") -> "SimilarityTransform":
        """Return ``self @ other``; ``other`` is applied first."""
        if other.destination_frame is not self.source_frame:
            raise ValueError("similarity transform frames do not compose")
        rotation: Matrix3x3 = tuple(
            tuple(
                sum(self.rotation[row][index] * other.rotation[index][column] for index in range(3))
                for column in range(3)
            )
            for row in range(3)
        )
        rotated_translation = tuple(
            sum(
                self.rotation[row][column]
                * (
                    other.translation_m.x,
                    other.translation_m.y,
                    other.translation_m.z,
                )[column]
                for column in range(3)
            )
            for row in range(3)
        )
        translation = Vector3(
            x=self.scale * rotated_translation[0] + self.translation_m.x,
            y=self.scale * rotated_translation[1] + self.translation_m.y,
            z=self.scale * rotated_translation[2] + self.translation_m.z,
        )
        return SimilarityTransform(
            source_frame=other.source_frame,
            destination_frame=self.destination_frame,
            scale=self.scale * other.scale,
            rotation=rotation,
            translation_m=translation,
        )


class CameraPose(ContractModel):
    """Camera pose ``T_world_camera`` with source timestamp and provenance."""

    timestamp: TimestampAssociation
    transform: RigidTransform
    provenance: DataProvenance
    scale_status: ScaleStatus = ScaleStatus.UNKNOWN

    @model_validator(mode="after")
    def validate_pose_frames(self) -> "CameraPose":
        if (
            self.transform.source_frame is not CoordinateFrame.CAMERA_OPTICAL
            or self.transform.destination_frame is not CoordinateFrame.WORLD_ENU
        ):
            raise ValueError("camera pose must be T_world_camera")
        return self


class DronePose(ContractModel):
    """Drone pose ``T_world_body`` with source timestamp and provenance."""

    timestamp: TimestampAssociation
    transform: RigidTransform
    provenance: DataProvenance
    scale_status: ScaleStatus = ScaleStatus.UNKNOWN

    @model_validator(mode="after")
    def validate_pose_frames(self) -> "DronePose":
        if (
            self.transform.source_frame is not CoordinateFrame.DRONE_BODY_FLU
            or self.transform.destination_frame is not CoordinateFrame.WORLD_ENU
        ):
            raise ValueError("drone pose must be T_world_body")
        return self