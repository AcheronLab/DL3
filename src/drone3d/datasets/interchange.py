"""Versioned JSON interchange manifest for offline dataset imports."""

from pathlib import PurePosixPath, PureWindowsPath
from typing import Literal

from pydantic import field_validator, model_validator

from drone3d.contracts import (
    CameraCalibration,
    CameraPose,
    DronePose,
    ImageFrameMetadata,
    IMUSample,
    IMUSampleBatch,
    RigidTransform,
    TelemetrySample,
    DataProvenance,
    TimestampAssociation,
)
from drone3d.contracts.base import ContractModel
from .models import DatasetSource

INTERCHANGE_FORMAT = "drone3d.dataset"
INTERCHANGE_VERSION = "1.0"


class ImageImport(ContractModel):
    metadata: ImageFrameMetadata
    payload_path: str

    @field_validator("payload_path")
    @classmethod
    def validate_relative_payload_path(cls, value: str) -> str:
        if not value or "\x00" in value or "\\" in value:
            raise ValueError("payload_path must be a nonempty POSIX relative path")
        path = PurePosixPath(value)
        windows_path = PureWindowsPath(value)
        if path.is_absolute() or windows_path.is_absolute() or windows_path.drive:
            raise ValueError("absolute payload paths are not allowed")
        if any(part in {"", ".", ".."} for part in value.split("/")):
            raise ValueError("payload path traversal is not allowed")
        return value


class IMUBatchImport(ContractModel):
    observation_id: str
    batch: IMUSampleBatch

    @field_validator("observation_id")
    @classmethod
    def validate_identifier(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("observation_id cannot be blank")
        return value


class PoseImport(ContractModel):
    observation_id: str
    pose: CameraPose | DronePose

    @field_validator("observation_id")
    @classmethod
    def validate_identifier(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("observation_id cannot be blank")
        return value


class TelemetryImport(ContractModel):
    observation_id: str
    telemetry: TelemetrySample

    @field_validator("observation_id")
    @classmethod
    def validate_identifier(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("observation_id cannot be blank")
        return value


class TransformImport(ContractModel):
    observation_id: str
    timestamp: TimestampAssociation
    transform: RigidTransform
    provenance: DataProvenance

    @field_validator("observation_id")
    @classmethod
    def validate_identifier(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("observation_id cannot be blank")
        return value


class DatasetInterchangeManifest(ContractModel):
    """One offline import manifest; payload files are relative to its directory."""

    format: Literal["drone3d.dataset"] = INTERCHANGE_FORMAT
    format_version: Literal["1.0"] = INTERCHANGE_VERSION
    source: DatasetSource | None = None
    images: tuple[ImageImport, ...] = ()
    imu_samples: tuple[IMUSample, ...] = ()
    imu_batches: tuple[IMUBatchImport, ...] = ()
    calibrations: tuple[CameraCalibration, ...] = ()
    poses: tuple[PoseImport, ...] = ()
    transforms: tuple[TransformImport, ...] = ()
    telemetry: tuple[TelemetryImport, ...] = ()

    @model_validator(mode="after")
    def validate_unique_observation_ids(self) -> "DatasetInterchangeManifest":
        identifiers: set[tuple[str, str]] = set()
        entries: list[tuple[str, str]] = []
        entries.extend(("image_frame", item.metadata.frame_id) for item in self.images)
        entries.extend(("imu_sample", item.sample_id) for item in self.imu_samples)
        entries.extend(("imu_batch", item.observation_id) for item in self.imu_batches)
        entries.extend(("camera_calibration", item.calibration_id) for item in self.calibrations)
        for item in self.poses:
            kind = "camera_pose" if isinstance(item.pose, CameraPose) else "drone_pose"
            entries.append((kind, item.observation_id))
        entries.extend(("transform", item.observation_id) for item in self.transforms)
        entries.extend(("telemetry", item.observation_id) for item in self.telemetry)
        for entry in entries:
            if entry in identifiers:
                raise ValueError(f"duplicate {entry[0]} observation ID: {entry[1]}")
            identifiers.add(entry)
        return self
