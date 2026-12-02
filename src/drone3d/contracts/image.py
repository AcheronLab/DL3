"""Image-frame metadata contracts; pixel payloads remain out of band."""

from enum import Enum
from math import isfinite

from pydantic import Field, field_validator, model_validator

from .base import ContractModel
from .primitives import ClockDomain, CoordinateFrame, Nanoseconds, Timestamp, TimestampSemantics
from .synchronization import TimestampAssociation


class ImageResolution(ContractModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class PixelFormat(str, Enum):
    MONO8 = "mono8"
    MONO16 = "mono16"
    RGB8 = "rgb8"
    BGR8 = "bgr8"
    RGBA8 = "rgba8"
    BGRA8 = "bgra8"
    YUV420P = "yuv420p"
    NV12 = "nv12"


class ColorSpace(str, Enum):
    UNKNOWN = "unknown"
    GRAYSCALE = "grayscale"
    SRGB = "srgb"
    LINEAR_SRGB = "linear_srgb"
    BT601 = "bt601"
    BT709 = "bt709"
    BT2020 = "bt2020"


class ChannelLayout(str, Enum):
    GRAY = "gray"
    RGB = "rgb"
    BGR = "bgr"
    RGBA = "rgba"
    BGRA = "bgra"
    YUV420 = "yuv420"


_IMAGE_LAYOUTS = {
    PixelFormat.MONO8: ChannelLayout.GRAY,
    PixelFormat.MONO16: ChannelLayout.GRAY,
    PixelFormat.RGB8: ChannelLayout.RGB,
    PixelFormat.BGR8: ChannelLayout.BGR,
    PixelFormat.RGBA8: ChannelLayout.RGBA,
    PixelFormat.BGRA8: ChannelLayout.BGRA,
}
_YUV_COLOR_SPACES = {ColorSpace.BT601, ColorSpace.BT709, ColorSpace.BT2020}
_RGB_COLOR_SPACES = {ColorSpace.UNKNOWN, ColorSpace.SRGB, ColorSpace.LINEAR_SRGB}


class ImageFrameMetadata(ContractModel):
    """Identity, timing, and encoding metadata for a separately stored image."""

    frame_id: str
    sequence_number: int = Field(ge=0)
    capture_timestamp: TimestampAssociation
    receive_timestamp: Timestamp | None = None
    resolution: ImageResolution
    pixel_format: PixelFormat
    color_space: ColorSpace
    channel_layout: ChannelLayout
    camera_id: str
    coordinate_frame: CoordinateFrame = CoordinateFrame.CAMERA_OPTICAL
    exposure_duration_ns: Nanoseconds | None = None
    camera_metadata: dict[str, str | int | float | bool] | None = None

    @field_validator("frame_id", "camera_id")
    @classmethod
    def validate_identifiers(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("frame and camera identifiers cannot be blank")
        return value

    @field_validator("receive_timestamp")
    @classmethod
    def validate_receive_semantics(cls, value: Timestamp | None) -> Timestamp | None:
        if value is not None and value.semantics is not TimestampSemantics.HOST_RECEIVE:
            raise ValueError("receive_timestamp must use host_receive semantics")
        if value is not None and value.clock_domain is ClockDomain.DEVICE:
            raise ValueError("host receive timestamps must use a host or wall-clock domain")
        return value

    @field_validator("exposure_duration_ns")
    @classmethod
    def validate_exposure_duration(cls, value: int | None) -> int | None:
        if value is not None and value < 0:
            raise ValueError("exposure duration cannot be negative")
        return value

    @field_validator("camera_metadata")
    @classmethod
    def validate_camera_metadata(
        cls, value: dict[str, str | int | float | bool] | None
    ) -> dict[str, str | int | float | bool] | None:
        if value is not None:
            for key, item in value.items():
                if not key.strip():
                    raise ValueError("camera metadata keys cannot be blank")
                if isinstance(item, float) and not isfinite(item):
                    raise ValueError("camera metadata numbers must be finite")
        return value

    @model_validator(mode="after")
    def validate_encoding_and_frame(self) -> "ImageFrameMetadata":
        if self.coordinate_frame is not CoordinateFrame.CAMERA_OPTICAL:
            raise ValueError("image pixels must reference the camera_optical frame")
        semantics = self.capture_timestamp.source_timestamp.semantics
        if semantics not in {
            TimestampSemantics.CAPTURE,
            TimestampSemantics.EXPOSURE_START,
            TimestampSemantics.EXPOSURE_MIDPOINT,
            TimestampSemantics.EXPOSURE_END,
        }:
            raise ValueError("capture timestamp must denote capture or exposure")
        expected = _IMAGE_LAYOUTS.get(self.pixel_format)
        if expected is not None:
            if self.channel_layout is not expected:
                raise ValueError("pixel format and channel layout disagree")
            if expected is ChannelLayout.GRAY and self.color_space not in {
                ColorSpace.GRAYSCALE,
                ColorSpace.UNKNOWN,
            }:
                raise ValueError("grayscale formats require grayscale or unknown color space")
            if expected is not ChannelLayout.GRAY and self.color_space not in _RGB_COLOR_SPACES:
                raise ValueError("RGB formats require RGB-compatible or unknown color space")
        elif (
            self.channel_layout is not ChannelLayout.YUV420
            or self.color_space not in _YUV_COLOR_SPACES
        ):
            raise ValueError("YUV formats require YUV420 layout and a BT.601/709/2020 color space")
        return self