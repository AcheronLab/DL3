"""Optional, bounded still-image decoding using the Pillow extra."""

from __future__ import annotations

import base64
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from io import BytesIO
import json
import warnings

from drone3d.contracts import ColorSpace, ImageFrameMetadata, PixelFormat

from .media import (
    DecodedImage,
    MediaDecoderError,
    MediaPipelineConfig,
    MediaProcessingErrorCode,
)


_SUPPORTED_FORMATS = frozenset({"JPEG", "PNG"})
_SUPPORTED_PIXEL_FORMATS = frozenset({PixelFormat.MONO8, PixelFormat.RGB8})
_MODE_FOR_PIXEL_FORMAT = {
    PixelFormat.MONO8: "L",
    PixelFormat.RGB8: "RGB",
}
_ORIENTATION_TAG = 274


def _json_safe_metadata(value: object) -> object:
    if isinstance(value, bytes):
        return {"base64": base64.b64encode(value).decode("ascii")}
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, float):
        if value != value or value in {float("inf"), float("-inf")}:
            raise ValueError("non-finite container metadata is not supported")
        return value
    if isinstance(value, (tuple, list)):
        return [_json_safe_metadata(item) for item in value]
    if isinstance(value, dict):
        return {
            str(key): _json_safe_metadata(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    raise ValueError(f"unsupported container metadata type: {type(value).__name__}")


class PillowImageDecoder:
    """Decode PNG and JPEG RGB8/MONO8 without transforming or resizing pixels.

    Non-identity EXIF orientation is rejected. Embedded metadata values are
    retained as deterministic JSON strings (binary values use base64).
    """

    name = "Pillow"

    def __init__(self, config: MediaPipelineConfig | None = None) -> None:
        self.config = config or MediaPipelineConfig()

    @property
    def version(self) -> str:
        try:
            return version("Pillow")
        except PackageNotFoundError as error:
            raise RuntimeError("Pillow is not installed; install the optional media extra") from error

    @property
    def supported_pixel_formats(self) -> frozenset[PixelFormat]:
        return _SUPPORTED_PIXEL_FORMATS

    def decode(
        self, payload: bytes, metadata: ImageFrameMetadata
    ) -> DecodedImage:
        try:
            from PIL import Image, UnidentifiedImageError
        except ImportError as error:
            raise MediaDecoderError(
                MediaProcessingErrorCode.DECODER_UNAVAILABLE,
                "Pillow is not installed; install the optional media extra.",
            ) from error

        if metadata.pixel_format not in _SUPPORTED_PIXEL_FORMATS:
            raise MediaDecoderError(
                MediaProcessingErrorCode.UNSUPPORTED_PIXEL_FORMAT,
                f"Pillow adapter supports MONO8 and RGB8, not {metadata.pixel_format.value}.",
            )
        if metadata.color_space not in {
            ColorSpace.UNKNOWN,
            ColorSpace.GRAYSCALE,
            ColorSpace.SRGB,
        }:
            raise MediaDecoderError(
                MediaProcessingErrorCode.UNSUPPORTED_PIXEL_FORMAT,
                f"declared color space is not supported without conversion: {metadata.color_space.value}",
            )
        if len(payload) > self.config.maximum_source_payload_bytes:
            raise MediaDecoderError(
                MediaProcessingErrorCode.PAYLOAD_TOO_LARGE,
                "source payload exceeds the configured byte limit.",
            )

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(BytesIO(payload)) as probe:
                    image_format = probe.format
                    width, height = probe.size
                    if image_format not in _SUPPORTED_FORMATS:
                        raise MediaDecoderError(
                            MediaProcessingErrorCode.UNSUPPORTED_ENCODING,
                            f"only PNG and JPEG are supported, received {image_format or 'unknown'}.",
                        )
                    self._validate_dimensions(width, height, metadata)
                    probe.verify()
                with Image.open(BytesIO(payload)) as image:
                    self._validate_dimensions(*image.size, metadata)
                    orientation = self._exif_orientation(image, Image)
                    if orientation != 1:
                        raise MediaDecoderError(
                            MediaProcessingErrorCode.EXIF_ORIENTATION_UNSUPPORTED,
                            f"EXIF orientation {orientation} is non-identity; no implicit rotation is applied.",
                        )
                    expected_mode = _MODE_FOR_PIXEL_FORMAT[metadata.pixel_format]
                    if image.mode != expected_mode:
                        raise MediaDecoderError(
                            MediaProcessingErrorCode.UNSUPPORTED_PIXEL_FORMAT,
                            f"declared {metadata.pixel_format.value} requires encoded Pillow mode "
                            f"{expected_mode}, received {image.mode}.",
                        )
                    preserved_metadata = self._preserve_metadata(image.info)
                    channels = 1 if metadata.pixel_format is PixelFormat.MONO8 else 3
                    pixel_bytes = width * height * channels
                    metadata_bytes = sum(
                        len(key.encode("utf-8")) + len(value.encode("utf-8"))
                        for key, value in preserved_metadata.items()
                    )
                    estimated_peak_bytes = (pixel_bytes * 2) + metadata_bytes
                    if estimated_peak_bytes > self.config.maximum_decoded_bytes:
                        raise MediaDecoderError(
                            MediaProcessingErrorCode.DECODED_MEMORY_LIMIT_EXCEEDED,
                            f"estimated decode memory {estimated_peak_bytes} bytes exceeds "
                            f"the configured limit {self.config.maximum_decoded_bytes}.",
                        )
                    image.load()
                    pixels = image.tobytes()
        except MediaDecoderError:
            raise
        except Image.DecompressionBombError as error:
            raise MediaDecoderError(
                MediaProcessingErrorCode.DECOMPRESSION_BOMB,
                "Pillow rejected the image as a decompression bomb.",
            ) from error
        except Image.DecompressionBombWarning as error:
            raise MediaDecoderError(
                MediaProcessingErrorCode.DECOMPRESSION_BOMB,
                "Pillow warned that the image exceeds its decompression-bomb threshold.",
            ) from error
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
            raise MediaDecoderError(
                MediaProcessingErrorCode.DECODE_FAILURE,
                f"image is corrupt, truncated, or unsupported: {error}",
            ) from error

        return DecodedImage(
            width=width,
            height=height,
            pixel_format=metadata.pixel_format,
            pixels=pixels,
            source_format=image_format.lower(),
            color_space=metadata.color_space.value,
            exif_orientation=orientation,
            orientation_policy="reject_non_identity",
            preserved_source_metadata=preserved_metadata,
        )

    def _validate_dimensions(
        self, width: int, height: int, metadata: ImageFrameMetadata
    ) -> None:
        if width <= 0 or height <= 0:
            raise MediaDecoderError(
                MediaProcessingErrorCode.DECODE_FAILURE,
                "image dimensions must be positive.",
            )
        pixel_count = width * height
        if pixel_count > self.config.maximum_image_pixels:
            raise MediaDecoderError(
                MediaProcessingErrorCode.PIXEL_LIMIT_EXCEEDED,
                f"image has {pixel_count} pixels; configured limit is "
                f"{self.config.maximum_image_pixels}.",
            )
        if (
            width != metadata.resolution.width
            or height != metadata.resolution.height
        ):
            raise MediaDecoderError(
                MediaProcessingErrorCode.DIMENSION_MISMATCH,
                f"encoded dimensions {width}x{height} do not match declared "
                f"{metadata.resolution.width}x{metadata.resolution.height}.",
            )

    @staticmethod
    def _exif_orientation(image, image_module) -> int:
        try:
            orientation = image.getexif().get(_ORIENTATION_TAG, 1)
        except (OSError, SyntaxError, ValueError) as error:
            raise MediaDecoderError(
                MediaProcessingErrorCode.DECODE_FAILURE,
                f"EXIF metadata is malformed: {error}",
            ) from error
        if isinstance(orientation, bool) or not isinstance(orientation, int):
            raise MediaDecoderError(
                MediaProcessingErrorCode.DECODE_FAILURE,
                "EXIF orientation must be an integer from 1 through 8.",
            )
        if orientation not in range(1, 9):
            raise MediaDecoderError(
                MediaProcessingErrorCode.DECODE_FAILURE,
                f"invalid EXIF orientation value: {orientation}.",
            )
        return orientation

    @staticmethod
    def _preserve_metadata(info: dict[str, object]) -> dict[str, str]:
        preserved: dict[str, str] = {}
        try:
            for key, value in sorted(info.items()):
                safe_value = _json_safe_metadata(value)
                preserved[str(key)] = json.dumps(
                    safe_value,
                    ensure_ascii=True,
                    allow_nan=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
        except (TypeError, ValueError) as error:
            raise MediaDecoderError(
                MediaProcessingErrorCode.DECODE_FAILURE,
                f"container metadata could not be preserved: {error}",
            ) from error
        return preserved
