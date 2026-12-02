"""Dependency-free media pipeline metadata and decoder interfaces."""

from __future__ import annotations

from enum import Enum
from hashlib import sha256
from typing import Protocol

from pydantic import Field, field_validator, model_validator

from drone3d.contracts import (
    ImageFrameMetadata,
    PixelFormat,
    TimestampAssociation,
)
from drone3d.contracts.base import ContractModel

from .models import ObservationKind
from .payloads import UnsafePayloadPathError
from .reader import (
    DatasetObservation,
    DatasetReader,
    IntegrityFailureError,
    InvalidReaderQueryError,
    MissingPayloadError,
)


class MediaProcessingStatus(str, Enum):
    SOURCE_VERIFIED = "source_verified"
    SUCCEEDED = "succeeded"
    NOT_IMPLEMENTED = "not_implemented"
    NOT_AVAILABLE = "not_available"
    FAILED = "failed"


class MediaProcessingErrorCode(str, Enum):
    DECODER_UNAVAILABLE = "decoder_unavailable"
    UNSUPPORTED_MEDIA_TYPE = "unsupported_media_type"
    UNSUPPORTED_PIXEL_FORMAT = "unsupported_pixel_format"
    UNSUPPORTED_ENCODING = "unsupported_encoding"
    EXIF_ORIENTATION_UNSUPPORTED = "exif_orientation_unsupported"
    DIMENSION_MISMATCH = "dimension_mismatch"
    DECOMPRESSION_BOMB = "decompression_bomb"
    PAYLOAD_TOO_LARGE = "payload_too_large"
    PIXEL_LIMIT_EXCEEDED = "pixel_limit_exceeded"
    DECODED_MEMORY_LIMIT_EXCEEDED = "decoded_memory_limit_exceeded"
    MISSING_PAYLOAD = "missing_payload"
    INTEGRITY_FAILURE = "integrity_failure"
    DECODE_FAILURE = "decode_failure"


class MediaPipelineError(Exception):
    """Base error for invalid media references or processing requests."""


class MediaDecoderError(Exception):
    """Expected, user-visible failure raised by a concrete decoder adapter."""

    def __init__(self, code: MediaProcessingErrorCode, message: str):
        super().__init__(message)
        self.code = code


class UnsupportedMediaTypeError(MediaPipelineError):
    """The observation is not a supported image frame."""


class MediaPayloadTooLargeError(MediaPipelineError):
    """A source payload exceeds the configured per-payload limit."""


class MediaMissingPayloadError(MediaPipelineError):
    """The source image has no available payload."""


class MediaIntegrityError(MediaPipelineError):
    """The source payload failed storage path, size, or SHA-256 verification."""


class MediaProcessingErrorInfo(ContractModel):
    code: MediaProcessingErrorCode
    message: str = Field(min_length=1)


class MediaPipelineConfig(ContractModel):
    """Resource and format limits for dependency-backed decoder adapters."""

    maximum_source_payload_bytes: int = Field(default=512 * 1024 * 1024, gt=0)
    maximum_image_pixels: int = Field(default=40_000_000, gt=0)
    maximum_decoded_bytes: int = Field(default=128 * 1024 * 1024, gt=0)
    allowed_pixel_formats: tuple[PixelFormat, ...] = tuple(PixelFormat)

    @field_validator("allowed_pixel_formats")
    @classmethod
    def require_unique_formats(
        cls, value: tuple[PixelFormat, ...]
    ) -> tuple[PixelFormat, ...]:
        if not value or len(set(value)) != len(value):
            raise ValueError("allowed_pixel_formats must be nonempty and unique")
        return value


class MediaSourceReference(ContractModel):
    """Immutable identity, timestamp, and payload hash for an original image."""

    dataset_id: str = Field(min_length=1)
    observation_kind: ObservationKind
    observation_id: str = Field(min_length=1)
    source_path: str = Field(min_length=1)
    source_payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_timestamp: TimestampAssociation
    image_metadata: ImageFrameMetadata

    @model_validator(mode="after")
    def validate_image_identity(self) -> "MediaSourceReference":
        if self.observation_kind is not ObservationKind.IMAGE_FRAME:
            raise ValueError("media source must reference an image_frame observation")
        if self.observation_id != self.image_metadata.frame_id:
            raise ValueError("source observation ID must match image frame ID")
        return self


class MediaInspectionResult(ContractModel):
    source: MediaSourceReference
    status: MediaProcessingStatus
    pixels_decoded: bool = False

    @model_validator(mode="after")
    def inspection_does_not_claim_decode(self) -> "MediaInspectionResult":
        if self.status is not MediaProcessingStatus.SOURCE_VERIFIED:
            raise ValueError("inspection results must have source_verified status")
        if self.pixels_decoded:
            raise ValueError("metadata inspection does not decode image pixels")
        return self


class MediaDerivedOutput(ContractModel):
    """Metadata for a derived output; it is not written into the source dataset."""

    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    media_type: str = Field(min_length=1)
    size_bytes: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    pixel_format: PixelFormat
    source_payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    decoder_name: str = Field(min_length=1)
    decoder_version: str = Field(min_length=1)
    source_format: str = Field(min_length=1)
    color_space: str
    exif_orientation: int = Field(ge=1, le=8)
    orientation_policy: str = Field(min_length=1)
    preserved_source_metadata: dict[str, str] = Field(default_factory=dict)


class MediaProcessingResult(ContractModel):
    source: MediaSourceReference
    status: MediaProcessingStatus
    pixels_decoded: bool = False
    decoder_name: str | None = None
    decoder_version: str | None = None
    derived_outputs: tuple[MediaDerivedOutput, ...] = ()
    errors: tuple[MediaProcessingErrorInfo, ...] = ()

    @model_validator(mode="after")
    def validate_processing_claims(self) -> "MediaProcessingResult":
        if self.status is MediaProcessingStatus.SUCCEEDED:
            if not self.pixels_decoded or not self.decoder_name or not self.decoder_version:
                raise ValueError("successful decoding requires pixels and decoder identity")
        elif self.pixels_decoded or self.derived_outputs or self.decoder_name or self.decoder_version:
            raise ValueError("non-successful processing cannot claim decoded or derived output")
        if self.status in {
            MediaProcessingStatus.NOT_IMPLEMENTED,
            MediaProcessingStatus.NOT_AVAILABLE,
            MediaProcessingStatus.FAILED,
        } and not self.errors:
            raise ValueError("non-successful processing requires explicit error details")
        if self.status is MediaProcessingStatus.NOT_IMPLEMENTED and any(
            item.code is not MediaProcessingErrorCode.DECODER_UNAVAILABLE
            for item in self.errors
        ):
            raise ValueError("not_implemented results must identify the unavailable decoder")
        for output in self.derived_outputs:
            if output.width != self.source.image_metadata.resolution.width:
                raise ValueError("derived output width must match declared source dimensions")
            if output.height != self.source.image_metadata.resolution.height:
                raise ValueError("derived output height must match declared source dimensions")
            if output.source_payload_sha256 != self.source.source_payload_sha256:
                raise ValueError("derived output must retain its source payload hash")
            if (
                output.decoder_name != self.decoder_name
                or output.decoder_version != self.decoder_version
            ):
                raise ValueError("derived output decoder identity must match its result")
        return self


class DecodedImage(ContractModel):
    """Pixel data returned by a future real decoder implementation."""

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    pixel_format: PixelFormat
    pixels: bytes = Field(min_length=1)
    source_format: str = Field(min_length=1)
    color_space: str
    exif_orientation: int = Field(ge=1, le=8)
    orientation_policy: str = Field(min_length=1)
    preserved_source_metadata: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_pixel_buffer_size(self) -> "DecodedImage":
        channels = {
            PixelFormat.MONO8: 1,
            PixelFormat.RGB8: 3,
        }.get(self.pixel_format)
        if channels is None:
            raise ValueError(f"decoded pixel format is unsupported: {self.pixel_format.value}")
        expected = self.width * self.height * channels
        if len(self.pixels) != expected:
            raise ValueError(
                f"pixel buffer has {len(self.pixels)} bytes; expected {expected}"
            )
        return self


class ImageDecoder(Protocol):
    """Structural interface implemented by a separately approved decoder.

    Implementations should wrap expected codec/format failures in
    :class:`MediaDecoderError`; unexpected programming errors remain visible.
    """

    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...

    @property
    def supported_pixel_formats(self) -> frozenset[PixelFormat]: ...

    def decode(self, payload: bytes, metadata: ImageFrameMetadata) -> DecodedImage: ...


class MediaPipeline:
    """Read-only bridge from DatasetReader image observations to decoder plugins.

    No decoder is bundled. Source bytes are read only after their cataloged
    content hash and size are verified by DatasetReader.
    """

    def __init__(
        self,
        reader: DatasetReader,
        *,
        config: MediaPipelineConfig | None = None,
        decoder: ImageDecoder | None = None,
    ) -> None:
        self._reader = reader
        self.config = config or MediaPipelineConfig()
        self._decoder = decoder
        decoder_config = getattr(decoder, "config", self.config)
        if decoder is not None and decoder_config != self.config:
            raise ValueError("pipeline and decoder configurations must match")

    @staticmethod
    def _source_reference(observation: DatasetObservation) -> MediaSourceReference:
        if observation.kind is not ObservationKind.IMAGE_FRAME or not isinstance(
            observation.record, ImageFrameMetadata
        ):
            raise UnsupportedMediaTypeError(
                f"media pipeline requires image_frame, got {observation.kind.value}"
            )
        if observation.payload is None:
            raise MediaMissingPayloadError(
                f"image observation has no payload reference: {observation.observation_id}"
            )
        return MediaSourceReference(
            dataset_id=observation.dataset_id,
            observation_kind=observation.kind,
            observation_id=observation.observation_id,
            source_path=observation.payload.source_path,
            source_payload_sha256=observation.payload.sha256,
            source_timestamp=observation.record.capture_timestamp,
            image_metadata=observation.record,
        )

    def _read_verified_source(
        self, observation: DatasetObservation
    ) -> tuple[MediaSourceReference, bytes]:
        source = self._source_reference(observation)
        if source.dataset_id != self._reader.dataset_id:
            raise MediaPipelineError("image observation belongs to a different dataset")
        if source.image_metadata.pixel_format not in self.config.allowed_pixel_formats:
            raise UnsupportedMediaTypeError(
                f"pixel format is not allowed by this pipeline: "
                f"{source.image_metadata.pixel_format.value}"
            )
        try:
            path = self._reader._store.payload_store.blob_path(
                source.dataset_id, source.source_payload_sha256
            )
            size_bytes = path.stat().st_size
        except FileNotFoundError as error:
            raise MediaMissingPayloadError(
                f"image payload file is missing: {source.source_payload_sha256}"
            ) from error
        except (OSError, UnsafePayloadPathError) as error:
            raise MediaIntegrityError(f"image payload path is unsafe: {error}") from error
        if size_bytes > self.config.maximum_source_payload_bytes:
            raise MediaPayloadTooLargeError(
                f"source payload is {size_bytes} bytes; configured maximum is "
                f"{self.config.maximum_source_payload_bytes}"
            )
        try:
            payload = self._reader.read_payload(observation)
        except MissingPayloadError as error:
            raise MediaMissingPayloadError(str(error)) from error
        except (IntegrityFailureError, InvalidReaderQueryError) as error:
            raise MediaIntegrityError(str(error)) from error
        return source, payload

    def inspect_image(self, observation: DatasetObservation) -> MediaInspectionResult:
        """Verify and describe an image reference without decoding its pixels."""
        source, _payload = self._read_verified_source(observation)
        return MediaInspectionResult(
            source=source,
            status=MediaProcessingStatus.SOURCE_VERIFIED,
            pixels_decoded=False,
        )

    def process_image(self, observation: DatasetObservation) -> MediaProcessingResult:
        """Run an installed decoder, or explicitly report that decoding is unavailable."""
        source, payload = self._read_verified_source(observation)
        if self._decoder is None:
            return MediaProcessingResult(
                source=source,
                status=MediaProcessingStatus.NOT_IMPLEMENTED,
                errors=(
                    MediaProcessingErrorInfo(
                        code=MediaProcessingErrorCode.DECODER_UNAVAILABLE,
                        message="No image decoder is installed or configured; pixels were not decoded.",
                    ),
                ),
            )
        if source.image_metadata.pixel_format not in self._decoder.supported_pixel_formats:
            return MediaProcessingResult(
                source=source,
                status=MediaProcessingStatus.NOT_AVAILABLE,
                errors=(
                    MediaProcessingErrorInfo(
                        code=MediaProcessingErrorCode.UNSUPPORTED_PIXEL_FORMAT,
                        message=(
                            f"Decoder {self._decoder.name} does not support "
                            f"{source.image_metadata.pixel_format.value}."
                        ),
                    ),
                ),
            )
        try:
            decoded = self._decoder.decode(payload, source.image_metadata)
            if not isinstance(decoded, DecodedImage):
                raise MediaDecoderError(
                    MediaProcessingErrorCode.DECODE_FAILURE,
                    "decoder must return a validated DecodedImage",
                )
            if (
                decoded.width != source.image_metadata.resolution.width
                or decoded.height != source.image_metadata.resolution.height
            ):
                raise MediaDecoderError(
                    MediaProcessingErrorCode.DIMENSION_MISMATCH,
                    "decoded dimensions do not match declared image metadata",
                )
            pixels = decoded.width * decoded.height
            if pixels > self.config.maximum_image_pixels:
                raise MediaDecoderError(
                    MediaProcessingErrorCode.PIXEL_LIMIT_EXCEEDED,
                    "decoded image exceeds the configured pixel-count limit",
                )
            metadata_bytes = sum(
                len(key.encode("utf-8")) + len(value.encode("utf-8"))
                for key, value in decoded.preserved_source_metadata.items()
            )
            estimated_peak_bytes = len(decoded.pixels) * 2 + metadata_bytes
            if estimated_peak_bytes > self.config.maximum_decoded_bytes:
                raise MediaDecoderError(
                    MediaProcessingErrorCode.DECODED_MEMORY_LIMIT_EXCEEDED,
                    "decoded image exceeds the configured decoded-memory limit",
                )
        except MediaDecoderError as error:
            return MediaProcessingResult(
                source=source,
                status=(
                    MediaProcessingStatus.NOT_AVAILABLE
                    if error.code is MediaProcessingErrorCode.DECODER_UNAVAILABLE
                    else MediaProcessingStatus.FAILED
                ),
                errors=(
                    MediaProcessingErrorInfo(
                        code=error.code,
                        message=f"{self._decoder.name} failed to decode source: {error}",
                    ),
                ),
            )
        derived = MediaDerivedOutput(
            sha256=sha256(decoded.pixels).hexdigest(),
            media_type=f"application/x-drone3d-{decoded.pixel_format.value}",
            size_bytes=len(decoded.pixels),
            width=decoded.width,
            height=decoded.height,
            pixel_format=decoded.pixel_format,
            source_payload_sha256=source.source_payload_sha256,
            decoder_name=self._decoder.name,
            decoder_version=self._decoder.version,
            source_format=decoded.source_format,
            color_space=decoded.color_space,
            exif_orientation=decoded.exif_orientation,
            orientation_policy=decoded.orientation_policy,
            preserved_source_metadata=decoded.preserved_source_metadata,
        )
        return MediaProcessingResult(
            source=source,
            status=MediaProcessingStatus.SUCCEEDED,
            pixels_decoded=True,
            decoder_name=self._decoder.name,
            decoder_version=self._decoder.version,
            derived_outputs=(derived,),
        )
