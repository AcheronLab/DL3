from io import BytesIO
import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from test_datasets import write_package

from drone3d.contracts import (
    ChannelLayout,
    ClockDomain,
    ColorSpace,
    ImageFrameMetadata,
    ImageResolution,
    PixelFormat,
)
from drone3d.datasets import (
    DatasetReader,
    DatasetStore,
    ObservationKind,
    PillowImageDecoder,
)
from drone3d.datasets.media import (
    MediaDecoderError,
    MediaIntegrityError,
    MediaMissingPayloadError,
    MediaPipeline,
    MediaPipelineConfig,
    MediaPipelineError,
    MediaPayloadTooLargeError,
    MediaProcessingErrorCode,
    MediaProcessingResult,
    MediaProcessingStatus,
    MediaSourceReference,
    UnsupportedMediaTypeError,
)


@pytest.fixture
def imported_image(tmp_path):
    store = DatasetStore(tmp_path / "store")
    store.create_dataset("Media fixture", dataset_id="media-fixture")
    package = tmp_path / "package"
    write_package(package)
    store.import_package("media-fixture", package)
    reader = DatasetReader(store, "media-fixture")
    image = next(reader.iter_observations(ObservationKind.IMAGE_FRAME))
    return store, package, reader, image


def _encoded_image(mode="RGB", size=(2, 2), *, image_format="PNG", exif=None):
    image = Image.new(mode, size)
    if mode == "RGB":
        image.putdata([(10, 20, 30)] * (size[0] * size[1]))
    else:
        image.putdata([73] * (size[0] * size[1]))
    buffer = BytesIO()
    options = {"format": image_format}
    if exif is not None:
        options["exif"] = exif.tobytes()
    image.save(buffer, **options)
    return buffer.getvalue()


def _create_pillow_image(
    tmp_path,
    *,
    mode="RGB",
    size=(2, 2),
    image_format="PNG",
    exif=None,
):
    store = DatasetStore(tmp_path / "store")
    store.create_dataset("Pillow fixture", dataset_id="pillow-fixture")
    package = tmp_path / "package"
    manifest = write_package(package)
    first = manifest.images[0]
    pixel_format = PixelFormat.RGB8 if mode == "RGB" else PixelFormat.MONO8
    metadata = first.metadata.model_copy(
        update={
            "resolution": ImageResolution(width=2, height=2),
            "pixel_format": pixel_format,
            "channel_layout": ChannelLayout.RGB if mode == "RGB" else ChannelLayout.GRAY,
            "color_space": ColorSpace.SRGB if mode == "RGB" else ColorSpace.GRAYSCALE,
        }
    )
    (package / first.payload_path).write_bytes(
        _encoded_image(mode, size, image_format=image_format, exif=exif)
    )
    manifest = manifest.model_copy(
        update={
            "images": (
                first.model_copy(update={"metadata": metadata}),
            )
        }
    )
    (package / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
    source_bytes = (package / first.payload_path).read_bytes()
    store.import_package("pillow-fixture", package)
    reader = DatasetReader(store, "pillow-fixture")
    observation = next(reader.iter_observations(ObservationKind.IMAGE_FRAME))
    return store, package, reader, observation, source_bytes


@pytest.fixture
def pillow_image(tmp_path):
    return _create_pillow_image(tmp_path)


def test_pipeline_config_rejects_invalid_limits_and_duplicate_formats():
    with pytest.raises(ValidationError):
        MediaPipelineConfig(maximum_source_payload_bytes=0)
    with pytest.raises(ValidationError):
        MediaPipelineConfig(allowed_pixel_formats=(PixelFormat.RGB8, PixelFormat.RGB8))
    with pytest.raises(ValidationError):
        MediaPipelineConfig(allowed_pixel_formats=())


def test_source_reference_preserves_identity_metadata_and_timestamp(imported_image):
    store, package, reader, image = imported_image
    before = reader.read_payload(image)
    original_input = (package / image.payload.source_path).read_bytes()
    catalog_before = store.database_path.read_bytes()
    pipeline = MediaPipeline(reader)

    inspected = pipeline.inspect_image(image)

    assert inspected.status is MediaProcessingStatus.SOURCE_VERIFIED
    assert inspected.pixels_decoded is False
    assert inspected.source.dataset_id == image.dataset_id
    assert inspected.source.observation_kind is ObservationKind.IMAGE_FRAME
    assert inspected.source.observation_id == image.observation_id
    assert inspected.source.source_path == image.payload.source_path
    assert inspected.source.source_payload_sha256 == image.payload.sha256
    assert (
        inspected.source.source_timestamp
        == image.record.capture_timestamp
    )
    assert (
        inspected.source.source_timestamp.source_timestamp.clock_id
        == image.record.capture_timestamp.source_timestamp.clock_id
    )
    assert inspected.source.image_metadata == image.record
    assert reader.read_payload(image) == before
    assert (package / image.payload.source_path).read_bytes() == original_input
    assert store.database_path.read_bytes() == catalog_before


def test_no_decoder_returns_not_implemented_without_fabricated_decode(imported_image):
    _store, _package, reader, image = imported_image

    first = MediaPipeline(reader).process_image(image)
    second = MediaPipeline(reader).process_image(image)

    assert first == second
    assert first.status is MediaProcessingStatus.NOT_IMPLEMENTED
    assert first.pixels_decoded is False
    assert first.decoder_name is None
    assert first.derived_outputs == ()
    assert first.errors[0].code is MediaProcessingErrorCode.DECODER_UNAVAILABLE
    assert MediaProcessingResult.model_validate_json(first.model_dump_json()) == first


def test_unsupported_observation_type_is_rejected(imported_image):
    _store, _package, reader, _image = imported_image
    telemetry = next(reader.iter_observations(ObservationKind.TELEMETRY))

    with pytest.raises(UnsupportedMediaTypeError):
        MediaPipeline(reader).process_image(telemetry)


def test_missing_payload_reference_and_payload_file_are_explicit(imported_image):
    store, _package, reader, image = imported_image
    missing_reference = image.__class__(
        dataset_id=image.dataset_id,
        kind=image.kind,
        observation_id=image.observation_id,
        record=image.record,
        payload=None,
    )
    with pytest.raises(MediaPipelineError, match="no payload reference"):
        MediaPipeline(reader).inspect_image(missing_reference)

    path = store.payload_store.blob_path(
        image.dataset_id, image.payload.sha256
    )
    path.unlink()
    with pytest.raises(MediaMissingPayloadError, match="payload file is missing"):
        MediaPipeline(reader).inspect_image(image)


def test_corrupt_payload_is_rejected_and_original_input_is_unchanged(imported_image):
    store, package, reader, image = imported_image
    original_input = (package / image.payload.source_path).read_bytes()
    path = store.payload_store.blob_path(image.dataset_id, image.payload.sha256)
    path.write_bytes(b"corrupted payload")

    with pytest.raises(MediaIntegrityError, match="SHA-256 verification"):
        MediaPipeline(reader).process_image(image)
    assert (package / image.payload.source_path).read_bytes() == original_input
    assert path.read_bytes() == b"corrupted payload"


def test_disallowed_format_and_payload_size_are_rejected(imported_image):
    store, _package, reader, image = imported_image
    format_pipeline = MediaPipeline(
        reader,
        config=MediaPipelineConfig(allowed_pixel_formats=(PixelFormat.MONO8,)),
    )
    with pytest.raises(UnsupportedMediaTypeError, match="pixel format"):
        format_pipeline.inspect_image(image)
    pipeline = MediaPipeline(
        reader,
        config=MediaPipelineConfig(maximum_source_payload_bytes=1),
    )
    with pytest.raises(MediaPayloadTooLargeError, match="configured maximum"):
        pipeline.inspect_image(image)


def test_source_model_rejects_wrong_observation_kind_and_invalid_digest(imported_image):
    _store, _package, _reader, image = imported_image
    with pytest.raises(ValidationError):
        MediaSourceReference(
            dataset_id=image.dataset_id,
            observation_kind=ObservationKind.TELEMETRY,
            observation_id=image.observation_id,
            source_path=image.payload.source_path,
            source_payload_sha256=image.payload.sha256,
            source_timestamp=image.record.capture_timestamp,
            image_metadata=image.record,
        )
    with pytest.raises(ValidationError):
        MediaSourceReference(
            dataset_id=image.dataset_id,
            observation_kind=ObservationKind.IMAGE_FRAME,
            observation_id=image.observation_id,
            source_path=image.payload.source_path,
            source_payload_sha256="not-a-sha256",
            source_timestamp=image.record.capture_timestamp,
            image_metadata=image.record,
        )


def test_declared_image_metadata_contract_remains_strict(imported_image):
    _store, _package, _reader, image = imported_image
    with pytest.raises(ValidationError):
        ImageFrameMetadata.model_validate(
            {
                **image.record.model_dump(mode="python"),
                "unknown_encoding": "invented",
            }
        )
    encoded = json.loads(image.record.model_dump_json())
    del encoded["resolution"]
    with pytest.raises(ValidationError):
        ImageFrameMetadata.model_validate_json(json.dumps(encoded))
    assert image.record.resolution.width > 0
    assert image.record.resolution.height > 0
    assert image.record.capture_timestamp.source_timestamp.clock_domain in ClockDomain


def test_pillow_decodes_real_png_with_exact_rgb_pixels_and_metadata(pillow_image):
    store, package, reader, observation, original = pillow_image
    expected_pixels = bytes((10, 20, 30) * 4)
    config = MediaPipelineConfig()

    result = MediaPipeline(
        reader,
        config=config,
        decoder=PillowImageDecoder(config),
    ).process_image(observation)

    assert result.status is MediaProcessingStatus.SUCCEEDED
    assert result.pixels_decoded is True
    assert result.decoder_name == "Pillow"
    assert result.decoder_version == "13.0.0"
    assert result.derived_outputs[0].sha256 == __import__("hashlib").sha256(expected_pixels).hexdigest()
    assert result.derived_outputs[0].size_bytes == len(expected_pixels)
    assert result.derived_outputs[0].width == 2
    assert result.derived_outputs[0].height == 2
    assert result.derived_outputs[0].pixel_format is PixelFormat.RGB8
    assert result.derived_outputs[0].source_format == "png"
    assert store.database_path.read_bytes()
    assert (package / observation.payload.source_path).read_bytes() == original
    assert reader.read_payload(observation) == original


def test_pillow_decodes_jpeg_and_mono_png_without_channel_guessing(tmp_path):
    _store, _package, _reader, jpeg_observation, _bytes = _create_pillow_image(
        tmp_path / "jpeg",
        image_format="JPEG",
    )
    jpeg_store = DatasetStore(tmp_path / "jpeg" / "store")
    jpeg_reader = DatasetReader(jpeg_store, "pillow-fixture")
    jpeg_observation = next(jpeg_reader.iter_observations(ObservationKind.IMAGE_FRAME))
    jpeg_result = MediaPipeline(
        jpeg_reader, decoder=PillowImageDecoder()
    ).process_image(jpeg_observation)
    assert jpeg_result.status is MediaProcessingStatus.SUCCEEDED
    assert jpeg_result.derived_outputs[0].source_format == "jpeg"

    _store, _package, mono_reader, mono_observation, _bytes = _create_pillow_image(
        tmp_path / "mono",
        mode="L",
    )
    mono_result = MediaPipeline(
        mono_reader, decoder=PillowImageDecoder()
    ).process_image(mono_observation)
    assert mono_result.status is MediaProcessingStatus.SUCCEEDED
    assert mono_result.derived_outputs[0].pixel_format is PixelFormat.MONO8
    assert mono_result.derived_outputs[0].size_bytes == 4


def test_pillow_rejects_non_identity_exif_orientation_and_preserves_identity_metadata(
    tmp_path,
):
    exif = Image.Exif()
    exif[274] = 6
    _store, _package, reader, observation, _bytes = _create_pillow_image(
        tmp_path / "rotated",
        exif=exif,
    )
    result = MediaPipeline(
        reader, decoder=PillowImageDecoder()
    ).process_image(observation)
    assert result.status is MediaProcessingStatus.FAILED
    assert result.errors[0].code is MediaProcessingErrorCode.EXIF_ORIENTATION_UNSUPPORTED

    exif[274] = 1
    exif[270] = "fixture description"
    _store, _package, reader, observation, _bytes = _create_pillow_image(
        tmp_path / "identity",
        exif=exif,
    )
    result = MediaPipeline(
        reader, decoder=PillowImageDecoder()
    ).process_image(observation)
    assert result.status is MediaProcessingStatus.SUCCEEDED
    output = result.derived_outputs[0]
    assert output.exif_orientation == 1
    assert output.orientation_policy == "reject_non_identity"
    assert "exif" in output.preserved_source_metadata


@pytest.mark.parametrize(
    ("config", "expected_code"),
    [
        (
            MediaPipelineConfig(maximum_image_pixels=3),
            MediaProcessingErrorCode.PIXEL_LIMIT_EXCEEDED,
        ),
        (
            MediaPipelineConfig(maximum_decoded_bytes=20),
            MediaProcessingErrorCode.DECODED_MEMORY_LIMIT_EXCEEDED,
        ),
    ],
)
def test_pillow_enforces_pixel_and_decoded_memory_limits(
    pillow_image, config, expected_code
):
    _store, _package, reader, observation, _bytes = pillow_image
    result = MediaPipeline(
        reader,
        config=config,
        decoder=PillowImageDecoder(config),
    ).process_image(observation)
    assert result.status is MediaProcessingStatus.FAILED
    assert result.errors[0].code is expected_code


def test_pillow_reports_corrupt_images_and_metadata_mismatches(pillow_image):
    store, package, reader, observation, original = pillow_image
    path = store.payload_store.blob_path(
        observation.dataset_id, observation.payload.sha256
    )
    # Create a separately cataloged corrupt image to retain payload integrity.
    manifest_path = package / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    corrupt_path = package / "media" / "corrupt.png"
    corrupt_path.write_bytes(b"not an image")
    manifest["images"][0]["payload_path"] = "media/corrupt.png"
    manifest["images"][0]["metadata"]["frame_id"] = "corrupt-frame"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    # Use a fresh catalog so the source identity is not in conflict.
    corrupt_store = DatasetStore(tmp_path := package.parent / "corrupt-store")
    corrupt_store.create_dataset("Corrupt fixture", dataset_id="pillow-fixture")
    corrupt_store.import_package("pillow-fixture", package)
    corrupt_reader = DatasetReader(corrupt_store, "pillow-fixture")
    corrupt_observation = next(
        corrupt_reader.iter_observations(ObservationKind.IMAGE_FRAME)
    )
    corrupt_result = MediaPipeline(
        corrupt_reader, decoder=PillowImageDecoder()
    ).process_image(corrupt_observation)
    assert corrupt_result.status is MediaProcessingStatus.FAILED
    assert corrupt_result.errors[0].code is MediaProcessingErrorCode.DECODE_FAILURE
    assert (package / observation.payload.source_path).read_bytes() == original
    assert path.read_bytes() == original


def test_pillow_rejects_unsupported_channel_modes_and_pixel_formats(pillow_image):
    _store, _package, reader, observation, _bytes = pillow_image
    metadata = observation.record.model_copy(
        update={
            "pixel_format": PixelFormat.RGBA8,
            "channel_layout": ChannelLayout.RGBA,
            "color_space": ColorSpace.SRGB,
        }
    )
    with pytest.raises(MediaDecoderError) as error:
        PillowImageDecoder().decode(
            reader.read_payload(observation),
            metadata,
        )
    assert error.value.code is MediaProcessingErrorCode.UNSUPPORTED_PIXEL_FORMAT
