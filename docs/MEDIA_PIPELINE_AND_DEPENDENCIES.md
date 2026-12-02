# Media Pipeline Architecture and Dependency Readiness

## Environment assessment

The original host and candidate assessment below predates the Pillow
implementation. Pillow 13.0.0 has since been explicitly approved as the
optional `media` extra and added to `pyproject.toml` and `poetry.lock`.

The project requires Python `>=3.12,<3.13`. The active Poetry environment is
Python 3.12.3; the system `python` resolves to Python 3.14.2 and is outside the
project's declared range. Use `poetry run` for project validation and future
media work.

The current locked dependencies include FastAPI, Pydantic, Uvicorn, pytest,
httpx2, and optional Pillow. OpenCV, PyAV, imageio, and NumPy are not installed
in the project environment. The host is Linux x86_64 on an Azure VM, with two visible
CPU cores, 7.8 GiB reported memory (about 3.1 GiB available during inspection),
and 18 GiB free on the workspace filesystem. `ffmpeg`, `ffprobe`, `v4l2-ctl`,
ImageMagick `identify`/`convert`, `nvidia-smi`, and `vainfo` were not found.
JPEG and PNG shared libraries are present, but that does not provide a usable
Python decoder or prove hardware acceleration.

No GPU capability is assumed. The host is a virtualized CPU environment and
the inspected tools do not establish an available GPU/driver stack.

## Dependency candidates

The following are alternatives, not an instruction to install every package.
Wheel sizes below are compressed PyPI Linux x86_64 wheel sizes observed during
this assessment (2026-12-02); installed size and transitive dependencies vary.
They are indicative, not a deployment guarantee.

| Candidate | Purpose and fit | Python 3.12 / native requirements | Approximate footprint and decision |
| --- | --- | --- | --- |
| [Pillow](https://pypi.org/project/Pillow/) | Still-image decoding, basic image metadata, EXIF access, and format conversion. Small, direct API; does not decode video. | A CPython 3.12 manylinux x86_64 wheel is published. It includes native extension code and bundled/optional codec support; source builds can require development headers for codecs. | Pillow 13.0.0 CPython 3.12 Linux wheel observed at about 7.1 MB. **Approved and implemented** as an optional still-image dependency. |
| [opencv-python-headless](https://pypi.org/project/opencv-python-headless/) | Broad image/video operations and computer-vision primitives without GUI components. Much larger than needed for image metadata and can encourage algorithm scope creep. | Published Linux wheel uses the CPython 3.7 stable ABI and is usable on Python 3.12. Native OpenCV binaries; the wheel also depends on NumPy. Headless avoids GUI libraries, not native binaries. | Current x86_64 wheels observed at about 57.7–63.7 MB compressed, before NumPy. **Defer** until an actual computer-vision requirement justifies it. |
| [PyAV](https://pypi.org/project/av/) | Python bindings for FFmpeg containers, streams, timestamps, codecs, and frame extraction; best fit for programmatic video timestamps and frame selection. | Current PyAV documentation requires Python 3.12+ and publishes Linux wheels bundling FFmpeg libraries. Source builds require FFmpeg development files and `pkg-config`. Native bindings and a substantial codec surface add maintenance/security update responsibility. | PyAV 19.0.2 CPython 3.12 Linux wheel observed at about 35.0 MB compressed; installed size is larger because FFmpeg libraries are bundled. **Defer until video ingestion/extraction is in scope.** |
| [FFmpeg / ffprobe](https://ffmpeg.org/ffmpeg.html) | Mature system tools for media inspection, decoding, and batch frame extraction. Useful for reproducible command-line jobs and operational preflight. | External executables and codecs are OS/package-manager specific; no Python ABI dependency. Hardware acceleration depends on the system build, drivers, and device access. | No single footprint is portable: distribution package splits, enabled codecs, and optional libraries vary. **Not present on this host**; defer unless a system dependency is explicitly approved. |

Pillow is the smallest focused first step for still images. For timestamp-aware video extraction, assess PyAV against FFmpeg
command-line extraction using representative recordings before choosing one.
OpenCV should not be added solely to decode images or video. Do not select GPU
variants or claim acceleration without a separately verified host and build.

## Implemented interfaces and Pillow adapter

`drone3d.datasets.media` defines:

- `MediaPipelineConfig`: positive source-payload, image-pixel, and
  decoded-memory limits (defaults 512 MiB, 40 million pixels, and 128 MiB),
  plus a unique allow-list of declared `PixelFormat` values.
- `MediaSourceReference`: dataset/observation identity, original package path,
  source SHA-256, full `TimestampAssociation`, and validated
  `ImageFrameMetadata`.
- `MediaInspectionResult`: explicit `SOURCE_VERIFIED` status. This means the
  source reference was checked and its payload verified; it does **not** mean
  pixels were decoded.
- `MediaProcessingResult`, status/error models, and `MediaDerivedOutput` for
  recording decoder identity/version and a separately identified derived
  pixel-buffer hash. Decoded pixels are not persisted.
- `ImageDecoder` protocol and `DecodedImage` contract, implemented by
  `PillowImageDecoder` in the optional media extra.
- `MediaPipeline.inspect_image()` and `.process_image()` over an existing
  `DatasetReader`.

The pipeline accepts only existing `image_frame` observations. It uses
`DatasetReader.read_payload()` after checking the configured payload-size
limit; the reader checks catalog references, storage containment, byte size,
and SHA-256 before returning bytes. `process_image()` without a decoder returns
`NOT_IMPLEMENTED` with `DECODER_UNAVAILABLE`; it never returns invented pixel
data, dimensions, or a successful decode. Unsupported observation types,
missing payloads, unsafe/integrity failures, and oversized payloads are explicit
errors.

The present reader returns one whole payload as `bytes`, so a verified
inspection temporarily uses memory proportional to that payload, bounded by
`maximum_source_payload_bytes`. The default limit is a guardrail, not a
streaming decoder implementation. Image formats in metadata describe expected
pixel layout; they do not prove that the payload bytes match the declaration.
The installed decoder supports PNG/JPEG encoded with the declared RGB8 or
MONO8 sample layout. It rejects implicit channel/color conversion and
non-identity EXIF orientation, preserves source metadata in result metadata,
and enforces source-byte, pixel-count, and decoded-memory bounds. Corrupt,
truncated, unsupported, or dimension-inconsistent images return explicit
decoder errors. It never resizes, normalizes, rotates, or rewrites source files.

## Original and derived data boundary

The reader is read-only. Source dataset catalog records and content-addressed
payloads are never rewritten by this media layer. Every result retains the
original image observation ID, payload hash, source path, image metadata, and
original timestamp association including clock domain, clock ID, semantics,
and any declared alignment.

Derived output records are separate metadata with their own digest, dimensions,
pixel format, decoder name/version, and source hash. The current pipeline
describes the decoded pixel buffer and saves its metadata in application
processing history; it does not persist the decoded bytes. Source files and
catalog records are not overwritten. Any future derived-file persistence must
use an explicitly separate output location/catalog.

There is no video observation/import contract in the current dataset catalog.
Video file discovery, stream metadata, frame timestamping/extraction, and
mapping extracted frames into `ImageFrameMetadata` remain **not implemented**.
The local application exposes verified image previews and persists processing
metadata in a separate application-state SQLite file; neither changes dataset
catalog records or source bytes.

## Next-phase dependency and installation plan

Pillow 13.0.0 has been approved and is declared as `media = ["pillow (==13.0.0)"]`
in `[project.optional-dependencies]`. Recreate that environment with
`poetry install --with dev --extras media`. The original dataset and output
boundaries remain unchanged. No other image/video/AI package is approved by
this media decision.

1. Maintain offline tests for supported/unsupported encodings,
   truncated/corrupt files, metadata mismatch, payload immutability, and
   deterministic derived metadata; verify the exact Python 3.12/Linux wheel in
   CI.
2. Handle video as a separate approval: compare PyAV with a pinned FFmpeg
   executable on representative container/codec samples, preserve presentation
   timestamps/time bases, and test deterministic extraction. Do not add OpenCV
   unless a distinct computer-vision feature needs it.
3. Assess hardware acceleration only in a target deployment with verified
   devices, drivers, codecs, and supported builds. The present host inspection
   does not justify a GPU dependency.

Video dependencies, system binaries, and hardware acceleration still require
separate approval and target-host verification.
