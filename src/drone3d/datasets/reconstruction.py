"""Dependency-free reconstruction preflight and explicit algorithm boundary."""

from __future__ import annotations

from typing import Protocol
from importlib.metadata import PackageNotFoundError

from drone3d.contracts.calibration import CameraCalibration, DistortionModel
from drone3d.contracts.image import PixelFormat
from drone3d.contracts.reconstruction import (
    ReconstructionFailureReason,
    ReconstructionImageSource,
    ReconstructionInputSelection,
    ReconstructionIssue,
    ReconstructionPreflightResult,
    ReconstructionPreflightStatus,
    ReconstructionRunResult,
    ReconstructionStatus,
    SelectedImagePair,
)

from .media import ImageDecoder, MediaDecoderError, MediaProcessingErrorCode
from .models import ObservationKind
from .reader import (
    DatasetReader,
    IntegrityFailureError,
    InvalidReaderQueryError,
    MissingPayloadError,
)


class ReconstructionAlgorithm(Protocol):
    """Algorithm adapter contract. No implementation is bundled here."""

    algorithm_id: str
    algorithm_version: str | None

    def run(self, pair: SelectedImagePair) -> ReconstructionRunResult: ...


class NotImplementedReconstructionAlgorithm:
    """Explicit terminal result returned whenever no algorithm is configured."""

    algorithm_id = "unconfigured"
    algorithm_version = None

    def run(self, pair: SelectedImagePair) -> ReconstructionRunResult:
        sources = (
            (pair.first, pair.second)
            if isinstance(pair, SelectedImagePair)
            else ()
        )
        return ReconstructionRunResult(
            dataset_id=pair.first.dataset_id,
            selection=ReconstructionInputSelection(
                dataset_id=pair.first.dataset_id,
                image_observation_ids=(pair.first.observation_id, pair.second.observation_id),
                calibration_observation_id=pair.calibration_observation_id,
            ),
            status=ReconstructionStatus.NOT_IMPLEMENTED,
            sources=sources,
            selected_pair=pair if isinstance(pair, SelectedImagePair) else None,
            algorithm_id=self.algorithm_id,
            algorithm_version=self.algorithm_version,
            issues=(
                ReconstructionIssue(
                    reason=ReconstructionFailureReason.ALGORITHM_NOT_CONFIGURED,
                    message="No reconstruction algorithm is configured for this run.",
                ),
            ),
        )


class ReconstructionPreflight:
    """Validate reader-backed reconstruction inputs without adding CV dependencies."""

    def __init__(
        self,
        reader: DatasetReader,
        *,
        decoder: ImageDecoder | None = None,
    ) -> None:
        self.reader = reader
        self.decoder = decoder

    @staticmethod
    def _issue(
        reason: ReconstructionFailureReason,
        message: str,
        observation_id: str | None = None,
    ) -> ReconstructionIssue:
        return ReconstructionIssue(
            reason=reason,
            message=message,
            observation_id=observation_id,
        )

    def run(self, selection: ReconstructionInputSelection) -> ReconstructionPreflightResult:
        issues: list[ReconstructionIssue] = []
        sources: list[ReconstructionImageSource] = []

        observations = []
        for observation_id in selection.image_observation_ids:
            try:
                observation = self.reader.get_observation(
                    ObservationKind.IMAGE_FRAME,
                    observation_id,
                )
            except InvalidReaderQueryError:
                issues.append(
                    self._issue(
                        ReconstructionFailureReason.MISSING_IMAGE,
                        f"Required image observation is missing: {observation_id}",
                        observation_id,
                    )
                )
                continue
            if observation.payload is None:
                issues.append(
                    self._issue(
                        ReconstructionFailureReason.MISSING_IMAGE,
                        f"Image observation has no payload reference: {observation_id}",
                        observation_id,
                    )
                )
                continue

            try:
                payload = self.reader.read_payload(observation)
            except MissingPayloadError:
                issues.append(
                    self._issue(
                        ReconstructionFailureReason.INVALID_SOURCE_REFERENCE,
                        f"Image payload is missing: {observation_id}",
                        observation_id,
                    )
                )
                continue
            except IntegrityFailureError:
                issues.append(
                    self._issue(
                        ReconstructionFailureReason.SOURCE_INTEGRITY_FAILURE,
                        f"Image payload failed integrity verification: {observation_id}",
                        observation_id,
                    )
                )
                continue

            metadata = observation.record
            if not hasattr(metadata, "resolution"):
                issues.append(
                    self._issue(
                        ReconstructionFailureReason.INVALID_SOURCE_REFERENCE,
                        f"Observation is not a valid image frame: {observation_id}",
                        observation_id,
                    )
                )
                continue

            if metadata.pixel_format not in (PixelFormat.RGB8, PixelFormat.MONO8):
                issues.append(
                    self._issue(
                        ReconstructionFailureReason.UNSUPPORTED_IMAGE_FORMAT,
                        f"Pixel format is unsupported by reconstruction: {metadata.pixel_format.value}",
                        observation_id,
                    )
                )

            if self.decoder is not None:
                if metadata.pixel_format not in self.decoder.supported_pixel_formats:
                    issues.append(
                        self._issue(
                            ReconstructionFailureReason.UNSUPPORTED_IMAGE_FORMAT,
                            f"Decoder does not support pixel format: {metadata.pixel_format.value}",
                            observation_id,
                        )
                    )
                else:
                    try:
                        decoded = self.decoder.decode(payload, metadata)
                        if (
                            decoded.width != metadata.resolution.width
                            or decoded.height != metadata.resolution.height
                        ):
                            issues.append(
                                self._issue(
                                    ReconstructionFailureReason.DIMENSION_MISMATCH,
                                    f"Decoded dimensions do not match metadata: {observation_id}",
                                    observation_id,
                                )
                            )
                    except MediaDecoderError as error:
                        reason = (
                            ReconstructionFailureReason.UNSUPPORTED_IMAGE_FORMAT
                            if error.code
                            in {
                                MediaProcessingErrorCode.UNSUPPORTED_MEDIA_TYPE,
                                MediaProcessingErrorCode.UNSUPPORTED_PIXEL_FORMAT,
                                MediaProcessingErrorCode.UNSUPPORTED_ENCODING,
                                MediaProcessingErrorCode.DECODER_UNAVAILABLE,
                            }
                            else ReconstructionFailureReason.DECODE_FAILURE
                            if error.code is MediaProcessingErrorCode.DECODE_FAILURE
                            else ReconstructionFailureReason.INVALID_SOURCE_REFERENCE
                        )
                        issues.append(self._issue(reason, str(error), observation_id))

            observations.append(observation)
            sources.append(
                ReconstructionImageSource(
                    dataset_id=self.reader.dataset_id,
                    observation_kind="image_frame",
                    observation_id=observation.observation_id,
                    source_path=observation.payload.source_path,
                    payload_sha256=observation.payload.sha256,
                    metadata=metadata,
                )
            )

        if len(sources) != 2:
            terminal_reasons = {
                ReconstructionFailureReason.SOURCE_INTEGRITY_FAILURE,
                ReconstructionFailureReason.DECODE_FAILURE,
                ReconstructionFailureReason.INVALID_SOURCE_REFERENCE,
            }
            status = (
                ReconstructionPreflightStatus.FAILED
                if any(issue.reason in terminal_reasons for issue in issues)
                else ReconstructionPreflightStatus.INSUFFICIENT_DATA
            )
            return ReconstructionPreflightResult(
                status=status,
                selection=selection,
                sources=tuple(sources),
                issues=tuple(issues),
            )

        first, second = sources
        if first.metadata.camera_id != second.metadata.camera_id:
            issues.append(
                self._issue(
                    ReconstructionFailureReason.DIMENSION_MISMATCH,
                    "Selected images use different cameras.",
                )
            )
        if first.metadata.resolution != second.metadata.resolution:
            issues.append(
                self._issue(
                    ReconstructionFailureReason.DIMENSION_MISMATCH,
                    "Selected images have different resolutions.",
                )
            )

        first_time = first.metadata.capture_timestamp.source_timestamp
        second_time = second.metadata.capture_timestamp.source_timestamp
        if (first_time.clock_domain, first_time.clock_id) != (
            second_time.clock_domain,
            second_time.clock_id,
        ):
            issues.append(
                self._issue(
                    ReconstructionFailureReason.INCOMPATIBLE_TIMELINE,
                    "Selected images do not share a source clock timeline.",
                )
            )
        elif first_time.value_ns >= second_time.value_ns:
            issues.append(
                self._issue(
                    ReconstructionFailureReason.INSUFFICIENT_IMAGES,
                    "Selected image timestamps must be chronologically distinct.",
                )
            )

        calibration = self._resolve_calibration(selection, first.metadata.camera_id)
        if isinstance(calibration, ReconstructionIssue):
            issues.append(calibration)
            calibration = None
        elif (
            calibration is not None
            and calibration.resolution != first.metadata.resolution
        ):
            issues.append(
                self._issue(
                    ReconstructionFailureReason.INVALID_INTRINSICS,
                    "Calibration resolution does not match the selected images.",
                    selection.calibration_observation_id,
                )
            )
            calibration = None
        elif calibration is not None and calibration.camera_id != first.metadata.camera_id:
            issues.append(
                self._issue(
                    ReconstructionFailureReason.INVALID_CALIBRATION,
                    "Calibration camera_id does not match the selected images.",
                    calibration.calibration_id,
                )
            )
            calibration = None
        elif calibration is not None and calibration.distortion.model not in {
            DistortionModel.NONE,
            DistortionModel.BROWN_CONRADY,
        }:
            issues.append(
                self._issue(
                    ReconstructionFailureReason.UNSUPPORTED_DISTORTION,
                    f"Distortion model is unsupported: {calibration.distortion.model.value}",
                    calibration.calibration_id,
                )
            )
            calibration = None

        if calibration is not None:
            try:
                pair = SelectedImagePair(
                    first=first,
                    second=second,
                    calibration_observation_id=calibration.calibration_id,
                    calibration=calibration,
                )
            except ValueError as error:
                issues.append(
                    self._issue(
                        ReconstructionFailureReason.INCOMPATIBLE_TIMELINE,
                        str(error),
                    )
                )
                pair = None
        else:
            pair = None

        if issues:
            status = ReconstructionPreflightStatus.FAILED
            pair = None
        else:
            status = ReconstructionPreflightStatus.READY

        return ReconstructionPreflightResult(
            status=status,
            selection=selection,
            sources=tuple(sources),
            selected_pair=pair,
            issues=tuple(issues),
        )

    def _resolve_calibration(
        self,
        selection: ReconstructionInputSelection,
        camera_id: str,
    ) -> CameraCalibration | ReconstructionIssue:
        if selection.calibration_observation_id is not None:
            try:
                observation = self.reader.get_observation(
                    ObservationKind.CAMERA_CALIBRATION,
                    selection.calibration_observation_id,
                )
            except InvalidReaderQueryError:
                return self._issue(
                    ReconstructionFailureReason.MISSING_CALIBRATION,
                    f"Requested calibration is missing: {selection.calibration_observation_id}",
                    selection.calibration_observation_id,
                )
            if not isinstance(observation.record, CameraCalibration):
                return self._issue(
                    ReconstructionFailureReason.INVALID_CALIBRATION,
                    "Requested observation is not a camera calibration.",
                    selection.calibration_observation_id,
                )
            return observation.record

        calibrations = tuple(
            item.record
            for item in self.reader.iter_observations(
                ObservationKind.CAMERA_CALIBRATION
            )
            if isinstance(item.record, CameraCalibration)
            and item.record.camera_id == camera_id
        )
        if not calibrations:
            return self._issue(
                ReconstructionFailureReason.MISSING_CALIBRATION,
                f"No calibration is available for camera: {camera_id}",
            )
        if len(calibrations) != 1:
            return self._issue(
                ReconstructionFailureReason.INVALID_CALIBRATION,
                f"Camera {camera_id} has multiple calibrations; select one explicitly.",
            )
        return calibrations[0]


class ReconstructionService:
    """Preflight plus terminal run status orchestration."""

    def __init__(
        self,
        reader: DatasetReader,
        *,
        decoder: ImageDecoder | None = None,
        algorithm: ReconstructionAlgorithm | None = None,
        artifact_root: object | None = None,
    ) -> None:
        self.preflight = ReconstructionPreflight(reader, decoder=decoder)
        if algorithm is not None:
            self.algorithm = algorithm
        else:
            try:
                from .sfm import SfmAlgorithm
                self.algorithm = SfmAlgorithm(
                    reader,
                    decoder,
                    artifact_root=artifact_root,
                )
            except (ImportError, RuntimeError, PackageNotFoundError):
                self.algorithm = NotImplementedReconstructionAlgorithm()

    def run(
        self,
        selection: ReconstructionInputSelection,
    ) -> tuple[ReconstructionPreflightResult, ReconstructionRunResult]:
        preflight = self.preflight.run(selection)
        if preflight.status is not ReconstructionPreflightStatus.READY:
            unavailable_reasons = {
                ReconstructionFailureReason.UNSUPPORTED_IMAGE_FORMAT,
                ReconstructionFailureReason.UNSUPPORTED_DISTORTION,
                ReconstructionFailureReason.MISSING_CALIBRATION,
                ReconstructionFailureReason.INVALID_CALIBRATION,
                ReconstructionFailureReason.INVALID_INTRINSICS,
            }
            terminal_reasons = {
                ReconstructionFailureReason.SOURCE_INTEGRITY_FAILURE,
                ReconstructionFailureReason.DECODE_FAILURE,
                ReconstructionFailureReason.INVALID_SOURCE_REFERENCE,
            }
            status = (
                ReconstructionStatus.FAILED
                if any(issue.reason in terminal_reasons for issue in preflight.issues)
                else ReconstructionStatus.NOT_AVAILABLE
                if any(issue.reason in unavailable_reasons for issue in preflight.issues)
                else ReconstructionStatus.INSUFFICIENT_DATA
                if preflight.status is ReconstructionPreflightStatus.INSUFFICIENT_DATA
                else ReconstructionStatus.FAILED
            )
            return preflight, ReconstructionRunResult(
                dataset_id=selection.dataset_id,
                selection=selection,
                status=status,
                sources=preflight.sources,
                algorithm_id=getattr(self.algorithm, "algorithm_id", "unconfigured"),
                algorithm_version=getattr(self.algorithm, "algorithm_version", None),
                issues=preflight.issues
                or (
                    ReconstructionIssue(
                        reason=ReconstructionFailureReason.INSUFFICIENT_IMAGES,
                        message="Reconstruction preflight did not produce a selected image pair.",
                    ),
                ),
            )

        pair = preflight.selected_pair
        if pair is None:
            raise RuntimeError("ready reconstruction preflight has no selected pair")
        result = self.algorithm.run(pair)
        if result.status is ReconstructionStatus.SUCCEEDED and isinstance(
            self.algorithm, NotImplementedReconstructionAlgorithm
        ):
            raise RuntimeError("unconfigured reconstruction algorithm cannot succeed")
        return preflight, result
