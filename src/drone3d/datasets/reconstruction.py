"""Dependency-free reconstruction preflight and explicit algorithm boundary."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol
from importlib.metadata import PackageNotFoundError

from drone3d.contracts.calibration import CameraCalibration, DistortionModel
from drone3d.contracts.image import PixelFormat
from drone3d.contracts.primitives import ScaleStatus
from drone3d.contracts.reconstruction import (
    ReconstructionFailureReason,
    ReconstructionArtifactKind,
    ReconstructionImageSource,
    ReconstructionInputSelection,
    ReconstructionInputCollection,
    ReconstructionObservationReference,
    ReconstructionGeometryRepresentation,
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


@dataclass(frozen=True)
class ReconstructionAdapterIdentity:
    adapter_id: str
    name: str
    version: str | None = None


@dataclass(frozen=True)
class ReconstructionAdapterCapabilities:
    supports_calibration: bool = True
    supports_sparse_geometry: bool = False
    supports_dense_geometry: bool = False
    supports_depth_maps: bool = False
    supports_camera_poses: bool = False
    supports_multiple_images: bool = False
    geometry_representations: tuple[ReconstructionGeometryRepresentation, ...] = ()
    output_artifact_kinds: tuple[ReconstructionArtifactKind, ...] = ()
    supported_scale_statuses: tuple[ScaleStatus, ...] = ()
    required_observation_types: tuple[str, ...] = ()
    supported_backends: tuple[str, ...] = ()
    resource_requirements: dict[str, object] | None = None
    execution_constraints: dict[str, object] | None = None


@dataclass(frozen=True)
class ReconstructionAdapterInputRequirements:
    minimum_images: int = 1
    maximum_images: int | None = None
    requires_calibration: bool = False
    supported_image_formats: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReconstructionAdapterRequest:
    selection: ReconstructionInputSelection
    sources: tuple[ReconstructionImageSource, ...]
    selected_pair: SelectedImagePair | None = None
    inputs: ReconstructionInputCollection | None = None
    run_id: str | None = None


class ReconstructionAlgorithm(Protocol):
    """Model-independent execution boundary for reconstruction adapters."""

    algorithm_id: str
    algorithm_version: str | None
    adapter_identity: ReconstructionAdapterIdentity
    adapter_capabilities: ReconstructionAdapterCapabilities
    adapter_input_requirements: ReconstructionAdapterInputRequirements

    def execute(self, request: ReconstructionAdapterRequest) -> ReconstructionRunResult: ...

    def run(self, pair: SelectedImagePair) -> ReconstructionRunResult: ...


class NotImplementedReconstructionAlgorithm:
    """Explicit terminal result returned whenever no algorithm is configured."""

    algorithm_id = "unconfigured"
    algorithm_version = None
    adapter_identity = ReconstructionAdapterIdentity("unconfigured", "Unconfigured")
    adapter_capabilities = ReconstructionAdapterCapabilities()
    adapter_input_requirements = ReconstructionAdapterInputRequirements()

    def execute(self, request: ReconstructionAdapterRequest) -> ReconstructionRunResult:
        pair = request.selected_pair
        if pair is None:
            return ReconstructionRunResult(
                dataset_id=request.selection.dataset_id,
                selection=request.selection,
                status=ReconstructionStatus.NOT_IMPLEMENTED,
                sources=request.sources,
                algorithm_id=self.algorithm_id,
                algorithm_version=self.algorithm_version,
                issues=(
                    ReconstructionIssue(
                        reason=ReconstructionFailureReason.ALGORITHM_NOT_CONFIGURED,
                        message="No reconstruction algorithm is configured for this run.",
                    ),
                ),
            )
        return self.run(pair)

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
                import_id=getattr(pair.first, "import_id", None),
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


class UnavailableReconstructionAdapter:
    algorithm_id: str
    algorithm_version = None
    adapter_identity: ReconstructionAdapterIdentity
    adapter_capabilities = ReconstructionAdapterCapabilities()
    adapter_input_requirements = ReconstructionAdapterInputRequirements()

    def __init__(self, adapter_id: str) -> None:
        self.algorithm_id = adapter_id
        self.adapter_identity = ReconstructionAdapterIdentity(adapter_id, "Unavailable adapter")

    def execute(self, request: ReconstructionAdapterRequest) -> ReconstructionRunResult:
        return ReconstructionRunResult(
            dataset_id=request.selection.dataset_id,
            selection=request.selection,
            status=ReconstructionStatus.NOT_AVAILABLE,
            sources=request.sources,
            selected_pair=request.selected_pair,
            algorithm_id=self.algorithm_id,
            algorithm_version=None,
            issues=(
                ReconstructionIssue(
                    reason=ReconstructionFailureReason.ALGORITHM_NOT_AVAILABLE,
                    message=f"Reconstruction adapter is unavailable: {self.algorithm_id}",
                ),
            ),
        )

    def run(self, pair: SelectedImagePair) -> ReconstructionRunResult:
        return self.execute(ReconstructionAdapterRequest(
            selection=ReconstructionInputSelection(
                dataset_id=pair.dataset_id if hasattr(pair, "dataset_id") else pair.first.dataset_id,
                import_id=getattr(pair.first, "import_id", None),
                image_observation_ids=(pair.first.observation_id, pair.second.observation_id),
                calibration_observation_id=pair.calibration_observation_id,
            ),
            sources=(pair.first, pair.second),
            selected_pair=pair,
        ))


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
        if selection.import_id != self.reader.import_id:
            issue = self._issue(
                ReconstructionFailureReason.DATASET_IMPORT_MISMATCH,
                "Selected import revision does not match the reader's exact revision scope.",
            )
            return ReconstructionPreflightResult(
                status=ReconstructionPreflightStatus.FAILED,
                selection=selection,
                issues=(issue,),
            )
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
                    import_id=observation.import_id,
                    observation_kind="image_frame",
                    observation_id=observation.observation_id,
                    source_path=observation.payload.source_path,
                    payload_sha256=observation.payload.sha256,
                    metadata=metadata,
                )
            )

        if not sources:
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

        if len(sources) != 2:
            terminal_reasons = {
                ReconstructionFailureReason.SOURCE_INTEGRITY_FAILURE,
                ReconstructionFailureReason.DECODE_FAILURE,
                ReconstructionFailureReason.INVALID_SOURCE_REFERENCE,
            }
            if any(issue.reason in terminal_reasons for issue in issues):
                status = ReconstructionPreflightStatus.FAILED
            elif issues:
                status = ReconstructionPreflightStatus.INSUFFICIENT_DATA
            else:
                status = ReconstructionPreflightStatus.READY
            return ReconstructionPreflightResult(
                status=status,
                selection=selection,
                sources=tuple(sources),
                selected_pair=None,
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
        adapter_id: str | None = None,
        artifact_root: object | None = None,
        run_id: str | None = None,
    ) -> None:
        self.preflight = ReconstructionPreflight(reader, decoder=decoder)
        self.run_id = run_id
        if algorithm is not None:
            self.algorithm = algorithm
        elif adapter_id not in (None, "two_view_orb_sfm"):
            self.algorithm = UnavailableReconstructionAdapter(adapter_id)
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

        requirements = self.algorithm.adapter_input_requirements
        image_count = len(selection.image_observation_ids)
        if image_count < requirements.minimum_images or (
            requirements.maximum_images is not None
            and image_count > requirements.maximum_images
        ):
            return preflight, ReconstructionRunResult(
                dataset_id=selection.dataset_id,
                selection=selection,
                status=ReconstructionStatus.NOT_AVAILABLE,
                sources=preflight.sources,
                algorithm_id=self.algorithm.algorithm_id,
                algorithm_version=self.algorithm.algorithm_version,
                issues=(
                    ReconstructionIssue(
                        reason=ReconstructionFailureReason.INVALID_SOURCE_REFERENCE,
                        message="Selected observation count is outside the adapter input requirements.",
                    ),
                ),
            )
        if requirements.requires_calibration and selection.calibration_observation_id is None:
            return preflight, ReconstructionRunResult(
                dataset_id=selection.dataset_id,
                selection=selection,
                status=ReconstructionStatus.NOT_AVAILABLE,
                sources=preflight.sources,
                algorithm_id=self.algorithm.algorithm_id,
                algorithm_version=self.algorithm.algorithm_version,
                issues=(
                    ReconstructionIssue(
                        reason=ReconstructionFailureReason.MISSING_CALIBRATION,
                        message="The selected reconstruction adapter requires calibration.",
                    ),
                ),
            )

        pair = preflight.selected_pair
        inputs = ReconstructionInputCollection(
            dataset_id=selection.dataset_id,
            import_id=selection.import_id,
            observations=tuple(
                ReconstructionObservationReference(
                    dataset_id=source.dataset_id,
                    import_id=source.import_id,
                    observation_kind="image_frame",
                    observation_id=source.observation_id,
                    payload_sha256=source.payload_sha256,
                )
                for source in preflight.sources
            ),
            calibration_observation_id=selection.calibration_observation_id,
        )
        if hasattr(self.algorithm, "execute"):
            result = self.algorithm.execute(ReconstructionAdapterRequest(
                selection=selection,
                sources=preflight.sources,
                selected_pair=pair,
                inputs=inputs,
                run_id=self.run_id,
            ))
        else:
            result = self.algorithm.run(pair)
        if result.status is ReconstructionStatus.SUCCEEDED:
            capabilities = self.algorithm.adapter_capabilities
            metadata = result.metadata
            if metadata is not None:
                unsupported = tuple(
                    representation
                    for representation in metadata.geometry_representations
                    if representation not in capabilities.geometry_representations
                )
                if unsupported:
                    return preflight, ReconstructionRunResult(
                        dataset_id=result.dataset_id,
                        selection=result.selection,
                        status=ReconstructionStatus.FAILED,
                        sources=result.sources,
                        algorithm_id=result.algorithm_id,
                        algorithm_version=result.algorithm_version,
                        issues=(
                            ReconstructionIssue(
                                reason=ReconstructionFailureReason.INVALID_SOURCE_REFERENCE,
                                message="Adapter result declared geometry representations outside its capabilities.",
                            ),
                        ),
                    )
        if result.status is ReconstructionStatus.SUCCEEDED and isinstance(
            self.algorithm, NotImplementedReconstructionAlgorithm
        ):
            raise RuntimeError("unconfigured reconstruction algorithm cannot succeed")
        return preflight, result


class ReconstructionExecutionService:
    """Own PENDING/RUNNING/terminal reconstruction lifecycle transitions."""

    def __init__(
        self,
        reader: DatasetReader,
        run_store: object,
        *,
        decoder: ImageDecoder | None = None,
        algorithm: ReconstructionAlgorithm | None = None,
        adapter_id: str | None = None,
        artifact_root: object | None = None,
    ) -> None:
        self.reader = reader
        self.run_store = run_store
        self.decoder = decoder
        self.algorithm = algorithm
        self.adapter_id = adapter_id
        self.artifact_root = artifact_root

    def execute(self, selection: ReconstructionInputSelection) -> tuple[str, ReconstructionRunResult]:
        adapter_name = self.adapter_id or "two_view_orb_sfm"
        pending = ReconstructionRunResult(
            dataset_id=selection.dataset_id,
            selection=selection,
            status=ReconstructionStatus.PENDING,
            algorithm_id=adapter_name,
        )
        run_id = self.run_store.record_reconstruction(pending)

        started_at = datetime.now(timezone.utc).isoformat()
        running = pending.model_copy(update={
            "status": ReconstructionStatus.RUNNING,
            "started_at": started_at,
        })
        try:
            self.run_store.update_reconstruction(run_id, running)
        except Exception as error:
            failed = pending.model_copy(update={
                "status": ReconstructionStatus.FAILED,
                "started_at": started_at,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "issues": (ReconstructionIssue(
                    reason=ReconstructionFailureReason.TERMINAL_STATE_PERSISTENCE_FAILED,
                    message=f"Failed to persist RUNNING reconstruction state: {error}",
                ),),
            })
            try:
                self.run_store.update_reconstruction(run_id, failed)
            except Exception:
                pass
            return run_id, failed

        try:
            _preflight, result = ReconstructionService(
                self.reader,
                decoder=self.decoder,
                algorithm=self.algorithm,
                adapter_id=self.adapter_id,
                artifact_root=self.artifact_root,
                run_id=run_id,
            ).run(selection)
        except Exception as error:
            result = ReconstructionRunResult(
                dataset_id=selection.dataset_id,
                selection=selection,
                status=ReconstructionStatus.FAILED,
                sources=(),
                algorithm_id=adapter_name,
                issues=(ReconstructionIssue(
                    reason=ReconstructionFailureReason.POSE_RECOVERY_FAILED,
                    message=str(error),
                ),),
            )

        terminal = result.model_copy(update={
            "started_at": started_at,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        })
        try:
            self.run_store.update_reconstruction(run_id, terminal)
        except Exception as error:
            if terminal.status is ReconstructionStatus.SUCCEEDED:
                try:
                    from .artifacts import ReconstructionArtifactStore

                    store = ReconstructionArtifactStore(self.artifact_root)
                    referenced_digests: set[str] = set()
                    for existing in self.run_store.list_reconstruction_for_dataset(selection.dataset_id):
                        existing_result = existing.get("result", {})
                        referenced_digests.update(
                            artifact.get("sha256")
                            for artifact in existing_result.get("artifacts", [])
                            if isinstance(artifact.get("sha256"), str)
                        )
                    store.cleanup_unreferenced(
                        dataset_id=selection.dataset_id,
                        referenced_sha256=referenced_digests,
                    )
                except Exception:
                    pass
            failed = terminal.model_copy(update={
                "status": ReconstructionStatus.FAILED,
                "artifacts": (),
                "points": (),
                "camera_poses": (),
                "coordinate_frame": None,
                "issues": (ReconstructionIssue(
                    reason=ReconstructionFailureReason.TERMINAL_STATE_PERSISTENCE_FAILED,
                    message=f"Failed to persist terminal reconstruction state: {error}",
                ),),
            })
            try:
                self.run_store.update_reconstruction(run_id, failed)
            except Exception:
                pass
            return run_id, failed
        return run_id, terminal
