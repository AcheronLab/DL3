"""Local, offline API for dataset inspection and media preflight."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import stat
import tempfile
from threading import Lock
from typing import Annotated
import zlib
from zipfile import BadZipFile, ZipFile

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.openapi.utils import get_openapi
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import Field, ValidationError, field_validator

from drone3d.contracts.base import ContractModel
from drone3d.contracts.benchmark import (
    BenchmarkDefinition,
    BenchmarkDefinitionReference,
    BenchmarkExperiment,
    BenchmarkTrial,
    benchmark_definition_sha256,
)
from drone3d.contracts.benchmark_aggregation import BenchmarkAggregationRequest, BenchmarkAggregationResult
from drone3d.contracts.benchmark_planning import BenchmarkExperimentPlan
from drone3d.contracts.evaluation import (
    EvaluationInputSnapshot,
    EvaluationPoseSample,
    EvaluationReport,
    EvaluationReportStatus,
    EvaluationRequest,
    EvaluationRequestStatus,
)
from drone3d.contracts.reconstruction import ReconstructionAlgorithmIdentity
from drone3d.datasets.catalog import (
    DatasetConflictError,
    DatasetImportRevisionError,
    DatasetNotFoundError,
    DatasetStore,
)
from drone3d.datasets.media import (
    MediaPipeline,
    MediaPipelineConfig,
    MediaPipelineError,
)
from drone3d.datasets.pillow_decoder import PillowImageDecoder
from drone3d.datasets.reconstruction import ReconstructionService
from drone3d.datasets.quality import (
    QualityProfile,
    QualityConfig,
    assess_dataset as run_quality_assessment,
)
from drone3d.api.state import ApplicationResultStore
from drone3d.benchmarking import (
    BenchmarkAggregationService,
    BenchmarkExperimentPlanner,
    BenchmarkPlanRevalidator,
    BenchmarkTrialExecutionService,
    BenchmarkTrialMaterializer,
    CatalogDatasetResolver,
    CatalogReconstructionExecutionFactory,
    ReconstructionAdapterCatalog,
)
from drone3d.benchmarking.aggregation import BenchmarkAggregationError
from drone3d.benchmarking.planning import DatasetPlanningResolutionError
from drone3d.benchmarking.execution import BenchmarkExecutionError
from drone3d.evaluation.correspondence import validate_evaluation_inputs
from drone3d.evaluation.metrics import MetricEngine
from drone3d.evaluation.orchestration import EvaluationOrchestrationService
from drone3d.datasets.reader import (
    DatasetNotFound,
    DatasetReader,
    InvalidDatasetStateError,
    InvalidReaderQueryError,
)
from drone3d.datasets.ingestion import (
    ImportValidationError,
    ObservationConflictError,
)
from drone3d.datasets.models import DATASET_ID_PATTERN, ObservationKind
from drone3d.contracts.reconstruction import ReconstructionInputSelection
from drone3d import __version__

APPLICATION_NAME = "DRONE LAB 3.0"
MAX_IMPORT_BYTES = 512 * 1024 * 1024
MAX_IMPORT_ENTRIES = 10_000
MAX_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024
MAX_SINGLE_FILE_BYTES = 512 * 1024 * 1024
MAX_OBSERVATIONS_PER_PAGE = 500


class ReconstructionInputRequest(ContractModel):
    dataset_id: str = Field(min_length=1)
    import_id: str | None = None
    adapter_id: str | None = None
    image_observation_ids: list[str]
    calibration_observation_id: str | None = None

    @field_validator("image_observation_ids")
    @classmethod
    def validate_image_observation_ids(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("reconstruction requires at least one image observation")
        if len(set(value)) != len(value):
            raise ValueError("reconstruction image observations must be distinct")
        if any(not item.strip() for item in value):
            raise ValueError("reconstruction identifiers cannot be blank")
        return value


class CreateDatasetRequest(ContractModel):
    dataset_id: str | None = None
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=4000)

    @field_validator("dataset_id")
    @classmethod
    def validate_dataset_id(cls, value: str | None) -> str | None:
        if value is not None and not DATASET_ID_PATTERN.fullmatch(value):
            raise ValueError("dataset_id must be a safe stable identifier")
        return value

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("dataset name cannot be blank")
        return value


class EvaluationExecutionRequest(ContractModel):
    request: EvaluationRequest
    metric_ids: tuple[str, ...]
    prediction_poses: tuple[EvaluationPoseSample, ...]
    ground_truth_poses: tuple[EvaluationPoseSample, ...]
    metric_configuration: dict[str, dict[str, object]] = Field(default_factory=dict)

    @field_validator("metric_ids")
    @classmethod
    def validate_metric_ids(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if not values or any(not item.strip() for item in values):
            raise ValueError("metric_ids must contain nonblank metric identifiers")
        if len(set(values)) != len(values):
            raise ValueError("metric_ids must be unique")
        return values


class BenchmarkTrialMaterializationRequest(ContractModel):
    experiment: BenchmarkExperiment
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    selections: dict[str, ReconstructionInputSelection]


class PageResponse(ContractModel):
    items: tuple[dict[str, object], ...]
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
    total: int = Field(ge=0)
    has_more: bool


class _SfmAdapterDescriptor:
    """Metadata-only registry entry; instantiate the numerical adapter on execution."""

    def __init__(self) -> None:
        from drone3d.datasets.sfm import SfmAlgorithm

        self.adapter_identity = SfmAlgorithm.adapter_identity
        self.adapter_capabilities = SfmAlgorithm.adapter_capabilities
        self.adapter_input_requirements = SfmAlgorithm.adapter_input_requirements
        self._algorithm_type = SfmAlgorithm

    def create_for_reader(self, reader: DatasetReader, decoder: object, artifact_root: Path):
        return self._algorithm_type(reader, decoder, artifact_root=artifact_root)


def _extract_package(archive_path: Path, destination: Path) -> None:
    try:
        with ZipFile(archive_path) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_IMPORT_ENTRIES:
                raise HTTPException(413, "package contains too many entries")
            total_size = 0
            seen: set[str] = set()
            files: set[str] = set()
            directories: set[str] = set()
            actual_total_size = 0
            root = destination.resolve()
            for entry in entries:
                name = entry.filename
                normalized_name = name[:-1] if entry.is_dir() and name.endswith("/") else name
                relative = PurePosixPath(normalized_name)
                parts = normalized_name.split("/")
                if (
                    not name
                    or "\\" in name
                    or "\x00" in name
                    or relative.is_absolute()
                    or any(part in {"", ".", ".."} for part in parts)
                    or (relative.parts and ":" in relative.parts[0])
                ):
                    raise HTTPException(422, f"unsafe package path: {name!r}")
                if normalized_name in seen:
                    raise HTTPException(422, f"duplicate package path: {name!r}")
                seen.add(normalized_name)
                if any("/".join(parts[:index]) in files for index in range(1, len(parts))):
                    raise HTTPException(422, f"package path conflicts with a file: {name!r}")
                if entry.is_dir():
                    if normalized_name in files:
                        raise HTTPException(422, f"package directory conflicts with a file: {name!r}")
                    directories.add(normalized_name)
                else:
                    if normalized_name in directories:
                        raise HTTPException(422, f"package file conflicts with a directory: {name!r}")
                    files.add(normalized_name)
                for index in range(1, len(parts)):
                    directories.add("/".join(parts[:index]))
                mode = entry.external_attr >> 16
                if stat.S_ISLNK(mode):
                    raise HTTPException(422, "symbolic links are not allowed in packages")
                if entry.file_size > MAX_SINGLE_FILE_BYTES:
                    raise HTTPException(413, f"package entry is too large: {name}")
                total_size += entry.file_size
                if total_size > MAX_UNCOMPRESSED_BYTES:
                    raise HTTPException(413, "package expands beyond the allowed size")
                target = destination.joinpath(*parts)
                if not target.resolve().is_relative_to(root):
                    raise HTTPException(422, f"unsafe package path: {name!r}")
                if entry.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as source, target.open("xb") as output:
                    written = 0
                    while chunk := source.read(1024 * 1024):
                        written += len(chunk)
                        actual_total_size += len(chunk)
                        if (
                            written > entry.file_size
                            or written > MAX_SINGLE_FILE_BYTES
                            or actual_total_size > MAX_UNCOMPRESSED_BYTES
                        ):
                            raise HTTPException(413, f"package entry expanded unexpectedly: {name}")
                        output.write(chunk)
                    if written != entry.file_size:
                        raise HTTPException(422, f"package entry size does not match: {name}")
            if not (destination / "manifest.json").is_file():
                raise HTTPException(
                    422, "package must contain manifest.json at its root"
                )
    except (BadZipFile, EOFError, NotImplementedError, OSError, RuntimeError, zlib.error) as exc:
        raise HTTPException(422, "uploaded file is not a valid supported ZIP package") from exc


def create_app(storage_root: str | Path | None = None) -> FastAPI:
    app = FastAPI(
        title="DRONE LAB 3.0",
        description="Offline dataset inspection and image preflight API.",
        version="3.0.0",
    )
    configured_root = (
        Path(storage_root)
        if storage_root is not None
        else Path(
            os.environ.get(
                "DRONE3D_DATA_DIR",
                Path.home() / ".local" / "share" / "drone3d",
            )
        )
    )
    app.state.storage_root = configured_root.expanduser().resolve()
    app.state.dataset_store = None
    app.state.run_store = None
    app.state.reconstruction_adapter_catalog = None
    app.state.metric_engine = None
    app.state.benchmark_evaluation_service = None
    app.state.benchmark_evaluation_request_factory = None
    store_lock = Lock()

    def stores() -> tuple[DatasetStore, ApplicationResultStore]:
        with store_lock:
            if app.state.dataset_store is None:
                root: Path = app.state.storage_root
                root.mkdir(parents=True, exist_ok=True)
                app.state.dataset_store = DatasetStore(root / "datasets")
                app.state.run_store = ApplicationResultStore(
                    root / "application-state.sqlite3"
                )
        return app.state.dataset_store, app.state.run_store

    def get_reader(dataset_id: str, import_id: str | None = None) -> DatasetReader:
        catalog, _ = stores()
        try:
            return DatasetReader(catalog, dataset_id, import_id=import_id)
        except DatasetNotFound as exc:
            raise HTTPException(404, str(exc)) from exc
        except (InvalidDatasetStateError, DatasetImportRevisionError) as exc:
            raise HTTPException(409, str(exc)) from exc

    def validate_resource_id(value: str, label: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}", value):
            raise HTTPException(422, f"invalid {label}")

    def benchmark_components():
        catalog, run_store = stores()
        resolver = CatalogDatasetResolver(catalog)
        adapter_catalog = app.state.reconstruction_adapter_catalog
        if adapter_catalog is None:
            adapter_catalog = ReconstructionAdapterCatalog((_SfmAdapterDescriptor(),))
        metric_engine = app.state.metric_engine or MetricEngine()
        planner = BenchmarkExperimentPlanner(
            definition_registry=run_store,
            dataset_resolver=resolver,
            adapter_catalog=adapter_catalog,
            metric_engine=metric_engine,
        )
        return catalog, run_store, resolver, adapter_catalog, metric_engine, planner

    def resolve_evaluation_payload(body: EvaluationExecutionRequest) -> tuple[EvaluationRequest, DatasetReader]:
        catalog, run_store = stores()
        request = body.request
        if request.prediction.trajectory_source.value != "inline_trajectory":
            raise HTTPException(
                422,
                "the local evaluation API requires trajectory_source=inline_trajectory for caller-supplied pose samples",
            )
        imports = catalog.list_imports_for_dataset(request.dataset_id)
        referenced_imports = {
            value for value in (
                request.dataset_import_id,
                request.ground_truth.dataset_import_id,
                request.prediction.dataset_import_id,
            ) if value is not None
        }
        if len(referenced_imports) > 1:
            raise HTTPException(422, "evaluation references disagree on the exact dataset import")
        import_id = next(iter(referenced_imports), None)
        if import_id is None:
            if len(imports) != 1:
                raise HTTPException(409, "evaluation requires an exact dataset import revision")
            import_id = imports[0].import_id
        if not any(item.import_id == import_id for item in imports):
            raise HTTPException(404, "dataset import revision was not found")
        if request.ground_truth.dataset_import_id not in (None, import_id):
            raise HTTPException(422, "ground-truth import revision differs from the evaluation revision")
        if request.prediction.dataset_import_id not in (None, import_id):
            raise HTTPException(422, "prediction import revision differs from the evaluation revision")
        request = request.model_copy(update={
            "dataset_import_id": import_id,
            "ground_truth": request.ground_truth.model_copy(update={"dataset_import_id": import_id}),
            "prediction": request.prediction.model_copy(update={"dataset_import_id": import_id}),
        })
        reader = get_reader(request.dataset_id, import_id)
        reconstruction = run_store.get_reconstruction_result(request.reconstruction_run_id)
        if reconstruction is None:
            raise HTTPException(404, "prediction reconstruction run was not found")
        if (
            reconstruction.dataset_id != request.dataset_id
            or reconstruction.selection.import_id != import_id
        ):
            raise HTTPException(409, "prediction reconstruction run belongs to another dataset revision")
        if reconstruction.status.value != "succeeded":
            raise HTTPException(409, "prediction reconstruction run did not succeed")
        metadata = reconstruction.metadata
        if metadata is None or metadata.coordinate is None:
            raise HTTPException(422, "prediction reconstruction has no canonical coordinate metadata")
        coordinate_kind = metadata.coordinate.kind.value
        expected_coordinate_frames = {
            "world": "world_enu",
            "camera": "camera_optical",
            "local_reconstruction": None,
        }
        expected_frame = expected_coordinate_frames.get(coordinate_kind)
        if expected_frame is None:
            raise HTTPException(422, "local reconstruction coordinates cannot be reinterpreted as evaluation world/camera coordinates")
        if request.prediction.coordinate_frame.value != expected_frame:
            raise HTTPException(422, "prediction coordinate frame differs from the reconstruction output")
        if request.prediction.scale_status is not metadata.scale_status:
            raise HTTPException(422, "prediction scale semantics differ from the reconstruction output")
        direction_mapping = {
            "camera_to_world": "cam2w",
            "world_to_camera": "world2cam",
        }
        coordinate_direction = metadata.coordinate.pose_direction
        if coordinate_direction is not None and direction_mapping.get(coordinate_direction.value) != request.prediction.pose_direction.value:
            raise HTTPException(422, "prediction pose direction differs from the reconstruction output")
        unit_mapping = {
            "meter": "meter",
            "relative_unknown": "relative_unknown",
            "unitless": "unitless",
        }
        if metadata.coordinate.unit is None or unit_mapping.get(metadata.coordinate.unit.value) != request.prediction.translation_unit.value:
            raise HTTPException(422, "prediction translation unit differs from or is unavailable in the reconstruction output")
        available_prediction_ids = set(
            reconstruction.outputs.camera_pose_observation_ids
            if reconstruction.outputs is not None
            else (pose.observation_id for pose in reconstruction.camera_poses)
        )
        if not set(request.prediction.frame_ids).issubset(available_prediction_ids):
            raise HTTPException(422, "prediction frame IDs are not present in the referenced reconstruction output")
        image_ids = {
            item.observation_id
            for item in reader.iter_observations(ObservationKind.IMAGE_FRAME)
        }
        if any(
            frame_id not in image_ids
            for frame_id in (*request.prediction.frame_ids, *request.ground_truth.frame_ids)
        ):
            raise HTTPException(422, "evaluation frame IDs must belong to the exact dataset import")
        return request, reader

    def execute_evaluation(body: EvaluationExecutionRequest, *, persist: bool) -> dict[str, object]:
        request, reader = resolve_evaluation_payload(body)
        validation = validate_evaluation_inputs(
            request,
            prediction_poses=body.prediction_poses,
            ground_truth_poses=body.ground_truth_poses,
        )
        if not persist:
            return {
                "request": request.model_dump(mode="json"),
                "validation": validation.model_dump(mode="json"),
                "input_frame_ids": {
                    "prediction": [item.frame_id for item in body.prediction_poses],
                    "ground_truth": [item.frame_id for item in body.ground_truth_poses],
                },
            }
        orchestration = EvaluationOrchestrationService(
            prediction_resolver=lambda _request: body.prediction_poses,
            ground_truth_resolver=lambda _request: body.ground_truth_poses,
            metric_engine=app.state.metric_engine or MetricEngine(),
            software_version=__version__,
        )
        report = orchestration.execute(
            request,
            metric_ids=body.metric_ids,
            metric_configuration=body.metric_configuration,
        )
        snapshot_payload = json.dumps(
            {
                "prediction_poses": [item.model_dump(mode="json") for item in body.prediction_poses],
                "ground_truth_poses": [item.model_dump(mode="json") for item in body.ground_truth_poses],
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        snapshot = EvaluationInputSnapshot(
            prediction_poses=body.prediction_poses,
            ground_truth_poses=body.ground_truth_poses,
            sha256=sha256(snapshot_payload.encode("utf-8")).hexdigest(),
        )
        report = report.model_copy(update={
            "input_snapshot": snapshot,
            "provenance": report.provenance.model_copy(update={
                "dataset_schema_version": None,
                "dataset_import_id": request.dataset_import_id,
            }),
        })
        _, run_store = stores()
        try:
            run_store.record_evaluation(report)
        except Exception as error:
            raise HTTPException(409, "evaluation identity is already persisted") from error
        return report.model_dump(mode="json")

    async def parse_json_contract(request: Request, contract_type: type[ContractModel]):
        try:
            return contract_type.model_validate_json(await request.body())
        except ValidationError as error:
            diagnostics = [
                {"loc": item.get("loc", ()), "type": item.get("type", "validation_error"), "message": item.get("msg", "Invalid request.")}
                for item in error.errors(include_url=False)
            ]
            raise HTTPException(422, {"code": "request_validation_failed", "errors": diagnostics}) from error

    @app.get("/health")
    def health() -> dict[str, str]:
        return {
            "application_name": APPLICATION_NAME,
            "application_version": __version__,
            "status": "ok",
        }

    @app.get("/hardware")
    def hardware() -> dict[str, object]:
        return {
            "detected": {
                "cpu_platform": {
                    "system": platform.system() or "unknown",
                    "release": platform.release() or "unknown",
                    "machine": platform.machine() or "unknown",
                    "processor": platform.processor() or "unknown",
                    "logical_cpu_count": os.cpu_count(),
                    "python_implementation": platform.python_implementation(),
                    "python_version": platform.python_version(),
                },
                "gpu": {
                    "verified_gpu_detected": None,
                    "detection_status": "not_checked",
                    "documented_device": "AMD Radeon RX 5700 XT / gfx1010",
                },
            },
            "supported": {
                "cpu_execution": {
                    "guaranteed_baseline": True,
                    "backend": "cpu",
                },
                "gpu_acceleration": {
                    "optional": True,
                    "guaranteed": False,
                },
            },
            "unverified_or_experimental": {
                "amd_rocm_pytorch": {
                    "verified": False,
                    "status": "not_officially_confirmed_for_gfx1010",
                },
                "cuda": {
                    "verified": False,
                    "status": "unavailable_on_documented_hardware",
                },
                "tensorrt": {
                    "verified": False,
                    "status": "unavailable_on_documented_hardware",
                },
            },
            "limitations": (
                "No GPU scientific, ROCm, CUDA, or TensorRT package is imported "
                "or used for detection. A positively verified GPU device is not claimed."
            ),
        }

    @app.get("/api/datasets")
    def list_datasets() -> list[dict[str, object]]:
        catalog, _ = stores()
        return [
            item.model_dump(mode="json")
            for item in catalog.list_datasets()
        ]

    @app.post("/api/datasets", status_code=201)
    def create_dataset(request: CreateDatasetRequest) -> dict[str, object]:
        catalog, _ = stores()
        try:
            dataset = catalog.create_dataset(
                name=request.name,
                description=request.description,
                dataset_id=request.dataset_id,
            )
        except DatasetConflictError as exc:
            raise HTTPException(409, str(exc)) from exc
        return dataset.model_dump(mode="json")

    @app.get("/api/datasets/{dataset_id}")
    def get_dataset(dataset_id: str) -> dict[str, object]:
        catalog, _ = stores()
        try:
            dataset = catalog.get_dataset(dataset_id)
            stats = catalog.get_dataset_statistics(dataset_id)
        except DatasetNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {
            "dataset": dataset.model_dump(mode="json"),
            "stats": stats.model_dump(mode="json"),
        }

    @app.get("/api/datasets/{dataset_id}/imports")
    def list_dataset_imports(
        dataset_id: str,
        limit: Annotated[int, Query(ge=1, le=MAX_OBSERVATIONS_PER_PAGE)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, object]:
        catalog, _ = stores()
        try:
            imports = catalog.list_imports_for_dataset(dataset_id)
        except DatasetNotFoundError as error:
            raise HTTPException(404, "dataset was not found") from error
        page = imports[offset:offset + limit]
        return PageResponse(
            items=tuple(item.model_dump(mode="json") for item in page),
            limit=limit,
            offset=offset,
            total=len(imports),
            has_more=offset + len(page) < len(imports),
        ).model_dump(mode="json")

    @app.get("/api/datasets/{dataset_id}/observations")
    def list_observations(
        dataset_id: str,
        import_id: str | None = None,
        kind: ObservationKind | None = None,
        limit: Annotated[int, Query(ge=1, le=MAX_OBSERVATIONS_PER_PAGE)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, object]:
        reader = get_reader(dataset_id, import_id)
        observations = reader.iter_observations(kinds=kind)
        page_with_lookahead = list(islice(observations, offset, offset + limit + 1))
        page = page_with_lookahead[:limit]
        return {
            "items": [
                {
                    "dataset_id": item.dataset_id,
                    "import_id": item.import_id,
                    "kind": item.kind.value,
                    "observation_id": item.observation_id,
                    "record": item.record.model_dump(mode="json"),
                    "payload": (
                        {
                            "sha256": item.payload.sha256,
                            "source_path": item.payload.source_path,
                        }
                        if item.payload
                        else None
                    ),
                }
                for item in page
            ],
            "limit": limit,
            "offset": offset,
            "has_more": len(page_with_lookahead) > limit,
        }

    @app.post("/api/datasets/{dataset_id}/import")
    async def import_package(dataset_id: str, request: Request) -> dict[str, object]:
        catalog, _ = stores()
        try:
            catalog.get_dataset(dataset_id)
        except DatasetNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > MAX_IMPORT_BYTES:
                    raise HTTPException(413, "uploaded package exceeds 512 MiB")
            except ValueError as exc:
                raise HTTPException(400, "invalid Content-Length header") from exc
        with tempfile.TemporaryDirectory(prefix="drone3d-import-") as temporary:
            temporary_path = Path(temporary)
            archive_path = temporary_path / "package.zip"
            received = 0
            with archive_path.open("wb") as output:
                async for chunk in request.stream():
                    received += len(chunk)
                    if received > MAX_IMPORT_BYTES:
                        raise HTTPException(413, "uploaded package exceeds 512 MiB")
                    output.write(chunk)
            package_path = temporary_path / "package"
            package_path.mkdir()
            _extract_package(archive_path, package_path)
            try:
                result = catalog.import_package(dataset_id, package_path)
            except DatasetNotFoundError as exc:
                raise HTTPException(404, str(exc)) from exc
            except ObservationConflictError as exc:
                raise HTTPException(409, str(exc)) from exc
            except (ImportValidationError, OSError, ValueError) as exc:
                raise HTTPException(422, str(exc)) from exc
        return result.model_dump(mode="json")

    @app.post("/api/datasets/{dataset_id}/quality")
    def assess_dataset(
        dataset_id: str,
        import_id: str | None = None,
        profile: QualityProfile = QualityProfile.GENERAL,
        max_gap_ns: Annotated[int | None, Query(ge=0)] = None,
        sync_tolerance_ns: Annotated[int | None, Query(ge=0)] = None,
    ) -> dict[str, object]:
        get_reader(dataset_id, import_id)
        report_config = QualityConfig(
            maximum_temporal_gap_ns=(
                max_gap_ns if max_gap_ns is not None else 1_000_000_000
            ),
            synchronization_tolerance_ns=(
                sync_tolerance_ns if sync_tolerance_ns is not None else 50_000_000
            ),
        )
        catalog, _ = stores()
        report = run_quality_assessment(
            catalog,
            dataset_id,
            profile=profile,
            config=report_config,
            import_id=import_id,
        )
        _, run_store = stores()
        run_store.record_quality(report)
        return report.model_dump(mode="json")

    @app.get("/api/datasets/{dataset_id}/quality/history")
    def list_quality_reports(dataset_id: str) -> list[dict[str, object]]:
        get_reader(dataset_id)
        _, run_store = stores()
        return run_store.list_quality_for_dataset(dataset_id)

    @app.post("/api/datasets/{dataset_id}/reconstruction/preflight")
    def reconstruction_preflight(
        dataset_id: str,
        selection_request: ReconstructionInputRequest,
    ) -> dict[str, object]:
        try:
            selection = ReconstructionInputSelection(
                dataset_id=selection_request.dataset_id,
                import_id=selection_request.import_id,
                image_observation_ids=tuple(selection_request.image_observation_ids),
                calibration_observation_id=selection_request.calibration_observation_id,
            )
        except ValidationError as exc:
            raise HTTPException(422, str(exc)) from exc
        if selection.dataset_id != dataset_id:
            raise HTTPException(422, "selection dataset_id must match the route dataset_id")
        reader = get_reader(dataset_id, selection.import_id)
        preflight = ReconstructionService(
            reader,
            decoder=PillowImageDecoder(),
        ).preflight.run(selection)
        return preflight.model_dump(mode="json")

    @app.post("/api/datasets/{dataset_id}/reconstruction/run")
    def reconstruction_run(
        dataset_id: str,
        selection_request: ReconstructionInputRequest,
    ) -> dict[str, object]:
        try:
            selection = ReconstructionInputSelection(
                dataset_id=selection_request.dataset_id,
                import_id=selection_request.import_id,
                image_observation_ids=tuple(selection_request.image_observation_ids),
                calibration_observation_id=selection_request.calibration_observation_id,
            )
        except ValidationError as exc:
            raise HTTPException(422, str(exc)) from exc
        if selection.dataset_id != dataset_id:
            raise HTTPException(422, "selection dataset_id must match the route dataset_id")
        reader = get_reader(dataset_id, selection.import_id)
        _, run_store = stores()
        from drone3d.datasets.reconstruction import ReconstructionExecutionService

        run_id, result = ReconstructionExecutionService(
            reader,
            run_store,
            decoder=PillowImageDecoder(),
            adapter_id=selection_request.adapter_id,
            artifact_root=app.state.storage_root / "reconstruction-artifacts",
        ).execute(selection)
        return {"run_id": run_id, "result": result.model_dump(mode="json")}

    @app.get("/api/datasets/{dataset_id}/reconstruction/runs/{run_id}/artifacts/{artifact_sha256}")
    def download_reconstruction_artifact(
        dataset_id: str,
        run_id: str,
        artifact_sha256: str,
    ) -> Response:
        get_reader(dataset_id)
        if len(artifact_sha256) != 64 or any(c not in "0123456789abcdef" for c in artifact_sha256):
            raise HTTPException(422, "invalid artifact SHA-256")
        _, run_store = stores()
        run = next(
            (
                item
                for item in run_store.list_reconstruction_for_dataset(dataset_id)
                if item["run_id"] == run_id
            ),
            None,
        )
        if run is None:
            raise HTTPException(404, "reconstruction run not found")
        result = run["result"]
        if result.get("status") != "succeeded":
            raise HTTPException(409, "failed or rejected reconstruction runs have no artifacts")
        artifact = next(
            (
                item
                for item in result.get("artifacts", [])
                if item.get("sha256") == artifact_sha256
            ),
            None,
        )
        if artifact is None:
            raise HTTPException(404, "reconstruction artifact not found")

        from drone3d.datasets.artifacts import ReconstructionArtifactStore

        artifact_store = ReconstructionArtifactStore(
            app.state.storage_root / "reconstruction-artifacts"
        )
        try:
            payload = artifact_store.retrieve(
                dataset_id=dataset_id,
                sha256=artifact_sha256,
                expected_size_bytes=artifact.get("size_bytes"),
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(404, "reconstruction artifact payload is missing") from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        if len(payload) != artifact.get("size_bytes"):
            raise HTTPException(409, "reconstruction artifact failed size verification")
        return Response(
            content=payload,
            media_type=artifact["media_type"],
            headers={"Content-Disposition": f'attachment; filename="{artifact["filename"]}"'},
        )

    @app.get("/api/datasets/{dataset_id}/reconstruction/runs")
    def list_reconstruction_runs(dataset_id: str) -> list[dict[str, object]]:
        get_reader(dataset_id)
        _, run_store = stores()
        return run_store.list_reconstruction_for_dataset(dataset_id)

    @app.get("/api/datasets/{dataset_id}/reconstruction/history")
    def list_reconstruction_history(dataset_id: str) -> list[dict[str, object]]:
        get_reader(dataset_id)
        _, run_store = stores()
        return run_store.list_reconstruction_for_dataset(dataset_id)

    @app.get("/api/datasets/{dataset_id}/observations/{observation_id}/media")
    def get_image_media(
        dataset_id: str,
        observation_id: str,
        kind: ObservationKind,
        import_id: str | None = None,
    ) -> Response:
        reader = get_reader(dataset_id, import_id)
        try:
            observation = reader.get_observation(kind, observation_id)
            pipeline = MediaPipeline(
                reader,
                decoder=PillowImageDecoder(),
                config=MediaPipelineConfig(),
            )
            result = pipeline.process_image(observation)
            payload = reader.read_payload(observation)
        except InvalidReaderQueryError as exc:
            raise HTTPException(404, "observation not found") from exc
        except MediaPipelineError as exc:
            raise HTTPException(415, str(exc)) from exc
        if result.status.value != "succeeded" or not result.derived_outputs:
            detail = result.errors[0].message if result.errors else "image decode failed"
            raise HTTPException(415, detail)
        media_type = {
            "jpeg": "image/jpeg",
            "png": "image/png",
        }.get(result.derived_outputs[0].source_format)
        if media_type is None:
            raise HTTPException(415, "image format cannot be displayed")
        return Response(
            content=payload,
            media_type=media_type,
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/datasets/{dataset_id}/observations/{observation_id}/process")
    def process_image(
        dataset_id: str,
        observation_id: str,
        kind: ObservationKind,
        import_id: str | None = None,
    ) -> dict[str, object]:
        reader = get_reader(dataset_id, import_id)
        try:
            observation = reader.get_observation(kind, observation_id)
            result = MediaPipeline(
                reader,
                decoder=PillowImageDecoder(),
                config=MediaPipelineConfig(),
            ).process_image(observation)
            _, run_store = stores()
            run_id = run_store.record(result)
        except InvalidReaderQueryError as exc:
            raise HTTPException(404, "observation not found") from exc
        except MediaPipelineError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"run_id": run_id, "result": result.model_dump(mode="json")}

    @app.get("/api/datasets/{dataset_id}/runs")
    def list_processing_runs(dataset_id: str) -> list[dict[str, object]]:
        get_reader(dataset_id)
        _, run_store = stores()
        return run_store.list_for_dataset(dataset_id)

    @app.post("/api/evaluations/validate")
    async def validate_evaluation(request: Request) -> dict[str, object]:
        body = await parse_json_contract(request, EvaluationExecutionRequest)
        return execute_evaluation(body, persist=False)

    @app.post("/api/evaluations", status_code=201)
    async def create_evaluation(request: Request) -> dict[str, object]:
        body = await parse_json_contract(request, EvaluationExecutionRequest)
        return execute_evaluation(body, persist=True)

    @app.get("/api/evaluations")
    def list_evaluations(
        dataset_id: str | None = None,
        limit: Annotated[int, Query(ge=1, le=MAX_OBSERVATIONS_PER_PAGE)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, object]:
        if dataset_id is not None and not DATASET_ID_PATTERN.fullmatch(dataset_id):
            raise HTTPException(422, "invalid dataset_id")
        _, run_store = stores()
        items = run_store.list_evaluations(dataset_id=dataset_id, limit=limit, offset=offset)
        total = run_store.count_evaluations(dataset_id=dataset_id)
        return PageResponse(
            items=tuple(items), limit=limit, offset=offset, total=total,
            has_more=offset + len(items) < total,
        ).model_dump(mode="json")

    @app.get("/api/evaluations/{evaluation_id}")
    def get_evaluation(evaluation_id: str) -> dict[str, object]:
        validate_resource_id(evaluation_id, "evaluation_id")
        _, run_store = stores()
        try:
            report = run_store.get_evaluation_report(evaluation_id)
        except Exception as error:
            raise HTTPException(409, "stored evaluation report failed integrity validation") from error
        if report is None:
            raise HTTPException(404, "evaluation was not found")
        return report.model_dump(mode="json")

    @app.post("/api/benchmarks/definitions", status_code=201)
    async def register_benchmark_definition(request: Request) -> dict[str, object]:
        definition = await parse_json_contract(request, BenchmarkDefinition)
        _, run_store = stores()
        try:
            reference = run_store.register_benchmark_definition(definition)
        except Exception as error:
            from drone3d.api.state import BenchmarkDefinitionConflictError
            if isinstance(error, BenchmarkDefinitionConflictError):
                raise HTTPException(409, "benchmark ID/version is already registered with different content") from error
            raise HTTPException(409, "benchmark definition identity is already registered") from error
        return {"reference": reference.model_dump(mode="json"), "definition_sha256": reference.definition_sha256}

    @app.get("/api/benchmarks/definitions")
    def list_benchmark_definitions(
        limit: Annotated[int, Query(ge=1, le=MAX_OBSERVATIONS_PER_PAGE)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, object]:
        _, run_store = stores()
        definitions = run_store.list_benchmark_definitions()
        page = definitions[offset:offset + limit]
        return PageResponse(
            items=tuple({
                "definition": item.model_dump(mode="json"),
                "reference": item.reference().model_dump(mode="json"),
                "definition_sha256": benchmark_definition_sha256(item),
            } for item in page), limit=limit,
            offset=offset, total=len(definitions), has_more=offset + len(page) < len(definitions),
        ).model_dump(mode="json")

    @app.get("/api/benchmarks/capabilities")
    def list_benchmark_capabilities() -> dict[str, object]:
        _, _, _, adapters, metrics, _ = benchmark_components()
        adapter_records = []
        for adapter in adapters.list_adapters():
            identity = adapter.adapter_identity
            capabilities = adapter.adapter_capabilities
            requirements = adapter.adapter_input_requirements
            adapter_records.append({
                "adapter_id": identity.adapter_id,
                "name": identity.name,
                "version": identity.version,
                "supports_calibration": capabilities.supports_calibration,
                "supports_multiple_images": capabilities.supports_multiple_images,
                "geometry_representations": [item.value for item in capabilities.geometry_representations],
                "artifact_kinds": [item.value for item in capabilities.output_artifact_kinds],
                "scale_statuses": [item.value for item in capabilities.supported_scale_statuses],
                "minimum_images": requirements.minimum_images,
                "maximum_images": requirements.maximum_images,
                "requires_calibration": requirements.requires_calibration,
                "supported_image_formats": list(requirements.supported_image_formats),
                "implemented": bool(getattr(adapter, "create_for_reader", None)),
            })
        metric_records = []
        for metric_id in metrics.metric_ids:
            capability = metrics.capability_for(metric_id)
            if capability is None:
                continue
            metric_records.append({
                "metric_id": capability.metric_id,
                "name": capability.name,
                "version": capability.version,
                "coordinate_frames": [item.value for item in capability.required_coordinate_frames],
                "scale_statuses": [item.value for item in capability.required_scale_statuses],
                "pose_directions": [item.value for item in capability.supported_pose_directions],
                "alignments": [item.value for item in capability.supported_alignments],
                "minimum_valid_samples": capability.minimum_valid_samples,
                "output_units": dict(capability.output_units),
            })
        return {
            "adapters": adapter_records,
            "metrics": metric_records,
            "unsupported": {
                "depth_metric": "Depth evaluation exists as a standalone function but is not registered in MetricEngine.",
                "artifact_pose_resolution": "Only explicit inline pose arrays are accepted by the evaluation API.",
            },
        }

    @app.get("/api/benchmarks/definitions/{benchmark_id}/{version}")
    def get_benchmark_definition(benchmark_id: str, version: str) -> dict[str, object]:
        _, run_store = stores()
        try:
            definition = run_store.get_benchmark_definition(benchmark_id, version)
        except Exception as error:
            raise HTTPException(409, "registered benchmark definition failed integrity validation") from error
        if definition is None:
            raise HTTPException(404, "benchmark definition was not found")
        return definition.model_dump(mode="json")
        reference = definition.reference()
        return {
            "definition": definition.model_dump(mode="json"),
            "reference": reference.model_dump(mode="json"),
            "definition_sha256": benchmark_definition_sha256(definition),
        }

    @app.post("/api/benchmarks/plans")
    async def create_benchmark_plan(request: Request) -> dict[str, object]:
        experiment = await parse_json_contract(request, BenchmarkExperiment)
        _, run_store, _, _, _, planner = benchmark_components()
        try:
            if run_store.resolve_benchmark_definition(experiment.benchmark_definition) is None:
                raise HTTPException(404, "exact benchmark definition was not found")
            plan = planner.plan(experiment)
            existing = run_store.get_benchmark_plan(plan.plan_sha256)
            if existing is None:
                run_store.record_benchmark_plan(plan)
        except HTTPException:
            raise
        except DatasetPlanningResolutionError as error:
            raise HTTPException(422, {"code": error.code, "message": str(error)}) from error
        except Exception as error:
            raise HTTPException(409, "benchmark plan could not be persisted") from error
        return plan.model_dump(mode="json")

    @app.get("/api/benchmarks/plans")
    def list_benchmark_plans(
        experiment_id: str | None = None,
        limit: Annotated[int, Query(ge=1, le=MAX_OBSERVATIONS_PER_PAGE)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, object]:
        if experiment_id is not None:
            validate_resource_id(experiment_id, "experiment_id")
        _, run_store = stores()
        plans = run_store.list_benchmark_plans() if experiment_id is None else run_store.list_benchmark_plans_for_experiment(experiment_id)
        page = plans[offset:offset + limit]
        return PageResponse(
            items=tuple(item.model_dump(mode="json") for item in page), limit=limit,
            offset=offset, total=len(plans), has_more=offset + len(page) < len(plans),
        ).model_dump(mode="json")

    @app.get("/api/benchmarks/plans/{plan_sha256}")
    def get_benchmark_plan(plan_sha256: str) -> dict[str, object]:
        if len(plan_sha256) != 64 or any(character not in "0123456789abcdef" for character in plan_sha256):
            raise HTTPException(422, "invalid plan SHA-256")
        _, run_store = stores()
        try:
            plan = run_store.get_benchmark_plan(plan_sha256)
        except Exception as error:
            raise HTTPException(409, "persisted plan failed integrity validation") from error
        if plan is None:
            raise HTTPException(404, "benchmark plan was not found")
        return plan.model_dump(mode="json")

    @app.post("/api/benchmarks/trials", status_code=201)
    async def materialize_benchmark_trials(request: Request) -> dict[str, object]:
        body = await parse_json_contract(request, BenchmarkTrialMaterializationRequest)
        _, run_store, resolver, _, _, planner = benchmark_components()
        service = BenchmarkTrialMaterializer(state_store=run_store, planner=planner, dataset_resolver=resolver)
        try:
            trials = service.materialize(body.plan_sha256, body.experiment, body.selections)
        except BenchmarkExecutionError as error:
            raise HTTPException(409, {"code": error.code, "message": str(error)}) from error
        except Exception as error:
            raise HTTPException(422, "trial materialization inputs are invalid") from error
        return {"items": [trial.model_dump(mode="json") for trial in trials]}

    @app.get("/api/benchmarks/trials")
    def list_benchmark_trials(
        experiment_id: str | None = None,
        limit: Annotated[int, Query(ge=1, le=MAX_OBSERVATIONS_PER_PAGE)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, object]:
        if experiment_id is not None:
            validate_resource_id(experiment_id, "experiment_id")
        _, run_store = stores()
        trials = run_store.list_benchmark_trials(limit=limit, offset=offset) if experiment_id is None else run_store.list_benchmark_trials_for_experiment(experiment_id)[offset:offset + limit]
        total = run_store.count_benchmark_trials() if experiment_id is None else len(run_store.list_benchmark_trials_for_experiment(experiment_id))
        return PageResponse(
            items=tuple(item.model_dump(mode="json") for item in trials), limit=limit,
            offset=offset, total=total, has_more=offset + len(trials) < total,
        ).model_dump(mode="json")

    @app.post("/api/benchmarks/trials/{trial_id}/execute")
    def execute_benchmark_trial(trial_id: str) -> dict[str, object]:
        validate_resource_id(trial_id, "trial_id")
        _, run_store, resolver, adapter_catalog, metric_engine, planner = benchmark_components()
        factory = CatalogReconstructionExecutionFactory(
            state_store=run_store,
            dataset_resolver=resolver,
            adapter_catalog=adapter_catalog,
            artifact_root=app.state.storage_root / "reconstruction-artifacts",
            decoder=PillowImageDecoder(),
        )
        validator = BenchmarkPlanRevalidator(
            state_store=run_store,
            dataset_resolver=resolver,
            adapter_catalog=adapter_catalog,
            metric_engine=metric_engine,
        )
        executor = BenchmarkTrialExecutionService(
            state_store=run_store,
            plan_store=run_store,
            plan_validator=validator,
            reconstruction_service_factory=factory,
            evaluation_service=app.state.benchmark_evaluation_service,
            evaluation_request_factory=app.state.benchmark_evaluation_request_factory,
        )
        try:
            trial = executor.execute_trial(trial_id)
        except BenchmarkExecutionError as error:
            raise HTTPException(409, {"code": error.code, "message": str(error)}) from error
        return trial.model_dump(mode="json")

    @app.get("/api/benchmarks/trials/{trial_id}")
    def get_benchmark_trial(trial_id: str) -> dict[str, object]:
        validate_resource_id(trial_id, "trial_id")
        _, run_store = stores()
        try:
            trial = run_store.get_benchmark_trial(trial_id)
        except Exception as error:
            raise HTTPException(409, "persisted trial failed integrity validation") from error
        if trial is None:
            raise HTTPException(404, "benchmark trial was not found")
        return trial.model_dump(mode="json")

    @app.post("/api/benchmarks/aggregates", status_code=201)
    async def create_benchmark_aggregate(request: Request) -> dict[str, object]:
        body = await parse_json_contract(request, BenchmarkAggregationRequest)
        _, run_store = stores()
        try:
            result = BenchmarkAggregationService(run_store).aggregate(body)
        except BenchmarkAggregationError as error:
            raise HTTPException(422, {"code": error.code, "message": str(error)}) from error
        except Exception as error:
            raise HTTPException(422, "benchmark aggregation inputs are invalid or unavailable") from error
        return result.model_dump(mode="json")

    @app.get("/api/benchmarks/aggregates/{aggregation_id}")
    def get_benchmark_aggregate(aggregation_id: str) -> dict[str, object]:
        validate_resource_id(aggregation_id, "aggregation_id")
        _, run_store = stores()
        try:
            result = run_store.get_benchmark_aggregate(aggregation_id)
        except Exception as error:
            raise HTTPException(409, "aggregate snapshot failed integrity validation") from error
        if result is None:
            raise HTTPException(404, "benchmark aggregate was not found")
        return result.model_dump(mode="json")

    @app.post("/api/benchmarks/aggregates/{aggregation_id}/verify")
    def verify_benchmark_aggregate(aggregation_id: str) -> dict[str, object]:
        validate_resource_id(aggregation_id, "aggregation_id")
        _, run_store = stores()
        try:
            result = run_store.get_benchmark_aggregate(aggregation_id)
        except Exception as error:
            raise HTTPException(409, "aggregate snapshot failed integrity validation") from error
        if result is None:
            raise HTTPException(404, "benchmark aggregate was not found")
        return {"aggregation_id": aggregation_id, "valid": True, "inputs_sha256": result.inputs_sha256}

    @app.get("/api/benchmarks/experiments/{experiment_id}/aggregates")
    def list_benchmark_aggregates(
        experiment_id: str,
        limit: Annotated[int, Query(ge=1, le=MAX_OBSERVATIONS_PER_PAGE)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, object]:
        validate_resource_id(experiment_id, "experiment_id")
        _, run_store = stores()
        try:
            results = run_store.list_benchmark_aggregates_for_experiment(experiment_id)
        except Exception as error:
            raise HTTPException(409, "aggregate history failed integrity validation") from error
        page = results[offset:offset + limit]
        return PageResponse(
            items=tuple(item.model_dump(mode="json") for item in page), limit=limit,
            offset=offset, total=len(results), has_more=offset + len(page) < len(results),
        ).model_dump(mode="json")

    def custom_openapi():
        if app.openapi_schema is not None:
            return app.openapi_schema
        schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
        )
        components = schema.setdefault("components", {}).setdefault("schemas", {})
        api_models = (
            EvaluationExecutionRequest,
            EvaluationReport,
            BenchmarkDefinition,
            BenchmarkDefinitionReference,
            BenchmarkExperiment,
            BenchmarkExperimentPlan,
            BenchmarkTrialMaterializationRequest,
            BenchmarkAggregationRequest,
            BenchmarkAggregationResult,
            BenchmarkTrial,
            PageResponse,
        )
        for model in api_models:
            model_schema = model.model_json_schema(ref_template="#/components/schemas/{model}")
            definitions = model_schema.pop("$defs", {})
            components.update(definitions)
            components[model.__name__] = model_schema
        request_models = {
            ("/api/evaluations/validate", "post"): EvaluationExecutionRequest,
            ("/api/evaluations", "post"): EvaluationExecutionRequest,
            ("/api/benchmarks/definitions", "post"): BenchmarkDefinition,
            ("/api/benchmarks/plans", "post"): BenchmarkExperiment,
            ("/api/benchmarks/trials", "post"): BenchmarkTrialMaterializationRequest,
            ("/api/benchmarks/aggregates", "post"): BenchmarkAggregationRequest,
        }
        for (path, method), model in request_models.items():
            schema["paths"][path][method]["requestBody"] = {
                "required": True,
                "content": {"application/json": {"schema": {"$ref": f"#/components/schemas/{model.__name__}"}}},
            }
        response_models = {
            ("/api/evaluations", "post", "201"): "EvaluationReport",
            ("/api/evaluations/{evaluation_id}", "get", "200"): "EvaluationReport",
            ("/api/benchmarks/plans", "post", "200"): "BenchmarkExperimentPlan",
            ("/api/benchmarks/plans/{plan_sha256}", "get", "200"): "BenchmarkExperimentPlan",
            ("/api/benchmarks/trials/{trial_id}", "get", "200"): "BenchmarkTrial",
            ("/api/benchmarks/trials/{trial_id}/execute", "post", "200"): "BenchmarkTrial",
            ("/api/benchmarks/aggregates", "post", "201"): "BenchmarkAggregationResult",
            ("/api/benchmarks/aggregates/{aggregation_id}", "get", "200"): "BenchmarkAggregationResult",
        }
        for (path, method, status), model_name in response_models.items():
            response = schema["paths"][path][method]["responses"].setdefault(status, {"description": "Successful response"})
            response["content"] = {"application/json": {"schema": {"$ref": f"#/components/schemas/{model_name}"}}}
        definition_envelope = {
            "type": "object",
            "required": ["definition", "reference", "definition_sha256"],
            "properties": {
                "definition": {"$ref": "#/components/schemas/BenchmarkDefinition"},
                "reference": {"$ref": "#/components/schemas/BenchmarkDefinitionReference"},
                "definition_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
            },
        }
        schema["paths"]["/api/benchmarks/definitions"]["post"]["responses"]["201"]["content"] = {
            "application/json": {"schema": definition_envelope}
        }
        schema["paths"]["/api/benchmarks/definitions/{benchmark_id}/{version}"]["get"]["responses"]["200"]["content"] = {
            "application/json": {"schema": definition_envelope}
        }
        app.openapi_schema = schema
        return schema

    app.openapi = custom_openapi

    @app.get("/api/{unmatched_path:path}")
    def unknown_api_route(unmatched_path: str) -> None:
        raise HTTPException(404, f"unknown API route: /api/{unmatched_path}")

    frontend_dist = Path(__file__).parents[3] / "frontend" / "dist"
    if (frontend_dist / "index.html").is_file():
        app.mount(
            "/",
            StaticFiles(directory=frontend_dist, html=True),
            name="frontend",
        )

    return app


app = create_app()
