"""Local, offline API for dataset inspection and media preflight."""

from __future__ import annotations

from datetime import datetime, timezone
from itertools import islice
import os
from pathlib import Path, PurePosixPath
import platform
import stat
import tempfile
from threading import Lock
from typing import Annotated
import zlib
from zipfile import BadZipFile, ZipFile

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import Field, ValidationError, field_validator

from drone3d.contracts.base import ContractModel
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
        if len(value) != 2:
            raise ValueError("reconstruction requires exactly two image observations")
        if len(set(value)) != 2:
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
