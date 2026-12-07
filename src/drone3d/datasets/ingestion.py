"""Validate-first imports from the versioned offline dataset interchange format."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any
from uuid import uuid4

from pydantic import ValidationError

from drone3d.contracts import CameraPose, DronePose

from .catalog import DatasetError, DatasetNotFoundError, DatasetStatus, DatasetStore
from .interchange import DatasetInterchangeManifest, INTERCHANGE_VERSION
from .models import DATASET_ID_PATTERN, ImportResult, ObservationKind, ValidationStatus
from .payloads import (
    PayloadIntegrityError,
    StagedPayload,
    UnsafePayloadPathError,
    resolve_package_file,
    stage_payload,
)


class ImportValidationError(DatasetError):
    """The interchange manifest or one of its referenced files is invalid."""


class ObservationConflictError(DatasetError):
    """An observation ID already exists with different content."""


@dataclass(frozen=True)
class _PreparedObservation:
    kind: ObservationKind
    observation_id: str
    record_json: str
    payload_source: Path | None = None
    payload_relative_path: str | None = None


def import_package(store: DatasetStore, dataset_id: str, package_root: Path) -> ImportResult:
    store._validate_storage_roots()
    try:
        package_root = package_root.expanduser().resolve(strict=True)
    except OSError as error:
        raise ImportValidationError(f"invalid package root: {error}") from error
    if not package_root.is_dir():
        raise ImportValidationError("package root must be a directory")
    try:
        manifest_path = resolve_package_file(package_root, "manifest.json")
        manifest = DatasetInterchangeManifest.model_validate_json(manifest_path.read_bytes())
    except (OSError, ValidationError, UnsafePayloadPathError) as error:
        raise ImportValidationError(f"invalid dataset manifest: {error}") from error

    prepared = _prepare_observations(manifest, package_root)
    if not prepared:
        raise ImportValidationError("dataset manifest contains no observations")

    if not DATASET_ID_PATTERN.fullmatch(dataset_id):
        raise DatasetNotFoundError(f"invalid dataset identifier: {dataset_id}")
    stage_directory = store.staging_root / uuid4().hex
    staged_by_source: dict[str, StagedPayload] = {}
    promoted_payloads: set[str] = set()
    try:
        with store._transaction() as connection:
            dataset_row = store._select_dataset(connection, dataset_id)
            if dataset_row["status"] != DatasetStatus.ACTIVE.value:
                raise DatasetNotFoundError(f"dataset is not active: {dataset_id}")

            for observation in prepared:
                if observation.payload_source is None:
                    continue
                source_key = observation.payload_relative_path
                assert source_key is not None
                if source_key not in staged_by_source:
                    staged_by_source[source_key] = stage_payload(
                        observation.payload_source,
                        stage_directory,
                        source_key,
                    )

            payload_by_observation = {
                (item.kind, item.observation_id): (
                    staged_by_source[item.payload_relative_path].sha256
                    if item.payload_relative_path is not None
                    else None
                )
                for item in prepared
            }
            import_id = _import_fingerprint(manifest, prepared, staged_by_source)
            prior_import = connection.execute(
                "SELECT observation_count FROM imports WHERE dataset_id=? AND import_id=?",
                (dataset_id, import_id),
            ).fetchone()
            if prior_import is not None:
                if prior_import["observation_count"] != len(prepared):
                    raise DatasetError("prior import observation count does not match its manifest")
                membership = connection.execute(
                    "SELECT kind, observation_id FROM import_observations "
                    "WHERE dataset_id=? AND import_id=? ORDER BY kind, observation_id",
                    (dataset_id, import_id),
                ).fetchall()
                if {
                    (row["kind"], row["observation_id"])
                    for row in membership
                } != {
                    (item.kind.value, item.observation_id) for item in prepared
                }:
                    raise DatasetError("prior import membership does not match its manifest")
                verified_payloads: set[str] = set()
                for observation in prepared:
                    expected_sha256 = payload_by_observation[
                        (observation.kind, observation.observation_id)
                    ]
                    existing = connection.execute(
                        "SELECT record_json, payload_sha256, source_path FROM observations "
                        "WHERE dataset_id=? AND kind=? AND observation_id=?",
                        (dataset_id, observation.kind.value, observation.observation_id),
                    ).fetchone()
                    if existing is None or (
                        existing["record_json"] != observation.record_json
                        or existing["payload_sha256"] != expected_sha256
                        or existing["source_path"] != observation.payload_relative_path
                    ):
                        raise DatasetError("prior import does not match the catalog observations")
                    if expected_sha256 is not None and expected_sha256 not in verified_payloads:
                        payload_row = connection.execute(
                            "SELECT storage_path, size_bytes FROM payloads "
                            "WHERE dataset_id=? AND sha256=?",
                            (dataset_id, expected_sha256),
                        ).fetchone()
                        if payload_row is None or not store.payload_store.verify(
                            dataset_id,
                            payload_row["storage_path"],
                            expected_sha256,
                            payload_row["size_bytes"],
                        ):
                            raise PayloadIntegrityError(
                                f"prior import payload failed verification: {expected_sha256}"
                            )
                        verified_payloads.add(expected_sha256)
                return ImportResult(
                    dataset_id=dataset_id,
                    import_id=import_id,
                    added_observations=0,
                    duplicate_observations=prior_import["observation_count"],
                    payload_count=0,
                    idempotent=True,
                )

            added_observations = 0
            duplicate_observations = 0
            added_payloads: set[str] = set()

            for observation in prepared:
                payload_sha256 = payload_by_observation[(observation.kind, observation.observation_id)]
                existing = connection.execute(
                    "SELECT record_json, payload_sha256, source_path FROM observations "
                    "WHERE dataset_id=? AND kind=? AND observation_id=?",
                    (dataset_id, observation.kind.value, observation.observation_id),
                ).fetchone()
                if existing is not None:
                    if (
                        existing["record_json"] != observation.record_json
                        or existing["payload_sha256"] != payload_sha256
                        or existing["source_path"] != observation.payload_relative_path
                    ):
                        raise ObservationConflictError(
                            f"{observation.kind.value} ID already has different content: "
                            f"{observation.observation_id}"
                        )
                    duplicate_observations += 1
                    continue

                if payload_sha256 is not None:
                    staged = next(
                        payload for payload in staged_by_source.values()
                        if payload.sha256 == payload_sha256
                    )
                    payload_row = connection.execute(
                        "SELECT storage_path, size_bytes FROM payloads "
                        "WHERE dataset_id=? AND sha256=?",
                        (dataset_id, payload_sha256),
                    ).fetchone()
                    if payload_row is None:
                        relative_path, created = store.payload_store.promote(dataset_id, staged)
                        if created:
                            promoted_payloads.add(payload_sha256)
                        connection.execute(
                            "INSERT INTO payloads (dataset_id, sha256, storage_path, size_bytes, "
                            "media_type, file_format) VALUES (?, ?, ?, ?, ?, ?)",
                            (
                                dataset_id,
                                payload_sha256,
                                relative_path,
                                staged.size_bytes,
                                staged.media_type,
                                staged.file_format,
                            ),
                        )
                        added_payloads.add(payload_sha256)
                    elif not store.payload_store.verify(
                        dataset_id,
                        payload_row["storage_path"],
                        payload_sha256,
                        payload_row["size_bytes"],
                    ):
                        raise PayloadIntegrityError(
                            f"existing payload failed verification: {payload_sha256}"
                        )

                connection.execute(
                    "INSERT INTO observations (dataset_id, kind, observation_id, record_json, "
                    "payload_sha256, source_path, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        dataset_id,
                        observation.kind.value,
                        observation.observation_id,
                        observation.record_json,
                        payload_sha256,
                        observation.payload_relative_path,
                        store._encode_datetime(store._utc_now()),
                    ),
                )
                added_observations += 1

            source_json = manifest.source.model_dump_json() if manifest.source else None
            connection.execute(
                "INSERT INTO imports (dataset_id, import_id, format_version, observation_count, "
                "payload_count, source_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    dataset_id,
                    import_id,
                    INTERCHANGE_VERSION,
                    len(prepared),
                    len(added_payloads),
                    source_json,
                    store._encode_datetime(store._utc_now()),
                ),
            )
            connection.executemany(
                "INSERT INTO import_observations (dataset_id, import_id, kind, observation_id) "
                "VALUES (?, ?, ?, ?)",
                (
                    (dataset_id, import_id, item.kind.value, item.observation_id)
                    for item in prepared
                ),
            )
            current = store._row_to_dataset(store._select_dataset(connection, dataset_id))
            updated = current.model_copy(
                update={
                    "source": current.source or manifest.source,
                    "validation_status": ValidationStatus.VALID,
                    "modified_at": store._utc_now(),
                }
            )
            store._write_dataset(connection, updated)
            result = ImportResult(
                dataset_id=dataset_id,
                import_id=import_id,
                added_observations=added_observations,
                duplicate_observations=duplicate_observations,
                payload_count=len(added_payloads),
                idempotent=False,
            )
            return result
    except sqlite3.IntegrityError as error:
        raise DatasetError(f"could not commit imported observations: {error}") from error
    except Exception:
        for payload_sha256 in promoted_payloads:
            store.payload_store.remove(dataset_id, payload_sha256)
        raise
    finally:
        store.payload_store.remove_stage(stage_directory)


def _prepare_observations(
    manifest: DatasetInterchangeManifest, package_root: Path
) -> tuple[_PreparedObservation, ...]:
    result: list[_PreparedObservation] = []
    try:
        for item in manifest.images:
            source = resolve_package_file(package_root, item.payload_path)
            result.append(
                _PreparedObservation(
                    ObservationKind.IMAGE_FRAME,
                    item.metadata.frame_id,
                    item.metadata.model_dump_json(),
                    source,
                    item.payload_path,
                )
            )
        for item in manifest.imu_samples:
            result.append(
                _PreparedObservation(
                    ObservationKind.IMU_SAMPLE,
                    item.sample_id,
                    item.model_dump_json(),
                )
            )
        for item in manifest.imu_batches:
            result.append(
                _PreparedObservation(
                    ObservationKind.IMU_BATCH,
                    item.observation_id,
                    item.batch.model_dump_json(),
                )
            )
        for item in manifest.calibrations:
            result.append(
                _PreparedObservation(
                    ObservationKind.CAMERA_CALIBRATION,
                    item.calibration_id,
                    item.model_dump_json(),
                )
            )
        for item in manifest.poses:
            kind = ObservationKind.CAMERA_POSE if isinstance(item.pose, CameraPose) else ObservationKind.DRONE_POSE
            result.append(
                _PreparedObservation(kind, item.observation_id, item.pose.model_dump_json())
            )
        for item in manifest.transforms:
            record = {
                "timestamp": json.loads(item.timestamp.model_dump_json()),
                "transform": json.loads(item.transform.model_dump_json()),
                "provenance": item.provenance.value,
            }
            result.append(
                _PreparedObservation(
                    ObservationKind.TRANSFORM,
                    item.observation_id,
                    _canonical_json(record),
                )
            )
        for item in manifest.telemetry:
            result.append(
                _PreparedObservation(
                    ObservationKind.TELEMETRY,
                    item.observation_id,
                    item.telemetry.model_dump_json(),
                )
            )
    except (OSError, UnsafePayloadPathError) as error:
        raise ImportValidationError(f"invalid payload reference: {error}") from error
    return tuple(result)


def _import_fingerprint(
    manifest: DatasetInterchangeManifest,
    observations: tuple[_PreparedObservation, ...],
    staged_payloads: dict[str, StagedPayload],
) -> str:
    payload_hashes = {
        relative_path: staged.sha256
        for relative_path, staged in staged_payloads.items()
    }
    material: dict[str, Any] = {
        "format": manifest.format,
        "format_version": manifest.format_version,
        "source": json.loads(manifest.source.model_dump_json()) if manifest.source else None,
        "observations": [
            {
                "kind": observation.kind.value,
                "observation_id": observation.observation_id,
                "record": json.loads(observation.record_json),
                "source_path": observation.payload_relative_path,
                "payload_sha256": payload_hashes.get(observation.payload_relative_path),
            }
            for observation in sorted(
                observations,
                key=lambda value: (value.kind.value, value.observation_id),
            )
        ],
    }
    return hashlib.sha256(_canonical_json(material).encode("utf-8")).hexdigest()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
