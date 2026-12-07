"""Shared content-addressed storage for reconstruction artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import stat
from uuid import uuid4

from drone3d.contracts.reconstruction import (
    ReconstructionArtifactKind,
    ReconstructionArtifactMetadata,
)


class ArtifactStoreError(RuntimeError):
    pass


class UnsafeArtifactPathError(ArtifactStoreError):
    pass


class ArtifactIntegrityError(ArtifactStoreError):
    pass


@dataclass(frozen=True)
class ArtifactWriteRequest:
    kind: ReconstructionArtifactKind
    filename: str
    media_type: str
    payload: bytes


class ReconstructionArtifactStore:
    """Persist already serialized reconstruction payloads without format knowledge."""

    def __init__(self, root: object) -> None:
        configured = Path(root).expanduser()
        if configured.is_symlink():
            raise UnsafeArtifactPathError("artifact storage root cannot be a symlink")
        configured.mkdir(parents=True, exist_ok=True)
        self.root = configured.resolve(strict=True)

    @staticmethod
    def _validate_dataset_id(dataset_id: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", dataset_id):
            raise UnsafeArtifactPathError("invalid artifact dataset identifier")

    @staticmethod
    def _validate_digest(digest: str) -> None:
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ArtifactIntegrityError("invalid artifact SHA-256")

    def _safe_child(self, parent: Path, name: str) -> Path:
        if parent.is_symlink():
            raise UnsafeArtifactPathError("artifact storage path cannot contain a symlink")
        candidate = parent / name
        try:
            candidate.resolve(strict=False).relative_to(self.root)
        except (ValueError, RuntimeError) as error:
            raise UnsafeArtifactPathError("artifact path escapes the storage root") from error
        return candidate

    def persist(
        self,
        *,
        dataset_id: str,
        request: ArtifactWriteRequest,
        run_id: str | None = None,
        source_observation_ids: tuple[str, ...] = (),
        coordinate_frame_id: str | None = None,
        scale_status: object | None = None,
        creation_provenance: dict[str, object] | None = None,
        dataset_import_id: str | None = None,
        algorithm_id: str | None = None,
        algorithm_version: str | None = None,
        model_name: str | None = None,
        model_version: str | None = None,
        checkpoint_sha256: str | None = None,
        serializer_format: str | None = None,
        serializer_version: str | None = None,
    ) -> ReconstructionArtifactMetadata:
        self._validate_dataset_id(dataset_id)
        if not request.payload:
            raise ArtifactIntegrityError("artifact payload cannot be empty")
        if not request.filename or Path(request.filename).name != request.filename:
            raise ArtifactStoreError("malformed artifact filename")
        if not request.media_type or "/" not in request.media_type:
            raise ArtifactStoreError("malformed artifact media type")

        self.root.mkdir(parents=True, exist_ok=True)
        if self.root.is_symlink():
            raise UnsafeArtifactPathError("artifact storage root cannot be a symlink")
        dataset_root = self._safe_child(self.root, dataset_id)
        dataset_root.mkdir(parents=True, exist_ok=False) if not dataset_root.exists() else None
        if dataset_root.is_symlink():
            raise UnsafeArtifactPathError("artifact dataset path cannot be a symlink")

        digest = hashlib.sha256(request.payload).hexdigest()
        content_root = self._safe_child(dataset_root, digest[:2])
        content_root.mkdir(parents=True, exist_ok=True)
        if content_root.is_symlink():
            raise UnsafeArtifactPathError("artifact shard path cannot be a symlink")
        path = self._safe_child(content_root, digest)

        if path.exists() or path.is_symlink():
            existing = self._read_verified(path, digest, len(request.payload))
            if existing != request.payload:
                raise ArtifactIntegrityError("content-addressed reconstruction artifact hash mismatch")
        else:
            temporary = content_root / f".artifact-{uuid4().hex}.tmp"
            try:
                temporary.write_bytes(request.payload)
                with temporary.open("rb") as payload_file:
                    os.fsync(payload_file.fileno())
                os.replace(temporary, path)
            except Exception:
                temporary.unlink(missing_ok=True)
                raise

        return ReconstructionArtifactMetadata(
            artifact_id=digest,
            kind=request.kind,
            filename=request.filename,
            media_type=request.media_type,
            sha256=digest,
            size_bytes=len(request.payload),
            storage_reference=f"{dataset_id}/{digest[:2]}/{digest}",
            run_id=run_id,
            dataset_id=dataset_id,
            source_observation_ids=source_observation_ids,
            coordinate_frame_id=coordinate_frame_id,
            scale_status=scale_status,
            creation_provenance=creation_provenance or {},
            dataset_import_id=dataset_import_id,
            algorithm_id=algorithm_id,
            algorithm_version=algorithm_version,
            model_name=model_name,
            model_version=model_version,
            checkpoint_sha256=checkpoint_sha256,
            serializer_format=serializer_format,
            serializer_version=serializer_version,
        )

    def retrieve(self, *, dataset_id: str, sha256: str, expected_size_bytes: int | None = None) -> bytes:
        self._validate_dataset_id(dataset_id)
        self._validate_digest(sha256)
        dataset_root = self._safe_child(self.root, dataset_id)
        shard_root = self._safe_child(dataset_root, sha256[:2])
        path = self._safe_child(shard_root, sha256)
        if path.is_symlink():
            raise UnsafeArtifactPathError("artifact path is a symlink")
        try:
            return self._read_verified(path, sha256, expected_size_bytes)
        except FileNotFoundError:
            raise

    def _read_verified(self, path: Path, digest: str, expected_size: int | None) -> bytes:
        if path.is_symlink():
            raise UnsafeArtifactPathError("artifact path is a symlink")
        flags = os.O_RDONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            descriptor = os.open(path, flags)
            with os.fdopen(descriptor, "rb", closefd=True) as artifact:
                payload = artifact.read()
        except FileNotFoundError:
            raise
        except OSError as error:
            raise UnsafeArtifactPathError("artifact path could not be opened safely") from error
        if expected_size is not None and len(payload) != expected_size:
            raise ArtifactIntegrityError("reconstruction artifact failed size verification")
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ArtifactIntegrityError("reconstruction artifact failed integrity verification")
        return payload

    def cleanup_unreferenced(self, *, dataset_id: str, referenced_sha256: set[str]) -> int:
        self._validate_dataset_id(dataset_id)
        dataset_root = self._safe_child(self.root, dataset_id)
        if not dataset_root.exists() or dataset_root.is_symlink():
            return 0
        removed = 0
        for shard in dataset_root.iterdir():
            if shard.is_symlink() or not shard.is_dir():
                continue
            for path in shard.iterdir():
                if path.is_symlink() or not path.is_file():
                    continue
                if path.name not in referenced_sha256:
                    path.unlink()
                    removed += 1
        return removed

    def path_for(self, *, dataset_id: str, sha256: str) -> Path:
        self._validate_dataset_id(dataset_id)
        self._validate_digest(sha256)
        dataset_root = self._safe_child(self.root, dataset_id)
        shard_root = self._safe_child(dataset_root, sha256[:2])
        return self._safe_child(shard_root, sha256)
