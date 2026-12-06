"""Shared content-addressed storage for reconstruction artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

from drone3d.contracts.reconstruction import (
    ReconstructionArtifactKind,
    ReconstructionArtifactMetadata,
)


@dataclass(frozen=True)
class ArtifactWriteRequest:
    kind: ReconstructionArtifactKind
    filename: str
    media_type: str
    payload: bytes


class ReconstructionArtifactStore:
    """Persist already serialized reconstruction payloads without format knowledge."""

    def __init__(self, root: object) -> None:
        self.root = Path(root).expanduser().resolve()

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
    ) -> ReconstructionArtifactMetadata:
        self.root.mkdir(parents=True, exist_ok=True)
        dataset_root = self.root / dataset_id
        dataset_root.mkdir(parents=True, exist_ok=True)

        digest = hashlib.sha256(request.payload).hexdigest()
        content_root = dataset_root / digest[:2]
        content_root.mkdir(parents=True, exist_ok=True)
        path = content_root / digest

        if not path.exists():
            temporary = path.with_suffix(".tmp")
            try:
                temporary.write_bytes(request.payload)
                temporary.replace(path)
            except Exception:
                temporary.unlink(missing_ok=True)
                raise
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError("content-addressed reconstruction artifact hash mismatch")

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
        )

    def retrieve(self, *, dataset_id: str, sha256: str, expected_size_bytes: int | None = None) -> bytes:
        if len(sha256) != 64 or any(character not in "0123456789abcdef" for character in sha256):
            raise ValueError("invalid artifact SHA-256")
        root = (self.root / dataset_id / sha256[:2]).resolve()
        if not root.is_relative_to(self.root):
            raise ValueError("artifact path escapes the application artifact store")
        path = root / sha256
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(sha256)
        payload = path.read_bytes()
        if expected_size_bytes is not None and len(payload) != expected_size_bytes:
            raise RuntimeError("reconstruction artifact failed size verification")
        if hashlib.sha256(payload).hexdigest() != sha256:
            raise RuntimeError("reconstruction artifact failed integrity verification")
        return payload

    def cleanup_unreferenced(self, *, dataset_id: str, referenced_sha256: set[str]) -> int:
        dataset_root = self.root / dataset_id
        if not dataset_root.exists():
            return 0
        removed = 0
        for path in dataset_root.glob("[0-9a-f][0-9a-f]/*"):
            if path.is_symlink() or not path.is_file():
                continue
            if path.name not in referenced_sha256:
                path.unlink()
                removed += 1
        return removed

    def path_for(self, *, dataset_id: str, sha256: str) -> Path:
        if len(sha256) != 64 or any(character not in "0123456789abcdef" for character in sha256):
            raise ValueError("invalid artifact SHA-256")
        return self.root / dataset_id / sha256[:2] / sha256
