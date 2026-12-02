"""Safe local content-addressed storage for original payload files."""

from dataclasses import dataclass
import hashlib
import mimetypes
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import tempfile

from .models import DATASET_ID_PATTERN


class PayloadError(Exception):
    """Base error for payload operations."""


class UnsafePayloadPathError(PayloadError):
    """A package path escapes its declared root or a blob path is unsafe."""


class PayloadIntegrityError(PayloadError):
    """A stored payload does not match its catalog metadata or digest."""


@dataclass(frozen=True)
class StagedPayload:
    sha256: str
    size_bytes: int
    staged_path: Path
    source_path: str
    media_type: str
    file_format: str


def resolve_package_file(package_root: Path, relative_path: str) -> Path:
    if not relative_path or "\x00" in relative_path or "\\" in relative_path:
        raise UnsafePayloadPathError("payload path must be a nonempty POSIX relative path")
    posix_path = PurePosixPath(relative_path)
    windows_path = PureWindowsPath(relative_path)
    if posix_path.is_absolute() or windows_path.is_absolute() or windows_path.drive:
        raise UnsafePayloadPathError("absolute payload paths are not allowed")
    if any(part in {"", ".", ".."} for part in relative_path.split("/")):
        raise UnsafePayloadPathError("payload path traversal is not allowed")

    root = package_root.resolve(strict=True)
    candidate = (root / Path(*posix_path.parts)).resolve(strict=True)
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise UnsafePayloadPathError("payload path resolves outside the package root") from error
    if not candidate.is_file():
        raise UnsafePayloadPathError("payload path must identify a regular file")
    return candidate


def stage_payload(source: Path, stage_directory: Path, relative_name: str) -> StagedPayload:
    stage_directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size_bytes = 0
    descriptor, temporary_name = tempfile.mkstemp(prefix="payload-", dir=stage_directory)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as destination, source.open("rb") as origin:
            while chunk := origin.read(1024 * 1024):
                destination.write(chunk)
                digest.update(chunk)
                size_bytes += len(chunk)
            destination.flush()
            os.fsync(destination.fileno())
        sha256 = digest.hexdigest()
        staged_path = stage_directory / sha256
        if staged_path.exists():
            temporary_path.unlink()
        else:
            temporary_path.rename(staged_path)
        suffix = Path(relative_name).suffix.lower()
        media_type = mimetypes.guess_type(relative_name)[0] or "application/octet-stream"
        return StagedPayload(
            sha256=sha256,
            size_bytes=size_bytes,
            staged_path=staged_path,
            source_path=relative_name,
            media_type=media_type,
            file_format=suffix.lstrip(".") or "unknown",
        )
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


class LocalPayloadStore:
    """Immutable content-addressed files under ``datasets/<id>/payloads``."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.datasets_root = self.root / "datasets"

    def relative_blob_path(self, dataset_id: str, sha256: str) -> str:
        if not DATASET_ID_PATTERN.fullmatch(dataset_id) or dataset_id in {".", ".."}:
            raise UnsafePayloadPathError("invalid dataset identifier")
        if len(sha256) != 64 or any(character not in "0123456789abcdef" for character in sha256):
            raise UnsafePayloadPathError("invalid SHA-256 digest")
        return f"datasets/{dataset_id}/payloads/sha256/{sha256[:2]}/{sha256}"

    def blob_path(self, dataset_id: str, sha256: str) -> Path:
        relative_path = self.relative_blob_path(dataset_id, sha256)
        if self.root.is_symlink() or self.root.resolve(strict=True) != self.root:
            raise UnsafePayloadPathError("storage root cannot be a symlink")
        if self.datasets_root.is_symlink():
            raise UnsafePayloadPathError("datasets directory cannot be a symlink")
        resolved_datasets_root = self.datasets_root.resolve(strict=True)
        try:
            resolved_datasets_root.relative_to(self.root)
        except ValueError as error:
            raise UnsafePayloadPathError("datasets directory escapes the storage root") from error

        dataset_root = self.datasets_root / dataset_id
        if dataset_root.is_symlink():
            raise UnsafePayloadPathError("dataset storage directory cannot be a symlink")
        resolved_dataset_root = dataset_root.resolve(strict=True)
        if not resolved_dataset_root.is_dir():
            raise UnsafePayloadPathError("dataset storage path must be a directory")
        try:
            resolved_dataset_root.relative_to(resolved_datasets_root)
        except ValueError as error:
            raise UnsafePayloadPathError("dataset storage path escapes the storage root") from error

        candidate = self.root / relative_path
        parent = candidate.parent
        while parent != dataset_root:
            if parent.is_symlink():
                raise UnsafePayloadPathError("payload storage directories cannot be symlinks")
            parent = parent.parent
        if candidate.is_symlink():
            raise UnsafePayloadPathError("payload file cannot be a symlink")
        resolved_candidate = candidate.resolve()
        try:
            resolved_candidate.relative_to(resolved_dataset_root)
        except ValueError as error:
            raise UnsafePayloadPathError("payload storage path escapes its dataset") from error
        return candidate

    def promote(self, dataset_id: str, staged: StagedPayload) -> tuple[str, bool]:
        destination = self.blob_path(dataset_id, staged.sha256)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination = self.blob_path(dataset_id, staged.sha256)
        relative_path = self.relative_blob_path(dataset_id, staged.sha256)
        try:
            os.link(staged.staged_path, destination)
            return relative_path, True
        except FileExistsError:
            if not self.verify_file(destination, staged.sha256, staged.size_bytes):
                raise PayloadIntegrityError("existing content-addressed payload is corrupt")
            return relative_path, False

    @staticmethod
    def verify_file(path: Path, expected_sha256: str, expected_size: int) -> bool:
        if path.is_symlink() or not path.is_file() or path.stat().st_size != expected_size:
            return False
        digest = hashlib.sha256()
        with path.open("rb") as payload_file:
            while chunk := payload_file.read(1024 * 1024):
                digest.update(chunk)
        return digest.hexdigest() == expected_sha256

    def verify(self, dataset_id: str, relative_path: str, sha256: str, size_bytes: int) -> bool:
        expected_path = self.relative_blob_path(dataset_id, sha256)
        if relative_path != expected_path:
            raise UnsafePayloadPathError("catalog payload path does not match its content address")
        return self.verify_file(self.blob_path(dataset_id, sha256), sha256, size_bytes)

    def remove(self, dataset_id: str, sha256: str) -> None:
        self.blob_path(dataset_id, sha256).unlink(missing_ok=True)

    def remove_stage(self, stage_directory: Path) -> None:
        staging_root = self.root / ".staging"
        if self.root.is_symlink() or self.root.resolve(strict=True) != self.root:
            raise UnsafePayloadPathError("storage root cannot be a symlink")
        if staging_root.is_symlink():
            raise UnsafePayloadPathError("staging directory cannot be a symlink")
        resolved_staging_root = staging_root.resolve(strict=True)
        try:
            resolved_staging_root.relative_to(self.root)
        except ValueError as error:
            raise UnsafePayloadPathError("staging directory escapes the storage root") from error
        if stage_directory.is_symlink():
            raise UnsafePayloadPathError("staging session cannot be a symlink")
        resolved = stage_directory.resolve()
        try:
            relative = resolved.relative_to(resolved_staging_root)
        except ValueError as error:
            raise UnsafePayloadPathError("staging path escapes the storage root") from error
        if len(relative.parts) != 1:
            raise UnsafePayloadPathError("staging session must be a direct child of .staging")
        if resolved.exists():
            shutil.rmtree(resolved)
