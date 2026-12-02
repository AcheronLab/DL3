"""Filesystem and catalog consistency checks."""

import json

from .catalog import DatasetStore
from .models import (
    ConsistencyReport,
    IntegrityIssue,
    IntegrityReport,
)
from .payloads import UnsafePayloadPathError


def verify_integrity(store: DatasetStore, dataset_id: str) -> IntegrityReport:
    """Verify every cataloged payload against its relative path, size, and SHA-256."""
    store.get_dataset(dataset_id, include_deleted=True)
    issues: list[IntegrityIssue] = []
    checked = 0
    with store._reader() as connection:
        rows = connection.execute(
            "SELECT sha256, storage_path, size_bytes FROM payloads WHERE dataset_id=?",
            (dataset_id,),
        ).fetchall()
    for row in rows:
        checked += 1
        try:
            valid = store.payload_store.verify(
                dataset_id,
                row["storage_path"],
                row["sha256"],
                row["size_bytes"],
            )
        except Exception as error:
            valid = False
            reason = str(error)
        else:
            reason = "missing, corrupt, or mismatched payload"
        if not valid:
            issues.append(
                IntegrityIssue(
                    path=row["storage_path"],
                    reason=reason,
                )
            )
    return IntegrityReport(
        dataset_id=dataset_id,
        checked_payloads=checked,
        issues=tuple(issues),
    )


def check_consistency(store: DatasetStore, dataset_id: str) -> ConsistencyReport:
    """Check catalog references and JSON metadata without changing storage."""
    store.get_dataset(dataset_id, include_deleted=True)
    issues: list[str] = []

    with store._reader() as connection:
        observation_rows = connection.execute(
            "SELECT kind, observation_id, record_json, payload_sha256, source_path "
            "FROM observations WHERE dataset_id=?",
            (dataset_id,),
        ).fetchall()
        payload_rows = connection.execute(
            "SELECT sha256, storage_path, size_bytes FROM payloads WHERE dataset_id=?",
            (dataset_id,),
        ).fetchall()

    payload_by_sha = {row["sha256"]: row for row in payload_rows}
    for row in observation_rows:
        try:
            json.loads(row["record_json"])
        except json.JSONDecodeError:
            issues.append(
                f"observation {row['kind']}:{row['observation_id']} has invalid JSON"
            )
        sha256 = row["payload_sha256"]
        if sha256 is None:
            if row["source_path"] is not None:
                issues.append(
                    f"observation {row['kind']}:{row['observation_id']} has a source path but no payload"
                )
            continue
        payload = payload_by_sha.get(sha256)
        if payload is None:
            issues.append(
                f"observation {row['kind']}:{row['observation_id']} references missing payload {sha256}"
            )
        elif not row["source_path"]:
            issues.append(
                f"observation {row['kind']}:{row['observation_id']} references a payload without a source path"
            )

    try:
        payload_probe = store.payload_store.blob_path(dataset_id, "0" * 64)
    except (OSError, UnsafePayloadPathError) as error:
        issues.append(f"payload storage path is missing or unsafe: {error}")
    else:
        payload_root = payload_probe.parents[2]
        known_paths = {row["storage_path"] for row in payload_rows}
        if payload_root.exists():
            for candidate in payload_root.rglob("*"):
                if candidate.is_symlink():
                    issues.append(
                        f"payload storage contains an unexpected symlink: {candidate}"
                    )
                elif candidate.is_file():
                    relative = candidate.relative_to(store.root).as_posix()
                    if relative not in known_paths:
                        issues.append(f"unregistered payload file: {relative}")

    integrity = verify_integrity(store, dataset_id)
    issues.extend(f"integrity: {issue.path}: {issue.reason}" for issue in integrity.issues)

    return ConsistencyReport(
        dataset_id=dataset_id,
        valid=not issues,
        observation_count=len(observation_rows),
        payload_count=len(payload_rows),
        issues=tuple(issues),
    )
