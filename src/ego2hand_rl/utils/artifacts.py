"""Explicit artifact locations and byte identity, independent of study imports."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any


def file_pin(path: str | Path) -> dict[str, Any]:
    target = Path(path).resolve(strict=True)
    digest = hashlib.sha256()
    with target.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(target), "bytes": target.stat().st_size, "sha256": digest.hexdigest()}


def verify_file_pin(pin: dict[str, Any]) -> Path:
    target = Path(pin["path"]).resolve(strict=True)
    actual = file_pin(target)
    if actual["bytes"] != pin["bytes"] or actual["sha256"] != pin["sha256"]:
        raise ValueError(f"Artifact bytes changed: {target}")
    return target


def member_pin(path: Path) -> dict[str, Any]:
    """Record the bytes of a member whose relative location is fixed by its schema."""
    return {key: value for key, value in file_pin(path).items() if key != "path"}
