"""Dependency, code and model provenance for training artifacts."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

from ego2hand_rl.utils.artifacts import member_pin, verify_file_pin


def stack_versions() -> dict:
    result = {}
    for name in ("mujoco", "mujoco-warp", "mjlab", "rsl-rl-lib", "torch", "warp-lang"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def source_hashes() -> dict:
    root = Path(__file__).resolve().parents[1]
    return {path.relative_to(root).as_posix(): member_pin(path)["sha256"] for path in sorted(root.rglob("*.py"))}


def load_checkpoint(path: Path, receipt: dict, device: str):
    model = verify_file_pin({**receipt["model"], "path": path / "model.pt"})
    return torch.load(model, weights_only=True, map_location=device)
