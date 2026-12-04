"""Backend-independent world-frame motion samples."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


@dataclass(frozen=True)
class Trajectory:
    arrays: dict[str, np.ndarray]
    world_frame: str

    def ordered(self, values: str, channels: str, expected: tuple[str, ...]) -> np.ndarray:
        """Return columns in the destination model's named order."""
        array = self.arrays[values]
        if channels not in self.arrays:
            return array  # Legacy input stores the model's order directly.
        labels = self.arrays[channels]
        if labels.ndim != 1 or labels.dtype.kind != "U" or array.ndim < 2 or len(labels) != array.shape[1]:
            raise ValueError(f"Expected one Unicode name in {channels} per {values} column")
        indices = {name: i for i, name in enumerate(labels.tolist())}
        if len(indices) != len(labels) or set(indices) != set(expected):
            raise ValueError(f"{channels} must name exactly the destination channels once each")
        return array[:, [indices[name] for name in expected]]


def load_trajectory(path: Path, world_frame: str, *, joint_space: bool = False) -> Trajectory:
    arrays = load_arrays(path)
    required = {"frames", "time_s", "object", "joints" if joint_space else "wrist"}
    if missing := required - arrays.keys():
        raise ValueError(f"Trajectory is missing {sorted(missing)}")
    frames, times = arrays["frames"], arrays["time_s"]
    if frames.ndim != 1 or frames.dtype.kind not in "iu" or len(frames) < 2 or np.any(frames[1:] <= frames[:-1]):
        raise ValueError("Expected strictly increasing source frame IDs")
    if times.shape != frames.shape or times.dtype.kind != "f" or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Expected finite, increasing source sample times in seconds")
    for name in (("object",) if joint_space else ("wrist", "object")):
        poses = arrays[name]
        if poses.shape != (len(frames), 7) or poses.dtype.kind != "f" or not np.isfinite(poses).all():
            raise ValueError(f"Expected {name} poses with shape ({len(frames)}, 7)")
    if not isinstance(world_frame, str) or not world_frame.strip():
        raise ValueError("Name the source world coordinate frame")
    return Trajectory(arrays, world_frame)
