"""Recorded initial state and actual actuator commands at physics rate."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from ego2hand_rl.data.trajectory import load_arrays


@dataclass(frozen=True)
class Controls:
    qpos: np.ndarray
    qvel: np.ndarray
    initial_ctrl: np.ndarray
    frame_end: np.ndarray
    ctrl: np.ndarray
    wrist: np.ndarray

    def validate(self, model: mujoco.MjModel, *, wrist_channels: int = 6) -> None:
        count = len(self.frame_end)
        if (
            self.frame_end.shape != (count,) or count < 2 or self.frame_end.dtype.kind not in "iu"
            or self.frame_end[0] != 0 or np.any(np.diff(self.frame_end.astype(np.int64)) <= 0)
        ):
            raise ValueError("Invalid substep boundaries")
        steps = int(self.frame_end[-1])
        velocities = 1 if wrist_channels == 0 and self.qvel.shape == (1, model.nv) else count
        for value, shape in (
            (self.qpos, (count, model.nq)), (self.qvel, (velocities, model.nv)),
            (self.initial_ctrl, (model.nu,)), (self.ctrl, (steps, model.nu)), (self.wrist, (steps, wrist_channels)),
        ):
            if value.shape != shape or value.dtype.kind != "f" or not np.isfinite(value).all():
                raise ValueError(f"Expected a finite recorded array of shape {shape}")


def read_controls(path: Path) -> Controls:
    return Controls(**load_arrays(path))
