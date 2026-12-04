"""Shared rollout configuration and on-policy defaults."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
import tomllib

from ego2hand_rl.tasks import TaskSpec, get_task


@dataclass(frozen=True)
class RolloutCfg:
    task: object = field(default_factory=lambda: get_task().config_type())
    seed: int = 42
    worlds: int = 64
    steps_per_world: int = 20
    iterations: int = 109

    def __post_init__(self):
        for value in (self.worlds, self.steps_per_world, self.iterations):
            if type(value) is not int or value <= 0:
                raise ValueError("Worlds, rollout length, and updates must be positive integers")

    @classmethod
    def from_values(cls, values: dict, task: TaskSpec | None = None) -> RolloutCfg:
        task = task or get_task()
        return cls(task=task.config_type(**values.get("task", {})),
                   **{key: value for key, value in values.items() if key not in ("task", "experiment", "run")})


@dataclass(frozen=True)
class TrainCfg(RolloutCfg):
    learning_rate: float = 3e-4

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.learning_rate < float("inf") or (self.worlds * self.steps_per_world) % 4:
            raise ValueError("Require a positive learning rate and a rollout divisible into four minibatches")


def training_values(path: Path | None, task: TaskSpec, algorithm: str) -> dict:
    if path is None:
        return deepcopy(dict(task.training_defaults.get(algorithm, {})))
    with path.open("rb") as stream:
        return tomllib.load(stream)


def load_train_cfg(path: Path | None = None, task: TaskSpec | None = None) -> TrainCfg:
    task = task or get_task()
    return TrainCfg.from_values(training_values(path, task, "ppo"), task)
