"""Task definitions and entry points for downstream tasks."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Callable


@dataclass(frozen=True)
class TaskSpec:
    name: str
    config_type: type
    make_env: Callable
    policy_interface: str
    training_defaults: Mapping[str, Mapping] = field(default_factory=dict)


def task_names() -> tuple[str, ...]:
    return tuple(sorted({"tracking", *(entry.name for entry in entry_points(group="ego2hand_rl.tasks"))}))


def get_task(name: str = "tracking") -> TaskSpec:
    if name == "tracking":
        from .tracking import TRACKING

        return TRACKING
    entries = entry_points(group="ego2hand_rl.tasks", name=name)
    if len(entries) != 1:
        raise ValueError(f"Expected one task named {name!r}. Available tasks: {', '.join(task_names())}")
    spec = next(iter(entries)).load()
    if not isinstance(spec, TaskSpec) or spec.name != name:
        raise ValueError(f"Task entry point {name!r} must export a matching TaskSpec")
    return spec
