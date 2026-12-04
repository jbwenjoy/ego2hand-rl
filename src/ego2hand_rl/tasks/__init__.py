"""Task definitions and entry points for downstream tasks."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import import_module
from importlib.metadata import entry_points
from typing import Callable


@dataclass(frozen=True)
class TaskSpec:
    name: str
    config_type: type
    make_env: Callable
    policy_interface: str
    training_defaults: Mapping[str, Mapping] = field(default_factory=dict)
    load_scene: Callable | None = None
    evaluate: Callable | None = None
    family: str | None = None
    sim2sim_episode_keys: tuple[str, ...] = ()
    benchmark: Callable | None = None
    reference_schema: str = "ego2hand.reference.v1"
    algorithms: tuple[str, ...] = ("ppo", "sac")
    evaluation_backends: tuple[str, ...] = ("warp", "native", "isaac")
    record_scene_states: bool = False
    ppo_resume_task_fields: frozenset[str] = frozenset()


_BUILTINS = {
    "tracking": ".tracking.floating_hand",
    "tracking.arm_hand_object": ".tracking.arm_hand_object",
    "in_hand.reorient": ".in_hand.reorient",
    "in_hand.spin": ".in_hand.spin",
    "in_hand.bottle_cap": ".in_hand.bottle_cap",
}


def task_names() -> tuple[str, ...]:
    return tuple(sorted({*_BUILTINS, *(entry.name for entry in entry_points(group="ego2hand_rl.tasks"))}))


def get_task(name: str = "tracking") -> TaskSpec:
    if name in _BUILTINS:
        return import_module(_BUILTINS[name], __package__).TASK
    entries = entry_points(group="ego2hand_rl.tasks", name=name)
    if len(entries) != 1:
        raise ValueError(f"Expected one task named {name!r}. Available tasks: {', '.join(task_names())}")
    spec = next(iter(entries)).load()
    if not isinstance(spec, TaskSpec) or spec.name != name:
        raise ValueError(f"Task entry point {name!r} must export a matching TaskSpec")
    return spec
