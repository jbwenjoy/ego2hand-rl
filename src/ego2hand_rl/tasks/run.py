"""Resolve task inputs before entering an algorithm's training loop."""

from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Callable

from ego2hand_rl.envs.backends import BackendCfg
from ego2hand_rl.tasks import TaskSpec


@dataclass(frozen=True)
class TaskRun:
    task: TaskSpec
    make_env: Callable
    inputs: dict
    step_report: Callable

    @property
    def legacy(self) -> bool:
        return self.task.load_scene is None

    def matches(self, receipt: dict) -> bool:
        return all(receipt.get(key) == value for key, value in self.inputs.items())


def _reference_steps(env, expected: int) -> dict:
    import torch.distributed as dist

    counts = env.exposure.detach().clone()
    if dist.is_initialized():
        dist.all_reduce(counts)
    exposure = counts.cpu().tolist()
    if sum(exposure) != expected:
        raise RuntimeError("Source exposure does not match the collected environment steps")
    result = {"per_reference_steps": exposure}
    if hasattr(env, "physics_report"):
        result["physics"] = env.physics_report
    return result


def _scene_steps(env, expected: int) -> dict:
    import torch.distributed as dist

    rank_count = dist.get_world_size() if dist.is_initialized() else 1
    if env.unwrapped.common_step_counter * env.num_envs * rank_count != expected:
        raise RuntimeError("Environment step count does not match the collection budget")
    return {"physics": env.physics_report}


def reference_run(task: TaskSpec, references: list[Path]) -> TaskRun:
    from ego2hand_rl.data.reference import load_reference

    bank = [load_reference(path) for path in references]
    if any(ref.manifest["schema"] != task.reference_schema for ref in bank):
        raise ValueError(f"Task {task.name!r} requires {task.reference_schema} reference bundles")
    return TaskRun(task, partial(task.make_env, bank), {"references": [ref.identity for ref in bank]},
                   _reference_steps)


def scene_run(task: TaskSpec, path: Path, robot_model: Path | None, backend: BackendCfg) -> TaskRun:
    if task.load_scene is None:
        raise ValueError(f"Task {task.name!r} requires a prepared reference")
    scene = task.load_scene(path, robot_model, engine=backend.engine)
    inputs = {"scene": scene.provenance, "backend": asdict(backend)}
    return TaskRun(task, partial(task.make_env, scene, backend=backend), inputs, _scene_steps)
