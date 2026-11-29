"""RSL-RL 6 SAC using the same observation, action and physics contract as PPO."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
import json
from pathlib import Path
import time
import tomllib

import torch
from tensordict import TensorDict

from supermimic_research.artifacts import verify_file_pin
from supermimic_research.learning.torch_imagination import ImaginationCfg
from supermimic_research.strict_json import write_json

from .env import TrackingEnv
from .reference import Reference, member_pin
from .runner import POLICY_INTERFACE, RolloutCfg, _checkpoint, _code, _versions


TRAINING_INTERFACE = "wuji_float_wrist.rsl6_sac.v1"
SIM_STATE_FIELDS = ("time", "qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied", "qacc_warmstart")
ENV_STATE_FIELDS = ("slot", "frame", "action", "episode_length_buf", "exposure")
SAC_STATE_FIELDS = ("_returns", "_return_history", "_noise", "_noise_steps_left")
REPLAY_OBSERVATIONS = ("observations", "next_observations")
REPLAY_SIGNALS = ("actions", "rewards", "dones", "terminated")


@dataclass(frozen=True)
class SacCfg(RolloutCfg):
    learning_rate: float = 3e-4
    hidden_dims: tuple[int, ...] = (256, 256)
    updates_per_iteration: int = 4
    batch_size: int = 256
    warmup_transitions: int = 1024
    return_steps: int = 3
    replay_capacity: int = 131_072
    imagination: ImaginationCfg | None = None

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "hidden_dims", tuple(self.hidden_dims))
        if not 0 < self.learning_rate < float("inf"):
            raise ValueError("Learning rate must be finite and positive")
        for value in (*self.hidden_dims, self.updates_per_iteration, self.batch_size,
                      self.return_steps, self.replay_capacity):
            if type(value) is not int or value < 1:
                raise ValueError("SAC dimensions and budgets must be positive integers")
        if type(self.warmup_transitions) is not int or self.warmup_transitions < 0:
            raise ValueError("Warmup transitions must be a nonnegative integer")
        if self.replay_capacity // self.worlds * self.worlds < max(
            self.return_steps * self.worlds, self.warmup_transitions,
        ):
            raise ValueError("Replay cannot hold the warmup and n-step horizon at this batch size")
        if isinstance(self.imagination, dict):
            object.__setattr__(self, "imagination", ImaginationCfg(**self.imagination))
        if self.imagination and self.imagination.history > self.replay_capacity // self.worlds:
            raise ValueError("Replay cannot hold the world-model history")


def load_sac_cfg(path: Path) -> SacCfg:
    with path.open("rb") as stream:
        return SacCfg.from_values(tomllib.load(stream))


def sac_runner(env: TrackingEnv, cfg: SacCfg, folder: Path | None, device: str):
    if version("rsl-rl-lib") != "6.0.0":
        raise ValueError("The SAC runner requires the isolated RSL-RL 6.0.0 profile")
    from rsl_rl.runners import OffPolicyRunner

    config = dict(
        seed=cfg.seed, num_steps_per_env=cfg.steps_per_world, save_interval=cfg.iterations,
        logger="tensorboard", obs_groups={"actor": ["policy"], "critic": ["policy"]},
        actor=dict(
            class_name="MLPModel", hidden_dims=cfg.hidden_dims, obs_normalization=True,
            distribution_cfg={"class_name": "SquashedGaussianDistribution"},
        ),
        critic=dict(class_name="QMLPModel", hidden_dims=cfg.hidden_dims, obs_normalization=True),
        algorithm=dict(
            class_name="SAC", actor_learning_rate=cfg.learning_rate, critic_learning_rate=cfg.learning_rate,
            alpha_learning_rate=cfg.learning_rate, num_updates=cfg.updates_per_iteration,
            batch_size=cfg.batch_size, num_return_steps=cfg.return_steps,
            num_warmup_transitions=cfg.warmup_transitions, replay_buffer_capacity=cfg.replay_capacity,
        ),
    )
    if cfg.imagination:
        config["algorithm"].update(
            class_name="supermimic_research.tasks.ego_tracking.imagined_sac:ImaginedSAC",
            imagination=asdict(cfg.imagination), observation_dim=env.get_observations()["policy"].shape[-1],
        )
    return OffPolicyRunner(env, config, log_dir=str(folder) if folder else None, device=device)


def replay_state(buffer) -> dict:
    """Preserve active ring slots and metadata. Unwritten storage contains no data."""
    slots = slice(0, buffer.num_steps)
    return dict(
        schema="ego2hand.rsl6-replay.v1", num_slots=buffer.num_slots, num_envs=buffer.num_envs,
        occupied_steps=buffer.num_steps, write_index=buffer.step,
        observations=buffer.observations[slots].cpu().to_dict(),
        next_observations=buffer.next_observations[slots].cpu().to_dict(),
        actions=buffer.actions[slots].cpu(), rewards=buffer.rewards[slots].cpu(),
        dones=buffer.dones[slots].cpu(), terminated=buffer.terminated[slots].cpu(),
    )


def restore_replay(buffer, state: dict) -> None:
    """Restore the occupied physical slots and both RSL-RL 6.0 cursor copies."""
    steps, cursor = state["occupied_steps"], state["write_index"]
    if (
        state["schema"] != "ego2hand.rsl6-replay.v1"
        or buffer.num_envs != state["num_envs"] or buffer.num_slots != state["num_slots"]
        or buffer.size or not 0 < steps <= buffer.num_slots or not 0 <= cursor < buffer.num_slots
        or (steps < buffer.num_slots and cursor != steps)
    ):
        raise ValueError("Checkpoint replay layout or cursor does not match the empty learner buffer")
    shape = (steps, buffer.num_envs)
    fields = {
        name: TensorDict(state[name], batch_size=shape) for name in REPLAY_OBSERVATIONS
    }
    for name in REPLAY_SIGNALS:
        value = state[name]
        if tuple(value.shape[:2]) != shape:
            raise ValueError(f"Invalid replay {name} shape")
        fields[name] = value

    first = buffer.Transition()
    for name, value in fields.items():
        setattr(first, name, value[0])
    buffer.add_transition(first)
    for name, value in fields.items():
        getattr(buffer, name)[:steps].copy_(value.to(buffer.device))
    buffer.num_steps = steps
    buffer.step = cursor
    buffer._num_steps_tensor.fill_(steps)
    buffer.write_index.fill_(cursor)


def _snapshot(owner, names):
    result = {}
    for name in names:
        value = getattr(owner, name)
        result[name] = None if value is None else value.detach().cpu().clone()
    return result


def _restore(owner, names, saved):
    if set(saved) != set(names):
        raise ValueError("Checkpoint state fields do not match the runtime")
    for name in names:
        target, value = getattr(owner, name), saved[name]
        if target is None and value is None:
            continue
        if target is None or value is None or target.shape != value.shape or target.dtype != value.dtype:
            raise ValueError(f"Checkpoint tensor {name} has the wrong shape or dtype")
        target.copy_(value)


def continuation_state(runner, device: str) -> dict:
    env, alg = runner.env, runner.alg
    return dict(
        schema="ego2hand.sac-continuation.v1", physics=_snapshot(env.data, SIM_STATE_FIELDS),
        environment=_snapshot(env, ENV_STATE_FIELDS), environment_rng=env.rng.get_state(),
        control_intervals=env.common_step_counter, physics_substeps=env.step_guard.substep,
        learner=_snapshot(alg, SAC_STATE_FIELDS), actor_loaded=alg._actor_loaded,
        pending_normalization_steps=alg._num_steps_since_update, torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None,
    )


def restore_continuation(runner, state: dict, device: str) -> None:
    if state["schema"] != "ego2hand.sac-continuation.v1":
        raise ValueError("Unsupported SAC continuation state")
    env, alg = runner.env, runner.alg
    _restore(env.data, SIM_STATE_FIELDS, state["physics"])
    _restore(env, ENV_STATE_FIELDS, state["environment"])
    env.rng.set_state(state["environment_rng"])
    env.common_step_counter = state["control_intervals"]
    env.step_guard.substep = state["physics_substeps"]
    env.sim.forward()
    env.data.qacc_warmstart.copy_(state["physics"]["qacc_warmstart"])
    env.step_guard.reset(env.world_ids)
    _restore(alg, SAC_STATE_FIELDS, state["learner"])
    alg._actor_loaded = state["actor_loaded"]
    alg._num_steps_since_update = state["pending_normalization_steps"]
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    torch.set_rng_state(state["torch_rng"])


def _load_payload(run: Path, receipt: dict, kind: str):
    path = verify_file_pin({**receipt[kind], "path": run / f"{kind}.pt"})
    return torch.load(path, map_location="cpu", weights_only=True)


def train_sac(
    references: list[Reference], cfg: SacCfg, output: Path, device: str, resume: Path | None = None,
) -> dict:
    versions, code = _versions(), _code()
    identity = [ref.identity for ref in references]
    previous = None
    if resume:
        previous = json.loads((resume / "run.json").read_text(encoding="utf-8"))
        if previous.get("training_interface") != TRAINING_INTERFACE or "continuation" not in previous:
            raise ValueError("This SAC checkpoint lacks complete continuation state; its actor can still be evaluated")
        old = SacCfg.from_values(previous["config"])
        if (
            replace(old, iterations=cfg.iterations) != cfg or previous["references"] != identity
            or previous["versions"] != versions or previous["device"] != device
        ):
            raise ValueError("SAC continuation requires the same configuration, references, device and versions")
    start = time.perf_counter()
    torch.manual_seed(cfg.seed)
    env = TrackingEnv(references, cfg.worlds, device, cfg.task, seed=cfg.seed, training=True)
    output.mkdir(parents=True, exist_ok=False)
    runner = sac_runner(env, cfg, output, device)
    completed = 0
    history_steps = 0
    if previous:
        runner.alg.load(_checkpoint(resume, previous, device), None, strict=True)
        restore_replay(runner.alg.storage, _load_payload(resume, previous, "replay"))
        restore_continuation(runner, _load_payload(resume, previous, "continuation"), device)
        completed, history_steps = previous["completed_iterations"], previous["environment_steps"]
        runner.current_learning_iteration = completed
    runner.learn(cfg.iterations)
    end = time.perf_counter()
    exposure = env.exposure.cpu().tolist()
    new_steps = cfg.worlds * cfg.steps_per_world * cfg.iterations
    if sum(exposure) != history_steps + new_steps:
        raise RuntimeError("Source exposure does not match the collected environment steps")
    torch.save(continuation_state(runner, device), output / "continuation.pt")
    runner.save(str(output / "model.pt"))
    torch.save(replay_state(runner.alg.storage), output / "replay.pt")
    report = dict(
        schema="ego2hand.sac.v1", policy_interface=POLICY_INTERFACE,
        training_interface=TRAINING_INTERFACE, references=identity, config=asdict(cfg),
        versions=versions, code=code, device=device,
        completed_iterations=completed + cfg.iterations, environment_steps=sum(exposure),
        new_environment_steps=new_steps, per_reference_steps=exposure,
        critic_updates=runner.alg.num_critic_updates, replay_transitions=runner.alg.storage.size,
        model=member_pin(output / "model.pt"), replay=member_pin(output / "replay.pt"), elapsed_s=end - start,
        continuation=member_pin(output / "continuation.pt"), resumed_from=str(resume.resolve()) if resume else None,
    )
    if cfg.imagination:
        report["imagination"] = runner.alg.imagination_metrics()
    write_json(output / "run.json", report)
    return report
