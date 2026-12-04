"""RSL-RL 6 SAC using the same observation, action and physics contract as PPO."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
import os
from pathlib import Path
import time

import torch
from tensordict import TensorDict

from ego2hand_rl.rl.checkpoints import load_checkpoint, source_hashes, stack_versions
from ego2hand_rl.rl.config import RolloutCfg, training_values
from ego2hand_rl.rl.algorithms.imagination import ImaginationCfg
from ego2hand_rl.rl.policy import export_policy
from ego2hand_rl.rl.training import RunOptions, TrainingRun, learn_with_checkpoints, read_checkpoint
from ego2hand_rl.tasks import TaskSpec, get_task
from ego2hand_rl.tasks.run import TaskRun
from ego2hand_rl.utils.artifacts import member_pin, verify_file_pin
from ego2hand_rl.utils.tensors import restore, snapshot


TRAINING_INTERFACE = "wuji_float_wrist.rsl6_sac.v1"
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


def load_sac_cfg(path: Path | None = None, task: TaskSpec | None = None) -> SacCfg:
    task = task or get_task()
    return SacCfg.from_values(training_values(path, task, "sac"), task)


def sac_runner(env, cfg: SacCfg, folder: Path | None, device: str, options: RunOptions | None = None):
    if version("rsl-rl-lib") != "6.0.0":
        raise ValueError("The SAC runner requires the isolated RSL-RL 6.0.0 profile")
    from rsl_rl.runners import OffPolicyRunner

    config = dict(
        seed=cfg.seed, num_steps_per_env=cfg.steps_per_world, save_interval=cfg.iterations,
        logger=options.writer() if options else "tensorboard", obs_groups={"actor": ["policy"], "critic": ["policy"]},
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
            class_name="ego2hand_rl.rl.algorithms.imagined_sac:ImaginedSAC",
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


def continuation_state(runner, device: str) -> dict:
    env, alg = runner.env, runner.alg
    return dict(
        schema="ego2hand.sac-continuation.v1", **env.continuation_state(),
        learner=snapshot(alg, SAC_STATE_FIELDS), actor_loaded=alg._actor_loaded,
        pending_normalization_steps=alg._num_steps_since_update, torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None,
    )


def restore_continuation(runner, state: dict, device: str) -> None:
    if state["schema"] != "ego2hand.sac-continuation.v1":
        raise ValueError("Unsupported SAC continuation state")
    env, alg = runner.env, runner.alg
    env.restore_continuation(state)
    restore(alg, SAC_STATE_FIELDS, state["learner"])
    alg._actor_loaded = state["actor_loaded"]
    alg._num_steps_since_update = state["pending_normalization_steps"]
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    torch.set_rng_state(state["torch_rng"])


def _load_payload(run: Path, receipt: dict, kind: str):
    path = verify_file_pin({**receipt[kind], "path": run / f"{kind}.pt"})
    return torch.load(path, map_location="cpu", weights_only=True)


def train_sac(job: TaskRun, cfg: SacCfg, output: Path, device: str, resume: Path | None = None,
              *, options: RunOptions = RunOptions(), video=None) -> dict:
    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        raise ValueError("SAC uses one process")
    task = job.task
    schema = "ego2hand.sac.v1" if job.legacy else "ego2hand.sac.v2"
    interface = TRAINING_INTERFACE if job.legacy else "rsl_rl.sac.v2"
    versions, code = stack_versions(), source_hashes()
    checkpoint = read_checkpoint(resume) if resume else None
    previous = checkpoint.receipt if checkpoint else None
    if previous:
        if (previous["schema"] != schema or previous.get("training_interface") != interface
                or "continuation" not in previous):
            raise ValueError("This SAC checkpoint lacks complete continuation state; its actor can still be evaluated")
        if previous.get("task", "tracking") != task.name or previous.get("policy_interface", task.policy_interface) != task.policy_interface:
            raise ValueError("SAC checkpoint uses a different task or policy interface")
        if (
            replace(SacCfg.from_values(previous["config"], task), iterations=cfg.iterations) != cfg
            or not job.matches(previous) or previous["versions"] != versions or previous["device"] != device
        ):
            raise ValueError("SAC continuation requires the same configuration, inputs, device and versions")
    start = time.perf_counter()
    segment = TrainingRun(output, config=cfg, algorithm="sac", task=task, inputs=job.inputs,
                          versions=versions, code=code, device=device, options=options,
                          previous=checkpoint, segment_seed=cfg.seed)
    torch.manual_seed(cfg.seed)
    env = job.make_env(cfg.worlds, device, cfg.task, seed=cfg.seed, training=True)
    contract = env.policy_contract() if hasattr(env, "policy_contract") else None
    if previous and previous.get("policy_contract", contract) != contract:
        raise ValueError("SAC continuation requires the same observation and action contract")
    simulation_env = env
    if options.action_diagnostics:
        from ego2hand_rl.rl.diagnostics import ActionDiagnostics

        simulation_env = ActionDiagnostics(env)
    runner = sac_runner(simulation_env, cfg, output, device, options)
    if previous:
        runner.alg.load(load_checkpoint(checkpoint.folder, previous, device), None, strict=True)
        restore_replay(runner.alg.storage, _load_payload(checkpoint.folder, previous, "replay"))
        restore_continuation(runner, _load_payload(checkpoint.folder, previous, "continuation"), device)
        runner.current_learning_iteration = segment.prior_iterations

    def save(folder, counters, final, save_model):
        steps = job.step_report(env, counters["total_environment_steps"])
        torch.save(continuation_state(runner, device), folder / "continuation.pt")
        save_model(str(folder / "model.pt"))
        torch.save(replay_state(runner.alg.storage), folder / "replay.pt")
        report = dict(
            schema=schema, task=task.name, policy_interface=task.policy_interface, training_interface=interface,
            **job.inputs, **steps, **counters, config=asdict(cfg), versions=versions, code=code, device=device,
            new_environment_steps=counters["environment_steps"],
            critic_updates=runner.alg.num_critic_updates, replay_transitions=runner.alg.storage.size,
            model=member_pin(folder / "model.pt"), replay=member_pin(folder / "replay.pt"),
            elapsed_s=time.perf_counter() - start, continuation=member_pin(folder / "continuation.pt"),
            resumed_from=str(checkpoint.folder) if checkpoint else None,
        )
        if cfg.imagination:
            report["imagination"] = runner.alg.imagination_metrics()
        progress = getattr(env, "progress_state", lambda: None)()
        if progress is not None:
            report["environment_progress"] = progress
        if contract is not None:
            report["policy_contract"] = contract
            report["policy"] = export_policy(
                runner.alg.get_policy(), env, cfg, job, folder, onnx=final and options.onnx,
            )
        return report

    def after_update(completed, save_model):
        segment.after_update(completed, lambda folder, counters, final: save(
            folder, counters, final, save_model,
        ), video)

    try:
        learn_with_checkpoints(runner, cfg.iterations, after_update)
        return segment.result()
    finally:
        if hasattr(env, "close"):
            env.close()
