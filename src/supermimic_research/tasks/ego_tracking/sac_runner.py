"""RSL-RL 6 SAC using the same observation, action and physics contract as PPO."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
import time
import tomllib

import torch

from supermimic_research.strict_json import write_json

from .env import TrackingEnv
from .reference import Reference, member_pin
from .runner import POLICY_INTERFACE, RolloutCfg, _code, _versions


@dataclass(frozen=True)
class SacCfg(RolloutCfg):
    learning_rate: float = 3e-4
    hidden_dims: tuple[int, ...] = (256, 256)
    updates_per_iteration: int = 4
    batch_size: int = 256
    warmup_transitions: int = 1024
    return_steps: int = 3
    replay_capacity: int = 131_072

    def __post_init__(self):
        super().__post_init__()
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


def train_sac(references: list[Reference], cfg: SacCfg, output: Path, device: str) -> dict:
    start = time.perf_counter()
    torch.manual_seed(cfg.seed)
    env = TrackingEnv(references, cfg.worlds, device, cfg.task, seed=cfg.seed, training=True)
    output.mkdir(parents=True, exist_ok=False)
    runner = sac_runner(env, cfg, output, device)
    runner.learn(cfg.iterations)
    end = time.perf_counter()
    exposure = env.exposure.cpu().tolist()
    if sum(exposure) != cfg.worlds * cfg.steps_per_world * cfg.iterations:
        raise RuntimeError("Source exposure does not match the collected environment steps")
    if runner.alg.num_critic_updates == 0:
        raise RuntimeError("The configured training budget ended before the first SAC update")
    runner.save(str(output / "model.pt"))
    torch.save(replay_state(runner.alg.storage), output / "replay.pt")
    report = dict(
        schema="ego2hand.sac.v1", policy_interface=POLICY_INTERFACE,
        references=[ref.identity for ref in references], config=asdict(cfg),
        versions=_versions(), code=_code(), device=device,
        completed_iterations=cfg.iterations, environment_steps=sum(exposure), per_reference_steps=exposure,
        critic_updates=runner.alg.num_critic_updates, replay_transitions=runner.alg.storage.size,
        model=member_pin(output / "model.pt"), replay=member_pin(output / "replay.pt"), elapsed_s=end - start,
    )
    write_json(output / "run.json", report)
    return report
