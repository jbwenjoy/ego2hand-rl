"""Local PPO training and deterministic policy playback through the same task."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from importlib.metadata import version
import json
from pathlib import Path
import time
import tomllib

import numpy as np
import torch
from mjlab.rl import MjlabOnPolicyRunner, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from supermimic_research.artifacts import verify_file_pin
from supermimic_research.strict_json import write_json

from .env import TrackingCfg, TrackingEnv
from .reference import Reference, member_pin


POLICY_INTERFACE = "wuji_float_wrist_residual.v1"
TRAINING_INTERFACE = "wuji_float_wrist_ppo.v1"


@dataclass(frozen=True)
class RolloutCfg:
    task: TrackingCfg = field(default_factory=TrackingCfg)
    seed: int = 42
    worlds: int = 64
    steps_per_world: int = 20
    iterations: int = 109

    def __post_init__(self):
        for value in (self.worlds, self.steps_per_world, self.iterations):
            if type(value) is not int or value <= 0:
                raise ValueError("Worlds, rollout length, and updates must be positive integers")

    @classmethod
    def from_values(cls, values: dict) -> RolloutCfg:
        return cls(task=TrackingCfg(**values.get("task", {})), **{k: v for k, v in values.items() if k != "task"})


@dataclass(frozen=True)
class TrainCfg(RolloutCfg):
    learning_rate: float = 3e-4

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.learning_rate < float("inf") or (self.worlds * self.steps_per_world) % 4:
            raise ValueError("Require a positive learning rate and a rollout divisible into four minibatches")


def load_train_cfg(path: Path) -> TrainCfg:
    with path.open("rb") as stream:
        return TrainCfg.from_values(tomllib.load(stream))


def _versions() -> dict:
    return {name: version(name) for name in ("mujoco", "mujoco-warp", "mjlab", "rsl-rl-lib", "torch", "warp-lang")}


def _code() -> dict:
    return {path.name: member_pin(path)["sha256"] for path in sorted(Path(__file__).parent.glob("*.py"))}


def _runner(env, cfg: TrainCfg, folder: Path | None, device: str) -> MjlabOnPolicyRunner:
    runner = RslRlOnPolicyRunnerCfg(
        seed=cfg.seed, num_steps_per_env=cfg.steps_per_world, max_iterations=cfg.iterations,
        obs_groups={"actor": ("policy",), "critic": ("policy",)}, logger="tensorboard",
        upload_model=False, save_interval=cfg.iterations,
        algorithm=RslRlPpoAlgorithmCfg(learning_rate=cfg.learning_rate),
    )
    runner.actor.obs_normalization = runner.critic.obs_normalization = True
    return MjlabOnPolicyRunner(env, asdict(runner), log_dir=str(folder) if folder else None, device=device)


def _checkpoint(path: Path, receipt: dict, device: str):
    model = verify_file_pin({**receipt["model"], "path": path / "model.pt"})
    return torch.load(model, weights_only=True, map_location=device)


def train(references: list[Reference], cfg: TrainCfg, output: Path, device: str, resume: Path | None) -> dict:
    identity = [ref.identity for ref in references]
    versions = _versions()
    code = _code()
    previous = None
    if resume:
        previous = json.loads((resume / "run.json").read_bytes())
        old_cfg = {**previous["config"], "iterations": cfg.iterations}
        if (
            previous["schema"] != "ego2hand.ppo.v1" or previous["references"] != identity
            or previous.get("policy_interface", POLICY_INTERFACE) != POLICY_INTERFACE
            or previous.get("training_interface", TRAINING_INTERFACE) != TRAINING_INTERFACE
            or old_cfg != asdict(cfg) or previous["versions"] != versions
        ):
            raise ValueError("PPO continuation requires the same reference bank, training interface, configuration and stack")
    start = time.perf_counter()
    seed = cfg.seed + (previous["completed_iterations"] if previous else 0)
    torch.manual_seed(seed)
    env = TrackingEnv(references, cfg.worlds, device, cfg.task, seed=seed, training=True)
    output.mkdir(parents=True, exist_ok=False)
    runner = _runner(env, cfg, output, device)
    if previous:
        runner.alg.load(_checkpoint(resume, previous, device), None, strict=True)
        runner.current_learning_iteration = previous["completed_iterations"]
    before = time.perf_counter()
    runner.learn(cfg.iterations)
    end = time.perf_counter()
    runner.save(str(output / "model.pt"))
    per_reference = env.exposure.cpu().tolist()
    expected = cfg.worlds * cfg.steps_per_world * cfg.iterations
    if sum(per_reference) != expected:
        raise RuntimeError("Source exposure does not match the collected environment steps")
    completed = cfg.iterations + (previous["completed_iterations"] if previous else 0)
    report = dict(
        schema="ego2hand.ppo.v1", policy_interface=POLICY_INTERFACE, training_interface=TRAINING_INTERFACE,
        references=identity,
        config=asdict(cfg), versions=versions, code=code, device=device,
        completed_iterations=completed, environment_steps=expected, per_reference_steps=per_reference,
        initialization_s=before - start, learning_s=end - before, elapsed_s=time.perf_counter() - start,
        continuation_from=str(resume.resolve()) if resume else None, model=member_pin(output / "model.pt"),
    )
    write_json(output / "run.json", report)
    return report


@torch.inference_mode()
def infer(reference: Reference, output: Path, device: str, run: Path | None, config: TrainCfg | None) -> dict:
    start = time.perf_counter()
    receipt = json.loads((run / "run.json").read_bytes()) if run else None
    # The original v1 receipts used this interface before labelling it explicitly.
    # Code hashes are provenance. Changes to learning or action semantics need new interfaces.
    if receipt and (
        receipt["schema"] not in ("ego2hand.ppo.v1", "ego2hand.sac.v1")
        or receipt.get("policy_interface", POLICY_INTERFACE) != POLICY_INTERFACE
        or receipt["versions"] != _versions()
    ):
        raise ValueError("Checkpoint policy interface or dependency versions do not match")
    agent = "zero_residual"
    build = _runner
    if receipt and receipt["schema"] == "ego2hand.sac.v1":
        from .sac_runner import SacCfg, sac_runner

        cfg = SacCfg.from_values(receipt["config"])
        agent, build = "sac", sac_runner
    elif receipt:
        cfg = TrainCfg.from_values(receipt["config"])
        agent = "ppo"
    else:
        cfg = config or TrainCfg()
    env = TrackingEnv([reference], 1, device, cfg.task, seed=cfg.seed, training=False, record=True)
    policy = None
    if receipt:
        runner = build(env, cfg, None, device)
        runner.alg.load(_checkpoint(run, receipt, device), {"actor": True}, strict=True)
        policy = runner.get_inference_policy(device)
    data = env.data

    def state():
        return (
            data.qpos[0].cpu().numpy().copy(), data.qvel[0].cpu().numpy().copy(),
            data.site_xpos[0, reference.binding.tip_sites].cpu().numpy().copy(),
        )

    initial_ctrl = data.ctrl[0].cpu().numpy().copy()
    positions, velocities, tips = [], [], []
    controls, wrenches, contacts = [], [], []
    obs = env.get_observations()
    failed = False
    for _ in range(len(reference.frames) - 1):
        qpos, qvel, tip = state()
        positions.append(qpos)
        velocities.append(qvel)
        tips.append(tip)
        action = policy(obs) if policy else torch.zeros_like(env.action)
        obs, _, done, info = env.step(action)
        controls.append(env.substep_ctrl.cpu().numpy().copy())
        wrenches.append(env.substep_wrist.cpu().numpy().copy())
        substep_contacts = env.substep_contacts.cpu().numpy().astype(np.float64)
        contacts.append(np.r_[substep_contacts[:, :2].mean(axis=0), substep_contacts[:, 2:].max(axis=0)])
        if bool(done[0]):
            failed = bool(info["failed"][0])
            break
    qpos, qvel, tip = state()
    positions.append(qpos)
    velocities.append(qvel)
    tips.append(tip)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "controls.npz", qpos=np.stack(positions), qvel=np.stack(velocities), initial_ctrl=initial_ctrl,
        frame_end=np.arange(len(positions)) * reference.substeps, ctrl=np.concatenate(controls), wrist=np.concatenate(wrenches),
    )
    np.savez_compressed(output / "observed.npz", tips=np.stack(tips), contacts=np.stack(contacts))
    report = dict(
        schema="ego2hand.controls.v1", reference=reference.identity, frames=len(positions),
        stop_reason="object_tracking" if failed else "source_end", source_end_frame=int(reference.frames[len(positions) - 1]),
        agent=agent, checkpoint=receipt["model"] if receipt else None,
        reference_seen_in_training=reference.identity in receipt["references"] if receipt else None,
        backend="warp", device=device, nconmax=cfg.task.nconmax, njmax=cfg.task.njmax,
        versions=_versions(), elapsed_s=time.perf_counter() - start,
        policy_interface=POLICY_INTERFACE, code=_code(),
        controls=member_pin(output / "controls.npz"), observed=member_pin(output / "observed.npz"),
    )
    write_json(output / "rollout.json", report)
    return report
