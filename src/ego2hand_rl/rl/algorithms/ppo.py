"""RSL-RL PPO training and continuation."""

from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import torch
from mjlab.rl import MjlabOnPolicyRunner, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from ego2hand_rl.rl.checkpoints import load_checkpoint, source_hashes, stack_versions
from ego2hand_rl.rl.config import TrainCfg
from ego2hand_rl.rl.policy import export_policy
from ego2hand_rl.tasks.run import TaskRun
from ego2hand_rl.utils.artifacts import member_pin
from ego2hand_rl.utils.json import write_json


TRAINING_INTERFACE = "wuji_float_wrist_ppo.v1"


def ppo_runner(env, cfg: TrainCfg, folder: Path | None, device: str) -> MjlabOnPolicyRunner:
    runner = RslRlOnPolicyRunnerCfg(
        seed=cfg.seed, num_steps_per_env=cfg.steps_per_world, max_iterations=cfg.iterations,
        obs_groups={"actor": ("policy",), "critic": ("policy",)}, logger="tensorboard",
        upload_model=False, save_interval=cfg.iterations,
        algorithm=RslRlPpoAlgorithmCfg(learning_rate=cfg.learning_rate),
    )
    runner.actor.obs_normalization = runner.critic.obs_normalization = True
    return MjlabOnPolicyRunner(env, asdict(runner), log_dir=str(folder) if folder else None, device=device)


def train(job: TaskRun, cfg: TrainCfg, output: Path, device: str, resume: Path | None) -> dict:
    task = job.task
    schema = "ego2hand.ppo.v1" if job.legacy else "ego2hand.ppo.v2"
    interface = TRAINING_INTERFACE if job.legacy else "rsl_rl.ppo.v2"
    versions = stack_versions()
    code = source_hashes()
    previous = None
    if resume:
        previous = json.loads((resume / "run.json").read_bytes())
        if (
            previous["schema"] != schema or not job.matches(previous)
            or previous.get("task", "tracking") != task.name
            or previous.get("policy_interface", task.policy_interface) != task.policy_interface
            or previous.get("training_interface", TRAINING_INTERFACE) != interface
            or previous["versions"] != versions
            or replace(TrainCfg.from_values(previous["config"], task), iterations=cfg.iterations) != cfg
        ):
            raise ValueError("PPO continuation requires the same inputs, training interface, configuration and stack")
    start = time.perf_counter()
    seed = cfg.seed + (previous["completed_iterations"] if previous else 0)
    torch.manual_seed(seed)
    env = job.make_env(cfg.worlds, device, cfg.task, seed=seed, training=True)
    if previous and "environment_progress" in previous:
        env.restore_progress(previous["environment_progress"])
    output.mkdir(parents=True, exist_ok=False)
    runner = ppo_runner(env, cfg, output, device)
    if previous:
        runner.alg.load(load_checkpoint(resume, previous, device), None, strict=True)
        runner.current_learning_iteration = previous["completed_iterations"]
    before = time.perf_counter()
    runner.learn(cfg.iterations)
    end = time.perf_counter()
    runner.save(str(output / "model.pt"))
    expected = cfg.worlds * cfg.steps_per_world * cfg.iterations
    steps = job.step_report(env, expected)
    completed = cfg.iterations + (previous["completed_iterations"] if previous else 0)
    report = dict(
        schema=schema, task=task.name, policy_interface=task.policy_interface, training_interface=interface,
        **job.inputs, **steps,
        config=asdict(cfg), versions=versions, code=code, device=device,
        completed_iterations=completed, environment_steps=expected,
        initialization_s=before - start, learning_s=end - before, elapsed_s=time.perf_counter() - start,
        continuation_from=str(resume.resolve()) if resume else None, model=member_pin(output / "model.pt"),
    )
    progress = getattr(env, "progress_state", lambda: None)()
    if progress is not None:
        report["environment_progress"] = progress
    if not job.legacy:
        report["policy"] = export_policy(runner.alg.get_policy(), env, cfg, job, output)
    write_json(output / "run.json", report)
    return report
