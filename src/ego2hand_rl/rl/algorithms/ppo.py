"""RSL-RL PPO, including segmented continuation and single-node multi-GPU."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
import time

import torch
import torch.distributed as dist
from mjlab.rl import MjlabOnPolicyRunner, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from ego2hand_rl.rl.checkpoints import load_checkpoint, source_hashes, stack_versions
from ego2hand_rl.rl.config import TrainCfg
from ego2hand_rl.rl.policy import export_policy
from ego2hand_rl.rl.training import RunOptions, TrainingRun, learn_with_checkpoints, read_checkpoint
from ego2hand_rl.tasks.run import TaskRun
from ego2hand_rl.utils.artifacts import member_pin

from .distributed import ObservationMoments, PpoRanks


TRAINING_INTERFACE = "wuji_float_wrist_ppo.v1"


def ppo_runner(env, cfg: TrainCfg, folder: Path | None, device: str, options: RunOptions | None = None):
    runner = RslRlOnPolicyRunnerCfg(
        seed=cfg.seed, num_steps_per_env=cfg.steps_per_world, max_iterations=cfg.iterations,
        obs_groups={"actor": ("policy",), "critic": ("policy",)}, logger="tensorboard",
        upload_model=False, save_interval=cfg.iterations,
        algorithm=RslRlPpoAlgorithmCfg(learning_rate=cfg.learning_rate),
    )
    runner.actor.obs_normalization = runner.critic.obs_normalization = True
    settings = asdict(runner)
    if options:
        settings["logger"] = options.writer()
    return MjlabOnPolicyRunner(env, settings, log_dir=str(folder) if folder else None, device=device)


def _matches_config(previous, cfg, task):
    old = TrainCfg.from_values(previous["config"], task)
    old_task = replace(old.task, **{field: getattr(cfg.task, field) for field in task.ppo_resume_task_fields})
    return replace(old, worlds=cfg.worlds, iterations=cfg.iterations, task=old_task) == cfg


def train(job: TaskRun, cfg: TrainCfg, output: Path, device: str, resume: Path | None,
          *, options: RunOptions = RunOptions(), video=None) -> dict:
    task = job.task
    schema = "ego2hand.ppo.v1" if job.legacy else "ego2hand.ppo.v2"
    interface = TRAINING_INTERFACE if job.legacy else "rsl_rl.ppo.v2"
    versions = stack_versions()
    code = source_hashes()
    ranks = PpoRanks.from_environment(device, cfg)
    device = ranks.device
    gpu_count = ranks.size if torch.device(device).type == "cuda" else 0
    checkpoint = read_checkpoint(resume) if resume else None
    previous = checkpoint.receipt if checkpoint else None
    old_gpu_count = None
    if previous:
        was_cuda = torch.device(previous.get("device", device)).type == "cuda"
        old_gpu_count = previous.get("gpu_count", 1) if was_cuda else 0
    if previous and (
        previous["schema"] != schema or not job.matches(previous)
        or previous.get("task", "tracking") != task.name
        or previous.get("policy_interface", task.policy_interface) != task.policy_interface
        or previous.get("training_interface", TRAINING_INTERFACE) != interface
        or previous["versions"] != versions or old_gpu_count != gpu_count
        or not _matches_config(previous, cfg, task)
    ):
        raise ValueError("PPO continuation requires matching inputs, policy, stack, GPU count and fixed settings")
    start = time.perf_counter()
    prior = previous["completed_iterations"] if previous else 0
    seed = cfg.seed + prior + ranks.rank
    segment = None
    if ranks.primary:
        segment = TrainingRun(output, config=cfg, algorithm="ppo", task=task, inputs=job.inputs,
                              versions=versions, code=code, device=device, options=options,
                              previous=checkpoint, gpu_count=gpu_count, segment_seed=seed)
    torch.manual_seed(seed)
    local = replace(cfg, worlds=cfg.worlds // ranks.size)
    env = job.make_env(local.worlds, device, cfg.task, seed=seed, training=True)
    if hasattr(env, "set_global_worlds"):
        env.set_global_worlds(cfg.worlds)
    if previous and "environment_progress" in previous:
        env.restore_progress(previous["environment_progress"])
    contract = env.policy_contract() if hasattr(env, "policy_contract") else None
    if previous and previous.get("policy_contract", contract) != contract:
        raise ValueError("PPO continuation requires the same observation and action contract")
    simulation_env = env
    if options.action_diagnostics:
        from ego2hand_rl.rl.diagnostics import ActionDiagnostics

        simulation_env = ActionDiagnostics(env)
    try:
        runner = ppo_runner(simulation_env, local, output if ranks.primary else None, device, options)
        ranks.sync()
        if previous:
            runner.alg.load(load_checkpoint(checkpoint.folder, previous, device), None, strict=True)
            runner.current_learning_iteration = prior
        moments = ObservationMoments(runner.alg) if ranks.size > 1 else None
        before = time.perf_counter()
        steps = {}

        def after_update(completed, save_model):
            if moments:
                moments.synchronize()
            offset = completed - prior
            if options.checkpoint_due(offset, cfg.iterations, video=video is not None):
                steps.update(job.step_report(env, offset * cfg.worlds * cfg.steps_per_world))
            if segment:
                segment.after_update(completed, lambda folder, counters, final: save(
                    folder, counters, final, save_model,
                ), video)

        def save(folder, counters, final, save_model):
            learning_s = time.perf_counter() - before
            save_model(str(folder / "model.pt"))
            report = dict(
                schema=schema, task=task.name, policy_interface=task.policy_interface, training_interface=interface,
                **job.inputs, **steps, **counters, config=asdict(cfg),
                versions=versions, code=code, device=device, gpu_count=gpu_count,
                initialization_s=before - start, learning_s=learning_s, elapsed_s=time.perf_counter() - start,
                continuation_from=str(checkpoint.folder) if checkpoint else None, model=member_pin(folder / "model.pt"),
            )
            progress = getattr(env, "progress_state", lambda: None)()
            if progress is not None:
                report["environment_progress"] = progress
            if contract is not None:
                report["policy_contract"] = contract
                report["policy"] = export_policy(
                    runner.alg.get_policy(), env, cfg, job, folder, onnx=final and options.onnx,
                )
            return report

        learn_with_checkpoints(runner, cfg.iterations, after_update)
        ranks.sync()
        return segment.result() if segment else {}
    finally:
        if ranks.size > 1 and dist.is_initialized():
            dist.destroy_process_group()
        if hasattr(env, "close"):
            env.close()
