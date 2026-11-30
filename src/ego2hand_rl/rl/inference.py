"""Policy rollout using the same task and simulation contract as training."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from ego2hand_rl.data.reference import Reference
from ego2hand_rl.rl.checkpoints import load_checkpoint, stack_versions
from ego2hand_rl.rl.config import TrainCfg, load_train_cfg
from ego2hand_rl.rl.algorithms.ppo import ppo_runner
from ego2hand_rl.tasks import TaskSpec, get_task
from ego2hand_rl.tasks.tracking.rollout import record_rollout


@torch.inference_mode()
def infer(reference: Reference, output: Path, device: str, run: Path | None, config: TrainCfg | None, *, task: TaskSpec | None = None) -> dict:
    receipt = json.loads((run / "run.json").read_bytes()) if run else None
    task = task or get_task(receipt.get("task", "tracking") if receipt else "tracking")
    # The original v1 receipts used this interface before labelling it explicitly.
    # Code hashes are provenance. Changes to learning or action semantics need new interfaces.
    if receipt and (
        receipt["schema"] not in ("ego2hand.ppo.v1", "ego2hand.sac.v1")
        or receipt.get("task", "tracking") != task.name
        or receipt.get("policy_interface", task.policy_interface) != task.policy_interface
        or receipt["versions"] != stack_versions()
    ):
        raise ValueError("Checkpoint policy interface or dependency versions do not match")
    agent = "zero_residual"
    build = ppo_runner
    if receipt and receipt["schema"] == "ego2hand.sac.v1":
        from ego2hand_rl.rl.algorithms.sac import SacCfg, sac_runner

        cfg = SacCfg.from_values(receipt["config"], task)
        agent, build = "sac", sac_runner
    elif receipt:
        cfg = TrainCfg.from_values(receipt["config"], task)
        agent = "ppo"
    else:
        cfg = config or load_train_cfg(task=task)
    env = task.make_env([reference], 1, device, cfg.task, seed=cfg.seed, training=False, record=True)
    policy = None
    if receipt:
        runner = build(env, cfg, None, device)
        runner.alg.load(load_checkpoint(run, receipt, device), {"actor": True}, strict=True)
        policy = runner.get_inference_policy(device)
    return record_rollout(env, reference, cfg, task, policy, agent, receipt, output, device)
