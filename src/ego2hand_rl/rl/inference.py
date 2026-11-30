"""Policy rollout using the same task and simulation contract as training."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from ego2hand_rl.data.reference import Reference
from ego2hand_rl.rl.checkpoints import load_checkpoint, source_hashes, stack_versions
from ego2hand_rl.rl.config import TrainCfg, load_train_cfg
from ego2hand_rl.rl.ppo import ppo_runner
from ego2hand_rl.tasks import TaskSpec, get_task
from ego2hand_rl.utils.artifacts import member_pin
from ego2hand_rl.utils.json import write_json


@torch.inference_mode()
def infer(reference: Reference, output: Path, device: str, run: Path | None, config: TrainCfg | None, *, task: TaskSpec | None = None) -> dict:
    start = time.perf_counter()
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
        from ego2hand_rl.rl.sac import SacCfg, sac_runner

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
        versions=stack_versions(), elapsed_s=time.perf_counter() - start,
        task=task.name, policy_interface=task.policy_interface, code=source_hashes(),
        controls=member_pin(output / "controls.npz"), observed=member_pin(output / "observed.npz"),
    )
    write_json(output / "rollout.json", report)
    return report
