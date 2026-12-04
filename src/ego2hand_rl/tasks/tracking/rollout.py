"""Record actual floating-wrist tracking controls and state for independent replay."""

import time

import numpy as np
import torch

from ego2hand_rl.envs.backends import physics_metadata
from ego2hand_rl.rl.checkpoints import source_hashes, stack_versions
from ego2hand_rl.utils.artifacts import member_pin
from ego2hand_rl.utils.json import write_json


def record_rollout(env, reference, cfg, task, policy, agent, receipt, output, device, *, manifest=None) -> dict:
    start = time.perf_counter()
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
    joint_artifact = {}
    if hasattr(reference, "actuator"):
        np.savez_compressed(
            output / "joints.npz", names=np.asarray(reference.layout.joint_names),
            frames=reference.frames[:len(positions)], position_rad=np.stack(positions)[:, reference.binding.finger_q],
            velocity_rad_s=np.stack(velocities)[:, reference.binding.finger_v],
            target_rad=np.concatenate(controls)[:, list(reference.actuator)],
            target_period_s=reference.control_dt / reference.substeps,
        )
        joint_artifact["joints"] = member_pin(output / "joints.npz")
    report = dict(
        schema="ego2hand.controls.v1", reference=reference.identity, frames=len(positions),
        stop_reason="object_tracking" if failed else "source_end", source_end_frame=int(reference.frames[len(positions) - 1]),
        agent=agent, checkpoint=receipt["model"] if receipt else None,
        reference_seen_in_training=reference.identity in receipt["references"] if receipt else None,
        backend="warp", device=device, nconmax=cfg.task.nconmax, njmax=cfg.task.njmax,
        versions=stack_versions(), elapsed_s=time.perf_counter() - start,
        physics=physics_metadata(env.model, "warp", nconmax=cfg.task.nconmax, njmax=cfg.task.njmax),
        task=task.name, policy_interface=task.policy_interface, code=source_hashes(),
        controls=member_pin(output / "controls.npz"), observed=member_pin(output / "observed.npz"),
        **joint_artifact,
        **({"policy": manifest["actor"]} if manifest else {}),
    )
    write_json(output / "rollout.json", report)
    return report
