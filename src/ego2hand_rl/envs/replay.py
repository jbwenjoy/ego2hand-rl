"""Integrate recorded substep commands in a fresh native or Warp simulation."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ego2hand_rl.assets.scenes.mujoco import Binding, load_scene
from ego2hand_rl.data.controls import Controls, read_controls
from ego2hand_rl.data.reference import Reference
from ego2hand_rl.envs.backends import physics_metadata
from ego2hand_rl.envs.backends.native import NativeReplay
from ego2hand_rl.utils.artifacts import file_pin, member_pin, verify_file_pin
from ego2hand_rl.utils.json import write_json


def integrate(
    model: mujoco.MjModel, binding: Binding, command: Controls, *, engine: str, device: str,
    nconmax: int, njmax: int, refresh: str = "forward",
) -> dict[str, np.ndarray]:
    if refresh not in ("forward", "kinematics"):
        raise ValueError("Unknown frame refresh operation")
    command.validate(model, wrist_channels=6 if binding.wrist_dof is not None else 0)
    if engine == "native":
        sim = NativeReplay(model, binding, command, refresh=refresh)
    elif engine == "warp":
        from ego2hand_rl.envs.backends.warp import WarpReplay

        sim = WarpReplay(model, binding, command, device, nconmax, njmax, refresh=refresh)
    else:
        raise ValueError(f"Unknown physics engine: {engine}")
    initial_qpos, initial_qvel, initial_tips = sim.state()
    qpos, qvel, tips = [initial_qpos], [initial_qvel], [initial_tips]
    contacts, upward_forces = [], []
    for start, end in zip(command.frame_end[:-1], command.frame_end[1:]):
        sums = np.zeros(2)
        peaks = np.zeros(4)
        upward = 0.0
        for index in range(start, end):
            summary = sim.step(command.ctrl[index], command.wrist[index])
            sums += summary[:2]
            peaks = np.maximum(peaks, summary[2:6])
            upward += summary[6]
        state = sim.state()
        if not all(np.isfinite(value).all() for value in state):
            raise ValueError("Replay produced a non-finite physical state")
        qpos.append(state[0])
        qvel.append(state[1])
        tips.append(state[2])
        contacts.append(np.concatenate((sums / (end - start), peaks)))
        upward_forces.append(upward / (end - start))
    result = dict(qpos=np.stack(qpos), qvel=np.stack(qvel), tips=np.stack(tips), contacts=np.stack(contacts))
    if binding.hand_geoms is not None:
        result["hand_upward_force_n"] = np.asarray(upward_forces)
    return result


def metrics(model, binding, actual, source, expected: Controls) -> dict:
    obj = actual["qpos"][:, binding.object_pos]
    source = source[:len(obj)]
    actual_rot = Rotation.from_quat(obj[:, 3:], scalar_first=True)
    reference_rot = Rotation.from_quat(source[:, 3:], scalar_first=True)
    error = np.linalg.norm(obj[:, :3] - source[:, :3], axis=1) * 1000
    angle = np.rad2deg((actual_rot.inv() * reference_rot).magnitude())
    up = -model.opt.gravity / np.linalg.norm(model.opt.gravity)
    lift = (obj[:, :3] - obj[0, :3]) @ up * 1000
    return dict(
        frames=len(obj), physics_substeps=int(expected.frame_end[-1]), position_rms_mm=rms(error),
        position_peak_mm=float(error.max()), rotation_rms_deg=rms(angle), rotation_peak_deg=float(angle.max()),
        endpoint_error_mm=float(error[-1]), peak_lift_mm=float(lift.max()),
        max_qpos_delta=float(np.abs(actual["qpos"] - expected.qpos).max()),
        max_qvel_delta=(float(np.abs(actual["qvel"] - expected.qvel).max())
                        if len(expected.qvel) == len(obj) else None),
    )


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def record_replay(
    model, binding: Binding, command: Controls, reference: Reference, output: Path, *,
    input_pin: dict, recorded_engine: str, engine: str, device: str, nconmax: int, njmax: int,
) -> dict:
    """Integrate the recorded commands and persist independent state and contact evidence."""
    if len(command.frame_end) > len(reference.frames) or not np.all(np.diff(command.frame_end) == reference.substeps):
        raise ValueError("Recorded controls do not follow the reference clock")
    evidence = integrate(model, binding, command, engine=engine, device=device, nconmax=nconmax, njmax=njmax)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "evidence.npz", **evidence)
    result = dict(
        schema="ego2hand.replay.v1", reference=reference.identity, input=input_pin, engine=engine,
        recorded_engine=recorded_engine, device=device if engine == "warp" else "cpu",
        physics=physics_metadata(model, engine, nconmax=nconmax, njmax=njmax),
        metrics=metrics(model, binding, evidence, reference.object, command),
        evidence=member_pin(output / "evidence.npz"),
    )
    write_json(output / "replay.json", result)
    return result


def replay_rollout(
    input_dir: Path, reference: Reference, output: Path, *, engine: str | None = None, device: str | None = None,
) -> dict:
    receipt_path = input_dir / "rollout.json"
    receipt = json.loads(receipt_path.read_bytes())
    if receipt["schema"] != "ego2hand.controls.v1" or receipt["reference"] != reference.identity:
        raise ValueError("Control trace uses a different prepared reference")
    command = read_controls(verify_file_pin({**receipt["controls"], "path": input_dir / "controls.npz"}))
    recorded_engine = receipt["backend"]
    engine = engine or recorded_engine
    device = device or (receipt["device"] if engine == recorded_engine else "cuda:0")
    return record_replay(
        load_scene(reference.model_path), reference.binding, command, reference, output,
        input_pin=file_pin(receipt_path), recorded_engine=recorded_engine, engine=engine, device=device,
        nconmax=receipt["nconmax"], njmax=receipt["njmax"],
    )
