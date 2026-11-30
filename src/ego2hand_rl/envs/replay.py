"""Integrate recorded substep commands in a fresh native or Warp simulation."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ego2hand_rl.assets.scene import Binding, load_scene
from ego2hand_rl.data.controls import Controls, read_controls
from ego2hand_rl.data.reference import Reference
from ego2hand_rl.envs.integrity import PhysicsStepError, check_native_clock
from ego2hand_rl.utils.artifacts import file_pin, member_pin, verify_file_pin
from ego2hand_rl.utils.json import write_json


class NativeReplay:
    FAILURE_WARNINGS = (
        mujoco.mjtWarning.mjWARN_BADQPOS,
        mujoco.mjtWarning.mjWARN_BADQVEL,
        mujoco.mjtWarning.mjWARN_BADQACC,
        mujoco.mjtWarning.mjWARN_BADCTRL,
        mujoco.mjtWarning.mjWARN_CONTACTFULL,
        mujoco.mjtWarning.mjWARN_CNSTRFULL,
    )

    def __init__(self, model: mujoco.MjModel, binding: Binding, command: Controls, *, refresh: str = "forward"):
        self.model = model
        self.binding = binding
        self.data = mujoco.MjData(model)
        self.data.qpos[:] = command.qpos[0]
        self.data.qvel[:] = command.qvel[0]
        self.data.ctrl[:] = command.initial_ctrl
        self.object_geoms = set(binding.object_geoms)
        self.hand_geoms = set(binding.hand_geoms) if binding.hand_geoms is not None else None
        self.up = -model.opt.gravity / np.linalg.norm(model.opt.gravity)
        self.refresh = refresh
        self.substep = 0
        self.contact_force = np.zeros(6)
        self.joint_range = model.jnt_range[model.actuator_trnid[:, 0]]
        mujoco.mj_forward(model, self.data)

    def step(self, ctrl: np.ndarray, wrist: np.ndarray) -> np.ndarray:
        self.data.ctrl[:] = ctrl
        if self.binding.wrist_dof is not None:
            self.data.qfrc_applied[self.binding.wrist_dof] = wrist
        before = self.data.time
        mujoco.mj_step(self.model, self.data)
        self.substep += 1
        warnings = [warning.name for warning in self.FAILURE_WARNINGS if self.data.warning[warning].number]
        if warnings:
            raise PhysicsStepError(f"Native physics warning at substep {self.substep}: {', '.join(warnings)}")
        check_native_clock(before, self.data.time, self.model.opt.timestep, self.substep)
        hand, table, count, overlap, self_overlap, upward = 0.0, 0.0, 0, 0.0, 0.0, 0.0
        for index, contact in enumerate(self.data.contact):
            a, b = int(contact.geom1), int(contact.geom2)
            if (a in self.object_geoms) != (b in self.object_geoms):
                overlap = max(overlap, -float(contact.dist))
                mujoco.mj_contactForce(self.model, self.data, index, self.contact_force)
                if self.binding.table_geom in (a, b):
                    table += self.contact_force[0]
                elif self.hand_geoms is None or (a if b in self.object_geoms else b) in self.hand_geoms:
                    hand += self.contact_force[0]
                    count += 1
                    if self.hand_geoms is not None:
                        force = contact.frame.reshape(3, 3).T @ self.contact_force[:3]
                        upward += (1 if b in self.object_geoms else -1) * float(force @ self.up)
            elif a not in self.object_geoms and self.binding.table_geom not in (a, b):
                self_overlap = max(self_overlap, -float(contact.dist))
        q = self.data.qpos[self.binding.finger_q]
        excursion = max(0.0, (self.joint_range[:, 0] - q).max(), (q - self.joint_range[:, 1]).max())
        return np.array([hand, table, count, overlap, self_overlap, excursion, upward])

    def state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.refresh == "forward":
            mujoco.mj_forward(self.model, self.data)
        else:
            mujoco.mj_kinematics(self.model, self.data)
        return self.data.qpos.copy(), self.data.qvel.copy(), self.data.site_xpos[self.binding.tip_sites].copy()


class WarpReplay:
    def __init__(self, model, binding, command, device, nconmax, njmax, *, refresh="forward"):
        import torch

        from ego2hand_rl.envs.warp import WarpContacts, WarpStepGuard, make_sim

        self.sim = make_sim(model, 1, device, nconmax, njmax)
        self.contacts = WarpContacts(self.sim, binding)
        self.guard = WarpStepGuard(self.sim)
        self.binding = binding
        self.refresh = refresh
        array = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
        self.sim.data.qpos[0].copy_(array(command.qpos[0]))
        self.sim.data.qvel[0].copy_(array(command.qvel[0]))
        self.sim.data.ctrl[0].copy_(array(command.initial_ctrl))
        self.ctrl, self.wrist = array(command.ctrl), array(command.wrist)
        self.joint_range = array(model.jnt_range[model.actuator_trnid[:, 0]])
        self.finger_q = binding.finger_q.tolist()
        self.summary = torch.empty(7, device=device)
        self.substep = 0
        self.sim.forward()

    def step(self, _ctrl, _wrist) -> np.ndarray:
        self.sim.data.ctrl[0].copy_(self.ctrl[self.substep])
        if self.binding.wrist_dof is not None:
            self.sim.data.qfrc_applied[0, self.binding.wrist_dof].copy_(self.wrist[self.substep])
        self.guard.step()
        self.guard.verify()
        self.substep += 1
        contacts = self.contacts.measure()[0]
        self.summary[:5].copy_(contacts[:5])
        self.summary[6] = contacts[5]
        q = self.sim.data.qpos[0, self.finger_q]
        self.summary[5] = (self.joint_range[:, 0] - q).maximum(q - self.joint_range[:, 1]).amax().clamp_min(0)
        return self.summary.cpu().numpy().copy()

    def state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.refresh == "forward":
            self.sim.forward()
        else:
            import mujoco_warp
            import warp as wp

            with wp.ScopedDevice(self.sim.wp_device):
                mujoco_warp.kinematics(self.sim.wp_model, self.sim.wp_data)
        self.contacts.check_capacity()
        data = self.sim.data
        return tuple(
            array.cpu().numpy().copy()
            for array in (data.qpos[0], data.qvel[0], data.site_xpos[0, self.binding.tip_sites])
        )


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
