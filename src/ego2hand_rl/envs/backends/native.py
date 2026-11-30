"""Native stepping for independent replay and closed-loop policy evaluation."""

from __future__ import annotations

import mujoco
import numpy as np

from ego2hand_rl.assets.scenes.mujoco import Binding
from ego2hand_rl.data.controls import Controls
from ego2hand_rl.envs.integrity import PhysicsStepError, check_native_clock


FAILURE_WARNINGS = (
    mujoco.mjtWarning.mjWARN_BADQPOS,
    mujoco.mjtWarning.mjWARN_BADQVEL,
    mujoco.mjtWarning.mjWARN_BADQACC,
    mujoco.mjtWarning.mjWARN_BADCTRL,
    mujoco.mjtWarning.mjWARN_CONTACTFULL,
    mujoco.mjtWarning.mjWARN_CNSTRFULL,
)

def step_native(model, data, substep: int) -> None:
    before = data.time
    mujoco.mj_step(model, data)
    warnings = [warning.name for warning in FAILURE_WARNINGS if data.warning[warning].number]
    if warnings:
        raise PhysicsStepError(f"Native physics warning at substep {substep}: {', '.join(warnings)}")
    check_native_clock(before, data.time, model.opt.timestep, substep)


class NativeBackend:
    """One CPU world for evaluating a policy with native MuJoCo."""

    def __init__(self, model, worlds: int, device: str):
        if worlds != 1 or device != "cpu":
            raise ValueError("Native policy evaluation requires one world on cpu")
        self.model = model
        self.data = mujoco.MjData(model)
        self.substep = 0

    def reset(self, ids) -> None:
        if len(ids):
            mujoco.mj_resetData(self.model, self.data)

    def set_state(self, ids, positions, velocities, targets) -> None:
        if len(ids):
            self.data.qpos[:] = positions[0].numpy()
            self.data.qvel[:] = velocities[0].numpy()
            self.data.ctrl[:] = targets[0].numpy()

    def write_controls(self, targets) -> None:
        self.data.ctrl[:] = targets[0].numpy()

    def step(self) -> None:
        self.substep += 1
        step_native(self.model, self.data, self.substep)

    def finish_interval(self) -> None:
        mujoco.mj_forward(self.model, self.data)

    def joint_state(self, binding):
        import torch

        q = torch.as_tensor(self.data.qpos[binding.qpos], dtype=torch.float32)
        v = torch.as_tensor(self.data.qvel[binding.qvel], dtype=torch.float32)
        return q.unsqueeze(0), v.unsqueeze(0)

    def body_pose(self, body_id: int):
        import torch

        result = np.concatenate((self.data.xpos[body_id], self.data.xquat[body_id]))
        return torch.as_tensor(result, dtype=torch.float32).unsqueeze(0)


class NativeReplay:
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
        self.substep += 1
        step_native(self.model, self.data, self.substep)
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
