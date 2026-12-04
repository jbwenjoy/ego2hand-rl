"""Map named hand and object commands to compiled MuJoCo state."""

from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from ego2hand_rl.envs.backends import BackendCfg, make_backend, physics_metadata


@dataclass(frozen=True)
class JointChannels:
    qpos: list[int]
    qvel: list[int]
    actuator: list[int]


def _bind_position_drives(model, joints, home):
    joint_ids = [model.joint(name).id for name in joints]
    channels = model.actuator_trnid[:, 0]
    drive_ids = {joint: i for i, joint in enumerate(channels)}
    if (
        len(joints) != model.nu or set(joint_ids) != set(channels.tolist())
        or not np.all(model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
        or not np.all(model.jnt_type[joint_ids] == mujoco.mjtJoint.mjJNT_HINGE)
        or not np.all(model.jnt_limited[joint_ids]) or not np.all(model.actuator_ctrllimited)
        or not np.all(model.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED)
        or not np.all(model.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE)
        or np.any(model.actuator_gainprm[:, 0] <= 0)
        or not np.array_equal(model.actuator_gainprm[:, 0], -model.actuator_biasprm[:, 1])
    ):
        raise ValueError("The hand needs one bounded position actuator per named hinge")
    actuator = [drive_ids[joint] for joint in joint_ids]
    channels = JointChannels(model.jnt_qposadr[joint_ids].tolist(), model.jnt_dofadr[joint_ids].tolist(), actuator)
    low = np.maximum(model.jnt_range[joint_ids, 0], model.actuator_ctrlrange[actuator, 0])
    high = np.minimum(model.jnt_range[joint_ids, 1], model.actuator_ctrlrange[actuator, 1])
    if np.any(low >= high) or np.any(np.asarray(home) < low) or np.any(np.asarray(home) > high):
        raise ValueError("The home pose must lie within the drive and joint limits")
    return channels, (low, high)


class HandPhysics:
    """Named state and position targets shared by both MuJoCo backends."""

    def __init__(self, scene, backend: BackendCfg, worlds: int, device: str):
        model = scene.model
        palm, obj = model.body(scene.palm).id, model.body(scene.object_body).id
        joint = int(model.body_jntadr[obj])
        if (
            obj == palm or palm == 0 or obj == 0 or model.body_weldid[palm] != 0 or model.body_parentid[obj] != 0
            or model.body_jntnum[obj] != 1 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE
            or model.nmocap or model.neq or model.body_gravcomp[obj] != 0
        ):
            raise ValueError("Reorientation requires a fixed palm and an independently free passive object")
        self.channels, self.limits = _bind_position_drives(model, scene.joints, scene.home)
        self.sim = make_backend(model, backend, worlds, device)
        # The palm is fixed by this scene, so its world orientation is invariant.
        initial = mujoco.MjData(model)
        mujoco.mj_kinematics(model, initial)
        self.palm_orientation = torch.as_tensor(initial.xquat[palm].copy(), device=device, dtype=torch.float32)
        self.object_body = obj
        self.substeps = scene.substeps
        self.report = physics_metadata(model, backend.engine, nconmax=backend.nconmax, njmax=backend.njmax)
        self.initial_qpos = torch.as_tensor(model.qpos0, device=device, dtype=torch.float32).clone()
        self.initial_qpos[self.channels.qpos] = torch.tensor(scene.home, device=device, dtype=torch.float32)
        qadr = int(model.jnt_qposadr[joint])
        pose = (*scene.object_position, *scene.object_orientation)
        self.initial_qpos[qadr:qadr + 7] = torch.tensor(pose, device=device, dtype=torch.float32)
        self.initial_qvel = torch.zeros(model.nv, device=device)
        gravity = torch.as_tensor(model.opt.gravity, dtype=torch.float32, device=device)
        if float(gravity.norm()) == 0.0:
            raise ValueError("Reorientation requires a direction for gravity")
        self.up = -gravity / gravity.norm()

    def _actuator_order(self, named_targets):
        commands = torch.empty_like(named_targets)
        commands[:, self.channels.actuator] = named_targets
        return commands

    def reset(self, ids, targets) -> None:
        count = len(ids)
        self.sim.reset(ids)
        self.sim.set_state(ids, self.initial_qpos.expand(count, -1), self.initial_qvel.expand(count, -1),
                           self._actuator_order(targets))
        self.sim.finish_interval()

    def advance(self, targets) -> None:
        self.sim.write_controls(self._actuator_order(targets))
        for _ in range(self.substeps):
            self.sim.step()
        self.sim.finish_interval()

    def joint_state(self):
        return self.sim.joint_state(self.channels)

    def object_pose(self):
        return self.sim.body_pose(self.object_body)

    def snapshot(self) -> dict:
        return {"state": self.sim.snapshot(), "substeps": self.sim.guard.substep}

    def restore(self, saved: dict, ids) -> None:
        self.sim.restore(saved["state"], saved["substeps"], ids)
