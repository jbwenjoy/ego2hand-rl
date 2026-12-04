"""Track retargeted arm and finger trajectories with joint-angle residuals."""

from dataclasses import dataclass

import torch
from mjlab.utils.lab_api.math import axis_angle_from_quat, quat_conjugate, quat_mul

from ego2hand_rl.controllers.joint_residual import JointResidualController
from ego2hand_rl.data.joint_reference import JointReference, SCHEMA
from ego2hand_rl.tasks import TaskSpec

from ..config import ReferenceTrackingCfg
from ..environment import ReferenceTrackingEnv
from ..rewards import evaluate


@dataclass(frozen=True)
class ArmTrackingCfg(ReferenceTrackingCfg):
    joint_residual_rad: float = 0.20

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.joint_residual_rad < float("inf"):
            raise ValueError("Joint residual scale must be finite and positive")


def observations(env):
    goal = env.offsets[env.slot] + env.frame + (env.frame < env.lengths[env.slot] - 1)
    q, v = env.data.qpos[:, env.finger_q], env.data.qvel[:, env.finger_v]
    current, target = env.object_pose(), env.object_ref[goal]
    return torch.cat((
        env.frame[:, None] / (env.lengths[env.slot, None] - 1), q, v, env.joint_ref[goal] - q,
        target[:, :3] - current[:, :3],
        axis_angle_from_quat(quat_mul(target[:, 3:], quat_conjugate(current[:, 3:]))), env.action,
    ), dim=-1)


class ArmTrackingEnv(ReferenceTrackingEnv[JointReference]):
    def action_size(self, reference):
        return len(reference.layout.joint_names)

    def setup_control(self, references, gravity):
        if self.model.opt.noslip_iterations:
            raise ValueError("Prepare a Warp joint reference with disable_noslip=true in the layout descriptor")
        self.joint_ref = torch.cat([self._array(x.joints) for x in references])
        self.controller = JointResidualController(
            self.reference.actuator, self._array(self.binding.finger_range),
            self.cfg.joint_residual_rad, self.reference.substeps,
        )

    def reset_reference(self, qpos, ctrl, ref_id, advanced):
        targets = self.joint_ref[ref_id]
        qpos[:, self.finger_q] = torch.where(advanced, targets, qpos[:, self.finger_q])
        channels = self.controller.actuator
        ctrl[:, channels] = torch.where(advanced, targets, ctrl[:, channels])
        return ctrl

    def commands(self, action, index):
        return self.controller.commands(action, self.joint_ref[index], self.joint_ref[index + 1],
                                        self.initial_ctrl[self.slot])

    def policy_contract(self):
        return dict(
            control_dt_s=round(self.reference.control_dt, 9),
            coordinates={"pose": "world", "quaternion": "wxyz", "units": "m, rad, s"},
            observations=[
                "source_progress", "joint_position", "joint_velocity", "joint_reference_error",
                "object_position_error", "object_rotation_error", "previous_action",
            ],
            actions=dict(controller="interpolated_joint_residual", joints=list(self.reference.layout.joint_names),
                         scale_rad=self.cfg.joint_residual_rad, range=[-1.0, 1.0]),
        )


def make_env(references, worlds, device, config, *, seed, training, record=False):
    return ArmTrackingEnv(references, worlds, device, config, seed=seed, training=training, record=record,
                          observe=observations, evaluate=evaluate, curriculum=config.curriculum)


TASK = TaskSpec(
    "tracking.arm_hand_object", ArmTrackingCfg, make_env, "named_arm_hand_residual.v1",
    family="tracking", reference_schema=SCHEMA,
)
