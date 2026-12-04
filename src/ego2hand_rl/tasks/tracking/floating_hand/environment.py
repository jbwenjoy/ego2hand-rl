"""Floating-wrist state, commands and portable actor contract."""

from functools import partial
from typing import NamedTuple

import torch

from ego2hand_rl.controllers.floating_wrist import FloatingWristController
from ego2hand_rl.data.reference import Reference

from ..environment import ReferenceTrackingEnv


class TrackingState(NamedTuple):
    wrist_pose: torch.Tensor
    object_pose: torch.Tensor
    finger_position: torch.Tensor
    finger_velocity: torch.Tensor
    wrist_velocity: torch.Tensor
    object_velocity: torch.Tensor


class TrackingEnv(ReferenceTrackingEnv[Reference]):
    def action_size(self, reference):
        return 6 + self.model.nu

    def setup_control(self, references, gravity):
        ref = self.reference
        self.wrist_ref = torch.cat([self._array(x.wrist) for x in references])
        self.finger_ref = torch.cat([self._array(x.fingers) for x in references])
        self.limits = self._array(self.binding.finger_range)
        self.gravity_force = -float(self.model.body_subtreemass[self.binding.wrist_body]) * gravity
        self.controller = FloatingWristController(
            ref.servo, self.cfg, self.limits, self.gravity_force, ref.control_dt, ref.substeps,
        )
        self.read_wrist = partial(self.physics.wrist_state, self.binding)

    def reset_reference(self, qpos, ctrl, ref_id, advanced):
        qpos[:, self.binding.wrist_pos] = torch.where(advanced, self.wrist_ref[ref_id], qpos[:, self.binding.wrist_pos])
        qpos[:, self.finger_q] = torch.where(advanced, self.finger_ref[ref_id], qpos[:, self.finger_q])
        return torch.where(advanced, self.finger_ref[ref_id], ctrl)

    def read_state(self) -> TrackingState:
        bind, data = self.binding, self.data
        return TrackingState(data.qpos[:, bind.wrist_pos], data.qpos[:, bind.object_pos],
                             data.qpos[:, self.finger_q], data.qvel[:, self.finger_v],
                             data.qvel[:, bind.wrist_dof], data.qvel[:, bind.object_dof])

    def commands(self, action, index):
        return self.controller.commands(
            action, self.wrist_ref[index], self.wrist_ref[index + 1],
            self.finger_ref[index], self.finger_ref[index + 1], self.read_wrist,
        )

    def policy_contract(self):
        contract = dict(
            control_dt_s=round(self.reference.control_dt, 9),
            coordinates={"pose": "world", "quaternion": "wxyz", "units": "m, rad, s"},
            observations=[
                "source_progress", "joint_position", "joint_velocity", "joint_reference_error",
                "wrist_position_error", "wrist_rotation_error", "object_position_relative_to_wrist",
                "object_rotation_relative_to_wrist", "object_position_error", "object_rotation_error",
                "wrist_velocity", "object_velocity", "previous_action",
            ],
            actions=dict(
                controller="floating_wrist_residual", joints=list(self.reference.manifest["layout"]["finger_joints"]),
                channels=["world_xyz", "world_rotvec", "ordered_fingers"],
                position_scale_m=self.cfg.wrist_position_residual_m,
                rotation_scale_rad=self.cfg.wrist_rotation_residual_rad,
                finger_scale_rad=self.cfg.finger_residual_rad, range=[-1.0, 1.0],
            ),
        )
        return contract
