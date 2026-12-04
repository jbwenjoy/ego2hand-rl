"""Wuji position targets and bounded wrist increments in the pregrasp frame."""

import torch

from ego2hand_rl.controllers.joint_position import JointPositionController
from ego2hand_rl.utils.quaternion import multiply, rotate


class BottleGraspController:
    def __init__(self, scene, cfg, limits, mount_pose, device):
        self.joints = JointPositionController(scene.pregrasp, limits, cfg.finger_scale_rad, device)
        self.cfg = cfg
        self.position0 = mount_pose[:3]
        self.mount_orientation = mount_pose[3:]
        self.palm_orientation = torch.tensor(scene.palm_orientation, device=device, dtype=torch.float32)
        self.palm_center = torch.tensor(scene.palm_position, device=device, dtype=torch.float32)
        self.mount_offset = self.position0 - self.palm_center

    def target(self, action, translation, rotation):
        pos, rot = action[:, -6:-3], action[:, -3:]
        translation.add_(pos * self.cfg.wrist_position_step_m).clamp_(
            -self.cfg.wrist_position_limit_m, self.cfg.wrist_position_limit_m,
        )
        rotation.add_(rot * self.cfg.wrist_rotation_step_rad)
        length = rotation.norm(dim=-1, keepdim=True)
        rotation.mul_((self.cfg.wrist_rotation_limit_rad / length.clamp_min(1e-8)).clamp_max(1.0))
        return self.joints.targets(action[:, :-6])

    def pose(self, translation, rotation):
        reference = self.palm_orientation.expand(translation.shape[0], -1)
        world_rotvec = rotate(reference, rotation)
        half = world_rotvec.norm(dim=-1, keepdim=True) * 0.5
        delta = torch.cat((half.cos(), world_rotvec * (0.5 * torch.sinc(half / torch.pi))), dim=-1)
        position = self.palm_center + rotate(reference, translation) + rotate(delta, self.mount_offset.expand_as(translation))
        orientation = multiply(delta, self.mount_orientation.expand_as(delta))
        return position, orientation
