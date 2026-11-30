"""Substep servo for the floating-wrist tracking model."""

import torch
from mjlab.utils.lab_api.math import axis_angle_from_quat, quat_apply, quat_conjugate, quat_from_angle_axis, quat_mul


def _from_rotvec(vector):
    angle = torch.linalg.vector_norm(vector, dim=-1)
    return quat_from_angle_axis(angle, vector / angle.clamp_min(1e-8).unsqueeze(-1))


def _limit_norm(vector, limit):
    return vector * (limit / torch.linalg.vector_norm(vector, dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1.0)


class FloatingWristController:
    def __init__(self, servo, cfg, limits, gravity_force, control_dt, substeps):
        self.servo = servo
        self.cfg = cfg
        self.limits = limits
        self.gravity_force = gravity_force
        self.control_dt = control_dt
        self.substeps = substeps

    def commands(self, action, wrist_a, wrist_b, finger_a, finger_b, read_wrist):
        """Yield finger targets and generalized wrist effort in physics step order."""
        cfg, servo = self.cfg, self.servo
        wrist_offset = action[:, :3] * cfg.wrist_position_residual_m
        orient_offset = _from_rotvec(action[:, 3:6] * cfg.wrist_rotation_residual_rad)
        finger_offset = action[:, 6:] * cfg.finger_residual_rad
        quat_a = quat_mul(orient_offset, wrist_a[:, 3:])
        quat_b = quat_mul(orient_offset, wrist_b[:, 3:])
        angular_delta = axis_angle_from_quat(quat_mul(quat_b, quat_conjugate(quat_a)))
        delta = wrist_b[:, :3] - wrist_a[:, :3]
        vref = _limit_norm(delta / self.control_dt, servo.vmax)
        wref = _limit_norm(angular_delta / self.control_dt, servo.wmax)
        for substep in range(self.substeps):
            mix = substep / self.substeps
            target_pos = wrist_a[:, :3] + mix * delta + wrist_offset
            target_rot = quat_mul(_from_rotvec(mix * angular_delta), quat_a)
            curr, vel, com = read_wrist()
            curr_inv = quat_conjugate(curr[:, 3:])
            error_rot = axis_angle_from_quat(quat_mul(target_rot, curr_inv))
            vgoal = _limit_norm(vref + servo.pos_gain * (target_pos - curr[:, :3]), servo.vmax)
            wgoal = _limit_norm(wref + servo.rot_gain * error_rot, servo.wmax)
            f = _limit_norm(servo.lin_damping * (vgoal - vel[:, :3]) + self.gravity_force, servo.max_force)
            lever = com - curr[:, :3]
            ff_torque = torch.cross(lever, self.gravity_force.expand_as(lever), dim=-1)
            torque = _limit_norm(
                servo.ang_damping * (wgoal - quat_apply(curr[:, 3:], vel[:, 3:])) + ff_torque,
                servo.max_torque,
            )
            wrench = torch.cat((f, quat_apply(curr_inv, torque)), dim=-1)
            ctrl = torch.lerp(finger_a, finger_b, mix).add(finger_offset).clamp(self.limits[:, 0], self.limits[:, 1])
            yield ctrl, wrench
