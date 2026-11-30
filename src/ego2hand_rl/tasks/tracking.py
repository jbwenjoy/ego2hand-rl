"""Task configuration, policy observations and reward for demonstration tracking."""

from dataclasses import dataclass

import torch
from mjlab.utils.lab_api.math import axis_angle_from_quat, quat_conjugate, quat_mul

from ego2hand_rl.envs.tracking import TrackingEnv
from ego2hand_rl.tasks import TaskSpec


@dataclass(frozen=True)
class TrackingCfg:
    nconmax: int = 128
    njmax: int = 384
    random_start_fraction: float = 0.5
    wrist_position_residual_m: float = 0.025
    wrist_rotation_residual_rad: float = 0.25
    finger_residual_rad: float = 0.35
    max_object_error_m: float = 0.20

    def __post_init__(self):
        if not 0 <= self.random_start_fraction <= 1:
            raise ValueError("random_start_fraction must be in [0, 1]")
        if min(self.nconmax, self.njmax) < 1:
            raise ValueError("Physics capacities must be positive")
        for value in (
            self.wrist_position_residual_m, self.wrist_rotation_residual_rad,
            self.finger_residual_rad, self.max_object_error_m,
        ):
            if not 0 < value < float("inf"):
                raise ValueError("Residual scales and object error threshold must be finite and positive")


def observations(env) -> torch.Tensor:
    bind = env.binding
    index = env.offsets[env.slot] + env.frame
    goal = index + (env.frame < env.lengths[env.slot] - 1)
    wrist = env.data.qpos[:, bind.wrist_pos]
    obj = env.data.qpos[:, bind.object_pos]
    wrist_goal, object_goal = env.wrist_ref[goal], env.object_ref[goal]
    state = torch.cat(
        (
            env.frame[:, None] / (env.lengths[env.slot, None] - 1),
            env.data.qpos[:, env.finger_q], env.data.qvel[:, env.finger_v],
            env.finger_ref[goal] - env.data.qpos[:, env.finger_q],
            wrist_goal[:, :3] - wrist[:, :3],
            axis_angle_from_quat(quat_mul(wrist_goal[:, 3:], quat_conjugate(wrist[:, 3:]))),
            obj[:, :3] - wrist[:, :3],
            axis_angle_from_quat(quat_mul(obj[:, 3:], quat_conjugate(wrist[:, 3:]))),
            object_goal[:, :3] - obj[:, :3],
            axis_angle_from_quat(quat_mul(object_goal[:, 3:], quat_conjugate(obj[:, 3:]))),
            env.data.qvel[:, bind.wrist_dof], env.data.qvel[:, bind.object_dof], env.action,
        ),
        dim=-1,
    )
    return state


def evaluate(env, actions, rate, load):
    index = env.offsets[env.slot] + env.frame
    obj = env.data.qpos[:, env.binding.object_pos]
    goal = env.object_ref[index]
    position = (obj[:, :3] - goal[:, :3]).norm(dim=-1)
    angle = axis_angle_from_quat(quat_mul(goal[:, 3:], quat_conjugate(obj[:, 3:]))).norm(dim=-1)
    motion = (goal[:, :3] - env.object_ref[env.offsets[env.slot], :3]) @ env.up
    needs_support = motion >= 0.10
    support = (load[:, 0] / (0.10 * env.weight)).clamp(0.0, 1.0) * (load[:, 1] < 0.05 * env.weight)
    tracking = 2.0 * torch.exp(-(position / 0.04).square()) + torch.exp(-(angle / 0.35).square())
    reward = tracking + needs_support * support - 0.02 * actions.square().mean(dim=-1) - 0.02 * rate
    failed = position > env.cfg.max_object_error_m
    return reward - failed.float(), failed, {
        "Tracking/object_error_m": position.mean(),
        "Tracking/tracking_failure": failed.float().mean(),
    }


def make_env(references, worlds, device, config, *, seed, training, record=False):
    return TrackingEnv(references, worlds, device, config, seed=seed, training=training, record=record,
                       observe=observations, evaluate=evaluate)


TRACKING = TaskSpec("tracking", TrackingCfg, make_env, "wuji_float_wrist_residual.v1")
