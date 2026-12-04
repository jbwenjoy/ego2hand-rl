"""Float the wrist and correct wrist and finger targets around the reference."""

from dataclasses import dataclass

import torch
from mjlab.utils.lab_api.math import axis_angle_from_quat, quat_conjugate, quat_mul

from ego2hand_rl.tasks import TaskSpec

from ..config import ReferenceTrackingCfg
from .environment import TrackingEnv
from ..rewards import evaluate


@dataclass(frozen=True)
class TrackingCfg(ReferenceTrackingCfg):
    wrist_position_residual_m: float = 0.025
    wrist_rotation_residual_rad: float = 0.25
    finger_residual_rad: float = 0.35

    def __post_init__(self):
        super().__post_init__()
        for value in (self.wrist_position_residual_m, self.wrist_rotation_residual_rad, self.finger_residual_rad):
            if not 0 < value < float("inf"):
                raise ValueError("Residual scales must be finite and positive")


def observations(env) -> torch.Tensor:
    index = env.offsets[env.slot] + env.frame
    goal = index + (env.frame < env.lengths[env.slot] - 1)
    measured = env.read_state()
    wrist, obj = measured.wrist_pose, measured.object_pose
    wrist_goal, object_goal = env.wrist_ref[goal], env.object_ref[goal]
    state = torch.cat(
        (
            env.frame[:, None] / (env.lengths[env.slot, None] - 1),
            measured.finger_position, measured.finger_velocity,
            env.finger_ref[goal] - measured.finger_position,
            wrist_goal[:, :3] - wrist[:, :3],
            axis_angle_from_quat(quat_mul(wrist_goal[:, 3:], quat_conjugate(wrist[:, 3:]))),
            obj[:, :3] - wrist[:, :3],
            axis_angle_from_quat(quat_mul(obj[:, 3:], quat_conjugate(wrist[:, 3:]))),
            object_goal[:, :3] - obj[:, :3],
            axis_angle_from_quat(quat_mul(object_goal[:, 3:], quat_conjugate(obj[:, 3:]))),
            measured.wrist_velocity, measured.object_velocity, env.action,
        ),
        dim=-1,
    )
    return state


def make_env(references, worlds, device, config, *, seed, training, record=False):
    return TrackingEnv(references, worlds, device, config, seed=seed, training=training, record=record,
                       observe=observations, evaluate=evaluate, curriculum=config.curriculum)


TASK = TaskSpec(
    "tracking", TrackingCfg, make_env, "wuji_float_wrist_residual.v1",
    family="tracking",
    training_defaults={"ppo": {}, "sac": {"hidden_dims": (128, 128, 128)}},
)
