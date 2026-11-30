"""Task configuration, policy observations and reward for demonstration tracking."""

from dataclasses import dataclass, field, fields
from math import isfinite

import torch
from mjlab.utils.lab_api.math import axis_angle_from_quat, quat_conjugate, quat_mul

from ego2hand_rl.envs.curriculum import CurriculumCfg
from ego2hand_rl.envs.tracking import TrackingEnv
from ego2hand_rl.tasks import TaskSpec


@dataclass(frozen=True)
class TrackingRewards:
    position: float = 2.0
    orientation: float = 1.0
    support: float = 1.0
    action_cost: float = 0.02
    action_rate_cost: float = 0.02
    failure_cost: float = 1.0

    def __post_init__(self):
        for term in fields(self):
            value = getattr(self, term.name)
            if isinstance(value, bool) or not isfinite(value) or value < 0:
                raise ValueError(f"Reward parameter {term.name} must be finite and nonnegative")


_DEFAULT_REWARDS = TrackingRewards()


@dataclass(frozen=True)
class TrackingCfg:
    nconmax: int = 128
    njmax: int = 384
    random_start_fraction: float = 0.5
    wrist_position_residual_m: float = 0.025
    wrist_rotation_residual_rad: float = 0.25
    finger_residual_rad: float = 0.35
    max_object_error_m: float = 0.20
    rewards: TrackingRewards = field(default_factory=TrackingRewards)
    curriculum: CurriculumCfg | None = None

    def __post_init__(self):
        if isinstance(self.rewards, dict):
            object.__setattr__(self, "rewards", TrackingRewards(**self.rewards))
        if isinstance(self.curriculum, dict):
            object.__setattr__(self, "curriculum", CurriculumCfg(**self.curriculum))
        if not isinstance(self.rewards, TrackingRewards):
            raise ValueError("Expected tracking reward weights")
        if self.curriculum is not None and not isinstance(self.curriculum, CurriculumCfg):
            raise ValueError("Expected configured reset curriculum stages")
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
    failed = position > env.cfg.max_object_error_m
    weights = getattr(env.cfg, "rewards", _DEFAULT_REWARDS)
    position_reward = weights.position * torch.exp(-(position / 0.04).square())
    rotation_reward = weights.orientation * torch.exp(-(angle / 0.35).square())
    support_reward = weights.support * (needs_support * support)
    action_cost = weights.action_cost * actions.square().mean(dim=-1)
    rate_cost = weights.action_rate_cost * rate
    failure_cost = weights.failure_cost * failed.float()
    reward = position_reward + rotation_reward + support_reward - action_cost - rate_cost - failure_cost
    log = {
        "Tracking/object_error_m": position.mean(),
        "Tracking/tracking_failure": failed.float().mean(),
    }
    if env.training:
        log["reward_terms"] = dict(
            position=position_reward, orientation=rotation_reward, support=support_reward,
            action=-action_cost, action_rate=-rate_cost, failure=-failure_cost,
        )
        curriculum = getattr(env, "curriculum", None)
        if curriculum is not None and curriculum.requires_support:
            log["airborne_support"] = (needs_support, support >= 1.0)
    return reward, failed, log


def make_env(references, worlds, device, config, *, seed, training, record=False):
    return TrackingEnv(references, worlds, device, config, seed=seed, training=training, record=record,
                       observe=observations, evaluate=evaluate, curriculum=config.curriculum)


TRACKING = TaskSpec(
    "tracking", TrackingCfg, make_env, "wuji_float_wrist_residual.v1",
    training_defaults={"ppo": {}, "sac": {"hidden_dims": (128, 128, 128)}},
)
