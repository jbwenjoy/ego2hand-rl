"""Shared hand and object tracking rewards."""

from dataclasses import dataclass, fields
from math import isfinite

import torch
from mjlab.utils.lab_api.math import axis_angle_from_quat, quat_conjugate, quat_mul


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


def evaluate(env, actions, rate, load):
    index = env.offsets[env.slot] + env.frame
    obj = env.object_pose()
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
