"""Reward for tracking signed spin speed while limiting off-axis motion."""

from dataclasses import dataclass, fields
from math import isfinite

import torch


@dataclass(frozen=True)
class SpinRewards:
    speed: float = 1.0
    off_axis_cost: float = 0.20
    displacement_cost: float = 2.0
    action_cost: float = 0.01
    action_rate_cost: float = 0.025
    drop_cost: float = 8.0

    def __post_init__(self):
        for term in fields(self):
            weight = getattr(self, term.name)
            if isinstance(weight, bool) or not isfinite(weight) or weight < 0:
                raise ValueError(f"Reward {term.name} must be finite and nonnegative")


def spin_reward(cfg, speed_error, off_axis, distance, actions, rate, dropped, active, speed_scale):
    terms = dict(
        speed=cfg.speed * torch.exp(-(speed_error / speed_scale).square()) * active,
        off_axis=-cfg.off_axis_cost * off_axis * active, displacement=-cfg.displacement_cost * distance,
        action=-cfg.action_cost * actions.square().mean(dim=-1), action_rate=-cfg.action_rate_cost * rate,
        drop=-cfg.drop_cost * dropped.float(),
    )
    return sum(terms.values()), terms
