"""Signed per-step contributions for cube reorientation."""

from dataclasses import dataclass, fields
from math import isfinite


@dataclass(frozen=True)
class ReorientRewards:
    progress: float = 2.0
    error_cost: float = 0.25
    displacement_cost: float = 1.0
    action_cost: float = 0.01
    action_rate_cost: float = 0.025
    success: float = 4.0
    drop_cost: float = 8.0

    def __post_init__(self):
        for term in fields(self):
            weight = getattr(self, term.name)
            if isinstance(weight, bool) or not isfinite(weight) or weight < 0:
                raise ValueError(f"Reward {term.name} must be finite and nonnegative")


def reorient_reward(cfg, progress, angle, distance, actions, rate, success, dropped):
    terms = dict(
        progress=cfg.progress * progress, error=-cfg.error_cost * angle,
        displacement=-cfg.displacement_cost * distance,
        action=-cfg.action_cost * actions.square().mean(dim=-1), action_rate=-cfg.action_rate_cost * rate,
        success=cfg.success * success.float(), drop=-cfg.drop_cost * dropped.float(),
    )
    return sum(terms.values()), terms
