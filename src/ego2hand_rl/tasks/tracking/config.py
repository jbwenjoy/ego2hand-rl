"""Configuration shared by the reference tracking tasks."""

from dataclasses import dataclass, field

from .curriculum import CurriculumCfg
from .rewards import TrackingRewards


@dataclass(frozen=True)
class ReferenceTrackingCfg:
    nconmax: int = 128
    njmax: int = 384
    random_start_fraction: float = 0.5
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
        if any(type(value) is not int or value < 1 for value in (self.nconmax, self.njmax)):
            raise ValueError("Physics capacities must be positive integers")
        if not 0 < self.max_object_error_m < float("inf"):
            raise ValueError("Object error threshold must be finite and positive")
