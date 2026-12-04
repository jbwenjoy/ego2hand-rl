"""Learning, release and episode randomization settings for the bottle task."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class ResistanceSegment:
    from_turns: float
    torque_nm: float

    def __post_init__(self):
        if not all(isfinite(x) and x >= 0 for x in (self.from_turns, self.torque_nm)):
            raise ValueError("Resistance segment rotations and torques must be nonnegative")


@dataclass(frozen=True)
class ResistanceStage:
    from_environment_steps: int
    multiplier: float

    def __post_init__(self):
        if (type(self.from_environment_steps) is not int or self.from_environment_steps < 0
                or not isfinite(self.multiplier) or self.multiplier < 0):
            raise ValueError("Invalid resistance curriculum stage")


def _ascending(values, field):
    points = tuple(getattr(value, field) for value in values)
    if points and (points[0] != 0 or any(a >= b for a, b in zip(points, points[1:]))):
        raise ValueError(f"{field} boundaries must start at zero and increase strictly")


@dataclass(frozen=True)
class BottleCapCfg:
    horizon: int = 300
    release_turns: float = 0.75
    hold_steps: int = 8
    lift_m: float = 0.025
    grip_force_n: float = 0.15
    max_cap_distance_m: float = 0.16
    finger_scale_rad: float = 0.40
    wrist_position_step_m: float = 0.003
    wrist_rotation_step_rad: float = 0.09
    wrist_position_limit_m: float = 0.075
    wrist_rotation_limit_rad: float = 1.25
    resistance_nm: float = 0.003
    resistance_profile: tuple[ResistanceSegment, ...] = ()
    resistance_curriculum: tuple[ResistanceStage, ...] = ()
    cap_scale_range: tuple[float, float] = (1.0, 1.0)
    bottle_xy_range_m: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self):
        if any(type(x) is not int for x in (self.horizon, self.hold_steps)) or not 0 < self.hold_steps <= self.horizon:
            raise ValueError("Require a positive horizon and a hold length within it")
        for name in ("release_turns", "lift_m", "grip_force_n", "max_cap_distance_m", "finger_scale_rad",
                     "wrist_position_step_m", "wrist_rotation_step_rad", "wrist_position_limit_m", "wrist_rotation_limit_rad"):
            if not isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not isfinite(self.resistance_nm) or self.resistance_nm < 0:
            raise ValueError("Bottle resistance must be nonnegative")
        scales, xy = tuple(self.cap_scale_range), tuple(self.bottle_xy_range_m)
        if len(scales) != 2 or not all(isfinite(x) for x in scales) or not 0 < scales[0] <= scales[1]:
            raise ValueError("Expected an increasing positive cap scale range")
        if len(xy) != 2 or not all(isfinite(x) and x >= 0 for x in xy):
            raise ValueError("Expected nonnegative symmetric XY offsets in meters")
        profile = tuple(ResistanceSegment(**entry) if isinstance(entry, dict) else entry
                        for entry in self.resistance_profile)
        course = tuple(ResistanceStage(**entry) if isinstance(entry, dict) else entry
                       for entry in self.resistance_curriculum)
        _ascending(profile, "from_turns")
        _ascending(course, "from_environment_steps")
        object.__setattr__(self, "cap_scale_range", scales)
        object.__setattr__(self, "bottle_xy_range_m", xy)
        object.__setattr__(self, "resistance_profile", profile)
        object.__setattr__(self, "resistance_curriculum", course)
