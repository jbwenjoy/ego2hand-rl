"""Configuration for the legacy floating-wrist servo."""

from dataclasses import dataclass, fields
from math import isfinite


@dataclass(frozen=True)
class WristServo:
    pos_gain: float
    rot_gain: float
    lin_damping: float
    ang_damping: float
    vmax: float
    wmax: float
    max_force: float
    max_torque: float

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isfinite(value) or value <= 0:
                raise ValueError(f"Invalid wrist servo parameter: {field.name}")
