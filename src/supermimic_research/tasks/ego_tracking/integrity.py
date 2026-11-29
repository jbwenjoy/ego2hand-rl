"""Explicit simulation failures that invalidate a controlled trajectory."""

from __future__ import annotations

import math


class PhysicsStepError(RuntimeError):
    """A step failed its physics contract, even if its resulting state is finite."""


def check_native_clock(before: float, after: float, timestep: float, step: int) -> None:
    expected = before + timestep
    if (
        not math.isfinite(after) or not after > before
        or not math.isclose(after, expected, rel_tol=0, abs_tol=2 * math.ulp(expected))
    ):
        raise PhysicsStepError(
            f"Native physics clock discontinuity at substep {step}: "
            f"{before:.17g} -> {after:.17g} s, expected {expected:.17g} s"
        )
