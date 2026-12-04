"""Measure world angular velocity from consecutive cube orientations."""

import torch

from ego2hand_rl.utils.quaternion import canonical, conjugate, multiply


def angular_velocity(previous, current, dt):
    """World angular velocity averaged over a control interval."""
    delta = canonical(multiply(current, conjugate(previous)))
    length = delta[..., 1:].norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(length, delta[..., :1])
    ratio = torch.where(length > 1e-7, angle / length.clamp_min(1e-7), 2.0)
    return delta[..., 1:] * (ratio / dt)
