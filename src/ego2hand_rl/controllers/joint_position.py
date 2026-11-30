"""Bounded policy-to-position commands in named joint order."""

import torch


class JointPositionController:
    def __init__(self, home, limits, action_scale: float, device: str):
        self.low = torch.as_tensor(limits[0], device=device, dtype=torch.float32)
        self.high = torch.as_tensor(limits[1], device=device, dtype=torch.float32)
        self.home = torch.as_tensor(home, device=device, dtype=torch.float32)
        self.action_scale = action_scale

    def targets(self, actions: torch.Tensor) -> torch.Tensor:
        return (self.home + self.action_scale * actions).clamp(self.low, self.high)
