"""Differentiable state, reward and stop prediction for the mjlab observation interface."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ImaginationCfg:
    history: int = 32
    batch: int = 128
    width: int = 192
    fit_horizon: int = 1
    horizon: int = 3
    every: int = 4
    model_warmup: int = 16
    seed: int = 318

    def __post_init__(self):
        if (
            min(self.history, self.batch, self.width, self.fit_horizon, self.horizon, self.every) < 1
            or self.model_warmup < 1 or self.fit_horizon > self.history
        ):
            raise ValueError("Invalid world-model history, horizons or update schedule")


class ObservationDynamics(nn.Module):
    """Residual MLP, normalized state delta and reward, with distinct stop heads."""

    def __init__(self, observation_dim: int, action_dim: int, width: int):
        super().__init__()
        self.input = nn.Linear(observation_dim + action_dim, width)
        self.residual = nn.Sequential(nn.LayerNorm(width, eps=1e-6), nn.Linear(width, width),
                                      nn.SiLU(), nn.Linear(width, width))
        self.output = nn.Linear(width, observation_dim + 1)
        self.stop = nn.Linear(width, 2)
        self.register_buffer("state_center", torch.zeros(observation_dim))
        self.register_buffer("state_scale", torch.ones(observation_dim))
        self.register_buffer("output_center", torch.zeros(observation_dim + 1))
        self.register_buffer("output_scale", torch.ones(observation_dim + 1))

    @torch.no_grad()
    def calibrate(self, observation, successor, reward):
        outcome = torch.cat((successor - observation, reward.unsqueeze(-1)), dim=-1)
        self.state_center.copy_(observation.mean(dim=(0, 1)))
        self.state_scale.copy_(observation.std(dim=(0, 1), unbiased=False).clamp_min(.01))
        self.output_center.copy_(outcome.mean(dim=(0, 1)))
        self.output_scale.copy_(outcome.std(dim=(0, 1), unbiased=False).clamp_min(.001))

    def forward(self, observation, action):
        features = (observation - self.state_center) / self.state_scale
        hidden = F.silu(self.input(torch.cat((features, action), dim=-1)))
        hidden = hidden + self.residual(hidden)
        output = self.output(hidden) * self.output_scale + self.output_center
        return observation + output[:, :-1], output[:, -1], self.stop(hidden)

    def sequence_loss(self, observation, action, successor, reward, terminated, done):
        """Fit real contiguous per-world windows and mask all samples after a reset."""
        state = observation[0]
        valid = torch.ones_like(reward[0])
        loss, count = torch.zeros((), device=state.device), torch.zeros((), device=state.device)
        for i in range(len(action)):
            state, prediction, stop = self(state, action[i])
            state_loss = F.smooth_l1_loss((state - successor[i]) / self.output_scale[:-1],
                                          torch.zeros_like(state), reduction="none").mean(dim=-1)
            reward_loss = F.smooth_l1_loss((prediction - reward[i]) / self.output_scale[-1],
                                           torch.zeros_like(prediction), reduction="none")
            flags = torch.stack((terminated[i], done[i] & ~terminated[i]), dim=-1).to(stop.dtype)
            stop_loss = F.binary_cross_entropy_with_logits(stop, flags, reduction="none").mean(dim=-1)
            loss = loss + ((state_loss + reward_loss + stop_loss) * valid).sum()
            count = count + valid.sum()
            valid = valid * (~done[i])
        return loss / count


def imagined_loss(model, start, actor, critic, *, steps, discount, denominator):
    """Keep the terminal transition's reward and discount the tail by survival."""
    state = start.detach()
    survival = torch.ones_like(state[:, 0])
    total = torch.zeros_like(survival)
    for _ in range(steps):
        state, reward, logits = model(state, actor(state))
        total = total + survival * reward / denominator
        survival = survival * discount * torch.sigmoid(-logits).prod(dim=-1)
    return -(total + survival * critic(state, actor(state))).mean()
