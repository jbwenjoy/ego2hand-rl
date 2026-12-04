"""Single-machine PPO rank setup and synchronized observation statistics."""

from dataclasses import dataclass
import os

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class PpoRanks:
    size: int = 1
    rank: int = 0
    device: str = "cpu"

    @classmethod
    def from_environment(cls, device, config):
        size = int(os.getenv("WORLD_SIZE", "1"))
        if size == 1:
            return cls(device=device)
        rank = int(os.environ["RANK"])
        local = int(os.environ["LOCAL_RANK"])
        if size < 2 or size != int(os.environ["LOCAL_WORLD_SIZE"]) or rank != local:
            raise ValueError("Distributed PPO requires a single torchrun node")
        if torch.device(device).type != "cuda" or size > torch.cuda.device_count():
            raise ValueError("Distributed PPO requires one visible CUDA device per rank")
        if config.worlds % size or (config.worlds // size * config.steps_per_world) % 4:
            raise ValueError("Split worlds evenly across ranks with four minibatches per local rollout")
        torch.cuda.set_device(local)
        return cls(size, rank, f"cuda:{local}")

    @property
    def primary(self):
        return self.rank == 0

    def sync(self):
        if self.size > 1:
            dist.barrier(device_ids=[self.rank])


class ObservationMoments:
    """Merge new rank-local moments once per update, counting shared history once."""

    def __init__(self, algorithm):
        self.modules = [net.obs_normalizer for net in (algorithm.actor, algorithm.critic)]
        self.prior = [self._moments(norm) for norm in self.modules]

    @staticmethod
    def _moments(norm):
        count = norm.count.double().expand_as(norm._mean)
        mean = norm._mean.double()
        return torch.stack((count, count * mean, count * (norm._var.double() + mean.square())))

    @torch.no_grad()
    def synchronize(self):
        for i, norm in enumerate(self.modules):
            new = self._moments(norm) - self.prior[i]
            dist.all_reduce(new)
            count, first, second = (new + self.prior[i]).unbind()
            if not bool(count.flatten()[0]):
                continue
            mean = first / count
            variance = (second / count - mean.square()).clamp_min(0)
            norm.count.copy_(count.flatten()[0].long())
            norm._mean.copy_(mean)
            norm._var.copy_(variance)
            norm._std.copy_(variance.sqrt())
            self.prior[i] = self._moments(norm)
