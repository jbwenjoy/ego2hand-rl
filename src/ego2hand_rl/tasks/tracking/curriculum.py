"""Promote reference reset stages using completed simulation episodes."""

from dataclasses import dataclass
from math import isfinite

import torch
import torch.distributed as dist

from ego2hand_rl.utils.tensors import restore, snapshot


@dataclass(frozen=True)
class ResetStage:
    random_start_fraction: float
    start_progress: tuple[float, float] = (0., 1.)
    min_episodes: int = 32
    success_rate: float = .8
    min_airborne_support_fraction: float | None = None

    def __post_init__(self):
        window = tuple(self.start_progress)
        if len(window) != 2 or not all(isfinite(value) for value in window) or not 0 <= window[0] < window[1] <= 1:
            raise ValueError("A reset stage needs an increasing start-progress window within [0, 1]")
        object.__setattr__(self, "start_progress", window)
        if not 0 <= self.random_start_fraction <= 1:
            raise ValueError("Stage random_start_fraction must be in [0, 1]")
        if type(self.min_episodes) is not int or self.min_episodes < 1 or not 0 < self.success_rate <= 1:
            raise ValueError("Stage promotion needs a positive episode budget and success rate in (0, 1]")
        if self.min_airborne_support_fraction is not None and not 0 < self.min_airborne_support_fraction <= 1:
            raise ValueError("Stage min_airborne_support_fraction must be in (0, 1]")


@dataclass(frozen=True)
class CurriculumCfg:
    stages: tuple[ResetStage, ...]

    def __post_init__(self):
        stages = tuple(ResetStage(**stage) if isinstance(stage, dict) else stage for stage in self.stages)
        if not stages or not all(isinstance(stage, ResetStage) for stage in stages):
            raise ValueError("Provide one or more reset curriculum stages")
        object.__setattr__(self, "stages", stages)


_EPISODE_FIELDS = ("episode_stage", "airborne", "supported")


class ResetCurriculum:
    def __init__(self, config: CurriculumCfg, worlds: int, device: str):
        self.config = config
        self.stage = self.episodes = self.successes = 0
        self.episode_stage = torch.zeros(worlds, device=device, dtype=torch.long)
        self.airborne = torch.zeros_like(self.episode_stage)
        self.supported = torch.zeros_like(self.episode_stage)

    @property
    def requires_support(self) -> bool:
        return (self.stage < len(self.config.stages) - 1
                and self.config.stages[self.stage].min_airborne_support_fraction is not None)

    def sample_frames(self, ids: torch.Tensor, last_frames: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
        """Sample from the active window, excluding each reference's terminal frame."""
        stage = self.config.stages[self.stage]
        self.episode_stage[ids] = self.stage
        self.airborne[ids] = 0
        self.supported[ids] = 0
        if stage.random_start_fraction == 0:
            return torch.zeros_like(last_frames)
        lo, hi = stage.start_progress
        start = (lo * last_frames).floor().long().minimum(last_frames - 1)
        stop = (hi * last_frames).ceil().long().maximum(start + 1).minimum(last_frames)
        choose = torch.rand(ids.numel(), device=ids.device, generator=rng) < stage.random_start_fraction
        frame = start + (torch.rand(ids.numel(), device=ids.device, generator=rng) * (stop - start)).long()
        return torch.where(choose, frame, 0)

    def record_support(self, measured: tuple[torch.Tensor, torch.Tensor] | None) -> None:
        if not self.requires_support:
            return
        if measured is None:
            raise ValueError("This reset curriculum requires the task's per-world airborne support measurements")
        required, supported = measured
        if any(value.shape != self.airborne.shape or value.dtype != torch.bool for value in (required, supported)):
            raise ValueError("Airborne support measurements must contain one boolean per world")
        self.airborne += required.to(torch.long)
        self.supported += (required & supported).to(torch.long)

    def complete(self, ended: torch.Tensor, failed: torch.Tensor) -> dict:
        """Only episodes launched in the active stage can inform its next promotion."""
        active = ended & (self.episode_stage == self.stage)
        if self.stage == len(self.config.stages) - 1:
            return {}
        stage = self.config.stages[self.stage]
        success = active & ~failed
        if stage.min_airborne_support_fraction is not None:
            success &= (self.airborne > 0) & (self.supported >= self.airborne * stage.min_airborne_support_fraction)
        counts = torch.stack((active.sum(), success.sum()))
        if dist.is_initialized():
            dist.all_reduce(counts)
        completed, successful = counts.tolist()
        self.episodes += completed
        self.successes += successful
        if self.episodes < stage.min_episodes:
            return {}
        rate = self.successes / self.episodes
        result = {"Curriculum/assessed_stage": self.stage, "Curriculum/success_rate": rate}
        self.episodes = self.successes = 0
        if rate >= stage.success_rate:
            self.stage += 1
        return result

    def progress(self) -> dict:
        return dict(stage=self.stage, episodes=self.episodes, successes=self.successes)

    def restore_progress(self, state: dict) -> None:
        stage, episodes, successes = (state[name] for name in ("stage", "episodes", "successes"))
        if (
            not all(type(value) is int for value in (stage, episodes, successes))
            or not 0 <= stage < len(self.config.stages)
            or not 0 <= successes <= episodes < self.config.stages[stage].min_episodes
        ):
            raise ValueError("Checkpoint contains invalid reset curriculum progress")
        self.stage, self.episodes, self.successes = stage, episodes, successes

    def state_dict(self) -> dict:
        return dict(progress=self.progress(), world_state=snapshot(self, _EPISODE_FIELDS))

    def load_state_dict(self, state: dict) -> None:
        self.restore_progress(state["progress"])
        restore(self, _EPISODE_FIELDS, state["world_state"])
