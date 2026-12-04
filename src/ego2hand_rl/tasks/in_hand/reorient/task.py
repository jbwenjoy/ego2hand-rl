"""Fixed-palm reorientation of a passive object."""

from dataclasses import dataclass, field
from math import isfinite, pi

import torch

from ego2hand_rl.assets.scenes.hand_object import load_hand_object_scene
from ego2hand_rl.tasks import TaskSpec
from ego2hand_rl.utils.quaternion import canonical, multiply

from ..cube import CubeEnv
from .evaluation import evaluate
from .rewards import ReorientRewards, reorient_reward


@dataclass(frozen=True)
class ReorientCfg:
    horizon: int = 96
    hold_steps: int = 5
    action_scale_rad: float = 0.35
    goal_min_rad: float = 0.30
    goal_max_rad: float = 0.70
    success_rad: float = 0.15
    drop_distance_m: float = 0.08
    drop_height_m: float = 0.045
    rewards: ReorientRewards = field(default_factory=ReorientRewards)

    def __post_init__(self):
        if isinstance(self.rewards, dict):
            object.__setattr__(self, "rewards", ReorientRewards(**self.rewards))
        if not isinstance(self.rewards, ReorientRewards):
            raise ValueError("Expected reorient reward weights")
        if type(self.horizon) is not int or type(self.hold_steps) is not int or not 0 < self.hold_steps <= self.horizon:
            raise ValueError("Require a positive horizon and a success hold within it")
        if not 0 < self.success_rad < self.goal_min_rad <= self.goal_max_rad <= pi:
            raise ValueError("Goal angles must exceed the success tolerance and be within pi radians")
        for value in (self.action_scale_rad, self.drop_distance_m, self.drop_height_m):
            if not isfinite(value) or value <= 0:
                raise ValueError("Require positive finite action scale and drop thresholds")


class ReorientEnv(CubeEnv):
    episode_fields = (*CubeEnv.episode_fields, "goal", "held", "previous_error")

    def setup_task(self):
        self.held = torch.zeros_like(self.episode_length_buf)
        self.goal = torch.empty((self.num_envs, 4), device=self.device)
        self.previous_error = torch.empty(self.num_envs, device=self.device)

    def policy_contract(self) -> dict:
        return {
            "robot": self.scene.provenance["robot"],
            "control_dt_s": self.scene.control_dt,
            "coordinates": {"pose": "world", "quaternion": "wxyz", "position": "m", "angle": "rad"},
            "observations": [
                ["joint_home_offset_rad", self.num_actions], ["joint_velocity_rad_s", self.num_actions],
                ["object_position_from_reset_m", 3], ["object_world_quaternion", 4],
                ["world_goal_error_quaternion", 4], ["previous_action", self.num_actions],
            ],
            "actions": self.action_contract(),
        }

    def reset(self, ids):
        super().reset(ids)
        count = len(ids)
        direction = torch.randn((count, 3), generator=self.rng)
        direction /= direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        angle = self.cfg.goal_min_rad + (self.cfg.goal_max_rad - self.cfg.goal_min_rad) * torch.rand(
            count, generator=self.rng,
        )
        half = angle[:, None] / 2.0
        rotation = torch.cat((half.cos(), direction * half.sin()), dim=-1).to(self.device)
        self.goal[ids] = multiply(rotation, self.initial_orientation.expand(count, -1))
        self.previous_error[ids] = angle.to(self.device)
        self.held[ids] = 0

    def measurement(self):
        pose = self.physics.object_pose()
        orientation = canonical(pose[:, 3:])
        inverse = torch.cat((orientation[:, :1], -orientation[:, 1:]), dim=-1)
        error = canonical(multiply(self.goal, inverse))
        return pose[:, :3] - self.initial_position, orientation, error

    def observations(self) -> torch.Tensor:
        q, v = self.physics.joint_state()
        shift, orientation, error = self.measurement()
        return torch.cat((q - self.controller.home, v, shift, orientation, error, self.action), dim=-1)

    def advance(self, actions):
        actions, rate = self.advance_physics(actions)
        shift, _, error = self.measurement()
        angle = 2.0 * torch.atan2(error[:, 1:].norm(dim=-1), error[:, 0])
        distance, dropped = self.drop_measurement(shift)
        self.held.copy_(torch.where((angle <= self.cfg.success_rad) & ~dropped, self.held + 1, 0))
        success = self.held >= self.cfg.hold_steps
        timeout = (self.episode_length_buf >= self.max_episode_length) & ~(success | dropped)
        reward, terms = reorient_reward(self.cfg.rewards, self.previous_error - angle, angle, distance,
                                        actions, rate, success, dropped)
        self.previous_error.copy_(angle)
        return reward, success | dropped | timeout, dict(success=success, dropped=dropped, time_outs=timeout,
                                                        angle_rad=angle, displacement_m=distance, reward_terms=terms)

    def step_log(self, metrics):
        return {"Reorient/error_rad": metrics["angle_rad"].mean()}


TASK = TaskSpec(
    "in_hand.reorient", ReorientCfg, ReorientEnv, "wuji_position_reorient.v1",
    family="in_hand", sim2sim_episode_keys=("goal_wxyz",),
    training_defaults={"ppo": {"worlds": 512, "steps_per_world": 24, "iterations": 1000}},
    load_scene=load_hand_object_scene, evaluate=evaluate,
    record_scene_states=True,
    ppo_resume_task_fields=frozenset({
        "horizon", "hold_steps", "goal_min_rad", "goal_max_rad", "success_rad",
        "drop_distance_m", "drop_height_m", "rewards",
    }),
)
