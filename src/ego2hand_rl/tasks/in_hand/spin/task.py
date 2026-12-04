"""Continuous signed cube spinning under a fixed palm."""

from dataclasses import dataclass, field
from math import isfinite, sqrt

import torch

from ego2hand_rl.assets.scenes.hand_object import load_hand_object_scene
from ego2hand_rl.tasks import TaskSpec
from ego2hand_rl.utils.quaternion import canonical, conjugate, rotate

from ..cube import CubeEnv
from ..rotations import angular_velocity
from .evaluation import evaluate
from .rewards import SpinRewards, spin_reward


@dataclass(frozen=True)
class SpinCfg:
    horizon: int = 240
    warmup_steps: int = 12
    hold_steps: int = 25
    action_scale_rad: float = 0.35
    axis_palm: tuple[float, float, float] = (0.0, 0.0, 1.0)
    target_speed_rad_s: float = 2.0
    speed_tolerance_rad_s: float = 0.75
    off_axis_tolerance_rad_s: float = 0.75
    drop_distance_m: float = 0.08
    drop_height_m: float = 0.045
    rewards: SpinRewards = field(default_factory=SpinRewards)

    def __post_init__(self):
        if isinstance(self.rewards, dict):
            object.__setattr__(self, "rewards", SpinRewards(**self.rewards))
        if not isinstance(self.rewards, SpinRewards):
            raise ValueError("Expected spin reward weights")
        axis = tuple(self.axis_palm)
        if len(axis) != 3 or not all(isfinite(x) for x in axis) or sum(x * x for x in axis) < 1e-12:
            raise ValueError("Spin axis must be a nonzero finite palm-local vector")
        length = sqrt(sum(x * x for x in axis))
        object.__setattr__(self, "axis_palm", tuple(x / length for x in axis))
        if (any(type(n) is not int for n in (self.horizon, self.warmup_steps, self.hold_steps))
                or self.warmup_steps < 0 or not 0 < self.hold_steps <= self.horizon - self.warmup_steps):
            raise ValueError("Require enough control steps after warmup for sustained spin")
        positives = (self.action_scale_rad, self.off_axis_tolerance_rad_s, self.drop_distance_m, self.drop_height_m)
        if not all(isfinite(x) and x > 0 for x in positives):
            raise ValueError("Expected positive finite spin and motion limits")
        if not isfinite(self.target_speed_rad_s) or not 0 < self.speed_tolerance_rad_s < abs(self.target_speed_rad_s):
            raise ValueError("Speed tolerance must be smaller than the absolute target speed")


class SpinEnv(CubeEnv):
    episode_fields = (*CubeEnv.episode_fields, "omega", "streak", "longest", "matched")

    def setup_task(self):
        self.axis = torch.tensor(self.cfg.axis_palm, dtype=torch.float32, device=self.device)
        self.palm_inverse = conjugate(self.physics.palm_orientation)
        self.omega = torch.zeros((self.num_envs, 3), device=self.device)
        self.streak = torch.zeros_like(self.episode_length_buf)
        self.longest = torch.zeros_like(self.streak)
        self.matched = torch.zeros_like(self.streak)

    def reset(self, ids):
        super().reset(ids)
        for value in (self.omega, self.streak, self.longest, self.matched):
            value[ids] = 0

    def policy_contract(self):
        n = self.num_actions
        return {
            "robot": self.scene.provenance["robot"], "control_dt_s": self.scene.control_dt,
            "coordinates": {"quaternion": "wxyz", "spin": "palm", "position": "world", "units": "m, rad, s"},
            "observations": [["joint_home_offset_rad", n], ["joint_velocity_rad_s", n],
                             ["object_position_from_reset_m", 3], ["object_world_quaternion", 4],
                             ["palm_angular_velocity", 3], ["palm_spin_command", 3], ["previous_action", n]],
            "actions": self.action_contract(),
        }

    def observations(self):
        q, v = self.physics.joint_state()
        pose = self.physics.object_pose()
        command = (self.axis * self.cfg.target_speed_rad_s).expand(self.num_envs, -1)
        return torch.cat((q - self.controller.home, v, pose[:, :3] - self.initial_position,
                          canonical(pose[:, 3:]), self.omega, command, self.action), dim=-1)

    def advance(self, actions):
        prior_orientation = self.physics.object_pose()[:, 3:]
        actions, rate = self.advance_physics(actions)
        pose = self.physics.object_pose()
        omega = angular_velocity(prior_orientation, pose[:, 3:], self.scene.control_dt)
        self.omega.copy_(rotate(self.palm_inverse.expand_as(prior_orientation), omega))
        signed_speed = self.omega @ self.axis
        off_axis = (self.omega - signed_speed[:, None] * self.axis).norm(dim=-1)
        speed_error = (signed_speed - self.cfg.target_speed_rad_s).abs()
        distance, dropped = self.drop_measurement(pose[:, :3] - self.initial_position)
        active = self.episode_length_buf > self.cfg.warmup_steps
        matched = active & (speed_error <= self.cfg.speed_tolerance_rad_s) & (
            off_axis <= self.cfg.off_axis_tolerance_rad_s) & ~dropped
        self.matched.add_(matched)
        self.streak.copy_(torch.where(matched, self.streak + 1, 0))
        self.longest.copy_(torch.maximum(self.longest, self.streak))
        success = (self.longest >= self.cfg.hold_steps) & ~dropped
        timeout = (self.episode_length_buf >= self.max_episode_length) & ~dropped
        reward, terms = spin_reward(self.cfg.rewards, speed_error, off_axis, distance, actions, rate, dropped, active,
                                    self.cfg.speed_tolerance_rad_s)
        return reward, dropped | timeout, dict(
            success=success, dropped=dropped, time_outs=timeout, angular_speed_rad_s=signed_speed,
            off_axis_rad_s=off_axis, speed_error_rad_s=speed_error, reward_terms=terms,
        )

    def step_log(self, metrics):
        return {"Spin/speed_rad_s": metrics["angular_speed_rad_s"].mean(),
                "Spin/off_axis_rad_s": metrics["off_axis_rad_s"].mean()}


TASK = TaskSpec(
    "in_hand.spin", SpinCfg, SpinEnv, "wuji_position_spin.v1",
    family="in_hand", load_scene=load_hand_object_scene, evaluate=evaluate,
    training_defaults={"ppo": {"worlds": 8192, "steps_per_world": 24, "iterations": 5000}},
    evaluation_backends=("warp", "native"), sim2sim_episode_keys=("axis_palm", "target_speed_rad_s"),
    record_scene_states=True,
    ppo_resume_task_fields=frozenset({
        "horizon", "warmup_steps", "hold_steps", "axis_palm", "target_speed_rad_s", "speed_tolerance_rad_s",
        "off_axis_tolerance_rad_s", "drop_distance_m", "drop_height_m", "rewards",
    }),
)
