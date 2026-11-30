"""Fixed-palm reorientation of a passive object."""

from dataclasses import dataclass
from math import isfinite, pi

import torch

from ego2hand_rl.assets.scenes.reorient import ReorientScene, load_reorient_scene
from ego2hand_rl.controllers.joint_position import JointPositionController
from ego2hand_rl.envs.backends import BackendCfg, make_hand_backend
from ego2hand_rl.tasks import TaskSpec
from ego2hand_rl.utils.tensors import restore, snapshot

from .evaluation import evaluate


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

    def __post_init__(self):
        if type(self.horizon) is not int or type(self.hold_steps) is not int or not 0 < self.hold_steps <= self.horizon:
            raise ValueError("Require a positive horizon and a success hold within it")
        if not 0 < self.success_rad < self.goal_min_rad <= self.goal_max_rad <= pi:
            raise ValueError("Goal angles must exceed the success tolerance and be within pi radians")
        for value in (self.action_scale_rad, self.drop_distance_m, self.drop_height_m):
            if not isfinite(value) or value <= 0:
                raise ValueError("Require positive finite action scale and drop thresholds")


def _multiply(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    w, v = first[..., :1], first[..., 1:]
    x, y = second[..., :1], second[..., 1:]
    return torch.cat((w * x - (v * y).sum(dim=-1, keepdim=True), w * y + x * v + torch.cross(v, y, dim=-1)), dim=-1)


def _canonical(quaternion: torch.Tensor) -> torch.Tensor:
    return torch.where(quaternion[..., :1] < 0.0, -quaternion, quaternion)


_EPISODE_STATE = ("episode_length_buf", "action", "goal", "held", "previous_error")


class ReorientEnv:
    def __init__(self, scene: ReorientScene, worlds: int, device: str, config: ReorientCfg,
                 *, backend: BackendCfg, seed: int, training: bool):
        self.num_envs, self.device, self.cfg = worlds, device, config
        self.training = training
        self.num_actions = len(scene.joints)
        self.max_episode_length = config.horizon
        self.common_step_counter = 0
        self.scene = scene
        self.physics = make_hand_backend(scene, backend, worlds, device)
        self.physics_report = self.physics.report
        self.controller = JointPositionController(scene.home, self.physics.limits, config.action_scale_rad, device)
        self.initial_position = torch.tensor(scene.object_position, device=device, dtype=torch.float32)
        self.initial_orientation = torch.tensor(scene.object_orientation, device=device, dtype=torch.float32)
        self.ids = torch.arange(worlds, device=device)
        self.rng = torch.Generator(device="cpu").manual_seed(seed)
        self.episode_length_buf = torch.zeros(worlds, device=device, dtype=torch.long)
        self.held = torch.zeros_like(self.episode_length_buf)
        self.action = torch.zeros((worlds, self.num_actions), device=device)
        self.goal = torch.empty((worlds, 4), device=device)
        self.previous_error = torch.empty(worlds, device=device)
        self.reset(self.ids)

    @property
    def unwrapped(self):
        return self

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
            "actions": {"controller": self.scene.provenance["controller"], "joints": list(self.scene.joints),
                        "home_rad": list(self.scene.home), "scale_rad": self.cfg.action_scale_rad,
                        "range": [-1.0, 1.0]},
        }

    def reset(self, ids: torch.Tensor) -> None:
        count = len(ids)
        self.action[ids] = 0.0
        self.physics.reset(ids, self.controller.targets(self.action[ids]))
        direction = torch.randn((count, 3), generator=self.rng)
        direction /= direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        angle = self.cfg.goal_min_rad + (self.cfg.goal_max_rad - self.cfg.goal_min_rad) * torch.rand(
            count, generator=self.rng,
        )
        half = angle[:, None] / 2.0
        rotation = torch.cat((half.cos(), direction * half.sin()), dim=-1).to(self.device)
        self.goal[ids] = _multiply(rotation, self.initial_orientation.expand(count, -1))
        self.previous_error[ids] = angle.to(self.device)
        self.episode_length_buf[ids] = 0
        self.held[ids] = 0

    def measurement(self):
        pose = self.physics.object_pose()
        orientation = _canonical(pose[:, 3:])
        inverse = torch.cat((orientation[:, :1], -orientation[:, 1:]), dim=-1)
        error = _canonical(_multiply(self.goal, inverse))
        return pose[:, :3] - self.initial_position, orientation, error

    def observations(self) -> torch.Tensor:
        q, v = self.physics.joint_state()
        shift, orientation, error = self.measurement()
        return torch.cat((q - self.controller.home, v, shift, orientation, error, self.action), dim=-1)

    def get_observations(self):
        from tensordict import TensorDict

        return TensorDict({"policy": self.observations()}, batch_size=[self.num_envs])

    def advance(self, actions: torch.Tensor):
        if actions.shape != self.action.shape or not bool(torch.isfinite(actions).all()):
            raise ValueError("Expected finite normalized actions for each named joint")
        actions = actions.clamp(-1.0, 1.0)
        rate = (actions - self.action).square().mean(dim=-1)
        self.action.copy_(actions)
        self.physics.advance(self.controller.targets(actions))
        self.common_step_counter += 1
        self.episode_length_buf += 1
        shift, _, error = self.measurement()
        angle = 2.0 * torch.atan2(error[:, 1:].norm(dim=-1), error[:, 0])
        distance = shift.norm(dim=-1)
        dropped = (distance > self.cfg.drop_distance_m) | (shift @ self.physics.up < -self.cfg.drop_height_m)
        self.held.copy_(torch.where((angle <= self.cfg.success_rad) & ~dropped, self.held + 1, 0))
        success = self.held >= self.cfg.hold_steps
        timeout = (self.episode_length_buf >= self.max_episode_length) & ~(success | dropped)
        reward = (
            2.0 * (self.previous_error - angle) - 0.25 * angle - distance
            - 0.01 * actions.square().mean(dim=-1) - 0.025 * rate
            + 4.0 * success.float() - 8.0 * dropped.float()
        )
        self.previous_error.copy_(angle)
        return reward, success | dropped | timeout, dict(success=success, dropped=dropped, time_outs=timeout,
                                                          angle_rad=angle, displacement_m=distance)

    def step(self, actions: torch.Tensor):
        reward, done, metrics = self.advance(actions)
        final = self.get_observations()
        log = {"Reorient/error_rad": metrics["angle_rad"].mean()}
        obs = final
        if self.training and bool(done.any()):
            log["Episode/success"] = metrics["success"][done].float()
            log["Episode/drop"] = metrics["dropped"][done].float()
            self.reset(self.ids[done])
            obs = self.get_observations()
        return obs, reward, done, {"time_outs": metrics["time_outs"], "final_obs": final, "log": log}

    def continuation_state(self) -> dict:
        return dict(physics=self.physics.snapshot(),
                    task=snapshot(self, _EPISODE_STATE), rng=self.rng.get_state(), steps=self.common_step_counter)

    def restore_continuation(self, saved: dict) -> None:
        self.physics.restore(saved["physics"], self.ids)
        restore(self, _EPISODE_STATE, saved["task"])
        self.rng.set_state(saved["rng"])
        self.common_step_counter = saved["steps"]


REORIENT = TaskSpec(
    "in_hand.reorient", ReorientCfg, ReorientEnv, "wuji_position_reorient.v1",
    training_defaults={"ppo": {"worlds": 128, "steps_per_world": 24, "iterations": 100}},
    load_scene=load_reorient_scene, evaluate=evaluate,
)
