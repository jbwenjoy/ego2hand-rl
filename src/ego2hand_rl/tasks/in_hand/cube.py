"""Common physics, named finger controls and episode state for the cube tasks."""

import torch

from ego2hand_rl.controllers.joint_position import JointPositionController
from ego2hand_rl.envs.backends import make_hand_backend
from ego2hand_rl.utils.tensors import restore, snapshot


class CubeEnv:
    episode_fields = ("episode_length_buf", "action")

    def __init__(self, scene, worlds, device, config, *, backend, seed, training):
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
        self.action = torch.zeros((worlds, self.num_actions), device=device)
        self.episode_reward_sums: dict[str, torch.Tensor] = {}
        self.setup_task()
        self.reset(self.ids)

    @property
    def unwrapped(self):
        return self

    def setup_task(self):
        raise NotImplementedError

    def reset(self, ids):
        self.action[ids] = 0.0
        self.physics.reset(ids, self.controller.targets(self.action[ids]))
        self.episode_length_buf[ids] = 0
        for total in self.episode_reward_sums.values():
            total[ids] = 0

    def advance_physics(self, actions):
        if actions.shape != self.action.shape or not bool(torch.isfinite(actions).all()):
            raise ValueError("Expected finite normalized actions for each named joint")
        actions = actions.clamp(-1.0, 1.0)
        rate = (actions - self.action).square().mean(dim=-1)
        self.action.copy_(actions)
        self.physics.advance(self.controller.targets(actions))
        self.common_step_counter += 1
        self.episode_length_buf += 1
        return actions, rate

    def drop_measurement(self, shift):
        distance = shift.norm(dim=-1)
        dropped = (distance > self.cfg.drop_distance_m) | (shift @ self.physics.up < -self.cfg.drop_height_m)
        return distance, dropped

    def action_contract(self):
        return {"controller": self.scene.provenance["controller"], "joints": list(self.scene.joints),
                "home_rad": list(self.scene.home), "scale_rad": self.cfg.action_scale_rad, "range": [-1.0, 1.0]}

    def get_observations(self):
        from tensordict import TensorDict

        return TensorDict({"policy": self.observations()}, batch_size=[self.num_envs])

    def step_log(self, metrics):
        raise NotImplementedError

    def step(self, actions):
        reward, done, metrics = self.advance(actions)
        final = self.get_observations()
        log = self.step_log(metrics)
        if self.training:
            for name, value in metrics.get("reward_terms", {}).items():
                if name not in self.episode_reward_sums:
                    with torch.inference_mode(False):
                        self.episode_reward_sums[name] = torch.zeros_like(value)
                self.episode_reward_sums[name].add_(value)
        obs = final
        if self.training and bool(done.any()):
            log["Episode/success"] = metrics["success"][done].float()
            log["Episode/drop"] = metrics["dropped"][done].float()
            log.update({f"EpisodeReward/{name}": total[done] for name, total in self.episode_reward_sums.items()})
            self.reset(self.ids[done])
            obs = self.get_observations()
        return obs, reward, done, {"time_outs": metrics["time_outs"], "final_obs": final, "log": log}

    def continuation_state(self) -> dict:
        return dict(
            physics=self.physics.snapshot(), task=snapshot(self, self.episode_fields),
            rng=self.rng.get_state(), steps=self.common_step_counter,
            episode_reward_sums={name: value.detach().cpu().clone() for name, value in self.episode_reward_sums.items()},
        )

    def restore_continuation(self, saved: dict) -> None:
        self.physics.restore(saved["physics"], self.ids)
        restore(self, self.episode_fields, saved["task"])
        self.rng.set_state(saved["rng"])
        self.common_step_counter = saved["steps"]
        self.episode_reward_sums = {name: value.to(self.device, copy=True)
                                    for name, value in saved.get("episode_reward_sums", {}).items()}
