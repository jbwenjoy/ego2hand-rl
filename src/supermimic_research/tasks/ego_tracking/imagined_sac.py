"""Fit a world model from the RSL-RL 6 replay and apply short actor imagination updates."""

from dataclasses import asdict

from rsl_rl.algorithms.sac import SAC
from tensordict import TensorDict
import torch

from supermimic_research.learning.torch_imagination import ImaginationCfg, ObservationDynamics, imagined_loss


class ImaginedSAC(SAC):
    def __init__(self, actor, critics, storage, *, imagination, observation_dim, **kwargs):
        super().__init__(actor, critics, storage, **kwargs)
        self.imagined = ImaginationCfg(**imagination)
        cfg = self.imagined
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg.seed)
            self.world_model = ObservationDynamics(observation_dim, actor.distribution.output_dim, cfg.width)
        self.world_model.to(self.device)
        self.world_rng = torch.Generator(device=self.device).manual_seed(cfg.seed)
        self.model_optimizer = torch.optim.Adam(self.world_model.parameters(), lr=3e-4)
        self.imagine_optimizer = torch.optim.Adam(self._raw_actor.parameters(), lr=1e-5)
        self.model_updates = 0
        self.imagined_actor_updates = 0
        self.calibrated = False

    def _fit(self):
        cfg, storage = self.imagined, self.storage
        indices = storage.latest_indices(cfg.history)
        obs = storage.observations["policy"]
        successor = storage.next_observations["policy"]
        if not self.calibrated:
            self.world_model.calibrate(obs[indices], successor[indices], storage.rewards[indices])
            self.calibrated = True
        if self.num_env_steps % cfg.every:
            return
        first = torch.randint(cfg.history - cfg.fit_horizon + 1, (cfg.batch,),
                              device=self.device, generator=self.world_rng)
        rows = indices[first + torch.arange(cfg.fit_horizon, device=self.device)[:, None]]
        worlds = torch.randint(storage.num_envs, (cfg.batch,), device=self.device, generator=self.world_rng)
        tape = (obs[rows, worlds], storage.actions[rows, worlds], successor[rows, worlds],
                storage.rewards[rows, worlds], storage.terminated[rows, worlds], storage.dones[rows, worlds])
        self.model_optimizer.zero_grad(set_to_none=True)
        loss = self.world_model.sequence_loss(*tape)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Non-finite world-model fit loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.world_model.parameters(), 1., error_if_nonfinite=True)
        self.model_optimizer.step()
        self.model_updates += 1
        if self.model_updates > cfg.model_warmup and self.num_critic_updates:
            self._imagine(tape[0][0])

    def _imagine(self, starts):
        def features(state):
            return TensorDict({"policy": state}, batch_size=[len(state)])

        def policy(state):
            return self._raw_actor(features(state), stochastic_output=False)

        def tail(state, action):
            obs = features(state)
            action = self._normalize_actions(action)
            return torch.stack([self._expected_value(critic(obs, action)) for critic in self.target_critics]).amin(0)

        denominator = (
            torch.maximum(self._return_normalizer._std.squeeze() + 1e-8,
                          self._max_abs_return / self.reward_normalization_max_return)
            if self.reward_normalization else 1.
        )
        self.imagine_optimizer.zero_grad(set_to_none=True)
        self.world_model.requires_grad_(False)
        try:
            loss = imagined_loss(self.world_model, starts, policy, tail,
                                 steps=self.imagined.horizon, discount=self.gamma, denominator=denominator)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Non-finite imagined actor loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._raw_actor.parameters(), .5, error_if_nonfinite=True)
            self.imagine_optimizer.step()
            self.imagined_actor_updates += 1
        finally:
            self.world_model.requires_grad_(True)

    def process_env_step(self, obs, rewards, dones, extras):
        diagnostics = super().process_env_step(obs, rewards, dones, extras)
        if self.storage.num_steps >= self.imagined.history:
            with torch.inference_mode(False), torch.enable_grad():
                self._fit()
        return diagnostics

    def save(self):
        return super().save() | {"imagination": dict(
            model=self.world_model.state_dict(), model_optimizer=self.model_optimizer.state_dict(),
            actor_optimizer=self.imagine_optimizer.state_dict(), rng=self.world_rng.get_state(),
            model_updates=self.model_updates, actor_updates=self.imagined_actor_updates, calibrated=self.calibrated,
        )}

    def load(self, loaded_dict, load_cfg, strict):
        restored = super().load(loaded_dict, load_cfg, strict)
        if load_cfg is None or load_cfg.get("optimizer"):
            state = loaded_dict["imagination"]
            self.world_model.load_state_dict(state["model"], strict=True)
            self.model_optimizer.load_state_dict(state["model_optimizer"])
            self.imagine_optimizer.load_state_dict(state["actor_optimizer"])
            self.world_rng.set_state(state["rng"].cpu())
            self.model_updates = state["model_updates"]
            self.imagined_actor_updates = state["actor_updates"]
            self.calibrated = state["calibrated"]
        return restored

    def imagination_metrics(self):
        return dict(config=asdict(self.imagined), model_updates=self.model_updates,
                    actor_updates=self.imagined_actor_updates)
