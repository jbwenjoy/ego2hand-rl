"""Action, observations, rewards and terminations for the mjlab managers."""

from dataclasses import dataclass

from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.manager_base import ManagerTermBase
import torch

from ego2hand_rl.utils.quaternion import canonical


@dataclass(kw_only=True)
class GraspActionCfg(ActionTermCfg):
    entity_name: str = ""

    def build(self, env):
        return GraspAction(self, env)


class GraspAction(ActionTerm):
    """Bind the combined finger and wrist action to the assembled scene."""

    def __init__(self, cfg, env):
        self.cfg = cfg
        ManagerTermBase.__init__(self, env)
        self.actions = torch.zeros((env.num_envs, self.action_dim), device=env.device)

    @property
    def action_dim(self):
        return len(self._env.bottle.channels.actuator) + 6

    @property
    def raw_action(self):
        return self.actions

    def process_actions(self, actions):
        self.actions.copy_(actions)
        self._env.bottle.process(actions)

    def apply_actions(self):
        self._env.bottle.apply()

    def reset(self, env_ids=None):
        self.actions[env_ids] = 0


def reset(env, env_ids):
    env.bottle.reset(env_ids)


def observations(env):
    b = env.bottle
    data = b.data
    cap = data.qpos[:, b.cap]
    mount = data.qpos[:, b.mount]
    return torch.cat((
        data.qpos[:, b.channels.qpos] - b.controller.joints.home, data.qvel[:, b.channels.qvel],
        cap[:, :3] - mount[:, :3], canonical(cap[:, 3:]), canonical(mount[:, 3:]),
        b.position, b.rotation, data.qpos[:, b.turn, None], data.qvel[:, b.turn_vel, None],
        data.qpos[:, b.slide, None], b.released[:, None].float(), env.action_manager.action,
    ), dim=-1)


def success(env):
    env.check_physics_clock()
    env.bottle.update_status()
    return env.bottle.success


def dropped(env):
    return env.bottle.failed


def time_limit(env):
    return (env.episode_length_buf >= env.bottle.cfg.horizon) & ~(env.bottle.success | env.bottle.failed)


def turn_progress(env):
    return env.bottle.turn_progress


def grip(env):
    return env.bottle.contact_load.clamp(max=4.0) / 4.0


def lift(env):
    b = env.bottle
    return (b.lift / b.cfg.lift_m).clamp(0, 1) * b.released


def action_rate(env):
    return (env.action_manager.action - env.action_manager.prev_action).square().mean(dim=-1)


def success_flag(env):
    return env.bottle.success
