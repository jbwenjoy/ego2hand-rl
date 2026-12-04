"""Connect the bottle task's mjlab managers to the shared PPO workflow."""

from math import nextafter

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
import warp as wp

from ego2hand_rl.assets.robots import wuji_hand2
from ego2hand_rl.assets.scenes.bottle import load_bottle_scene
from ego2hand_rl.envs.backends import physics_metadata
from ego2hand_rl.envs.integrity import PhysicsStepError
from ego2hand_rl.tasks import TaskSpec

from . import mdp
from .config import BottleCapCfg
from .evaluation import benchmark, evaluate
from .runtime import BottleRuntime


class BottleManagerEnv(ManagerBasedRlEnv):
    def __init__(self, cfg, device, scene, task_cfg, seed, training):
        self.bottle_args = scene, task_cfg, seed, training
        super().__init__(cfg, device)

    def step(self, action):
        self.interval_start = self.sim.data.time.clone()
        return super().step(action)

    def check_physics_clock(self):
        expected = self.interval_start + self.step_dt
        current = self.sim.data.time
        tolerance = 4 * self.cfg.decimation * torch.finfo(current.dtype).eps * (expected.abs() + 1.0)
        if not bool(((current - expected).abs() <= tolerance).all()):
            raise PhysicsStepError("Bottle physics did not advance one control interval")

    def load_managers(self):
        self.bottle = BottleRuntime(self, *self.bottle_args)
        super().load_managers()


class BottleEnv(RslRlVecEnvWrapper):
    def __init__(self, scene, worlds, device, config, *, backend, seed, training):
        if backend.engine != "warp":
            raise ValueError("Bottle cap uses the mjlab Warp backend")
        wp.init()
        if torch.device(device).type == "cuda":
            torch.cuda.set_stream(wp.stream_to_torch(wp.get_stream(device)))
        settings = ManagerBasedRlEnvCfg(
            scene=SceneCfg(num_envs=worlds, spec_fn=scene.assemble),
            sim=SimulationCfg(
                nconmax=backend.nconmax, njmax=backend.njmax,
                mujoco=MujocoCfg(timestep=scene.timestep, integrator="implicitfast", cone="elliptic", iterations=50),
            ),
            decimation=scene.substeps, episode_length_s=nextafter(config.horizon * scene.control_dt, 0.0),
            auto_reset=training, scale_rewards_by_dt=False,
            observations={"policy": ObservationGroupCfg(terms={"state": ObservationTermCfg(func=mdp.observations)})},
            actions={"grasp": mdp.GraspActionCfg()},
            events={"bottle_reset": EventTermCfg(func=mdp.reset, mode="reset")},
            # The first term updates the per-interval release and hold state.
            terminations={
                "success": TerminationTermCfg(func=mdp.success),
                "dropped": TerminationTermCfg(func=mdp.dropped),
                "horizon": TerminationTermCfg(func=mdp.time_limit, time_out=True),
            },
            rewards={
                "turn": RewardTermCfg(func=mdp.turn_progress, weight=8.0),
                "grip": RewardTermCfg(func=mdp.grip, weight=0.06),
                "lift": RewardTermCfg(func=mdp.lift, weight=1.0),
                "action_rate": RewardTermCfg(func=mdp.action_rate, weight=-0.025),
                "success": RewardTermCfg(func=mdp.success_flag, weight=5.0),
                "drop": RewardTermCfg(func=mdp.dropped, weight=-5.0),
            },
        )
        self.scene_spec = scene
        self.task_cfg = config
        env = BottleManagerEnv(settings, device, scene, config, seed, training)
        self.runtime = env.bottle
        self.physics_report = physics_metadata(env.sim.mj_model, "warp", nconmax=backend.nconmax, njmax=backend.njmax)
        super().__init__(env, clip_actions=1.0)

    def set_global_worlds(self, worlds):
        self.runtime.global_worlds = worlds

    def progress_state(self):
        b = self.runtime
        return dict(resistance_environment_steps=b.prior_steps + self.unwrapped.common_step_counter * b.global_worlds)

    def restore_progress(self, state):
        progress = state["resistance_environment_steps"]
        if type(progress) is not int or progress < 0:
            raise ValueError("Invalid resistance curriculum progress")
        self.runtime.prior_steps = progress

    def reset_episode(self, seed):
        self.runtime.rng.manual_seed(seed)
        self.env.reset()

    def policy_contract(self):
        cfg = self.task_cfg
        actions = len(wuji_hand2.FINGER_JOINTS)
        return {
            "robot": "wuji_hand2", "control_dt_s": self.scene_spec.control_dt,
            "coordinates": {"pose": "world", "wrist_increments": "pregrasp_palm", "quaternion": "wxyz", "units": "m,rad,s"},
            "observations": [
                ["joint_home_offset", actions], ["joint_velocity", actions], ["cap_relative_to_mount", 3],
                ["cap_orientation", 4], ["mount_orientation", 4], ["wrist_target_xyz", 3],
                ["wrist_target_rotvec", 3], ["thread_angle", 1], ["thread_speed", 1],
                ["thread_height", 1], ["released", 1], ["previous_action", actions + 6],
            ],
            "actions": dict(
                controller="bottle_grasp", joints=list(wuji_hand2.FINGER_JOINTS), home_rad=list(self.scene_spec.pregrasp),
                finger_scale_rad=cfg.finger_scale_rad, wrist_position_step_m=cfg.wrist_position_step_m,
                wrist_rotation_step_rad=cfg.wrist_rotation_step_rad, wrist_position_limit_m=cfg.wrist_position_limit_m,
                wrist_rotation_limit_rad=cfg.wrist_rotation_limit_rad, range=[-1.0, 1.0],
            ),
        }


TASK = TaskSpec(
    "in_hand.bottle_cap", BottleCapCfg, BottleEnv, "wuji_bottle_grasp.v1",
    family="in_hand", load_scene=load_bottle_scene, evaluate=evaluate, benchmark=benchmark,
    algorithms=("ppo",), evaluation_backends=("warp",),
    training_defaults={"ppo": {"worlds": 64, "steps_per_world": 32, "iterations": 300}},
)
