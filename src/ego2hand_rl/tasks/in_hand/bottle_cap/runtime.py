"""Per-world cap states, resistance, randomized reset and contact-based hold."""

from math import tau
from types import SimpleNamespace

import numpy as np
import torch

from ego2hand_rl.assets.robots import wuji_hand2
from ego2hand_rl.controllers.bottle_grasp import BottleGraspController
from ego2hand_rl.envs.backends.hand import _bind_position_drives
from ego2hand_rl.envs.backends.warp import WarpContacts


class BottleRuntime:
    def __init__(self, env, scene, cfg, seed, training):
        self.env, self.scene, self.cfg = env, scene, cfg
        self.training = training
        self.data = env.sim.data
        self.model = env.sim.mj_model
        self.global_worlds = env.num_envs
        self.prior_steps = 0
        self.rng = torch.Generator(device="cpu").manual_seed(seed)
        self.ids = torch.arange(env.num_envs, device=env.device)
        self.qpos0 = self.tensor(self.model.qpos0)
        self.channels, limits = _bind_position_drives(self.model, wuji_hand2.FINGER_JOINTS, scene.pregrasp)
        self.mount = self._joint_pose("grasp_base")
        self.cap = self._joint_pose("cap_free")
        self.turn = int(self.model.joint("thread_turn").qposadr[0])
        self.turn_vel = int(self.model.joint("thread_turn").dofadr[0])
        self.slide = int(self.model.joint("thread_slide").qposadr[0])
        self.clutch = self.model.equality("cap_engaged").id
        self.target_id = int(self.model.body("grasp_target").mocapid[0])
        self.bottle_id = self.model.body("bottle").id
        self.cap_geom = self.model.geom("cap_shell").id
        self.controller = BottleGraspController(scene, cfg, limits, self.qpos0[self.mount], env.device)
        if cfg.cap_scale_range[1] > scene.bottle.max_cap_scale:
            raise ValueError("Cap scale exceeds the scene's collision envelope")
        # Compile the bounding radius for the largest supported cap. Per-world
        # narrowphase dimensions stay within that envelope.
        env.sim.expand_model_fields(("body_pos", "geom_size"))
        self.cap_center = self.tensor(scene.cap_center)
        self.cap_scale = torch.ones(env.num_envs, device=env.device)
        self.offset_xy = torch.zeros((env.num_envs, 2), device=env.device)
        self.position = torch.zeros((env.num_envs, 3), device=env.device)
        self.rotation = torch.zeros_like(self.position)
        self.released = torch.zeros_like(self.ids, dtype=torch.bool)
        self.failed = torch.zeros_like(self.released)
        self.success = torch.zeros_like(self.released)
        self.held = torch.zeros_like(self.ids)
        self.release_step = torch.zeros_like(self.ids)
        self.peak_turns = torch.zeros_like(self.cap_scale)
        self.previous_turns = torch.zeros_like(self.peak_turns)
        self.turn_progress = torch.zeros_like(self.peak_turns)
        self.lift = torch.zeros_like(self.peak_turns)
        self.gripping = torch.zeros_like(self.released)
        self.contact_load = torch.zeros_like(self.peak_turns)
        self.contacts_thumb, self.contacts_fingers = self._bind_contacts()

    def tensor(self, data):
        return torch.as_tensor(data, dtype=torch.float32, device=self.env.device)

    def _joint_pose(self, name):
        start = int(self.model.joint(name).qposadr[0])
        return slice(start, start + 7)

    def _bind_contacts(self):
        thumb = []
        fingers = []
        for geom, body_id in enumerate(self.model.geom_bodyid):
            name = self.model.body(int(body_id)).name
            if name.startswith("r_thumb_"):
                thumb.append(geom)
            elif name.startswith(("r_index_finger_", "r_middle_finger_", "r_ring_finger_", "r_pinky_")):
                fingers.append(geom)
        if not thumb or not fingers:
            raise ValueError("The hand must expose thumb and opposition finger geometries")
        def binding(ids):
            return SimpleNamespace(object_geoms=np.array([self.cap_geom]), table_geom=-1, hand_geoms=np.array(ids))

        return WarpContacts(self.env.sim, binding(thumb)), WarpContacts(self.env.sim, binding(fingers))

    def resistance(self):
        turns = self.data.qpos[:, self.turn] / tau
        torque = torch.full_like(turns, self.cfg.resistance_nm)
        for entry in self.cfg.resistance_profile:
            torque = torch.where(turns >= entry.from_turns, entry.torque_nm, torque)
        steps = self.prior_steps + self.env.common_step_counter * self.global_worlds
        multiplier = 1.0
        if self.training:
            for stage in self.cfg.resistance_curriculum:
                if steps >= stage.from_environment_steps:
                    multiplier = stage.multiplier
        return torque * multiplier

    def reset(self, ids):
        if ids is None:
            ids = self.ids
        count = len(ids)
        samples = torch.rand((count, 3), generator=self.rng).to(self.env.device)
        lo, hi = self.cfg.cap_scale_range
        self.cap_scale[ids] = lo + (hi - lo) * samples[:, 0]
        self.offset_xy[ids] = (2 * samples[:, 1:] - 1) * self.tensor(self.cfg.bottle_xy_range_m)
        positions = self.cap_center.expand(count, -1).clone()
        positions[:, :2] += self.offset_xy[ids]
        self.env.sim.model.body_pos[ids, self.bottle_id] = positions
        self.env.sim.model.geom_size[ids, self.cap_geom, 0] = self.scene.bottle.cap_radius_m * self.cap_scale[ids]
        self.data.qpos[ids] = self.qpos0
        self.data.qpos[ids, self.cap.start:self.cap.start + 3] = positions
        self.data.qpos[ids[:, None], self.channels.qpos] = self.controller.joints.home
        self.data.ctrl[ids[:, None], self.channels.actuator] = self.controller.joints.home
        self.data.mocap_pos[ids, self.target_id] = self.qpos0[self.mount][:3]
        self.data.mocap_quat[ids, self.target_id] = self.qpos0[self.mount][3:]
        self.data.eq_active[ids, self.clutch] = True
        for value in (self.position, self.rotation, self.released, self.failed, self.success,
                      self.held, self.peak_turns, self.previous_turns, self.turn_progress,
                      self.lift, self.gripping, self.contact_load, self.release_step):
            value[ids] = 0

    def process(self, actions):
        targets = self.controller.target(actions, self.position, self.rotation)
        self.data.ctrl[:, self.channels.actuator] = targets
        position, orientation = self.controller.pose(self.position, self.rotation)
        self.data.mocap_pos[:, self.target_id] = position
        self.data.mocap_quat[:, self.target_id] = orientation

    def apply(self):
        velocity = self.data.qvel[:, self.turn_vel]
        self.data.qfrc_applied[:, self.turn_vel] = -self.resistance() * torch.tanh(velocity / 0.08) * ~self.released

    def update_status(self):
        self.contacts_thumb.check_capacity()
        if not bool(torch.isfinite(self.data.qpos).all() & torch.isfinite(self.data.qvel).all()):
            raise RuntimeError("Bottle simulation produced a non-finite state")
        turns = self.data.qpos[:, self.turn] / tau
        engaged = ~self.released
        self.peak_turns.copy_(torch.maximum(self.peak_turns, turns))
        self.turn_progress.copy_((turns - self.previous_turns) * engaged)
        self.previous_turns.copy_(turns)
        newly_released = engaged & (turns >= self.cfg.release_turns) & (
            self.data.qpos[:, self.slide] >= self.scene.bottle.pitch_m * self.cfg.release_turns * 0.9
        )
        self.release_step.copy_(torch.where(newly_released, self.env.episode_length_buf, self.release_step))
        self.released.logical_or_(newly_released)
        self.data.eq_active[:, self.clutch] = ~self.released
        delta = self.data.qpos[:, self.cap.start:self.cap.start + 3] - self.cap_center
        delta[:, :2] -= self.offset_xy
        self.lift.copy_(delta[:, 2])
        thumb = self.contacts_thumb.measure()[:, 0]
        fingers = self.contacts_fingers.measure()[:, 0]
        self.contact_load.copy_(thumb + fingers)
        self.gripping.copy_((thumb >= self.cfg.grip_force_n) & (fingers >= self.cfg.grip_force_n))
        self.failed.copy_((delta.norm(dim=-1) > self.cfg.max_cap_distance_m) | (self.lift < -0.04))
        holding = self.released & self.gripping & (self.lift >= self.cfg.lift_m) & ~self.failed
        self.held.copy_(torch.where(holding, self.held + 1, 0))
        self.success.copy_(self.held >= self.cfg.hold_steps)
