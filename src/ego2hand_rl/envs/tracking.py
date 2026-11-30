"""One contact-only tracking task on mjlab.Simulation, exposed as an RSL VecEnv."""

from __future__ import annotations


from mjlab.utils.lab_api.math import axis_angle_from_quat, quat_apply, quat_conjugate, quat_from_angle_axis, quat_mul
import mujoco
import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from ego2hand_rl.data.reference import Reference
from ego2hand_rl.envs.curriculum import CurriculumCfg, ResetCurriculum
from ego2hand_rl.envs.warp import WarpContacts, WarpStepGuard, make_sim
from ego2hand_rl.utils.tensors import restore, snapshot


_SIM_STATE = ("time", "qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied", "qacc_warmstart")
_ENV_STATE = ("slot", "frame", "action", "episode_length_buf", "exposure")


def _from_rotvec(x):
    angle = torch.linalg.vector_norm(x, dim=-1)
    return quat_from_angle_axis(angle, x / angle.clamp_min(1e-8).unsqueeze(-1))


def _limit_norm(x, limit):
    return x * (limit / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1.0)


class TrackingEnv(VecEnv):
    """Prepared state/reference data and simulated measurements, with explicit partial resets."""

    def __init__(
        self, references: list[Reference], worlds: int, device: str, cfg,
        *, seed: int, training: bool, observe, evaluate, record: bool = False,
        curriculum: CurriculumCfg | None = None,
    ):
        if not references or worlds < 1 or (record and (worlds != 1 or len(references) != 1 or training)):
            raise ValueError("Recording requires a one-world, one-reference evaluation")
        self.reference = ref = references[0]
        if any(
            x.manifest["files"]["scene.mjb"] != ref.manifest["files"]["scene.mjb"]
            or x.manifest["layout"] != ref.manifest["layout"] or x.servo != ref.servo
            or x.substeps != ref.substeps or abs(x.control_dt - ref.control_dt) > 1e-8
            for x in references
        ):
            raise ValueError("A reference bank must share the compiled model, layout, servo and source clock")
        self.num_envs, self.device, self.cfg = worlds, device, cfg
        self.training, self.record = training, record
        self.observe, self.evaluate = observe, evaluate
        self.curriculum = ResetCurriculum(curriculum, worlds, device) if training and curriculum else None
        self.episode_reward_sums: dict[str, torch.Tensor] = {}
        self.common_step_counter = 0
        self.max_episode_length = max(len(x.frames) for x in references) - 1
        self.model = mujoco.MjModel.from_binary_path(str(ref.model_path))
        self.num_actions = 6 + self.model.nu
        self.binding = ref.binding
        self.sim = make_sim(self.model, worlds, device, cfg.nconmax, cfg.njmax)
        self.contacts = WarpContacts(self.sim, self.binding)
        self.step_guard = WarpStepGuard(self.sim)
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.episode_length_buf = torch.zeros(worlds, dtype=torch.long, device=device)
        self.slot = torch.zeros_like(self.episode_length_buf)
        self.frame = torch.zeros_like(self.slot)
        self.world_ids = torch.arange(worlds, device=device)
        self.action = torch.zeros((worlds, self.num_actions), device=device)
        self.lengths = torch.tensor([len(x.frames) for x in references], dtype=torch.long, device=device)
        self.offsets = self.lengths.cumsum(0) - self.lengths
        self.exposure = torch.zeros(len(references), dtype=torch.long, device=device)
        self.data = self.sim.data

        self.wrist_ref = torch.cat([self._array(x.wrist) for x in references])
        self.finger_ref = torch.cat([self._array(x.fingers) for x in references])
        self.object_ref = torch.cat([self._array(x.object) for x in references])
        self.initial_qpos = torch.stack([self._array(x.initial_qpos) for x in references])
        self.initial_qvel = torch.stack([self._array(x.initial_qvel) for x in references])
        self.initial_ctrl = torch.stack([self._array(x.initial_ctrl) for x in references])
        self.finger_q = self.binding.finger_q.tolist()
        self.finger_v = self.binding.finger_v.tolist()
        self.limits = self._array(self.binding.finger_range)
        self.joint_range = self._array(self.model.jnt_range[self.model.actuator_trnid[:, 0]])
        gravity = self._array(self.model.opt.gravity)
        self.up = -gravity / gravity.norm()
        self.weight = self.model.body_mass[self.binding.object_body] * float(gravity.norm())
        self.gravity_force = -float(self.model.body_subtreemass[self.binding.wrist_body]) * gravity
        self.substep_ctrl = torch.empty((ref.substeps, self.model.nu), device=device) if record else None
        self.substep_wrist = torch.empty((ref.substeps, 6), device=device) if record else None
        self.substep_contacts = torch.empty((ref.substeps, 6), device=device) if record else None
        self.reset(self.world_ids)

    @property
    def unwrapped(self) -> TrackingEnv:
        return self

    def _array(self, data):
        return torch.as_tensor(data, dtype=torch.float32, device=self.device)

    def continuation_state(self) -> dict:
        state = dict(
            physics=snapshot(self.data, _SIM_STATE), environment=snapshot(self, _ENV_STATE),
            environment_rng=self.rng.get_state(), control_intervals=self.common_step_counter,
            physics_substeps=self.step_guard.substep,
        )
        state["episode_reward_sums"] = {name: value.detach().cpu().clone()
                                        for name, value in self.episode_reward_sums.items()}
        if self.curriculum is not None:
            state["reset_curriculum"] = self.curriculum.state_dict()
        return state

    def restore_continuation(self, state: dict) -> None:
        saved_sums = state.get("episode_reward_sums", {})
        if any(not isinstance(value, torch.Tensor) or value.shape != self.episode_length_buf.shape
               or not value.is_floating_point() for value in saved_sums.values()):
            raise ValueError("Checkpoint contains invalid per-world reward sums")
        saved_course = state.get("reset_curriculum")
        if (self.curriculum is None) != (saved_course is None):
            raise ValueError("Checkpoint reset curriculum differs from the environment")

        physics = state["physics"]
        restore(self.data, _SIM_STATE, physics)
        restore(self, _ENV_STATE, state["environment"])
        self.rng.set_state(state["environment_rng"])
        self.common_step_counter = state["control_intervals"]
        self.step_guard.substep = state["physics_substeps"]
        self.sim.forward()
        self.data.qacc_warmstart.copy_(physics["qacc_warmstart"])
        self.step_guard.reset(self.world_ids)
        self.episode_reward_sums = {name: value.to(self.device, copy=True) for name, value in saved_sums.items()}
        if self.curriculum is not None:
            self.curriculum.load_state_dict(saved_course)

    def progress_state(self) -> dict | None:
        if self.curriculum is not None:
            return {"reset_curriculum": self.curriculum.progress()}
        return None

    def restore_progress(self, state: dict) -> None:
        """Restore the course for a new collection segment with fresh episodes."""
        if self.curriculum is None:
            raise ValueError("Checkpoint requires a reset curriculum")
        self.curriculum.restore_progress(state["reset_curriculum"])
        self.reset(self.world_ids)

    def _accumulate_rewards(self, terms: dict) -> None:
        for name, value in terms.items():
            if not isinstance(value, torch.Tensor) or value.shape != self.episode_length_buf.shape:
                raise ValueError(f"Reward term {name} must contain one contribution per world")
            if name not in self.episode_reward_sums:
                with torch.inference_mode(False):
                    self.episode_reward_sums[name] = torch.zeros_like(value)
            self.episode_reward_sums[name].add_(value.detach())

    def reset(self, ids: torch.Tensor) -> None:
        count = ids.numel()
        self.sim.reset(ids)
        self.step_guard.reset(ids)
        self.slot[ids] = torch.randint(len(self.lengths), (count,), device=self.device, generator=self.rng)
        slot = self.slot[ids]
        self.frame[ids] = 0
        if self.curriculum is not None:
            self.frame[ids] = self.curriculum.sample_frames(ids, self.lengths[slot] - 1, self.rng)
        elif self.training and self.cfg.random_start_fraction > 0:
            starts = torch.rand(count, device=self.device, generator=self.rng) < self.cfg.random_start_fraction
            frame = (torch.rand(count, device=self.device, generator=self.rng) * (self.lengths[slot] - 1)).long()
            self.frame[ids] = torch.where(starts, frame, 0)
        frame = self.frame[ids]
        ref_id = self.offsets[slot] + frame
        advanced = frame.ne(0)[:, None]
        bind = self.binding
        qpos = self.initial_qpos[slot].clone()
        qpos[:, bind.wrist_pos] = torch.where(advanced, self.wrist_ref[ref_id], qpos[:, bind.wrist_pos])
        qpos[:, bind.object_pos] = torch.where(advanced, self.object_ref[ref_id], qpos[:, bind.object_pos])
        qpos[:, self.finger_q] = torch.where(advanced, self.finger_ref[ref_id], qpos[:, self.finger_q])
        self.data.qpos[ids] = qpos
        self.data.qvel[ids] = torch.where(advanced, 0.0, self.initial_qvel[slot])
        self.data.ctrl[ids] = torch.where(advanced, self.finger_ref[ref_id], self.initial_ctrl[slot])
        self.data.qfrc_applied[ids] = 0.0
        self.episode_length_buf[ids] = 0
        for total in self.episode_reward_sums.values():
            total[ids] = 0
        self.action[ids] = 0.0
        self.sim.forward()
        self.contacts.check_capacity()

    def get_observations(self) -> TensorDict:
        return TensorDict({"policy": self.observe(self)}, batch_size=[self.num_envs])

    def _drive(self, action: torch.Tensor) -> torch.Tensor:
        """Bounded wrist generalized efforts and finger targets at physics rate."""
        ref, bind, cfg = self.reference, self.binding, self.cfg
        index = self.offsets[self.slot] + self.frame
        wrist_a, wrist_b = self.wrist_ref[index], self.wrist_ref[index + 1]
        finger_a, finger_b = self.finger_ref[index], self.finger_ref[index + 1]
        wrist_offset = action[:, :3] * cfg.wrist_position_residual_m
        orient_offset = _from_rotvec(action[:, 3:6] * cfg.wrist_rotation_residual_rad)
        finger_offset = action[:, 6:] * cfg.finger_residual_rad
        quat_a = quat_mul(orient_offset, wrist_a[:, 3:])
        quat_b = quat_mul(orient_offset, wrist_b[:, 3:])
        angular_delta = axis_angle_from_quat(quat_mul(quat_b, quat_conjugate(quat_a)))
        delta = wrist_b[:, :3] - wrist_a[:, :3]
        servo = ref.servo
        vref = _limit_norm(delta / ref.control_dt, servo.vmax)
        wref = _limit_norm(angular_delta / ref.control_dt, servo.wmax)
        for substep in range(ref.substeps):
            mix = substep / ref.substeps
            target_pos = wrist_a[:, :3] + mix * delta + wrist_offset
            target_rot = quat_mul(_from_rotvec(mix * angular_delta), quat_a)
            curr = self.data.qpos[:, bind.wrist_pos]
            curr_inv = quat_conjugate(curr[:, 3:])
            vel = self.data.qvel[:, bind.wrist_dof]
            error_rot = axis_angle_from_quat(quat_mul(target_rot, curr_inv))
            vgoal = _limit_norm(vref + servo.pos_gain * (target_pos - curr[:, :3]), servo.vmax)
            wgoal = _limit_norm(wref + servo.rot_gain * error_rot, servo.wmax)
            f = _limit_norm(servo.lin_damping * (vgoal - vel[:, :3]) + self.gravity_force, servo.max_force)
            lever = self.data.subtree_com[:, bind.wrist_body] - curr[:, :3]
            ff_torque = torch.cross(lever, self.gravity_force.expand_as(lever), dim=-1)
            torque = _limit_norm(
                servo.ang_damping * (wgoal - quat_apply(curr[:, 3:], vel[:, 3:])) + ff_torque,
                servo.max_torque,
            )
            wrench = torch.cat((f, quat_apply(curr_inv, torque)), dim=-1)
            ctrl = torch.lerp(finger_a, finger_b, mix).add(finger_offset).clamp(self.limits[:, 0], self.limits[:, 1])
            self.data.ctrl.copy_(ctrl)
            self.data.qfrc_applied[:, bind.wrist_dof].copy_(wrench)
            if self.record:
                self.substep_ctrl[substep].copy_(ctrl[0])
                self.substep_wrist[substep].copy_(wrench[0])
            self.step_guard.step()
            if self.record:
                self.substep_contacts[substep, :5].copy_(self.contacts.measure()[0, :5])
                q = self.data.qpos[0, self.finger_q]
                outside = (self.joint_range[:, 0] - q).maximum(q - self.joint_range[:, 1])
                self.substep_contacts[substep, 5] = outside.amax().clamp_min(0)
        self.step_guard.verify()
        load = self.contacts.measure().clone()
        self.sim.forward()
        self.contacts.check_capacity()
        return load

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        if actions.shape != self.action.shape or not bool(torch.isfinite(actions).all()):
            raise ValueError("Expected finite residual actions matching the batch and actuator layout")
        actions = actions.clamp(-1.0, 1.0)
        rate = (actions - self.action).square().mean(dim=-1)
        self.action.copy_(actions)
        load = self._drive(actions)
        self.common_step_counter += 1
        self.exposure.index_add_(0, self.slot, torch.ones_like(self.slot))
        self.frame += 1
        self.episode_length_buf += 1
        reward, failed, log = self.evaluate(self, actions, rate, load)
        state_ok = torch.isfinite(self.data.qpos).all(dim=-1) & torch.isfinite(self.data.qvel).all(dim=-1)
        if not bool(state_ok.all()):
            raise RuntimeError("A simulated world became non-finite")
        log = dict(log)
        terms = log.pop("reward_terms", {})
        support = log.pop("airborne_support", None)
        if self.training:
            self._accumulate_rewards(terms)
        if self.curriculum is not None:
            self.curriculum.record_support(support)
        terminated = failed | (self.frame == self.lengths[self.slot] - 1)
        # Natural source end and tracking failure are terminal. No artificial time cutoff is used.
        final_obs = self.get_observations()
        extras = {
            "time_outs": torch.zeros_like(terminated), "final_obs": final_obs, "failed": failed,
            "log": log,
        }
        if self.training and bool(terminated.any()):
            log["Episode/source_complete"] = (~failed[terminated]).float()
            log.update({f"EpisodeReward/{name}": total[terminated] for name, total in self.episode_reward_sums.items()})
            if self.curriculum is not None:
                log.update(self.curriculum.complete(terminated, failed))
            self.reset(self.world_ids[terminated])
            obs = self.get_observations()
        else:
            obs = final_obs
        if self.curriculum is not None:
            log["Curriculum/stage"] = self.curriculum.stage
        return obs, reward, terminated, extras
