"""Integrate recorded substep commands in a fresh native or Warp simulation."""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import tempfile
from zipfile import ZipFile

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .integrity import PhysicsStepError, check_native_clock
from .reference import Binding, Layout, Reference, bind, load_arrays


@dataclass(frozen=True)
class Controls:
    qpos: np.ndarray
    qvel: np.ndarray
    initial_ctrl: np.ndarray
    frame_end: np.ndarray
    ctrl: np.ndarray
    wrist: np.ndarray

    def validate(self, model: mujoco.MjModel, *, wrist_channels: int = 6) -> None:
        count = len(self.frame_end)
        if (
            self.frame_end.shape != (count,) or count < 2 or self.frame_end.dtype.kind not in "iu"
            or self.frame_end[0] != 0 or np.any(np.diff(self.frame_end.astype(np.int64)) <= 0)
        ):
            raise ValueError("Invalid substep boundaries")
        steps = int(self.frame_end[-1])
        velocities = 1 if wrist_channels == 0 and self.qvel.shape == (1, model.nv) else count
        for value, shape in (
            (self.qpos, (count, model.nq)), (self.qvel, (velocities, model.nv)),
            (self.initial_ctrl, (model.nu,)), (self.ctrl, (steps, model.nu)), (self.wrist, (steps, wrist_channels)),
        ):
            if value.shape != shape or value.dtype.kind != "f" or not np.isfinite(value).all():
                raise ValueError(f"Expected a finite recorded array of shape {shape}")


def read_controls(path: Path) -> Controls:
    return Controls(**load_arrays(path))


def load_carton_replay(path: Path) -> tuple[mujoco.MjModel, Binding, Controls, np.ndarray]:
    """Read the original data-only carton archive without executing its bundled script."""
    with ZipFile(path) as archive:
        # A compiled model must be loaded from a file. The context unlinks this one file.
        with tempfile.NamedTemporaryFile(suffix=".mjb", delete_on_close=False) as model_file:
            model_file.write(archive.read("scene.mjb"))
            model_file.flush()
            model = mujoco.MjModel.from_binary_path(model_file.name)
        with np.load(io.BytesIO(archive.read("controls.npz")), allow_pickle=False) as stored:
            expected = stored["source_carton"]
            command = Controls(
                stored["expected_qpos"], stored["expected_qvel"], stored["initial_ctrl"],
                stored["frame_end_substep"], stored["finger_target"], stored["wrist_wrench"],
            )
            np.testing.assert_array_equal(command.qpos[0], stored["initial_qpos"])
            np.testing.assert_array_equal(command.qvel[0], stored["initial_qvel"])
    layout = Layout(
        "wrist_free", "carton_free", "table", tuple(f"right_finger{i}_tip" for i in range(1, 6)),
        tuple(model.joint(int(j)).name for j in model.actuator_trnid[:, 0]),
    )
    source = np.column_stack((expected[:, :3, 3], Rotation.from_matrix(expected[:, :3, :3]).as_quat(scalar_first=True)))
    return model, bind(model, layout), command, source


class NativeReplay:
    FAILURE_WARNINGS = (
        mujoco.mjtWarning.mjWARN_BADQPOS,
        mujoco.mjtWarning.mjWARN_BADQVEL,
        mujoco.mjtWarning.mjWARN_BADQACC,
        mujoco.mjtWarning.mjWARN_BADCTRL,
        mujoco.mjtWarning.mjWARN_CONTACTFULL,
        mujoco.mjtWarning.mjWARN_CNSTRFULL,
    )

    def __init__(self, model: mujoco.MjModel, binding: Binding, command: Controls, *, refresh: str = "forward"):
        self.model = model
        self.binding = binding
        self.data = mujoco.MjData(model)
        self.data.qpos[:] = command.qpos[0]
        self.data.qvel[:] = command.qvel[0]
        self.data.ctrl[:] = command.initial_ctrl
        self.object_geoms = set(binding.object_geoms)
        self.hand_geoms = set(binding.hand_geoms) if binding.hand_geoms is not None else None
        self.up = -model.opt.gravity / np.linalg.norm(model.opt.gravity)
        self.refresh = refresh
        self.substep = 0
        self.contact_force = np.zeros(6)
        self.joint_range = model.jnt_range[model.actuator_trnid[:, 0]]
        mujoco.mj_forward(model, self.data)

    def step(self, ctrl: np.ndarray, wrist: np.ndarray) -> np.ndarray:
        self.data.ctrl[:] = ctrl
        if self.binding.wrist_dof is not None:
            self.data.qfrc_applied[self.binding.wrist_dof] = wrist
        before = self.data.time
        mujoco.mj_step(self.model, self.data)
        self.substep += 1
        warnings = [warning.name for warning in self.FAILURE_WARNINGS if self.data.warning[warning].number]
        if warnings:
            raise PhysicsStepError(f"Native physics warning at substep {self.substep}: {', '.join(warnings)}")
        check_native_clock(before, self.data.time, self.model.opt.timestep, self.substep)
        hand, table, count, overlap, self_overlap, upward = 0.0, 0.0, 0, 0.0, 0.0, 0.0
        for index, contact in enumerate(self.data.contact):
            a, b = int(contact.geom1), int(contact.geom2)
            if (a in self.object_geoms) != (b in self.object_geoms):
                overlap = max(overlap, -float(contact.dist))
                mujoco.mj_contactForce(self.model, self.data, index, self.contact_force)
                if self.binding.table_geom in (a, b):
                    table += self.contact_force[0]
                elif self.hand_geoms is None or (a if b in self.object_geoms else b) in self.hand_geoms:
                    hand += self.contact_force[0]
                    count += 1
                    if self.hand_geoms is not None:
                        force = contact.frame.reshape(3, 3).T @ self.contact_force[:3]
                        upward += (1 if b in self.object_geoms else -1) * float(force @ self.up)
            elif a not in self.object_geoms and self.binding.table_geom not in (a, b):
                self_overlap = max(self_overlap, -float(contact.dist))
        q = self.data.qpos[self.binding.finger_q]
        excursion = max(0.0, (self.joint_range[:, 0] - q).max(), (q - self.joint_range[:, 1]).max())
        return np.array([hand, table, count, overlap, self_overlap, excursion, upward])

    def state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.refresh == "forward":
            mujoco.mj_forward(self.model, self.data)
        else:
            mujoco.mj_kinematics(self.model, self.data)
        return self.data.qpos.copy(), self.data.qvel.copy(), self.data.site_xpos[self.binding.tip_sites].copy()


class WarpReplay:
    def __init__(self, model, binding, command, device, nconmax, njmax, *, refresh="forward"):
        import torch

        from .warp_sim import WarpContacts, WarpStepGuard, make_sim

        self.sim = make_sim(model, 1, device, nconmax, njmax)
        self.contacts = WarpContacts(self.sim, binding)
        self.guard = WarpStepGuard(self.sim)
        self.binding = binding
        self.refresh = refresh
        array = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
        self.sim.data.qpos[0].copy_(array(command.qpos[0]))
        self.sim.data.qvel[0].copy_(array(command.qvel[0]))
        self.sim.data.ctrl[0].copy_(array(command.initial_ctrl))
        self.ctrl, self.wrist = array(command.ctrl), array(command.wrist)
        self.joint_range = array(model.jnt_range[model.actuator_trnid[:, 0]])
        self.finger_q = binding.finger_q.tolist()
        self.summary = torch.empty(7, device=device)
        self.substep = 0
        self.sim.forward()

    def step(self, _ctrl, _wrist) -> np.ndarray:
        self.sim.data.ctrl[0].copy_(self.ctrl[self.substep])
        if self.binding.wrist_dof is not None:
            self.sim.data.qfrc_applied[0, self.binding.wrist_dof].copy_(self.wrist[self.substep])
        self.guard.step()
        self.guard.verify()
        self.substep += 1
        contacts = self.contacts.measure()[0]
        self.summary[:5].copy_(contacts[:5])
        self.summary[6] = contacts[5]
        q = self.sim.data.qpos[0, self.finger_q]
        self.summary[5] = (self.joint_range[:, 0] - q).maximum(q - self.joint_range[:, 1]).amax().clamp_min(0)
        return self.summary.cpu().numpy().copy()

    def state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.refresh == "forward":
            self.sim.forward()
        else:
            import mujoco_warp
            import warp as wp

            with wp.ScopedDevice(self.sim.wp_device):
                mujoco_warp.kinematics(self.sim.wp_model, self.sim.wp_data)
        self.contacts.check_capacity()
        data = self.sim.data
        return tuple(
            array.cpu().numpy().copy()
            for array in (data.qpos[0], data.qvel[0], data.site_xpos[0, self.binding.tip_sites])
        )


def integrate(
    model: mujoco.MjModel, binding: Binding, command: Controls, *, engine: str, device: str,
    nconmax: int, njmax: int, refresh: str = "forward",
) -> dict[str, np.ndarray]:
    if refresh not in ("forward", "kinematics"):
        raise ValueError("Unknown frame refresh operation")
    command.validate(model, wrist_channels=6 if binding.wrist_dof is not None else 0)
    if engine == "native":
        sim = NativeReplay(model, binding, command, refresh=refresh)
    elif engine == "warp":
        sim = WarpReplay(model, binding, command, device, nconmax, njmax, refresh=refresh)
    else:
        raise ValueError(f"Unknown physics engine: {engine}")
    initial_qpos, initial_qvel, initial_tips = sim.state()
    qpos, qvel, tips = [initial_qpos], [initial_qvel], [initial_tips]
    contacts, upward_forces = [], []
    for start, end in zip(command.frame_end[:-1], command.frame_end[1:]):
        sums = np.zeros(2)
        peaks = np.zeros(4)
        upward = 0.0
        for index in range(start, end):
            summary = sim.step(command.ctrl[index], command.wrist[index])
            sums += summary[:2]
            peaks = np.maximum(peaks, summary[2:6])
            upward += summary[6]
        state = sim.state()
        if not all(np.isfinite(value).all() for value in state):
            raise ValueError("Replay produced a non-finite physical state")
        qpos.append(state[0])
        qvel.append(state[1])
        tips.append(state[2])
        contacts.append(np.concatenate((sums / (end - start), peaks)))
        upward_forces.append(upward / (end - start))
    result = dict(qpos=np.stack(qpos), qvel=np.stack(qvel), tips=np.stack(tips), contacts=np.stack(contacts))
    if binding.hand_geoms is not None:
        result["hand_upward_force_n"] = np.asarray(upward_forces)
    return result


def metrics(model, binding, actual, source, expected: Controls) -> dict:
    obj = actual["qpos"][:, binding.object_pos]
    source = source[:len(obj)]
    actual_rot = Rotation.from_quat(obj[:, 3:], scalar_first=True)
    reference_rot = Rotation.from_quat(source[:, 3:], scalar_first=True)
    error = np.linalg.norm(obj[:, :3] - source[:, :3], axis=1) * 1000
    angle = np.rad2deg((actual_rot.inv() * reference_rot).magnitude())
    up = -model.opt.gravity / np.linalg.norm(model.opt.gravity)
    lift = (obj[:, :3] - obj[0, :3]) @ up * 1000
    return dict(
        frames=len(obj), physics_substeps=int(expected.frame_end[-1]), position_rms_mm=rms(error),
        position_peak_mm=float(error.max()), rotation_rms_deg=rms(angle), rotation_peak_deg=float(angle.max()),
        endpoint_error_mm=float(error[-1]), peak_lift_mm=float(lift.max()),
        max_qpos_delta=float(np.abs(actual["qpos"] - expected.qpos).max()),
        max_qvel_delta=(float(np.abs(actual["qvel"] - expected.qvel).max())
                        if len(expected.qvel) == len(obj) else None),
    )


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def score(model, reference: Reference, actual, result, cfg: dict, replay_tolerance: float | None) -> dict:
    """Apply the archived carton criteria, distinguishing live and independent evidence."""
    binding = reference.binding
    count = len(actual["qpos"])
    if count > len(reference.frames):
        raise ValueError("Rollout exceeded the source window")
    complete = count == len(reference.frames)
    source = reference.object
    up = -model.opt.gravity / np.linalg.norm(model.opt.gravity)
    source_lift = (source[:, :3] - source[0, :3]) @ up * 1000
    airborne = source_lift[1:] > cfg["source_lift_for_airborne_mm"]
    if not np.isclose(reference.control_dt * cfg["fps_nominal"], 1.0, atol=1e-7, rtol=0):
        raise ValueError("Reference clock differs from the frozen evaluation protocol")
    weight = model.body_mass[binding.object_body] * np.linalg.norm(model.opt.gravity)
    hand, table, contacts, penetration, self_overlap, excursion = actual["contacts"].T
    supported = (
        (table / weight < cfg["maximum_table_mean_force_in_air_bodyweights"])
        & (hand / weight >= cfg["minimum_hand_mean_force_in_air_bodyweights"])
    )
    supported_air = int((supported & airborne[:len(supported)]).sum())
    n_release = cfg["release_last_n_intervals"]
    static_pos = rms(np.linalg.norm(source[:, :3] - source[0, :3], axis=1) * 1000)
    reference_rot = Rotation.from_quat(source[:, 3:], scalar_first=True)
    static_rot = rms(np.rad2deg((reference_rot[0].inv() * reference_rot).magnitude()))
    result.update(
        complete_source_window=complete, source_airborne_intervals=int(airborne.sum()),
        supported_airborne_intervals=supported_air, peak_source_lift_mm=float(source_lift.max()),
        min_table_bodyweights_final=float(table[-n_release:].min() / weight),
        max_hand_contacts_final=int(contacts[-n_release:].max()),
        max_carton_penetration_mm=float(penetration.max() * 1000),
        max_self_penetration_mm=float(self_overlap.max() * 1000),
        max_joint_excursion_deg=float(np.rad2deg(excursion.max())),
        actual_fingertip_rms_mm=rms(np.linalg.norm(actual["tips"] - reference.tips[:count], axis=2) * 1000),
        stationary_position_rms_mm=static_pos, stationary_rotation_rms_deg=static_rot,
    )
    gates = {
        "complete_source_window": complete,
        "position": result["position_rms_mm"] <= cfg["maximum_position_rms_mm"]
                    and result["position_peak_mm"] <= cfg["maximum_position_error_mm"],
        "rotation": result["rotation_rms_deg"] <= cfg["maximum_rotation_rms_deg"]
                    and result["rotation_peak_deg"] <= cfg["maximum_rotation_error_deg"],
        "beats_fixed_pose": result["position_rms_mm"] < static_pos and result["rotation_rms_deg"] < static_rot,
        "endpoint": complete and result["endpoint_error_mm"] <= cfg["maximum_endpoint_error_mm"],
        "lift": abs(result["peak_lift_mm"] - source_lift.max()) <= cfg["maximum_peak_lift_error_mm"],
        "hand_support_in_air": airborne.any() and supported_air / airborne.sum() >= cfg["minimum_supported_airborne_fraction"],
        "release": complete and len(table) >= n_release and result["max_hand_contacts_final"] == 0
                   and result["min_table_bodyweights_final"] >= cfg["minimum_final_table_support_bodyweights"],
        "penetration": result["max_carton_penetration_mm"] <= cfg["maximum_carton_penetration_mm"]
                       and result["max_self_penetration_mm"] <= cfg["maximum_self_penetration_mm"],
        "joint_limits": result["max_joint_excursion_deg"] <= cfg["maximum_joint_excursion_deg"],
        "hand_tracking": result["actual_fingertip_rms_mm"] <= cfg["maximum_fingertip_rms_mm"],
        "recorded_command_replay": replay_tolerance is not None
                                   and max(result["max_qpos_delta"], result["max_qvel_delta"]) <= replay_tolerance,
    }
    return dict(
        metrics=result, gates=gates,
        passed_physical_gates=all(value for name, value in gates.items() if name != "recorded_command_replay"),
        passed_numeric_development_gates=all(gates.values()),
    )
