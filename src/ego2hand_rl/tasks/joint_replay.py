"""Import the G2 joint-position experiment and replay it through either physics backend."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from ego2hand_rl.utils.artifacts import file_pin, verify_file_pin
from ego2hand_rl.utils.json import write_json

from ego2hand_rl.assets.scene import Binding
from ego2hand_rl.data.reference import load_arrays
from ego2hand_rl.data.controls import Controls, read_controls
from ego2hand_rl.envs.replay import integrate, metrics
from ego2hand_rl.utils.artifacts import member_pin
from ego2hand_rl.utils.transforms import matrix_to_pose


def bind_g2(model: mujoco.MjModel) -> Binding:
    obj = model.joint("ego_object_free").id
    object_body = int(model.jnt_bodyid[obj])
    table = model.geom("pickup_table").id
    actuated = model.actuator_trnid[:, 0].copy()
    if (
        model.nmocap or model.neq or model.na or model.body_gravcomp.any()
        or not model.nu or model.njnt != model.nu + 1 or len(np.unique(actuated)) != model.nu
        or not np.all(model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
        or not np.all(model.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED)
        or not np.all(model.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE)
        or not np.all(model.actuator_gainprm[:, 0] > 0)
        or not np.array_equal(model.actuator_gainprm[:, 0], -model.actuator_biasprm[:, 1])
        or obj in actuated or not np.all(model.jnt_type[actuated] == mujoco.mjtJoint.mjJNT_HINGE)
        or model.jnt_type[obj] != mujoco.mjtJoint.mjJNT_FREE
        or np.any(model.body_parentid == object_body)
        or not np.all(model.jnt_limited[actuated]) or model.geom_bodyid[table] != 0
        or model.opt.disableflags & (mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_GRAVITY)
    ):
        raise ValueError("Expected a passive free object and independent G2 position-actuator channels")
    object_geoms = np.flatnonzero(model.geom_bodyid == object_body)
    hand = np.flatnonzero([model.body(int(body)).name.startswith("r_") for body in model.geom_bodyid])
    if not len(object_geoms) or not len(hand):
        raise ValueError("Missing the G2 right-hand or object collision geometry")
    obj_q, obj_v = int(model.jnt_qposadr[obj]), int(model.jnt_dofadr[obj])
    return Binding(
        wrist_pos=None, wrist_dof=None, wrist_body=None, object_pos=slice(obj_q, obj_q + 7),
        object_dof=slice(obj_v, obj_v + 6), object_body=object_body,
        finger_q=model.jnt_qposadr[actuated], finger_v=model.jnt_dofadr[actuated],
        finger_range=model.jnt_range[actuated], table_geom=table,
        object_geoms=object_geoms, tip_sites=[], hand_geoms=hand,
    )


def reference_controls(initial, driven, targets, period: float, timestep: float) -> tuple[np.ndarray, np.ndarray]:
    """Recreate the original cumulative clock and position target interpolation."""
    if len(targets) < 2 or targets.shape[1] != len(driven) or len(np.unique(driven)) != len(driven):
        raise ValueError("Invalid position target channels or source interval count")
    ends = np.array([round(i / (timestep / period)) for i in range(len(targets))])
    if np.any(np.diff(ends) <= 0):
        raise ValueError("Each source interval must contain at least one physics step")
    command = np.tile(initial, (ends[-1], 1))
    for i, (first, last) in enumerate(zip(ends[:-1], ends[1:])):
        alpha = np.arange(1, last - first + 1, dtype=np.float64)[:, None] / (last - first)
        command[first:last, driven] = (1 - alpha) * targets[i] + alpha * targets[i + 1]
    return ends, command


def prepare_g2(scene: Path, reference: Path, initial: Path, airborne_path: Path, baseline: Path,
               subdivide: int, output: Path) -> dict:
    """Pack the verified pre-migration scene, commands and comparison states without running them."""
    if subdivide < 1:
        raise ValueError("Subdivide must be positive")
    model = mujoco.MjModel.from_xml_path(str(scene.resolve(strict=True)))
    bind_g2(model)
    arrays = load_arrays(reference)
    start = load_arrays(initial)["qpos"][0]
    expected = load_arrays(baseline)["qpos"]
    airborne = load_arrays(airborne_path)["airborne"]
    frames = arrays["source_frames"]
    targets = arrays["arm_and_fingers"]
    if (
        frames.ndim != 1 or frames.dtype.kind not in "iu" or not np.all(np.diff(frames) == 1)
        or targets.shape != (len(frames), len(arrays["joint_names"]))
        or airborne.shape != (len(frames) - 1,) or airborne.dtype.kind != "b" or not airborne.any()
        or arrays["object_reference"].shape != (len(frames), 4, 4) or not np.array_equal(start, expected[0])
    ):
        raise ValueError("The G2 reference, initial state, airborne mask and expected rollout disagree")
    actuator_by_joint = {int(joint): index for index, joint in enumerate(model.actuator_trnid[:, 0])}
    driven = [actuator_by_joint[model.joint(str(name)).id] for name in arrays["joint_names"]]
    initial_ctrl = start[model.jnt_qposadr[model.actuator_trnid[:, 0]]].copy()
    ends, commands = reference_controls(initial_ctrl, driven, targets, 1 / 30, model.opt.timestep)
    model.opt.timestep /= subdivide
    controls = Controls(
        expected, np.zeros((1, model.nv)), initial_ctrl, ends * subdivide,
        np.repeat(commands, subdivide, axis=0), np.empty((ends[-1] * subdivide, 0)),
    )
    controls.validate(model, wrist_channels=0)
    output.mkdir(parents=True, exist_ok=False)
    mujoco.mj_saveModel(model, str(output / "scene.mjb"), None)
    np.savez_compressed(output / "controls.npz", **vars(controls))
    np.savez_compressed(output / "source.npz", frames=frames, object=matrix_to_pose(arrays["object_reference"]),
                        airborne=airborne)
    record = dict(
        schema="ego2hand.g2-replay.v1", subdivide=subdivide, fps=30,
        base_command_sha256=hashlib.sha256(commands.tobytes()).hexdigest(),
        inputs={key: file_pin(path) for key, path in (
            ("scene", scene), ("reference", reference), ("initial", initial),
            ("airborne", airborne_path), ("baseline", baseline),
        )},
        files={name: member_pin(output / name) for name in ("scene.mjb", "controls.npz", "source.npz")},
    )
    write_json(output / "bundle.json", record)
    return record


def replay_g2(bundle: Path, output: Path, *, engine: str, device: str, nconmax: int, njmax: int,
              disable_noslip: bool = False) -> dict:
    receipt = bundle / "bundle.json"
    data = json.loads(receipt.read_bytes())
    if data["schema"] != "ego2hand.g2-replay.v1":
        raise ValueError("Unsupported G2 replay bundle schema")
    for name in ("scene.mjb", "controls.npz", "source.npz"):
        verify_file_pin({**data["files"][name], "path": bundle / name})
    model = mujoco.MjModel.from_binary_path(str(bundle / "scene.mjb"))
    archived_noslip = int(model.opt.noslip_iterations)
    if disable_noslip:
        model.opt.noslip_iterations = 0
    binding = bind_g2(model)
    command = read_controls(bundle / "controls.npz")
    source = load_arrays(bundle / "source.npz")
    if len(source["object"]) != len(command.frame_end) or len(source["airborne"]) != len(command.frame_end) - 1:
        raise ValueError("G2 evidence length differs from the frozen source window")
    actual = integrate(model, binding, command, engine=engine, device=device, nconmax=nconmax, njmax=njmax,
                       refresh="kinematics")
    result = metrics(model, binding, actual, source["object"], command)
    weight = model.body_mass[binding.object_body] * np.linalg.norm(model.opt.gravity)
    forces = np.column_stack((actual["hand_upward_force_n"], actual["contacts"][:, :2])) / weight
    air = source["airborne"]
    result.update(
        dt=model.opt.timestep, supported_high=int((air & (forces[:, 0] >= .1) & (forces[:, 2] < .05)).sum()),
        high=int(air.sum()), mean_upward_high_bw=float(forces[air, 0].mean()),
        release_last_three=bool(np.all(forces[-3:, 1] < .05) and np.all(forces[-3:, 2] >= .7)),
        min_terminal_table_bw=float(forces[-3:, 2].min()), max_terminal_hand_bw=float(forces[-3:, 1].max()),
        depth_mm=float(actual["contacts"][:, 3].max() * 1000),
    )
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "evidence.npz", **actual, forces_bw=forces, high=air)
    report = dict(
        schema="ego2hand.g2-evidence.v1", input=file_pin(receipt), engine=engine,
        device=device if engine == "warp" else "cpu", nconmax=nconmax, njmax=njmax,
        noslip_iterations={"archived": archived_noslip, "applied": int(model.opt.noslip_iterations)},
        base_command_sha256=data["base_command_sha256"], metrics=result, evidence=member_pin(output / "evidence.npz"),
    )
    write_json(output / "replay.json", report)
    return report
