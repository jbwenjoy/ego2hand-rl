"""Versioned reference bundles for one floating Wuji Hand 2 and one free object."""

from __future__ import annotations

from dataclasses import dataclass, fields
import json
from pathlib import Path
import shutil

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from supermimic_research.artifacts import file_pin, verify_file_pin
from supermimic_research.strict_json import write_json


@dataclass(frozen=True)
class Layout:
    wrist_joint: str
    object_joint: str
    table_geom: str
    fingertip_sites: tuple[str, ...]
    finger_joints: tuple[str, ...]


@dataclass(frozen=True)
class Binding:
    wrist_pos: slice | None
    wrist_dof: slice | None
    object_pos: slice
    object_dof: slice
    wrist_body: int | None
    object_body: int
    finger_q: np.ndarray
    finger_v: np.ndarray
    finger_range: np.ndarray
    table_geom: int
    object_geoms: np.ndarray
    tip_sites: list[int]
    hand_geoms: np.ndarray | None = None


@dataclass(frozen=True)
class WristServo:
    pos_gain: float
    rot_gain: float
    lin_damping: float
    ang_damping: float
    vmax: float
    wmax: float
    max_force: float
    max_torque: float

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid wrist servo parameter: {field.name}")


@dataclass(frozen=True)
class Reference:
    root: Path
    manifest: dict
    binding: Binding
    servo: WristServo
    frames: np.ndarray
    time_s: np.ndarray
    wrist: np.ndarray
    fingers: np.ndarray
    object: np.ndarray
    tips: np.ndarray
    initial_qpos: np.ndarray
    initial_qvel: np.ndarray
    initial_ctrl: np.ndarray
    substeps: int

    @property
    def model_path(self) -> Path:
        return self.root / "scene.mjb"

    @property
    def control_dt(self) -> float:
        return float(self.time_s[1] - self.time_s[0])

    @property
    def identity(self) -> str:
        return file_pin(self.root / "reference.json")["sha256"]


def bind(model: mujoco.MjModel, layout: Layout) -> Binding:
    wrist = model.joint(layout.wrist_joint).id
    obj = model.joint(layout.object_joint).id
    free = mujoco.mjtJoint.mjJNT_FREE
    if wrist == obj or model.jnt_type[wrist] != free or model.jnt_type[obj] != free:
        raise ValueError("Expected distinct free wrist and object joints")
    wrist_body, object_body = map(int, model.jnt_bodyid[[wrist, obj]])
    fingers = np.array([model.joint(name).id for name in layout.finger_joints])
    if (
        model.nmocap or model.neq or model.na or model.body_gravcomp.any()
        or not model.nu or len(fingers) != model.nu or len(np.unique(fingers)) != model.nu
        or not np.all(model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
        or not np.array_equal(model.actuator_trnid[:, 0], fingers)
        or not np.all(model.jnt_type[fingers] == mujoco.mjtJoint.mjJNT_HINGE)
        or not np.all(model.body_rootid[model.jnt_bodyid[fingers]] == wrist_body)
        or np.any(model.body_parentid == object_body)
        or model.opt.disableflags & (mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_GRAVITY)
    ):
        raise ValueError("Expected a rigid free object driven only by contact, with wrist and finger actuation")
    if not np.all(model.jnt_limited[fingers]) or not np.all(model.actuator_ctrllimited):
        raise ValueError("Expected joint and control limits on every finger channel")
    low = np.maximum(model.jnt_range[fingers, 0], model.actuator_ctrlrange[:, 0])
    high = np.minimum(model.jnt_range[fingers, 1], model.actuator_ctrlrange[:, 1])
    if np.any(low >= high):
        raise ValueError("Empty intersection of finger limits")
    wrist_q, object_q = map(int, model.jnt_qposadr[[wrist, obj]])
    wrist_v, object_v = map(int, model.jnt_dofadr[[wrist, obj]])
    table_geom = model.geom(layout.table_geom).id
    object_geoms = np.flatnonzero(model.geom_bodyid == object_body)
    if not len(object_geoms) or model.geom_bodyid[table_geom] != 0:
        raise ValueError("Expected collidable object geometry and a fixed table")
    return Binding(
        slice(wrist_q, wrist_q + 7), slice(wrist_v, wrist_v + 6),
        slice(object_q, object_q + 7), slice(object_v, object_v + 6), wrist_body, object_body,
        model.jnt_qposadr[fingers], model.jnt_dofadr[fingers], np.stack((low, high), axis=-1),
        table_geom, object_geoms, [model.site(name).id for name in layout.fingertip_sites],
    )


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def member_pin(path: Path) -> dict:
    return {key: value for key, value in file_pin(path).items() if key != "path"}


def load_reference(root: Path) -> Reference:
    root = root.resolve(strict=True)
    manifest = json.loads((root / "reference.json").read_bytes())
    if manifest["schema"] != "ego2hand.reference.v1":
        raise ValueError("Unsupported reference schema")
    for name in ("scene.mjb", "reference.npz"):
        verify_file_pin({**manifest["files"][name], "path": root / name})
    layout = Layout(**manifest["layout"])
    model = mujoco.MjModel.from_binary_path(str(root / "scene.mjb"))
    binding = bind(model, layout)
    values = load_arrays(root / "reference.npz")
    frames = values["frames"]
    count = len(frames)
    if frames.shape != (count,) or frames.dtype.kind not in "ui" or count < 2 or np.any(np.diff(frames.astype(np.int64)) <= 0):
        raise ValueError("Expected strictly increasing source frame IDs")
    shapes = {
        "time_s": (count,), "wrist": (count, 7), "fingers": (count, model.nu),
        "object": (count, 7), "tips": (count, len(layout.fingertip_sites), 3),
        "initial_qpos": (model.nq,), "initial_qvel": (model.nv,), "initial_ctrl": (model.nu,),
    }
    for name, shape in shapes.items():
        if values[name].shape != shape or values[name].dtype.kind != "f" or not np.isfinite(values[name]).all():
            raise ValueError(f"Invalid reference array: {name}, expected {shape} of finite floats")
    for name, quat in (
        ("wrist", values["wrist"][:, 3:]), ("object", values["object"][:, 3:]),
        ("initial wrist", values["initial_qpos"][binding.wrist_pos][3:]),
        ("initial object", values["initial_qpos"][binding.object_pos][3:]),
    ):
        if not np.allclose(np.linalg.norm(quat, axis=-1), 1.0, atol=1e-6, rtol=0):
            raise ValueError(f"Invalid wxyz quaternion: {name}")
    periods = np.diff(values["time_s"])
    substeps = int(round(periods[0] / model.opt.timestep))
    if (
        values["time_s"][0] != 0 or substeps < 1 or not np.allclose(
            periods, substeps * model.opt.timestep, atol=1e-8, rtol=0
        )
    ):
        raise ValueError("The source control period must be an integer number of physics substeps")
    return Reference(root, manifest, binding, WristServo(**manifest["wrist_servo"]), **values, substeps=substeps)


def _pose(transforms: np.ndarray) -> np.ndarray:
    return np.column_stack(
        (transforms[:, :3, 3], Rotation.from_matrix(transforms[:, :3, :3]).as_quat(scalar_first=True))
    )


def prepare_carton(report_path: Path, output: Path) -> Reference:
    """Import a retargeted HO-Cap trace with its original model and source receipt."""
    report = json.loads(report_path.read_bytes())
    model_path = verify_file_pin(report["mjb"])
    trace_path = verify_file_pin(report["trace"])
    source_report_path = verify_file_pin(report["source_report"])
    source = json.loads(source_report_path.read_bytes())
    source_path = verify_file_pin(source["source_poses"])
    raw = load_arrays(source_path)
    retarget = load_arrays(trace_path)
    np.testing.assert_array_equal(raw["frames"], retarget.get("source_frame_ids", retarget["frame_index"]))
    np.testing.assert_array_equal(raw["world_from_carton"], retarget["world_from_carton_source"])
    np.testing.assert_array_equal(raw["world_right_hand21"], retarget["source_right_hand21"])
    model = mujoco.MjModel.from_binary_path(str(model_path))
    layout = Layout(
        "wrist_free", "carton_free", "table", tuple(f"right_finger{i}_tip" for i in range(1, 6)),
        tuple(model.joint(int(joint_id)).name for joint_id in model.actuator_trnid[:, 0]),
    )
    bind(model, layout)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(model_path, output / "scene.mjb")
    np.savez_compressed(
        output / "reference.npz", frames=raw["frames"], time_s=retarget["source_nominal_time_s"],
        wrist=_pose(retarget["target_wrist"]), fingers=retarget["target_finger_q"],
        object=_pose(raw["world_from_carton"]), tips=raw["world_right_hand21"][:, [4, 8, 12, 16, 20]],
        initial_qpos=retarget["sim_qpos"][0], initial_qvel=retarget["sim_qvel"][0],
        initial_ctrl=retarget["finger_ctrl"][0],
    )
    write_json(
        output / "reference.json",
        dict(
            schema="ego2hand.reference.v1", source_id=source["sequence"], object_id=source["object_id"],
            world_frame="HO-Cap tag1, source world retained", quaternion="wxyz", units="m, rad, s",
            clock="nominal source frame clock", layout=vars(layout), wrist_servo=report["wrist"],
            inputs={"retarget_report": file_pin(report_path), "retarget_trace": file_pin(trace_path),
                    "source_report": file_pin(source_report_path), "source_poses": file_pin(source_path)},
            files={name: member_pin(output / name) for name in ("scene.mjb", "reference.npz")},
        ),
    )
    return load_reference(output)
