"""Compile and bind contact-only MuJoCo scenes from named assets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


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


def load_scene(path: Path) -> mujoco.MjModel:
    """Load a compiled model or compile MJCF with assets relative to the XML."""
    path = path.resolve(strict=True)
    if path.suffix.lower() == ".mjb":
        return mujoco.MjModel.from_binary_path(str(path))
    if path.suffix.lower() == ".xml":
        return mujoco.MjModel.from_xml_path(str(path))
    raise ValueError(f"Expected a MuJoCo .xml or .mjb scene: {path}")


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
    support_body = int(model.geom_bodyid[table_geom])
    if not len(object_geoms) or model.body_weldid[support_body] != 0:
        raise ValueError("Expected collidable object geometry and a fixed table")
    return Binding(
        slice(wrist_q, wrist_q + 7), slice(wrist_v, wrist_v + 6),
        slice(object_q, object_q + 7), slice(object_v, object_v + 6), wrist_body, object_body,
        model.jnt_qposadr[fingers], model.jnt_dofadr[fingers], np.stack((low, high), axis=-1),
        table_geom, object_geoms, [model.site(name).id for name in layout.fingertip_sites],
    )


def joint_ranges(model: mujoco.MjModel, binding: Binding) -> np.ndarray:
    by_address = {int(address): i for i, address in enumerate(model.jnt_qposadr)}
    return model.jnt_range[[by_address[q] for q in binding.finger_q]]
