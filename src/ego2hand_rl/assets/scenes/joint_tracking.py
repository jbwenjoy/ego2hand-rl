"""Named fixed-base tracking joints, full drive order and object contact binding."""

from dataclasses import dataclass

import mujoco
import numpy as np

from .mujoco import Binding


@dataclass(frozen=True)
class JointLayout:
    joint_names: tuple[str, ...]
    hand_body: str
    object_joint: str
    table_geom: str
    fingertip_sites: tuple[str, ...] = ()

    def __post_init__(self):
        names = tuple(self.joint_names)
        if not names or any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
            raise ValueError("Joint layout needs unique, explicit actor joint names")
        object.__setattr__(self, "joint_names", names)
        object.__setattr__(self, "fingertip_sites", tuple(self.fingertip_sites))


def bind_joint_tracking(model, layout: JointLayout):
    active = model.actuator_trnid[:, 0]
    hinges = mujoco.mjtJoint.mjJNT_HINGE
    ids = [model.joint(name).id for name in layout.joint_names]
    obj = model.joint(layout.object_joint).id
    hand = model.body(layout.hand_body).id
    body = int(model.jnt_bodyid[obj])
    table = model.geom(layout.table_geom).id
    drives = {int(joint): i for i, joint in enumerate(active)}
    if (
        model.nmocap or model.neq or model.na or model.body_gravcomp.any()
        or not model.nu or len(drives) != model.nu
        or model.njnt != model.nu + 1 or not set(ids) <= drives.keys()
        or not np.all(model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
        or not np.all(model.jnt_type[active] == hinges)
        or not np.all(model.jnt_limited[active])
        or not np.all(model.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED)
        or not np.all(model.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE)
        or np.any(model.actuator_gainprm[:, 0] <= 0)
        or not np.array_equal(model.actuator_gainprm[:, 0], -model.actuator_biasprm[:, 1])
        or not np.all(model.actuator_gear[:, 0] == 1)
        or model.jnt_type[obj] != mujoco.mjtJoint.mjJNT_FREE or model.body_parentid[body] != 0
        or np.any(model.body_parentid == body) or obj in drives or hand in (0, body)
        or model.body_weldid[model.geom_bodyid[table]] != 0
        or model.opt.disableflags & (mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_GRAVITY)
    ):
        raise ValueError("Expected a fixed-base chain of position drives and a passive free object")
    raw = model.jnt_range[active].copy()
    limited = model.actuator_ctrllimited != 0
    raw[limited, 0] = np.maximum(raw[limited, 0], model.actuator_ctrlrange[limited, 0])
    raw[limited, 1] = np.minimum(raw[limited, 1], model.actuator_ctrlrange[limited, 1])
    if np.any(raw[:, 0] >= raw[:, 1]):
        raise ValueError("Joint and drive limits do not intersect")

    descendants = {hand}
    for i in range(hand + 1, model.nbody):
        if model.body_parentid[i] in descendants:
            descendants.add(i)
    hand_geoms = np.flatnonzero(np.isin(model.geom_bodyid, list(descendants)))
    object_geoms = np.flatnonzero(model.geom_bodyid == body)
    if not len(hand_geoms) or not len(object_geoms):
        raise ValueError("Expected hand and object geometry")
    q, v = int(model.jnt_qposadr[obj]), int(model.jnt_dofadr[obj])
    actuator = tuple(drives[joint] for joint in ids)
    binding = Binding(
        wrist_pos=None, wrist_dof=None, wrist_body=None, object_pos=slice(q, q + 7),
        object_dof=slice(v, v + 6), object_body=body, finger_q=model.jnt_qposadr[ids],
        finger_v=model.jnt_dofadr[ids], finger_range=raw[list(actuator)], table_geom=table,
        object_geoms=object_geoms, tip_sites=[model.site(name).id for name in layout.fingertip_sites],
        hand_geoms=hand_geoms,
    )
    return binding, actuator, raw
