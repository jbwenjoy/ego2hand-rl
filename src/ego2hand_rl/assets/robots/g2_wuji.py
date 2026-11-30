"""Named bindings for the fixed-base AgiBot G2 with the mounted Wuji hand."""

import mujoco
import numpy as np

from ego2hand_rl.assets.scenes.mujoco import Binding


SOURCE = "https://github.com/agibot-world/GenieSimAssets"
REVISION = "34e5a838eaf4a1fa69d947c395bc8f44bc0cda56"
MODEL_PATH = "mujoco/rubik_cube/scene.xml"
MODEL_SHA256 = "dc6d0894d78d64fed3c7510693edcff6f5d67db83a1d2a3187e99631652d15b3"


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
