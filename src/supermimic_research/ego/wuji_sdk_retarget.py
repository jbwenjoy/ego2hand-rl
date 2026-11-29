"""Wuji Hand 2 right-hand finger reference from HO-Cap's ordered 21 landmarks."""
import numpy as np


def right_hand_angles(keypoints_m):
    from wuji_sdk import Handedness, HandModel, RetargetSession

    points=np.asarray(keypoints_m,dtype=np.float32)
    if points.ndim!=3 or points.shape[1:]!=(21,3) or not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected a finite, nonempty sequence of wrist and five four-landmark fingers in metres")
    # One session per sequence, preserving the SDK's temporal filter and warm start.
    session=RetargetSession.for_hand(HandModel.WujiHand2,side=Handedness.Right)
    angles=np.stack([session.step(np.ascontiguousarray(frame)).copy() for frame in points])
    if angles.shape!=(len(points),20) or not np.isfinite(angles).all():
        raise ValueError("Invalid Wuji SDK firmware-order output")
    return angles


def apply_hand2_reference(model, wrists, angles):
    """Map named finger-major firmware coordinates to actuators and compute world tips."""
    import mujoco
    from scipy.spatial.transform import Rotation

    angles=np.asarray(angles,dtype=float)
    if angles.shape!=(len(wrists),20) or not np.isfinite(angles).all():
        raise ValueError("Expected one finite 20-angle SDK output per wrist pose")
    firmware=[f"right_finger{f}_joint{j}" for f in range(1,6) for j in range(1,5)]
    joints=model.actuator_trnid[:,0]
    names=[model.joint(j).name for j in joints]
    if len(names)!=20 or set(names)!=set(firmware):raise ValueError("Incompatible Wuji Hand 2 joint layout")
    raw=angles[:,[firmware.index(n) for n in names]]
    q=np.clip(raw,np.maximum(model.jnt_range[joints,0],model.actuator_ctrlrange[:,0]),
              np.minimum(model.jnt_range[joints,1],model.actuator_ctrlrange[:,1]))
    data=mujoco.MjData(model)
    sites=[model.site(f"right_finger{f}_tip").id for f in range(1,6)]
    tips=[]
    for w,row in zip(wrists,q,strict=True):
        data.qpos[:3]=w[:3,3]
        data.qpos[3:7]=Rotation.from_matrix(w[:3,:3]).as_quat(scalar_first=True)
        data.qpos[model.jnt_qposadr[joints]]=row
        mujoco.mj_kinematics(model,data)
        tips.append(data.site_xpos[sites].copy())
    return q,np.stack(tips),int(np.count_nonzero(q!=raw))
