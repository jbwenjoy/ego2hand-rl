"""AgiBot G2 crsB right-arm and Wuji hand binding for native MuJoCo."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from supermimic_research.ego.hand_frames import palm_frame


DIGITS=("thumb","index_finger","middle_finger","ring_finger","pinky")


def transform(position, rotation):
    result=np.eye(4)
    result[:3,:3]=rotation
    result[:3,3]=position
    return result


@dataclass
class HandFrames:
    wrist: int
    joints: np.ndarray
    palm_in_wrist: np.ndarray
    neutral_anchors: np.ndarray
    neutral_axes: np.ndarray
    tips: np.ndarray
    tips_are_sites: bool

    def wrist_pose(self,data):
        return transform(data.xpos[self.wrist],data.xmat[self.wrist].reshape(3,3))

    def tip_positions(self,data):
        return (data.site_xpos if self.tips_are_sites else data.xpos)[self.tips]


def hand_frames(model, *, g2):
    data=mujoco.MjData(model)
    names=[f"r_{digit}_joint{j}" if g2 else f"right_finger{i}_joint{j}"
           for i,digit in enumerate(DIGITS,1) for j in range(1,5)]
    joints=np.array([model.joint(n).id for n in names])
    if not np.all(model.jnt_type[joints]==mujoco.mjtJoint.mjJNT_HINGE):
        raise ValueError("Expected twenty named finger hinges")
    data.qpos[model.jnt_qposadr[joints]]=0.
    mujoco.mj_kinematics(model,data)
    wrist=model.body("r_wrist" if g2 else "right_palm_link").id
    axes=data.xmat[wrist].reshape(3,3)
    anchors=(data.xanchor[joints]-data.xpos[wrist])@axes
    palm=palm_frame(np.zeros(3),anchors[[4,8,12,16]])
    tips=np.array([model.body(f"r_{d}_distal").id for d in DIGITS] if g2 else
                  [model.site(f"right_finger{k}_tip").id for k in range(1,6)])
    return HandFrames(wrist,joints,palm,(anchors-palm[:3,3])@palm[:3,:3],data.xaxis[joints]@axes@palm[:3,:3],tips,not g2)


def official_scene(bundle):
    receipt=json.loads((bundle/"manifest.json").read_bytes())
    directory=bundle/"official"
    for file in [receipt["scene"],*receipt["files"]]:
        path=directory/file["file"]
        with path.open("rb") as stream:
            if path.stat().st_size!=file["bytes"] or hashlib.file_digest(stream,"sha256").hexdigest()!=file["sha256"]:
                raise ValueError(f"Changed G2 asset: {path}")
    model=mujoco.MjModel.from_xml_path(str(directory/"scene.xml"))
    init=json.loads((directory/"initial_state.json").read_bytes())
    if model.nu!=54 or init["joint_names"]!=[model.joint(i).name for i in range(model.njnt)]:
        raise ValueError("G2 actuator layout or initial-state joint order changed")
    q=np.asarray(init["qpos"],float)
    if q.shape!=(model.nq,) or not np.isfinite(q).all():
        raise ValueError("Invalid official initial pose")
    return model,q


def velocity_limits(urdf):
    tree=ET.parse(urdf)
    names=[f"idx{60+j}_arm_r_joint{j}" for j in range(1,8)]+[
        f"hand_r_{d.replace('_finger','')}_joint{j}" for d in DIGITS for j in range(1,5)]
    limits=np.array([float(tree.find(f"joint[@name='{n}']/limit").get("velocity")) for n in names])
    if not np.isfinite(limits).all() or not (limits>0).all():
        raise ValueError("Expected published positive URDF angular velocity limits")
    return limits


def compose_object_scene(bundle, xml_path, mesh_path, object_pose, physics):
    """Keep the official G2 robot and table, replace the task's cube by one independent rigid body."""
    tree=ET.parse(bundle/"official/scene.xml")
    assets=bundle/"official/assets"
    tree.find("compiler").set("meshdir",os.path.relpath(assets,xml_path.parent).replace(os.sep,"/"))
    world=tree.find("worldbody")
    cube=world.find("body[@name='cube:middle']")
    if cube is None:raise ValueError("Unrecognized official task scene")
    world.remove(cube)
    ET.SubElement(tree.find("asset"),"mesh",name="ego_object_hull",file=os.path.relpath(mesh_path,assets).replace(os.sep,"/"))
    def values(v):return " ".join(str(float(x)) for x in v)
    body=ET.SubElement(world,"body",name="ego_object",pos=values(object_pose[:3,3]),
                       quat=values(Rotation.from_matrix(object_pose[:3,:3]).as_quat(scalar_first=True)))
    ET.SubElement(body,"freejoint",name="ego_object_free")
    J=np.asarray(physics["inertia_body_kg_m2"])
    ET.SubElement(body,"inertial",pos=values(physics["com_body_m"]),mass=str(physics["mass_kg"]),
                  fullinertia=values(J[[0,1,2,0,0,1],[0,1,2,1,2,2]]))
    ET.SubElement(body,"geom",name="ego_object_collision",type="mesh",mesh="ego_object_hull",
                  friction="0.7 0.005 0.0001",solref="0.006 1",rgba="0.7 0.25 0.1 1")
    tree.write(xml_path,encoding="utf-8",xml_declaration=True)
    model=mujoco.MjModel.from_xml_path(str(xml_path))
    if model.nu!=54 or model.nq!=61 or model.nv!=60:
        raise ValueError("Expected 54 robot hinges and one free object")
    return model
