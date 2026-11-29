"""Check joint ordering and end-site geometry against the vendor's right Hand 2 URDF."""
import argparse
from itertools import combinations
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from compare_wuji_sdk_hocap import SOURCES, read, pinned, rms
from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


def urdf_chains(urdf):
    by_child={j.find("child").get("link"):j for j in ET.parse(urdf).findall("joint")}
    result=[]
    for finger in ("thumb","index_finger","middle_finger","ring_finger","pinky"):
        link=f"r_{finger}_tip"
        chain=[]
        while link!="r_wrist":
            j=by_child[link]
            origin=j.find("origin")
            pose=np.eye(4)
            pose[:3,3]=np.fromstring(origin.get("xyz"),sep=" ")
            pose[:3,:3]=Rotation.from_euler("xyz",np.fromstring(origin.get("rpy"),sep=" ")).as_matrix()
            axis=None if j.get("type")=="fixed" else np.fromstring(j.find("axis").get("xyz"),sep=" ")
            chain.append((pose,axis,j.get("name")))
            link=j.find("parent").get("link")
        chain.reverse()
        if sum(axis is not None for _,axis,_ in chain)!=4:raise ValueError("Expected four serial joints")
        result.append(chain)
    return result


def vendor_fk(chains,angles):
    tips=[]
    for f,chain in enumerate(chains):
        pose=np.broadcast_to(np.eye(4),(len(angles),4,4)).copy()
        j=0
        for origin,axis,_ in chain:
            pose=pose@origin
            if axis is not None:
                local=Rotation.from_rotvec(angles[:,4*f+j,None]*axis).as_matrix()
                pose[:,:3,:3]=pose[:,:3,:3]@local
                j+=1
        tips.append(pose[:,:3,3])
    return np.stack(tips,axis=1)


def audit(run):
    urdf=run/"official_right.urdf"
    chains=urdf_chains(urdf)
    rows=[]
    for name,(src,direct) in SOURCES.items():
        desc=read(direct)
        with np.load(pinned(desc["trace"])) as base:
            local_q=base["target_finger_q"]
            wrist=base["target_wrist"]
        with np.load(pinned(read(src)["source_poses"])) as z:
            human=z["world_right_hand21"][:,[4,8,12,16,20]]
        model=mujoco.MjModel.from_binary_path(str(pinned(desc["mjb"])))
        data=mujoco.MjData(model)
        sites=[model.site(f"right_finger{f}_tip").id for f in range(1,6)]
        qids=model.jnt_qposadr[model.actuator_trnid[:,0]]
        with np.load(run/"angles"/(name+".npz")) as a: sdk_q=a["finger_q"].astype(float)
        for kind,q in (("local_ik",local_q),("wuji_sdk",sdk_q)):
            tips=vendor_fk(chains,q)
            sim=[]
            for theta in q:
                data.qpos[:7]=[0,0,0,1,0,0,0]
                data.qpos[qids]=theta
                mujoco.mj_kinematics(model,data)
                sim.append(data.site_xpos[sites].copy())
            parity=np.linalg.norm(tips-np.stack(sim),axis=2)*1000
            world=wrist[:,None,:3,3]+np.stack(sim)@wrist[:,:3,:3].transpose(0,2,1)
            delta=world-human
            dist_err=[]
            for i,j in combinations(range(5),2):
                dist_err.append(np.linalg.norm(world[:,i]-world[:,j],axis=-1)-np.linalg.norm(human[:,i]-human[:,j],axis=-1))
            rows.append(dict(source=name,method=kind,official_vs_local_tip_rms_mm=rms(parity),
                official_vs_local_tip_max_mm=float(parity.max()),world_tip_rms_mm=rms(1000*np.linalg.norm(delta,axis=-1)),
                centroid_displacement_rms_mm=rms(1000*np.linalg.norm(delta.mean(1),axis=-1)),
                tip_separation_rms_mm=rms(1000*np.asarray(dist_err)),
                thumb_index_separation_rms_mm=rms(1000*dist_err[0])))
    write_json(run/"joint_and_shape_audit.json",dict(urdf=file_pin(urdf),script=file_pin(__file__),
        urdf_public_source="https://raw.githubusercontent.com/wuji-technology/wuji-description/8271644a78d69ed9a4adcf9165d882c64ad33dfa/hand2/hand2_beta1/body/urdf/right.urdf",
        chain_joint_names=[[n for _,a,n in chain if a is not None] for chain in chains],rows=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    audit(p.parse_args().run)
