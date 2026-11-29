"""Step-aligned frozen playing-card-box replay with a common real tabletop and initial pose."""
import json
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import warp as wp
from scipy.spatial.transform import Rotation as R

from compare_deodorant_depth_table import passive
from select_scan_minimax import ROOT,MODELS,model_for,sha,write

OUT=Path("runs/cards_backend_match_v1")


def first(mask):
    indices=np.flatnonzero(mask)
    return int(indices[0]+1) if len(indices) else None


def compile_table(files,hull,coef):
    # Compile the fixed box at its final world pose so the static BVH matches the visible geom.
    from types import SimpleNamespace
    from unittest.mock import patch
    import xml.etree.ElementTree as ET
    normal=np.r_[-coef[:2],1.];normal/=np.linalg.norm(normal)
    quat=np.zeros(4);mujoco.mju_quatZ2Vec(quat,normal)
    center=np.array([0.,0.,coef[2]])-.72*normal
    def compile_xml(xml):
        root=ET.fromstring(xml)
        table=root.find("worldbody/geom")
        table.set("pos"," ".join(map(str,center)))
        table.set("quat"," ".join(map(str,quat)))
        return mujoco.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
    adapter=SimpleNamespace(MjModel=SimpleNamespace(from_xml_string=compile_xml))
    with patch("select_scan_minimax.mujoco",adapter):
        return model_for(files,hull)


def native(model,pose,coef,count):
    normal=np.r_[-coef[:2],1.];normal/=np.linalg.norm(normal)
    data=mujoco.MjData(model)
    data.qpos[:]=pose[[0,1,2,6,3,4,5]]
    mujoco.mj_forward(model,data)
    np.testing.assert_allclose(data.geom_xmat[0].reshape(3,3)[:,2],normal,atol=1e-8)
    np.testing.assert_allclose(data.geom_xpos[0]+.72*normal,[0,0,coef[2]],atol=1e-8)
    trace=[]
    for i in range(count):
        mujoco.mj_step(model,data)
        forces=[]
        for j,c in enumerate(data.contact):
            force=np.zeros(6)
            mujoco.mj_contactForce(model,data,j,force)
            forces.append(float(force[0]))
        trace.append(dict(pose=data.qpos[[0,1,2,4,5,6,3]].tolist(),loads_N=forces,time_s=(i+1)*model.opt.timestep))
    return trace


def summarize(tr,pose):
    pos=np.array([s["pose"] for s in tr])
    angle=np.rad2deg((R.from_quat(pose[3:]).inv()*R.from_quat(pos[:,3:])).magnitude())
    load=np.array([sum(s["loads_N"]) for s in tr])
    return dict(peak_deg=float(angle.max()),peak_step=int(np.argmax(angle)+1),
        drift_mm=float(np.linalg.norm(pos[:,:3]-pose[:3],axis=1).max()*1000),
        first_load_step=first(load>.01),first_5deg=first(angle>5)),angle,load


def main():
    OUT.mkdir(exist_ok=True,parents=True);wp.set_device("cpu")
    frozen=ROOT/"G21_2/selection.json"
    assert sha(frozen)==json.loads((ROOT/"locked_assets.json").read_bytes())["G21_2"]
    selection=json.loads(frozen.read_bytes())
    source=ROOT/"ego/subject_3_20231024_162756";report=json.loads((source/"result.json").read_bytes())
    parquet,=(source/"selected").rglob("data.parquet")
    phase=report["windows"]["before"]
    files=[]
    for k,digest in selection["scores"][selection["selected"]]["hashes"].items():
        file=ROOT/"G21_2"/selection["selected"]/k
        assert sha(file)==digest==sha(next((source/"selected").rglob(k)))
        files.append(file)
    hull=trimesh.load_mesh(MODELS/"G21_2/cleaned_mesh_10000.obj",process=True).convex_hull

    ref=np.load(parquet.with_name("reference_inputs.npz"));assert ref["frames"][0]==756
    pose=np.r_[ref["object_body_position"][0,0],ref["object_body_wxyz"][0,0,[1,2,3,0]]]
    pose[2]+=phase["baseline"]["reset_dz_mm"]/1000
    pose=pose.astype(np.float32).astype(float)
    coef=np.array(report["coeff"])
    model=compile_table(files,hull,coef)
    wt=[]
    sim=passive(parquet,coef,6,pose=pose,trace=wt,verify_support="box")
    assert abs(sim["peak_rotation_deg"]-phase["selected"]["peak_rotation_deg"])<.001
    f=sim["fixture"]
    for prop in ("friction","solref","solimp"):
        np.testing.assert_allclose(getattr(model,"geom_"+prop),np.array(f[prop])[[0,1,1,1,1]],rtol=1e-6)
    np.testing.assert_allclose(model.body_inertia[1],f["inertia"],rtol=1e-5)
    assert abs(model.opt.timestep-f["dt"])<1e-12 and abs(model.body_mass[1]-f["mass"])<1e-7
    nt=native(model,pose,coef,len(wt))
    def rotations(t):return R.from_quat([s["pose"][3:] for s in t])
    diff=np.rad2deg((rotations(nt).inv()*rotations(wt)).magnitude())
    ns,na,nl=summarize(nt,pose);ws,wa,wl=summarize(wt,pose)
    metrics=dict(frame=756,dt=f["dt"],coef=coef.tolist(),initial_pose=pose.tolist(),native=ns,training=ws,
                 tilt_deg=float(np.rad2deg(np.arctan(np.linalg.norm(coef[:2])))),
                 first_difference={str(x):first(diff>x) for x in [.0001,.001,.01,.1,.5,1.]},max_difference=float(diff.max()))
    write(OUT/"result.json",metrics)
    np.savetxt(OUT/"substeps.csv",np.column_stack((np.arange(1,len(wt)+1),np.arange(1,len(wt)+1)*f["dt"]*1000,na,wa,diff,nl,wl)),delimiter=",",header="step,ms,native_deg,training_deg,orientation_delta_deg,native_normal_N,training_normal_N",comments="")
    write(OUT/"contact_trace.json",dict(native=nt,training=wt))
    print(metrics,flush=True)


if __name__=="__main__":main()


