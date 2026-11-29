"""Paired release-pose controls for the locked non-bottle screening miss."""
from pathlib import Path
import json

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R
import trimesh
import warp as wp
from compare_deodorant_depth_table import passive
from match_cards_backends import compile_table
from probe_flash_wuji_replay import rebuilt
from screen_scan_coverage import RADII,N_DIRECTIONS
from select_scan_minimax import model_for,sample,sha,write
from supermimic_research.runtime.compiled_support_geometry import object_support_parts

BASE=Path("runs/nonbottle_compiled_blind_v1")
OUT=Path("runs/spatula_release_pose_v1")
OID="G21_3"
read=lambda p:json.loads(p.read_bytes())


def run_native(m,p):
    d=mujoco.MjData(m);d.qpos[:]=p[[0,1,2,6,3,4,5]]
    initial=R.from_quat(p[3:]);steps=[]
    for i in range(240):
        mujoco.mj_step(m,d)
        torque=np.zeros(3);points=[];forces=[]
        for j,c in enumerate(d.contact):
            f=np.zeros(6);mujoco.mj_contactForce(m,d,j,f)
            sign=1 if m.geom_bodyid[c.geom2]==1 else -1
            basis=c.frame.reshape(3,3).T
            force=sign*basis@f[:3]; torque+=np.cross(c.pos-d.xipos[1],force)+sign*basis@f[3:]
            if f[0]>.01:
                points.append((d.xmat[1].reshape(3,3).T@(c.pos-d.xpos[1])*1000).tolist());forces.append(float(f[0]))
        rot=R.from_quat(d.qpos[[4,5,6,3]])
        steps.append(dict(step=i+1,deg=float(np.rad2deg((rot*initial.inv()).magnitude())),mm=float(np.linalg.norm(d.qpos[:3]-p[:3])*1000),
                          loaded_points_local_mm=points,loads_N=forces,tau_mNm=(1000*torque).tolist()))
    return steps


def main():
    OUT.mkdir(exist_ok=True,parents=True);wp.set_device("cpu")
    folder=BASE/"compiled"/OID;pf=folder/"prediction.json";forecast=read(pf)
    assert sha(pf)==read(BASE/"predictions_lock.json")["files"][OID]
    files=[folder/k for k in forecast["files"]];assert all(sha(p)==forecast["files"][p.name] for p in files)
    scan=BASE/"source/models"/OID/"cleaned_mesh_10000.obj";hull=trimesh.load_mesh(scan,process=True).convex_hull
    pq,=(BASE/OID/"flash").rglob("data.parquet");env=rebuilt(pq,Path("runs/sdk_shared_recovery_v1/train/checkpoints/policy_1255680.safetensors"),True,sim_profile="supermimic_research.runtime.phase2_contact.Hand12Carton6Config")
    cloud=np.concatenate(object_support_parts(env));coef=np.array(read(BASE/(OID+"_prediction.json"))["coeff"])
    n=np.r_[-coef[:2],1.];n/=np.linalg.norm(n);z=np.array([0,0,1.])
    tilt=R.from_matrix(trimesh.geometry.align_vectors(z,n)[:3,:3])
    case=next(c for c in read(BASE/"source_selection.json")["cases"] if c["object"]==OID)
    p=np.array(case["windows"]["after"]["pose"]);p[2]+=read(folder/"results.json")["after"]["actual"]["reset_dz_mm"]/1000
    p=p.astype(np.float32).astype(float)
    rel=tilt.inv()*R.from_quat(p[3:]);all_rot=[]
    for base in sample(hull,hull.center_mass)[::5]:
        offsets=[[0,0,0]]+[[r*np.cos(a),r*np.sin(a),0] for r in RADII for a in np.arange(N_DIRECTIONS)*2*np.pi/N_DIRECTIONS]
        all_rot.extend(R.from_rotvec(np.deg2rad(off))*base for off in offsets)
    candidates=R.concatenate(all_rot);dots=candidates.inv().apply(z)@rel.inv().apply(z);idx=int(np.argmax(dots));nearest=candidates[idx]
    match=rel*R.from_matrix(trimesh.geometry.align_vectors(nearest.inv().apply(z),rel.inv().apply(z))[:3,:3])
    rows={};traces={};ps={}
    for tabletop in ("flat","tilted"):
        measured=tabletop=="tilted";cf=coef if measured else np.zeros(3);normal=n if measured else z
        m=compile_table(files,hull,cf) if measured else model_for(files,hull)
        for label,orient in (("original_yaw",nearest),("matched_yaw",match),("true",rel)):
            rot=tilt*orient if measured else orient
            origin=p[:3].copy()
            if not measured and label=="original_yaw":origin[:2]=0
            world=rot.apply(cloud)+origin
            origin[2]-=((world-[0,0,cf[2]])@normal).min()/normal[2]
            start=np.r_[origin,rot.as_quat()]
            if measured and label=="true":start=p.copy()
            key=tabletop+"_"+label;ps[key]=start
            steps=run_native(m,start);traces[key]=steps
            loads=next(s for s in steps if s["loads_N"])
            rows[key]=dict(mm=max(s["mm"] for s in steps),deg=max(s["deg"] for s in steps),first_load=loads,
                           first_cross=next((s["step"] for s in steps if s["deg"]>5),None))
    assert abs(rows["flat_original_yaw"]["deg"]-forecast["windows"]["after"]["deg"])<.005
    previous=next(x for x in read(BASE/"posthoc_exact.json") if x["object"]==OID and x["phase"]=="after")
    assert abs(rows["tilted_true"]["deg"]-previous["deg"])<.002
    sensitivity={}
    for key in ("tilted_matched_yaw","tilted_true"):
        start=ps[key].copy()
        orient=R.from_quat(start[3:]);xyz=orient.apply(cloud)+start[:3]
        start[2]-=((xyz-[0,0,coef[2]])@n).min()/n[2]
        site=np.array([.0005,-.1227,.0104])
        sensitivity[key]=dict(second_site_gap_mm=float((orient.apply(site)+start[:3]-[0,0,coef[2]])@n*1000))
        for dtype in (np.float32,np.float64):
            st=run_native(compile_table(files,hull,coef),start.astype(dtype).astype(float))
            sensitivity[key][dtype.__name__]=max(s["deg"] for s in st)
    write(OUT/"precision.json",sensitivity)
    train={}
    for key in ("tilted_matched_yaw","tilted_true"):
        trace=[]
        train[key]=passive(pq,coef,6,pose=ps[key],trace=trace,verify_support="box",compiled_support=True)
        write(OUT/(key+"_training.json"),trace)
    assert abs(train["tilted_true"]["peak_rotation_deg"]-read(folder/"results.json")["after"]["actual"]["peak_rotation_deg"])<.002
    write(OUT/"traces.json",traces)
    report=dict(support_angle_deg=float(np.rad2deg(np.arccos(np.clip(dots[idx],-1,1)))),yaw_correction_deg=float(np.rad2deg((match*nearest.inv()).magnitude())),table_tilt_deg=float(np.rad2deg(tilt.magnitude())),
                nearest_index=idx,native=rows,training=train)
    write(OUT/"result.json",report)
    print([(k,v["deg"]) for k,v in rows.items()],flush=True)


if __name__=="__main__":main()

