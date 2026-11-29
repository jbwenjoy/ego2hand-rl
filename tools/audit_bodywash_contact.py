"""Inspect compiled support vertices and contact wrenches for the frozen G15_1 reset."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
import trimesh
import warp as wp
from scipy.spatial.transform import Rotation as R
import compare_deodorant_depth_table as sim
from supermimic_research.runtime import flash_relations
from stage_scan_blind import ROOT,DATA
from select_scan_minimax import model_for,sha,write
from match_cards_backends import summarize

OUT=Path("runs/bodywash_contact_audit_v1")
oid="G15_1"
pred=json.loads((ROOT/(oid+"_prediction.json")).read_bytes())
case=next(c for c in json.loads((ROOT/"source_selection.json").read_bytes())["cases"] if c["object"]==oid)
coef=np.array(pred["coeff"]); n=np.r_[-coef[:2],1.];n/=np.linalg.norm(n)
pose=np.array(case["windows"]["before"]["pose"])
pose[2]+=json.loads((ROOT/oid/"replay.json").read_bytes())["before"]["sim"]["reset_dz_mm"]/1000
pose=pose.astype(np.float32).astype(float)
pq,=(ROOT/oid/"flash").rglob("data.parquet")
files=[ROOT/oid/pred["selected"]/k for k in pred["files"]]
hull=trimesh.load_mesh(DATA/"models"/oid/"cleaned_mesh_10000.obj",process=True).convex_hull


def compiled(m,geoms,save=None):
    rows=[]
    for part,g in enumerate(geoms):
        mesh=m.geom_dataid[g];va=m.mesh_vertadr[mesh];nv=m.mesh_vertnum[mesh]
        pts=R.from_quat(m.geom_quat[g][[1,2,3,0]]).apply(m.mesh_vert[va:va+nv])+m.geom_pos[g]
        adr=m.mesh_graphadr[mesh];assert adr>=0
        k=m.mesh_graph[adr];ids=m.mesh_graph[adr+2+k:adr+2+2*k];assert ids.min()>=0 and ids.max()<nv
        def gap(points):
            return ((R.from_quat(pose[3:]).apply(points)+pose[:3]-[0,0,coef[2]])@n)*1000
        v=pts[ids];height=gap(v)
        if save is not None:
            np.save(OUT/f"{save}_p{part}.npy",v)
        rows.append(dict(raw=int(nv),graph=int(k),raw_gap_mm=float(min(gap(pts))),graph_gap_mm=float(min(height)),
             bottom_local_mm=(v[np.argmin(height)]*1000).tolist(),graph_under_1mm=int(sum(height<1))))
    return rows


def native(cap=None):
    def xml(text):
        root=ET.fromstring(text);table=root.find("worldbody/geom");quat=np.zeros(4);mujoco.mju_quatZ2Vec(quat,n)
        table.set("quat"," ".join(map(str,quat)));table.set("pos"," ".join(map(str,np.array([0,0,coef[2]])-.72*n)))
        if cap:
            for el in root.findall("asset/mesh"):el.set("maxhullvert",str(cap))
        return mujoco.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
    with patch("select_scan_minimax.mujoco",SimpleNamespace(MjModel=SimpleNamespace(from_xml_string=xml))):
        m=model_for(files,hull)
    geo=compiled(m,range(1,6),"native" if cap is None else "native64");d=mujoco.MjData(m);d.qpos[:]=pose[[0,1,2,6,3,4,5]];mujoco.mj_forward(m,d)
    rows=[]
    for j in range(240):
        mujoco.mj_step(m,d);pts=[];forces=[];loads=[];direct=np.zeros(3)
        for i,c in enumerate(d.contact):
            wrench=np.zeros(6);mujoco.mj_contactForce(m,d,i,wrench)
            sign=1 if m.geom_bodyid[c.geom2]==1 else -1
            pts.append(c.pos.tolist());forces.append((sign*c.frame.reshape(3,3).T@wrench[:3]).tolist())
            direct+=sign*c.frame.reshape(3,3).T@wrench[3:];loads.append(wrench[0])
        rows.append(dict(pose=d.qpos[[0,1,2,4,5,6,3]].tolist(),world_points=pts,forces_on_object=forces,loads_N=loads,com=d.xipos[1].tolist(),direct=direct.tolist()))
    return rows,geo


def training(cap=None):
    saved=sim.rebuilt;orient=flash_relations.orient_exported_table;info={}
    def tune(setup,p):
        orient(setup,p)
        meshes=[setup.scene.model.shape_source[s] for s in setup.scene.objects[0].shapes.ids() if setup.scene.model.shape_source[s] is not None]
        info["caps"]=[int(o.maxhullvert) for o in meshes]
        if cap=="bottom":
            s,= [s for s in setup.scene.objects[0].shapes.ids() if setup.scene.model.shape_flags.numpy()[s] & int(__import__("newton").ShapeFlags.COLLIDE_SHAPES) and len(setup.scene.model.shape_source[s].vertices)==962]
            setup.scene.model.shape_source[s].maxhullvert=2048
        elif cap:
            for mesh in meshes:mesh.maxhullvert=cap
    def build(*args,**kwargs):
        env=saved(*args,**kwargs);m=env.solver.mj_model
        mapping=env.solver.mjc_geom_to_newton_shape.numpy()[0]
        ids=env.scene.objects[0].shapes.ids()
        gs=[i for i,s in enumerate(mapping) if s in ids and (m.geom_contype[i] or m.geom_conaffinity[i])]
        info["geometry"]=compiled(m,gs,"train64" if cap is None else "train"+str(cap))
        info["condim_seen_config"]=m.geom_condim[gs].tolist()
        return env
    rows=[]
    with patch.object(flash_relations,"orient_exported_table",tune),patch.object(sim,"rebuilt",build):
        info["summary"]=sim.passive(pq,coef,6,pose=pose,trace=rows,verify_support="box")
    return rows,info


def process(label,rows,geo):
    metrics,angles,load=summarize(rows,pose)
    tau=[]
    for row in rows:
        pts=np.asarray(row["world_points"]).reshape(-1,3);forces=np.asarray(row["forces_on_object"]).reshape(-1,3)
        tau.append(np.sum(np.cross(pts-row["com"],forces),axis=0)+row.get("direct",np.zeros(3)))
    tau=np.array(tau);first=metrics["first_load_step"]-1;r=rows[first];f=np.array(r["loads_N"]);ix=np.argmax(f)
    pt=np.array(r["world_points"][ix]);arm=pt-r["com"]
    metrics.update(first_point_world_mm=(pt*1000).tolist(),first_arm_mm=(arm*1000).tolist(),first_load_N=float(f[ix]),first_tau_mNm=(tau[first]*1000).tolist(),
        peak_tau_mNm=float(1000*np.linalg.norm(tau,axis=1).max()),geometry=geo)
    angles=angles.tolist()
    write(OUT/(label+".json"),dict(metrics=metrics,steps=[dict(r,step=i+1,angle_deg=angles[i],torque_Nm=tau[i].tolist()) for i,r in enumerate(rows)]))
    print(label,metrics,flush=True)
    return metrics


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True);wp.set_device("cpu")
    for p in files:assert sha(p)==pred["files"][p.name]==sha(next((ROOT/oid/"flash").rglob(p.name)))
    a,g=native();base=process("native",a,g)
    b,info=training();wb=process("training",b,info["geometry"])
    write(OUT/"training_model.json",info)
    assert abs(base["peak_deg"]-1.00121)<.002 and abs(wb["peak_deg"]-14.01943)<.002
    cap=info["caps"][0]
    if cap>0:
        t,g=native(cap);process("native_training_cap",t,g)
    b,info=training(2048);process("training_full_hull",b,info["geometry"])


    b,info=training("bottom");process("training_bottom_full",b,info["geometry"])
    # Re-express precisely the training-compiled graphs in the object frame for a diagnostic native run.
    saved=files.copy()
    files=[]
    for i in range(5):
        points=np.load(OUT/f"train64_p{i}.npy")
        f=OUT/f"graph_transfer_p{i}.obj"
        trimesh.convex.convex_hull(points).export(f,digits=12)
        files.append(f)
    a,g=native();process("native_exact_training_graph",a,g)
