"""Evaluate previously committed source-window predictions in the training backend."""
import json
from copy import deepcopy
import shutil
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
import warp as wp
from stage_scan_blind import ROOT,DATA
from pathlib import Path
from select_scan_minimax import sha,write
from prepare_hocap_flashchord import write_assets
from materialize_hocap_flashchord import materialize
from supermimic_research.artifacts import file_pin
from compare_deodorant_depth_table import passive


def prepare(case,pred):
    oid=case["object"];d=ROOT/oid;flash=d/"flash";asset=flash/"assets/object_assets/hocap"/oid
    template=next(Path("runs/sdk_shared_cohort_table_v2/heldout/subject_3_20231024_154531").rglob("reference_inputs.npz"))
    source=DATA/"models"/oid/"cleaned_mesh_10000.obj"
    assert sha(source)==pred["scan_sha256"]
    mesh=trimesh.load_mesh(source,process=True);hull=mesh.convex_hull
    hpath=d/"hull.obj";hull.export(hpath);mass=.15;inertia=hull.moment_inertia*mass/hull.volume
    if not asset.exists():
        write_assets(asset,oid,source,hpath,mass,hull.center_mass,inertia)
        xml=ET.parse(asset/"object.urdf");link=xml.find("link");original=link.find("collision");link.remove(original)
        for name,h in pred["files"].items():
            target=asset/name;shutil.copyfile(d/pred["selected"]/name,target);assert sha(target)==h
            part=deepcopy(original);part.find("geometry/mesh").set("filename",name);link.append(part)
        xml.write(asset/"object.urdf")
    for k,v in pred["files"].items():assert sha(asset/k)==v
    seq="blind_"+oid;origin=flash/"assets/human_motion_data/hocap"
    work=origin/f"processed/sequence_id={seq}/robot_name=wuji_hand2";work.mkdir(parents=True,exist_ok=True)
    stage=origin/f"reconstructed_stage/{seq}_support.usda";stage.parent.mkdir(exist_ok=True,parents=True)
    coef=np.array(pred["coeff"]);n=np.r_[-coef[:2],1.];n/=np.linalg.norm(n)
    q=np.array([-n[1],n[0],0.,1+n[2]]);q/=np.linalg.norm(q);center=np.array([0,0,coef[2]])-.72*n
    stage.write_text('#usda 1.0\n(\n    upAxis = "Z"\n    metersPerUnit = 1\n)\ndef Cube "Table"\n{\n    double size = 1.44\n    double3 xformOp:translate = '+str(tuple(map(float,center)))+'\n    quatd xformOp:orient = '+str(tuple(map(float,q[[3,0,1,2]])))+'\n    uniform token[] xformOpOrder = ["xformOp:translate","xformOp:orient"]\n}\n')
    first,last=case["frames"];frames=np.arange(first,last+1)
    poses=np.load(DATA/case["sequence"]/"poses_o.npy")[case["index"],frames]
    with np.load(template) as t:
        vals={k:(np.repeat(t[k][:1],len(frames),axis=0) if k not in ("robot_joint_names","ee_link_names","hand_frame_names") else t[k]) for k in t.files}
    vals.update(frames=frames,object_body_position=poses[:,None,4:],object_body_wxyz=poses[:,None,[3,0,1,2]])
    for k in ("contact_positions","contact_normals","contact_part_ids","hand_contact_active"):vals[k]=np.zeros_like(vals[k])
    vals["tip_to_scan_m"]=np.full_like(vals["tip_to_scan_m"],np.nan)
    cache=work/"reference_inputs.npz";np.savez_compressed(cache,**vals)
    export=dict(robot_name="wuji_hand2",object_id=oid,sequence=seq,original_sequence=case["sequence"],frame_range=case["frames"],source_fps=30.,
        object_mesh=f"/producer/assets/object_assets/hocap/{oid}/visual.obj",object_urdf=f"/producer/assets/object_assets/hocap/{oid}/object.urdf",
        mesh_radius_m=float(np.linalg.norm(mesh.vertices-hull.center_mass,axis=1).max()),arrays=file_pin(cache),support=file_pin(stage),
        asset_pins=[file_pin(p) for p in asset.iterdir()],physics=dict(mass_kg=mass,com_body_m=hull.center_mass.tolist(),inertia_body_kg_m2=inertia.tolist(),support_shape_center_m=center.tolist(),support_shape_quat_xyzw=q.tolist()),
        fixture="No-hand stability only; robot parked. Object motion from this HO-Cap recording; detached hand distances in source_selection.json.")
    manifest=work/"export.json";write(manifest,export);materialize(manifest)
    return work/"data.parquet"


if __name__=="__main__":
    wp.set_device("cpu");lock=json.loads((ROOT/"predictions_lock.json").read_bytes())
    assert sha(ROOT/"source_selection.json")==lock["source"] and sha(ROOT/"protocol.json")==lock["protocol"]
    cases=json.loads((ROOT/"source_selection.json").read_bytes())["cases"]
    for c,h in zip(cases,lock["predictions"],strict=True):
        f=ROOT/(c["object"]+"_prediction.json");assert sha(f)==h;pred=json.loads(f.read_bytes())
        pq=prepare(c,pred);res={}
        for phase,w in c["windows"].items():
            sim=passive(pq,np.array(pred["coeff"]),6,pose=np.array(w["pose"]),align=True,verify_support="box")
            assert sim["fixture"]["object_collision_count"]==len(pred["files"])
            res[phase]=dict(sim=sim,stable=max(sim["peak_rotation_deg"],sim["peak_drift_mm"])<=5,predicted=pred["windows"][phase]["stable"])
        write(ROOT/c["object"]/"replay.json",res);print(c["object"],[(p,x["stable"]) for p,x in res.items()],flush=True)

