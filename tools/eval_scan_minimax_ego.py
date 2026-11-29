"""Paired evaluation on Ego endpoints after hashing both object asset selections."""
import json
import shutil
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation
from compare_deodorant_depth_table import estimate, depth_scene, passive, CAMERAS, DATA, RUNS
from fetch_heldout_depth_frames import fetch_window
from select_scan_minimax import ROOT, sha, write, OBJECTS


def evaluate(folder,source):
    oid=source["object_id"]; out=ROOT/"ego"/folder.name;out.mkdir(parents=True,exist_ok=True)
    fetch_window(source,{"depth_camera_serials":CAMERAS},DATA,RUNS/"ego_retarget_goal_review_v1/hocap",
                 RUNS/"phase2_source_selection_v1/archive_urls.yaml",out/"intake.json",True)
    first,last=source["frames"]
    plane,fits=estimate(source["sequence"],[first,(first+last)//2,last])
    parquet,=folder.rglob("data.parquet")
    variants={m:depth_scene(parquet,plane,out/m/"flash") for m in ("baseline","selected")}
    choice=json.loads((ROOT/oid/"selection.json").read_bytes());best=choice["selected"]
    path,=(out/"selected").rglob("object.urdf");xml=ET.parse(path);link=xml.find("link")
    old=link.find("collision");link.remove(old)
    for name,digest in choice["scores"][best]["hashes"].items():
        dest=path.parent/name
        shutil.copyfile(ROOT/oid/best/name,dest)
        assert sha(dest)==digest
        part=deepcopy(old);part.find("geometry/mesh").set("filename",name);link.append(part)
    xml.write(path)
    a=np.load(parquet.with_name("reference_inputs.npz"));pos=a["object_body_position"][:,0]
    quat=a["object_body_wxyz"][:,0,[1,2,3,0]];dist=a["tip_to_scan_m"].reshape(len(pos),-1).min(1)*1000
    result=dict(object=oid,sequence=source["sequence"],coeff=plane.tolist(),fits=fits,asset=best,windows={})
    for phase in ("before","after"):
        for length in range(6,2,-1):
            i=0 if phase=="before" else len(pos)-length-1
            win=slice(i,i+length+1);r=Rotation.from_quat(quat[win])
            mm=np.linalg.norm(pos[win]-pos[i],axis=1).max()*1000
            deg=np.rad2deg((r[0].inv()*r).magnitude()).max()
            if mm<=5 and deg<=5 and min(dist[win])>=30:break
        else:
            result["windows"][phase]=dict(eligible=False);continue
        pose=np.r_[pos[i],quat[i]]
        row=dict(eligible=True,source_frames=a["frames"][win][[0,-1]].tolist(),source_mm=mm,source_deg=deg,min_tip_mm=min(dist[win]))
        for mode,path in variants.items():
            sim=passive(path,plane,6,pose=pose,align=mode=="baseline",dz=row.get("baseline",{}).get("reset_dz_mm",0)/1000,verify_support="box")
            sim["pass"]=sim["peak_rotation_deg"]<=5 and sim["peak_drift_mm"]<=5
            row[mode]=sim
        for key in ("friction","solref","solimp","mass","inertia","dt"):
            np.testing.assert_allclose(row["selected"]["fixture"][key],row["baseline"]["fixture"][key])
        assert row["selected"]["fixture"]["object_collision_count"]==choice["scores"][best]["parts"]
        result["windows"][phase]=row
    write(out/"result.json",result)
    print(oid,[(k,v.get("selected",{}).get("pass")) for k,v in result["windows"].items()],flush=True)


if __name__=="__main__":
    wp.set_device("cpu")
    lock={oid:sha(ROOT/oid/"selection.json") for oid in OBJECTS}
    path=ROOT/"locked_assets.json"
    if path.exists(): assert lock==json.loads(path.read_bytes())
    else:write(path,lock)
    for folder in sorted((RUNS/"sdk_shared_cohort_table_v2/heldout").iterdir()):
        source=json.loads((folder/"source.json").read_bytes())
        if source["object_id"] in OBJECTS[1:]: evaluate(folder,source)
