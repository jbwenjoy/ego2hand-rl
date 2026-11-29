"""Screen recorded hand/object relative motions and near-surface tool paths; retain visual evidence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
import trimesh
import yaml

from supermimic_research.ego.hand_frames import palm_frame
from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/multiskill_intake_v1"
PLAN=ROOT/"configs/multiskill_intake_v1.json"
DATA=ROOT/"runs/sdk_hand12_data_audit_v1"


def read(p):
    return json.loads(p.read_bytes())


def strip(paths,ids,title,dest):
    canvas=Image.new("RGB",(180*len(ids),126),"#14212a")
    draw=ImageDraw.Draw(canvas)
    for col,(path,frame) in enumerate(zip(paths,ids,strict=True)):
        with Image.open(path) as im:
            canvas.paste(im.convert("RGB").resize((180,101)),(col*180,23))
        draw.text((col*180+2,5),str(frame) if col else f"{title} {frame}",fill="white")
    canvas.save(dest,quality=90)


def regrasp():
    cfg=read(PLAN)["regrasp"]
    cohort=ROOT/"runs/sdk_shared_cohort_table_v2"
    rows=[]
    for folder in sorted(cohort.glob("*/*/reference.npz")):
        folder=folder.parent
        meta=read(folder/"source.json")
        seq,obj=meta["sequence"],meta["object_id"]
        staged=DATA/"staged"/folder.parent.name/folder.name
        with np.load(staged/"source_carton.npz") as a:
            frames=a["frames"];poses=a["world_from_carton"];hand=a["world_right_hand21"]
        with np.load(next(folder.rglob("reference_inputs.npz"))) as a:
            dist=a["tip_to_scan_m"].reshape(-1,5)
        palm=np.array([palm_frame(h[0],h[[5,9,13,17]]) for h in hand])
        relative=np.linalg.inv(palm)@poses
        rot=Rotation.from_matrix(relative[:,:3,:3])
        verts=trimesh.load_mesh(staged/"carton_collision.obj",process=False).vertices
        bottom=(poses[:,2,:3]@verts.T).min(axis=1)+poses[:,2,3]
        supported=bottom-np.median(bottom[:3])>cfg["min_bottom_clearance_m"]
        candidates=[]
        for width in cfg["windows_frames"]:
            for i in range(len(frames)-width+1):
                j=i+width-1
                if not supported[i:j+1].all():continue
                if (dist[i:j+1].min(axis=1)<=cfg["near_tip_m"]).mean()<cfg["minimum_hand_object_near_fraction"]:continue
                k=cfg["endpoint_frames"]
                before=np.median(dist[i:i+k],axis=0);after=np.median(dist[j-k+1:j+1],axis=0)
                arrive=np.flatnonzero((before>=cfg["far_tip_m"])&(after<=cfg["near_tip_m"]))
                depart=np.flatnonzero((after>=cfg["far_tip_m"])&(before<=cfg["near_tip_m"]))
                ang=float(np.rad2deg((rot[i].inv()*rot[j]).magnitude()))
                move=float(np.linalg.norm(relative[j,:3,3]-relative[i,:3,3]))
                if not len(arrive) or not len(depart):continue
                if ang<cfg["relative_rotation_deg"] and move<cfg["relative_translation_m"]:continue
                candidates.append(dict(first=int(frames[i]),last=int(frames[j]),arrival=arrive.tolist(),departure=depart.tolist(),
                                       palm_relative_rotation_deg=ang,palm_relative_translation_mm=1000*move))
        row=dict(sequence=seq,object=obj,overlapping_windows=len(candidates))
        if candidates:
            best=max(candidates,key=lambda c:c["palm_relative_rotation_deg"])
            ids=np.linspace(best["first"],best["last"],7).round().astype(int)
            rgb=DATA/"source"/seq/"hololens_kv5h72"
            preview=OUT/f"regrasp_{folder.name}.jpg"
            strip([rgb/f"color_{i:06}.jpg" for i in ids],ids,obj,preview)
            row.update(candidate=best,preview=file_pin(preview))
        rows.append(row)
    write_json(OUT/"regrasp.json",dict(protocol=file_pin(PLAN),rows=rows))
    print([(r["sequence"],r["overlapping_windows"]) for r in rows],flush=True)


def wiping():
    sys.path.insert(0,str(ROOT/"runs/hocap_supplementary_reservation_v1"))
    import fetch
    fetch.DATA=OUT/"source"
    fetch.configure()
    # The public Box file ID is unchanged; all members are checked against the cached original ZIP index.
    fetch.rr.get_url=lambda key:f"https://app.box.com/shared/static/{fetch.rr.ids[key]}.zip"
    cfg=read(PLAN)["wiping"]
    scenes=read(DATA/"report.json")["sequences"]
    def inspect(s):
        seq=s["sequence"];sub=seq.split("/")[0]
        obj,=set(s["objects"])&set(cfg["review_tools"])
        raw,=fetch.get("poses",[seq+"/poses_o.npy"])
        model,=fetch.get("models",[f"models/{obj}/cleaned_mesh_10000.obj"])
        pose=np.load(raw)[s["objects"].index(obj)]
        verts=trimesh.load_mesh(model,process=False).convex_hull.vertices
        bottom=(Rotation.from_quat(pose[:,:4]).as_matrix()[:,2,:]@verts.T).min(axis=1)+pose[:,6]
        # A low-percentile support-height estimate is used only to propose RGB windows.
        threshold=np.quantile(bottom,.05)+cfg["near_support_band_m"]
        xy=pose[:,4:6];width=cfg["window_frames"];choices=[]
        for i in range(0,len(pose)-width+1,3):
            near=float((bottom[i:i+width]<=threshold).mean())
            path=float(np.linalg.norm(np.diff(xy[i:i+width],axis=0),axis=1).sum())
            if near>=cfg["minimum_near_fraction"] and path>=cfg["minimum_tangential_path_m"]:
                choices.append(dict(first=i,last=i+width-1,path_m=path,near_fraction=near))
        top=[]
        for w in sorted(choices,key=lambda v:-v["path_m"]):
            if all(abs(w["first"]-u["first"])>=width for u in top):top.append(w)
            if len(top)==3:break
        # Always inspect the highest-motion segment as context even if no near-plane segment qualifies.
        travel=np.linalg.norm(np.diff(pose[:,4:],axis=0),axis=1)
        maxi=int(np.argmax(np.convolve(travel,np.ones(width-1),mode="valid")))
        overview={"first":maxi,"last":maxi+width-1,"screen":"high_motion_context"}
        serial=yaml.safe_load(fetch.get(sub,[seq+"/meta.yaml"])[0].read_bytes())["hololens"]["serial"]
        for ix,w in enumerate([*top,overview]):
            ids=np.linspace(w["first"],w["last"],7).round().astype(int)
            paths=fetch.get(sub,[f"{seq}/{serial}/color_{v:06}.jpg" for v in ids])
            p=OUT/f"tool_{obj}_{seq.replace('/','_')}_{ix}.jpg"
            strip(paths,ids,obj,p)
            w["preview"]=file_pin(p)
        return dict(sequence=seq,object=obj,raw_pose=file_pin(raw),mesh=file_pin(model),overlapping_windows=len(choices),selected=top,overview=overview)
    targets=[s for s in scenes if s["task"]==3 and s["sides"]==["right"] and set(s["objects"])&set(cfg["review_tools"])]
    with ThreadPoolExecutor(3) as pool: rows=list(pool.map(inspect,targets))
    write_json(OUT/"tool_windows.json",dict(protocol=file_pin(PLAN),rows=rows))
    print([(r["sequence"],r["object"],r["overlapping_windows"]) for r in rows],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["regrasp","wiping"])
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    (regrasp if args.mode=="regrasp" else wiping)()
