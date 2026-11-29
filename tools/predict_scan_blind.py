"""Precommit all nearest-direction predictions before any FlashCHORD replay."""
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation as R
from stage_scan_blind import ROOT,DATA,fetch,CAMERAS
from select_scan_minimax import candidates,sample,model_for,sha,write
from screen_scan_coverage import rollout,RADII,N_DIRECTIONS
import compare_deodorant_depth_table as dt


def predict(case):
    oid=case["object"];dest=ROOT/oid;dest.mkdir(exist_ok=True)
    scan=DATA/"models"/oid/"cleaned_mesh_10000.obj"
    mesh=trimesh.load_mesh(scan,process=True);hull=mesh.convex_hull;poses=sample(hull,hull.center_mass)
    scores={};assets={}
    for kind,parts in candidates(mesh).items():
        path=dest/kind;path.mkdir(exist_ok=True);files=[]
        for i,part in enumerate(parts):
            f=path/f"p{i}.obj";part.export(f);files.append(f)
        model=model_for(files,hull);trials=np.array([rollout(model,r,hull.vertices) for r in poses])
        scores[kind]=float(trials[:,2:].max()/5);assets[kind]=files
    selected=min(scores,key=lambda k:(scores[k],len(assets[k])))
    model=model_for(assets[selected],hull)
    normals=[];metrics=[]
    for base in poses[::5]:
        offsets=[[0,0,0]]
        for radius in RADII:
            for j in range(N_DIRECTIONS):
                a=2*np.pi*j/N_DIRECTIONS;offsets.append([radius*np.cos(a),radius*np.sin(a),0])
        for offset in offsets:
            r=R.from_rotvec(np.deg2rad(offset))*base
            normals.append(r.inv().apply([0,0,-1]));metrics.append(rollout(model,r,hull.vertices))
    seq=case["sequence"];a,b=case["frames"];frames=[a,(a+b)//2,b]
    meta=yaml.safe_load((DATA/seq/"meta.yaml").read_bytes())
    fetch.get("calibration",[f"calibration/extrinsics/{meta['extrinsics']}",*[f"calibration/intrinsics/{c}.yaml" for c in CAMERAS]])
    for cam in CAMERAS:
        fetch.get(seq.split("/")[0],[f"{seq}/{cam}/depth_{i:06d}.png" for i in frames])
        fetch.get("labels",[f"{seq}/{cam}/label_{i:06d}.npz" for i in frames])
    with patch.object(dt,"DATA",DATA): plane,fits=dt.estimate(seq,frames)
    n=np.r_[-plane[:2],1.];n/=np.linalg.norm(n)
    predictions={}
    for phase,w in case["windows"].items():
        down=R.from_quat(w["pose"][3:]).inv().apply(-n);dots=np.array(normals)@down;i=int(np.argmax(dots))
        predictions[phase]=dict(direction_error_deg=float(np.rad2deg(np.arccos(np.clip(dots[i],-1,1)))),
              mm=metrics[i][0],deg=metrics[i][1],stable=bool(max(metrics[i][:2])<=5))
    return dict(object=oid,sequence=seq,scan_sha256=sha(scan),scores=scores,selected=selected,
                files={f.name:sha(f) for f in assets[selected]},coeff=plane.tolist(),fits=fits,poses=len(normals),windows=predictions)


if __name__=="__main__":
    fetch.DATA=DATA;fetch.configure()
    cases=json.loads((ROOT/"source_selection.json").read_bytes())["cases"];assert len(cases)==3
    protocol=json.loads((ROOT/"protocol.json").read_bytes())
    for k,v in protocol["hashes"].items():assert sha(Path("tools")/k)==v
    results=[]
    for case in cases:
        p=ROOT/(case["object"]+"_prediction.json")
        if not p.exists():write(p,predict(case))
        results.append(sha(p))
    write(ROOT/"predictions_lock.json",dict(predictions=results,protocol=sha(ROOT/"protocol.json"),source=sha(ROOT/"source_selection.json")))
