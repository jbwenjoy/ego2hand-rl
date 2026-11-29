"""Blind three-object validation of the frozen ring screen. Source-only intake."""
from pathlib import Path
import json,sys
import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation as R
from select_scan_minimax import sha,write
from choose_hocap_source_window import candidate_bounds
from supermimic_research.assets.proximity import SurfaceQuery
from compare_deodorant_depth_table import CAMERAS
sys.path.insert(0,str(Path("runs/hocap_supplementary_reservation_v1").resolve()))
import fetch

ROOT=Path("runs/scan_ring_blind_v1")
DATA=ROOT/"source"
SEQUENCES=["subject_7/20231022_193506","subject_1/20231025_165502","subject_1/20231025_165807","subject_2/20231022_201942","subject_7/20231023_162803"]
EXCLUDE="G19_3 G04_2 G15_2 G10_3 G16_4 G20_1 G05_2 G22_1 G11_1 G10_1 G16_1 G21_4 G09_1 G06_1 G07_2 G21_2 G05_3".split()
def intake():
    ROOT.mkdir(parents=True,exist_ok=True)
    protocol=dict(sequences=SEQUENCES,exclude=EXCLUDE,source_rule="first qualifying novel object by ID in each distinct unused recording, stop at 3; isolated pick/place, >=100mm displacement, >=8 frames within 10mm; nearest 7-frame pre/post source windows detached >=30mm and peak <=5mm/5deg",
        select="frozen minimax asset selection using original 5 poses per face",screen="fixed 1,2,4,6 degree radii, eight directions plus center; nearest support direction, 240 substep peaks, fail if mm or degrees >5",
        hashes={k:sha(Path("tools")/k) for k in ("select_scan_minimax.py","screen_scan_coverage.py","compare_deodorant_depth_table.py")})
    pf=ROOT/"protocol.json"
    if pf.exists():assert json.loads(pf.read_bytes())==protocol
    else:write(pf,protocol)
    fetch.DATA=DATA;fetch.configure()
    cases=[];audit=[]
    for seq in SEQUENCES:
        end=seq.split("/")[0]
        meta=yaml.safe_load(fetch.get(end,[seq+"/meta.yaml"])[0].read_bytes())
        poses=np.load(fetch.get("poses",[seq+"/poses_o.npy"])[0])
        for j,oid in enumerate(meta["object_ids"]):
            if oid in EXCLUDE or oid in [c["object"] for c in cases]:continue
            meshpath,=fetch.get("models",[f"models/{oid}/cleaned_mesh_10000.obj"])
            mesh=trimesh.load_mesh(meshpath,process=True)
            bound,reason=candidate_bounds(poses,j,mesh.convex_hull.vertices)
            if not bound:audit.append([seq,oid,reason]);continue
            lo,hi=bound["probe_first"],bound["probe_last"]
            paths=fetch.get("labels",[f"{seq}/{CAMERAS[0]}/label_{i:06d}.npz" for i in range(lo,hi+1)])
            tips=[]
            for path in paths:
                with np.load(path) as a:
                    hand=a["hand_joints_3d"]
                    active=[h for h in hand if np.isfinite(h).all() and np.all(h[:,2]>0)]
                    if len(active)!=1:tips.append(np.full((5,3),np.nan));continue
                    obj=a["obj_poses"][j]
                    tips.append((active[0][[4,8,12,16,20]]-obj[:3,3])@obj[:3,:3])
            tips=np.array(tips); valid=np.isfinite(tips).all(axis=(1,2));dist=np.full(len(tips),np.nan)
            if valid.any():dist[valid]=SurfaceQuery(mesh.vertices,mesh.faces).nearest(tips[valid].reshape(-1,3))[1].reshape(-1,5).min(axis=1)*1000
            def window(i):
                r=R.from_quat(poses[j,i:i+7,:4]);pos=poses[j,i:i+7,4:];ds=dist[i-lo:i-lo+7]
                mm=float(1000*np.linalg.norm(pos-pos[0],axis=1).max());deg=float(np.rad2deg((r[0].inv()*r).magnitude()).max())
                if len(ds)==7 and np.isfinite(ds).all() and ds.min()>=30 and mm<=5 and deg<=5:
                    return dict(first=i,last=i+6,mm=mm,deg=deg,tip_mm=float(ds.min()),pose=np.r_[pos[0],poses[j,i,:4]].tolist())
            before=next((w for i in range(bound["lift_frame"]-7,lo-1,-1) if (w:=window(i))),None)
            after=next((w for i in range(bound["placement_frame"],hi-5) if (w:=window(i))),None)
            if not before or not after:audit.append([seq,oid,"no detached stationary pair"]);continue
            sl=slice(before["first"],after["last"]+1);move=np.linalg.norm(poses[:,sl,4:]-poses[:,before["first"]:before["first"]+1,4:],axis=-1).max(axis=1)
            if move[j]<.1 or np.delete(move,j).max()>.025 or sum(dist[before["first"]-lo:after["last"]-lo+1]<=10)<8:
                audit.append([seq,oid,"source isolation or engagement"]);continue
            cases.append(dict(sequence=seq,object=oid,index=j,side=meta["mano_sides"],windows=dict(before=before,after=after),frames=[before["first"],after["last"]]))
            print(cases[-1],flush=True);break
        write(ROOT/"source_selection.json",dict(cases=cases,excluded=audit))
        if len(cases)==3:break
    assert len(cases)==3


if __name__=="__main__":intake()
