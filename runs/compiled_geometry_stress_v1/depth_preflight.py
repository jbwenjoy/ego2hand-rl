import json, shutil, sys
from pathlib import Path
sys.path.insert(0,"tools")
from validate_geometry_stress import *
from unittest.mock import patch
import compare_deodorant_depth_table as dt
from compare_deodorant_depth_table import CAMERAS

def plane(case):
    seq=case["sequence"];a,b=case["frames"];frames=[a,(a+b)//2,b];meta=yaml.safe_load((DATA/seq/"meta.yaml").read_bytes())
    get("calibration",[f"calibration/extrinsics/{meta['extrinsics']}",*[f"calibration/intrinsics/{c}.yaml" for c in CAMERAS]])
    for cam in CAMERAS:
        get(seq.split("/")[0],[f"{seq}/{cam}/depth_{i:06d}.png" for i in frames])
        get("labels",[f"{seq}/{cam}/label_{i:06d}.npz" for i in frames])
    with patch.object(dt,"DATA",DATA):
        try:dt.estimate(seq,frames)
        except ValueError as e:
            if "samples" in str(e) or "spatial support" in str(e):
                return str(e)
            raise
    return None

def recover():
    fetch.configure();fetch.DATA=DATA;reserve.get=get
    src,ranked,geom,used=register()
    original=ROOT/"source_selection_initial.json"
    if not original.exists():shutil.copyfile(ROOT/"source_selection.json",original)
    original=read(original)
    statefile=ROOT/"depth_preflight.json"
    state=read(statefile) if statefile.exists() else dict(cases=[],audit=[])
    cases=state["cases"];audit=state["audit"]
    done={(s,o) for s,o,r in original["audit"] if r!="selected"}|{(s,o) for s,o,r in audit}
    def check(c):
        error=plane(c)
        if error:audit.append([c["sequence"],c["object"],"table calibration: "+error])
        else:
            cases.append(c);audit.append([c["sequence"],c["object"],"qualified and depth verified"])
        write(statefile,state);print(audit[-1],flush=True)
    for c in original["cases"]:
        if (c["sequence"],c["object"]) not in done:check(c)
    cached={p.parent.parent.name+"/"+p.parent.name for p in entries if p.name=="poses_o.npy"}
    for local in (True,False):
        for item in ranked:
            if len(cases)==3:break
            oid=item["object"]
            if any(c["object"]==oid for c in cases):continue
            mesh=trimesh.load_mesh(geom[oid],process=True)
            for s in sorted(src,key=lambda x:x["sequence"]):
                seq=s["sequence"];pair=(seq,oid)
                if oid not in s["objects"] or (seq in cached)!=local or seq in used or pair in done or any((x[0],x[1])==pair for x in audit) or any(c["sequence"]==seq for c in cases):continue
                meta=yaml.safe_load(get(seq.split("/")[0],[seq+"/meta.yaml"])[0].read_bytes())
                poses=np.load(get("poses",[seq+"/poses_o.npy"])[0]);j=meta["object_ids"].index(oid)
                c=reserve.eligible(seq,oid,j,poses,mesh,meta["mano_sides"])
                if c:
                    frac={ph:footprint(mesh,Rotation.from_quat(w["pose"][3:])) for ph,w in c["windows"].items()}
                    if min(frac.values())<=.30:
                        c["source_footprint_ratio"]=frac
                        dest=DATA/"models"/oid/"cleaned_mesh_10000.obj";dest.parent.mkdir(parents=True,exist_ok=True)
                        if not dest.exists():shutil.copyfile(geom[oid],dest)
                        check(c)
                        if c in cases:break
                        continue
                audit.append([seq,oid,"no source and geometry qualifying pair"]);write(statefile,state);print(audit[-1],flush=True)
    assert len(cases)==3
    write(ROOT/"source_selection.json",dict(cases=cases,initial_source_audit=original["audit"],depth_and_reserve_audit=audit))

recover()
