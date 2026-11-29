"""Geometry-enriched source cohort, evaluated with the frozen compiled-hull screen."""
import json,shutil,sys
from pathlib import Path
import numpy as np
import trimesh
import yaml
from scipy.spatial import ConvexHull,QhullError
from scipy.spatial.transform import Rotation
import stage_compiled_reserve as reserve
import validate_compiled_new_objects as driver
from select_scan_minimax import sample,sha,write
from stage_scan_blind import fetch

ROOT=Path("runs/compiled_geometry_stress_v1");DATA=ROOT/"source";OUT=ROOT/"compiled"
OLD=Path("runs/compiled_new_objects_v1")
read=driver.read
entries=[Path(x) for x in (ROOT/"inventory.txt").read_text(encoding="utf-8-sig").splitlines()]
cache=[OLD/"source",driver.CACHED,driver.PREVIOUS/"source",Path("runs/sdk_hand12_data_audit_v1/source")]
for p in entries:
    if p.name=="poses_o.npy" and p.parents[2] not in cache:cache.append(p.parents[2])
baseget=fetch.get
def get(key,names):
    names=list(names)
    for name in names:
        dest=DATA/name
        if dest.exists():continue
        for base in cache:
            src=base/name
            if src.is_file():
                dest.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(src,dest);break
    return baseget(key,names)


def footprint(mesh,r):
    cloud=r.apply(mesh.vertices)
    near=cloud[cloud[:,2]<=cloud[:,2].min()+.001]
    def area(points):
        try:return ConvexHull(points[:,:2]).volume
        except (QhullError,ValueError):return 0.
    return float(area(near)/area(cloud))


def register():
    old=read(OLD/"frozen.json")
    exclude=set(old["excluded_assets"]);used_seq=set(old["excluded_recordings"])
    for p in entries:
        if p.name!="export.json":continue
        try:d=read(p);oid=d["object_id"];seq=d["original_sequence"]
        except (KeyError,ValueError):continue
        if oid.startswith("G"):exclude.add(oid);used_seq.add(seq)
    src=read(Path("runs/sdk_hand12_data_audit_v1/report.json"))["sequences"]
    geom={}
    for p in entries:
        if p.name=="cleaned_mesh_10000.obj" and p.parent.name not in exclude:geom.setdefault(p.parent.name,p)
    rules=dict(excluded_assets=sorted(exclude),excluded_recordings=sorted(used_seq),hashes=old["hashes"],
        candidate_scans={k:str(v) for k,v in sorted(geom.items())},
        geometry="At each distinct feasible hull support normal compute planar area of convex envelope of scan vertices within 1mm of the lowest point / full projected silhouette. Select models whose minimum ratio <=0.20 and rank ascending by median then minimum ratio. At least one of two source endpoints must have ratio <=0.30 (world Z).",
        order="first eligible distinct object and distinct recording in scan rank order; local unused recordings before remote unused recordings within each rank; one pass over all ranked objects with locally available poses first, then remaining recordings. Stop at 3; no simulator output in cohort selection.",
        source="stage_compiled_reserve.eligible; 7 detached stationary frames before/after, both hands if present, isolated lift and place",
        acceptance="unchanged 1,2,4,6 degrees x 8; shared compiled collision graph, 5mm and 5deg in 0.2s; count false admits; analyze denominator actual unstable and predicted admits separately",
        selection_script=sha(Path(__file__)),source_helper=sha(Path("tools/stage_compiled_reserve.py")))
    p=ROOT/"frozen.json"
    if p.exists():assert read(p)==rules
    else:write(p,rules)
    assert all(sha(Path(p))==h for p,h in rules["hashes"].items())
    ranked=[]
    for oid,path in sorted(geom.items()):
        mesh=trimesh.load_mesh(path,process=True);h=mesh.convex_hull
        fractions=[footprint(mesh,r) for r in sample(h,h.center_mass)[::5]]
        if min(fractions)<=.20:ranked.append(dict(object=oid,min=min(fractions),median=float(np.median(fractions)),ratios=fractions))
    ranked.sort(key=lambda d:(d["median"],d["min"],d["object"]))
    write(ROOT/"geometry_rank.json",ranked)
    return src,ranked,geom,used_seq


def intake():
    src,ranked,geom,used=register()
    fetch.configure();fetch.DATA=DATA;reserve.get=get
    cached={p.parent.parent.name+"/"+p.parent.name for p in entries if p.name=="poses_o.npy"}
    selection=ROOT/"intake_progress.json"
    state=read(selection) if selection.exists() else dict(cases=[],audit=[])
    cases=state["cases"];audit=state["audit"];done={(x[0],x[1]) for x in audit}
    for local in (True,False):
        for item in ranked:
            oid=item["object"]
            if any(c["object"]==oid for c in cases):continue
            mesh=trimesh.load_mesh(geom[oid],process=True)
            for s in sorted(src,key=lambda x:x["sequence"]):
                seq=s["sequence"]
                if oid not in s["objects"] or (seq in cached)!=local or seq in used or (seq,oid) in done or any(c["sequence"]==seq for c in cases):continue
                meta=yaml.safe_load(get(seq.split("/")[0],[seq+"/meta.yaml"])[0].read_bytes())
                poses=np.load(get("poses",[seq+"/poses_o.npy"])[0]);j=meta["object_ids"].index(oid)
                c=reserve.eligible(seq,oid,j,poses,mesh,meta["mano_sides"])
                reason="no qualifying source lift and detached pair"
                if c:
                    frac={ph:footprint(mesh,Rotation.from_quat(w["pose"][3:])) for ph,w in c["windows"].items()}
                    c["source_footprint_ratio"]=frac
                    if min(frac.values())<=.30:
                        cases.append(c);reason="selected"
                        meshpath=DATA/"models"/oid/"cleaned_mesh_10000.obj";meshpath.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(geom[oid],meshpath)
                    else:reason="source endpoints both above footprint cutoff"
                audit.append((seq,oid,reason));write(selection,state)
                print(seq,oid,reason,flush=True)
                if reason=="selected":break
            if len(cases)>=3:break
        if len(cases)>=3:break
    assert len(cases)==3
    write(ROOT/"source_selection.json",state)


def main():
    driver.ROOT=ROOT;driver.DATA=DATA;driver.OUT=OUT
    if sys.argv[1]=="intake":intake()
    elif sys.argv[1]=="predict":
        fetch.get=get;driver.predict()
    elif sys.argv[1]=="replay":driver.replay()

if __name__=="__main__":main()
