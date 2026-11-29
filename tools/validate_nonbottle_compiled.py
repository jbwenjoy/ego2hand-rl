"""Category-filtered blind test using the locked compiled-hull screening method."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,sys,shutil
from unittest.mock import patch
import numpy as np
import trimesh,yaml
from scipy.spatial.transform import Rotation
import validate_geometry_stress as prev
import validate_compiled_new_objects as driver
import stage_compiled_reserve as reserve
from select_scan_minimax import sha,sample,write
from stage_scan_blind import fetch,CAMERAS
from compare_deodorant_depth_table import estimate
import compare_deodorant_depth_table as dt

ROOT=Path("runs/nonbottle_compiled_blind_v1");DATA=ROOT/"source";OUT=ROOT/"compiled"
PRIOR=Path("runs/compiled_geometry_stress_v1")
ALLOW="G01_4 G02_2 G02_3 G04_1 G04_3 G04_4 G05_4 G06_4 G07_1 G07_4 G09_2 G11_3 G11_4 G15_4 G16_3 G18_3 G18_4 G19_2 G19_4 G20_4 G21_3 G22_3 G22_4".split()
read=driver.read
entries=[Path(p) for p in (ROOT/"inventory.txt").read_text(encoding="utf-8-sig").splitlines()]
caches=[PRIOR/"source",Path("runs/compiled_new_objects_v1/source"),*prev.cache]
for p in entries:
    if p.name=="poses_o.npy" and p.parents[2] not in caches:caches.append(p.parents[2])
raw_get=fetch.get

def get(key,names):
    names=list(names)
    for name in names:
        dst=DATA/name
        if dst.exists():continue
        for base in caches:
            src=base/name
            if src.is_file():
                dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst);break
    return raw_get(key,names)

def table(case):
    seq=case["sequence"];a,b=case["frames"];frames=[a,(a+b)//2,b]
    meta=yaml.safe_load((DATA/seq/"meta.yaml").read_bytes())
    get("calibration",[f"calibration/extrinsics/{meta['extrinsics']}",*[f"calibration/intrinsics/{c}.yaml" for c in CAMERAS]])
    for cam in CAMERAS:
        get(seq.split("/")[0],[f"{seq}/{cam}/depth_{i:06d}.png" for i in frames])
        get("labels",[f"{seq}/{cam}/label_{i:06d}.npz" for i in frames])
    with patch.object(dt,"DATA",DATA):estimate(seq,frames)

def intake():
    fetch.configure();fetch.DATA=DATA;reserve.get=get
    f=read(PRIOR/"frozen.json")
    used=set(f["excluded_assets"]);seq_used=set(f["excluded_recordings"])
    for p in entries:
        if p.name!="export.json" or ROOT in p.parents:continue
        try:d=read(p);oid=d["object_id"];seq=d["original_sequence"]
        except (KeyError,ValueError):continue
        if oid.startswith("G"):used.add(oid);seq_used.add(seq)
    catalog=read(Path("runs/sdk_hand12_data_audit_v1/report.json"))["sequences"]
    contract=dict(hashes=f["hashes"],excluded_assets=sorted(used),excluded_recordings=sorted(seq_used),
        candidates=sorted(set(ALLOW)-used),intake_code=sha(Path(__file__)),catalog="HO-Cap non-bottle utensils, toys, cans, cartons, shoes and handheld devices; source metadata checked before simulation.",
        geometry=f["geometry"],order="cached scans before uncached, within tier rank by median and minimum near-bottom area fraction; cached unused recordings first, then unused remote recordings. Distinct objects/recordings. Stop at three source and depth qualified.",
        source="unchanged long-window source eligibility and fixed two-camera depth preflight; no prediction outcomes for enrollment",
        screen="use frozen compiled-hull ring flow and unmodified 0.2 s 5mm / 5deg decision; lock all predictions before any training stepping")
    pf=ROOT/"frozen.json"
    if pf.exists():assert read(pf)==contract
    else:write(pf,contract)
    assert all(sha(Path(k))==v for k,v in contract["hashes"].items())
    existing={p.parent.name:p for p in entries if p.name=="cleaned_mesh_10000.obj" and ROOT not in p.parents}
    candidates=contract["candidates"]
    def scan(oid):
        path=existing.get(oid)
        if path is None:path,=get("models",[f"models/{oid}/cleaned_mesh_10000.obj"])
        mesh=trimesh.load_mesh(path,process=True);h=mesh.convex_hull
        ratios=[prev.footprint(mesh,r) for r in sample(h,h.center_mass)[::5]]
        return dict(object=oid,path=str(path),cached=oid in existing,median=float(np.median(ratios)),minimum=min(ratios),scan_sha=sha(path))
    rankfile=ROOT/"geometry_rank.json"
    if rankfile.exists():rank=read(rankfile)
    else:
        with ThreadPoolExecutor(4) as pool:rank=list(pool.map(scan,candidates))
        rank.sort(key=lambda x:(not x["cached"],x["median"],x["minimum"],x["object"]));write(rankfile,rank)
    local={p.parent.parent.name+"/"+p.parent.name for p in entries if p.name=="poses_o.npy"}
    statefile=ROOT/"source_progress.json";state=read(statefile) if statefile.exists() else dict(cases=[],audit=[])
    cases=state["cases"];audit=state["audit"];done={(a[0],a[1]) for a in audit}
    for cached in (True,False):
        for item in rank:
            if len(cases)>=3:break
            oid=item["object"]
            if item["minimum"]>.20 or any(c["object"]==oid for c in cases):continue
            mesh=trimesh.load_mesh(item["path"],process=True)
            for s in sorted(catalog,key=lambda d:d["sequence"]):
                seq=s["sequence"]
                if seq in seq_used or oid not in s["objects"] or (seq in local)!=cached or (seq,oid) in done or any(c["sequence"]==seq for c in cases):continue
                meta=yaml.safe_load(get(seq.split("/")[0],[seq+"/meta.yaml"])[0].read_bytes())
                poses=np.load(get("poses",[seq+"/poses_o.npy"])[0]);j=meta["object_ids"].index(oid)
                c=reserve.eligible(seq,oid,j,poses,mesh,meta["mano_sides"]);reason="no source window pair"
                if c:
                    frac={ph:prev.footprint(mesh,Rotation.from_quat(w["pose"][3:])) for ph,w in c["windows"].items()}
                    c["source_footprint_ratio"]=frac;reason="endpoint footprint above 30%"
                    if min(frac.values())<=.30:
                        try:table(c)
                        except ValueError as e:reason="depth preparation: "+str(e)
                        else:
                            reason="selected";cases.append(c)
                            dst=DATA/"models"/oid/"cleaned_mesh_10000.obj";dst.parent.mkdir(parents=True,exist_ok=True)
                            if not dst.exists():shutil.copyfile(item["path"],dst)
                            assert sha(dst)==item["scan_sha"]
                audit.append([seq,oid,reason]);done.add((seq,oid));write(statefile,state);print(audit[-1],flush=True)
                if reason=="selected":break
    assert len(cases)==3,"insufficient source-qualified recordings"
    write(ROOT/"source_selection.json",state)

if __name__=="__main__":
    driver.ROOT=ROOT;driver.DATA=DATA;driver.OUT=OUT
    if sys.argv[1]=="intake":intake()
    elif sys.argv[1]=="predict":fetch.get=get;driver.predict()
    elif sys.argv[1]=="replay":driver.replay()
