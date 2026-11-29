"""Precommit band decisions and exact-pose checks before any new training-backend scoring."""
import sys,json,shutil,time
from pathlib import Path
from collections import defaultdict
from unittest.mock import patch
import numpy as np
import trimesh,yaml,mujoco,warp as wp
import validate_nonbottle_compiled as prior
import validate_compiled_new_objects as driver
import stage_compiled_reserve as reserve
from select_scan_minimax import sha,write
from stage_scan_blind import fetch
from match_cards_backends import compile_table
from scipy.spatial.transform import Rotation as R

ROOT=Path("runs/critical_pose_blind_v1");DATA=ROOT/"source";OUT=ROOT/"compiled"
read=driver.read
entries=[Path(p) for p in (ROOT/"inventory.txt").read_text(encoding="utf-8-sig").splitlines()]
cache=[Path("runs/nonbottle_compiled_blind_v1/source"),*prior.caches]
for p in entries:
    if p.name=="poses_o.npy" and p.parents[2] not in cache:cache.append(p.parents[2])
prior.caches=cache;prior.DATA=DATA
get=prior.get

def intake():
    fetch.configure();fetch.DATA=DATA;reserve.get=get
    used=set(read(Path("runs/nonbottle_compiled_blind_v1/frozen.json"))["excluded_assets"]);spans=defaultdict(list)
    meshes={}
    for p in entries:
        if ROOT in p.parents:continue
        if p.name=="cleaned_mesh_10000.obj":meshes.setdefault(p.parent.name,p)
        if p.name=="export.json":
            try:d=read(p);oid=d["object_id"];seq=d["original_sequence"];a,b=d["frame_range"]
            except (KeyError,ValueError):continue
            if oid.startswith("G"):used.add(oid);spans[seq].append((a,b))
    available=sorted(set(meshes)-used)
    # Existing object and source metadata are allowed; no simulated outcome allowed for new objects.
    catalog=read(Path("runs/sdk_hand12_data_audit_v1/report.json"))["sequences"]
    local={p.parent.parent.name+"/"+p.parent.name for p in entries if p.name=="poses_o.npy"}
    # Prefer a new non-bottle asset with an already documented unused source segment before the remaining inventory.
    known=["G22_4"]
    order=sorted(available,key=lambda o:(o not in known,o not in prior.ALLOW,o))
    contract=dict(band_sha=sha(ROOT/"band_lock.json"),hashes=read(Path("runs/nonbottle_compiled_blind_v1/frozen.json"))["hashes"],
        excluded_assets=sorted(used),candidate_order=order,enroll="First four source-qualified new object IDs in distinct recording/actions; local source archives before remote. Where a recording was used for another object, require strictly disjoint windows. No prediction-based stopping. Single rigid scan, zero hand contacts.",
        windows="Source-only long-window eligibility, two calibrated views, same detector and material assumptions. Lock all first-stage and triggered second-stage decisions before any training-side rollout.",
        cost="Time the conditional exact-pose path incl geometry read, native model compilation, 240 substeps and decision; report actual conditional cost, warm model time, all-window counterfactual measured only after scoring.")
    fp=ROOT/"frozen.json"
    if fp.exists():assert read(fp)==contract
    else:write(fp,contract)
    assert all(sha(Path(p))==h for p,h in contract["hashes"].items())
    progress=ROOT/"source_progress.json";state=read(progress) if progress.exists() else dict(cases=[],audit=[])
    cases=state["cases"];audit=state["audit"];done={(a[0],a[1]) for a in audit}
    for cached in (True,False):
        for oid in order:
            if len(cases)>=4:break
            if oid in [c["object"] for c in cases]:continue
            mesh=trimesh.load_mesh(meshes[oid],process=True)
            for s in sorted(catalog,key=lambda s:(s["task"]!=1,s["sequence"])):
                seq=s["sequence"]
                if (seq in local)!=cached or oid not in s["objects"] or (seq,oid) in done or any(c["sequence"]==seq for c in cases):continue
                meta=yaml.safe_load(get(seq.split("/")[0],[seq+"/meta.yaml"])[0].read_bytes())
                poses=np.load(get("poses",[seq+"/poses_o.npy"])[0]);j=meta["object_ids"].index(oid)
                c=reserve.eligible(seq,oid,j,poses,mesh,meta["mano_sides"]);reason="no qualifying source pair"
                if c:
                    a,b=c["frames"]
                    if any(a<=y and b>=x for x,y in spans[seq]):reason="overlap earlier sampled action"
                    else:
                        try:prior.table(c)
                        except ValueError as e:reason="depth preflight: "+str(e)
                        else:
                            dst=DATA/"models"/oid/"cleaned_mesh_10000.obj";dst.parent.mkdir(parents=True,exist_ok=True)
                            if not dst.exists():shutil.copyfile(meshes[oid],dst)
                            c["earlier_recording_segments"]=sorted(set(spans[seq]));cases.append(c);reason="selected"
                audit.append([seq,oid,reason]);done.add((seq,oid));write(progress,state);print(audit[-1],flush=True)
                if reason=="selected":break
        if len(cases)>=4:break
    assert len(cases)==4
    write(ROOT/"source_selection.json",state)


def exact(m,p):
    start=time.perf_counter()
    d=mujoco.MjData(m);d.qpos[:]=p[[0,1,2,6,3,4,5]];mujoco.mj_forward(m,d)
    states=np.empty((240,7))
    for i in range(240):mujoco.mj_step(m,d);states[i]=d.qpos
    mm=float(np.linalg.norm(states[:,:3]-p[:3],axis=1).max()*1000)
    deg=float(np.rad2deg((R.from_quat(p[3:]).inv()*R.from_quat(states[:,[4,5,6,3]])).magnitude()).max())
    return dict(mm=mm,deg=deg,stable=max(mm,deg)<=5,run_seconds=time.perf_counter()-start)


def load_model(c,forecast):
    oid=c["object"];folder=OUT/oid;meta=read(ROOT/(oid+"_prediction.json"))
    files=[folder/k for k in forecast["files"]]
    assert all(sha(p)==forecast["files"][p.name] for p in files)
    hull=trimesh.load_mesh(DATA/"models"/oid/"cleaned_mesh_10000.obj",process=True).convex_hull
    return compile_table(files,hull,np.array(meta["coeff"]))


def corrected_pose(c,phase,guess):
    p=np.array(c["windows"][phase]["pose"]);p[2]+=guess["reset_dz_mm"]/1000
    return p.astype(np.float32).astype(float)


def predict():
    import predict_scan_blind as raw,replay_scan_blind as build,recheck_compiled_ring as screen
    contract=read(ROOT/"frozen.json");assert sha(ROOT/"band_lock.json")==contract["band_sha"]
    assert all(sha(Path(p))==v for p,v in contract["hashes"].items())
    wp.set_device("cpu");fetch.configure();fetch.DATA=DATA;fetch.get=get
    for m in [raw,build,screen]:m.DATA=DATA;m.ROOT=ROOT
    screen.OUT=OUT
    cases=read(ROOT/"source_selection.json")["cases"];assert len(cases)==len({c["object"] for c in cases})==4
    locks={};final={};band=read(ROOT/"band_lock.json")
    for c in cases:
        oid=c["object"];assert oid not in contract["excluded_assets"]
        pf=ROOT/(oid+"_prediction.json")
        if not pf.exists():write(pf,raw.predict(c))
        build.prepare(c,read(pf));ts=time.perf_counter();screen.prepare(c);screen_s=time.perf_counter()-ts
        p=OUT/oid/"prediction.json";forecast=read(p);locks[oid]=sha(p)
        decision={};model=None;compile_s=0.
        start=time.perf_counter()
        for ph,g in forecast["windows"].items():
            trigger=g["stable"] and (g["mm"]>=5-band["width_mm"] or g["deg"]>=5-band["width_deg"])
            e=None
            if trigger:
                if model is None:
                    t=time.perf_counter();model=load_model(c,forecast);compile_s=time.perf_counter()-t
                e=exact(model,corrected_pose(c,ph,g))
            decision[ph]=dict(trigger=trigger,initial=g["stable"],final=e["stable"] if trigger else g["stable"],exact=e)
        conditional_s=time.perf_counter()-start
        q=OUT/oid/"decision.json";write(q,dict(windows=decision,conditional_seconds=conditional_s,compile_seconds=compile_s,screen_prepare_seconds=screen_s));final[oid]=sha(q)
        print("committed",oid,flush=True)
    write(ROOT/"predictions_lock.json",dict(files=locks,final=final,protocol=sha(ROOT/"frozen.json"),source=sha(ROOT/"source_selection.json")))


def replay():
    lock=read(ROOT/"predictions_lock.json")
    assert all(sha(OUT/o/"decision.json")==h for o,h in lock["final"].items())
    driver.ROOT=ROOT;driver.OUT=OUT;driver.DATA=DATA;driver.replay()
    cost=[]
    for c in read(ROOT/"source_selection.json")["cases"]:
        oid=c["object"];f=read(OUT/oid/"prediction.json")
        t=time.perf_counter();m=load_model(c,f);setup=time.perf_counter()-t
        rows={ph:exact(m,corrected_pose(c,ph,g)) for ph,g in f["windows"].items()}
        cost.append(dict(object=oid,setup_seconds=setup,windows=rows))
    write(ROOT/"posthoc_all.json",cost)


if __name__=="__main__":{"intake":intake,"predict":predict,"replay":replay}[sys.argv[1]]()
