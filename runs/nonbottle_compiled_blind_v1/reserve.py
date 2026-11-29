"""Source-only reserve: new nonoverlapping actions with different objects in earlier recordings."""
from pathlib import Path
import sys
sys.path.insert(0,"tools")
from validate_nonbottle_compiled import *
from select_scan_minimax import write,sha

def intervals():
    spans={}
    for p in entries:
        if p.name!="export.json" or ROOT in p.parents:continue
        try:d=read(p);seq=d["original_sequence"];r=d["frame_range"]
        except (KeyError,ValueError):continue
        spans.setdefault(seq,set()).add(tuple(r))
    return spans


def intake_reserve():
    fetch.configure();fetch.DATA=DATA;reserve.get=get
    contract=read(ROOT/"frozen.json"); span=intervals()
    candidates=read(ROOT/"geometry_rank.json");catalog=read(Path("runs/sdk_hand12_data_audit_v1/report.json"))["sequences"]
    statefile=ROOT/"reserve_source_progress.json";state=read(statefile) if statefile.exists() else dict(cases=[],audit=[])
    cases=state["cases"];audit=state["audit"]
    known={c["object"] for c in read(ROOT/"source_progress.json")["cases"]}
    for g in candidates:
        if len(cases)>=3:break
        oid=g["object"]
        if g["minimum"]>.20 or oid in known or oid in [c["object"] for c in cases]:continue
        mesh=trimesh.load_mesh(g["path"],process=True)
        for s in sorted(catalog,key=lambda x:(x["task"]!=1,x["sequence"])):
            seq=s["sequence"]
            if seq not in contract["excluded_recordings"] or seq not in span or oid not in s["objects"] or [seq,oid] in [x[:2] for x in audit] or seq in [c["sequence"] for c in cases]:continue
            meta=yaml.safe_load(get(seq.split("/")[0],[seq+"/meta.yaml"])[0].read_bytes())
            poses=np.load(get("poses",[seq+"/poses_o.npy"])[0]);j=meta["object_ids"].index(oid)
            c=reserve.eligible(seq,oid,j,poses,mesh,meta["mano_sides"]);reason="no source pair"
            if c:
                a,b=c["frames"];frac={ph:prev.footprint(mesh,Rotation.from_quat(w["pose"][3:])) for ph,w in c["windows"].items()}
                c["source_footprint_ratio"]=frac;c["prior_intervals_in_recording"]=sorted(span[seq])
                if any(a<=y and b>=x for x,y in span[seq]):reason="overlaps prior action"
                elif min(frac.values())>.30:reason="endpoint near-base area too large"
                else:
                    try:table(c)
                    except ValueError as e:reason="depth preflight: "+str(e)
                    else:
                        cases.append(c);reason="reserve qualified"
                        dst=DATA/"models"/oid/"cleaned_mesh_10000.obj";dst.parent.mkdir(parents=True,exist_ok=True)
                        if not dst.exists():shutil.copyfile(g["path"],dst)
            audit.append([seq,oid,reason]);write(statefile,state);print(audit[-1],flush=True)
            if reason=="reserve qualified":break

def finish():
    pri=read(ROOT/"source_progress.json");cases=pri["cases"];n=len(cases)
    assert n<3
    for c in read(ROOT/"reserve_source_progress.json")["cases"]:
        if len(cases)==3:break
        if c["object"] not in [v["object"] for v in cases] and c["sequence"] not in [v["sequence"] for v in cases]:cases.append(c)
    assert len(cases)==3 and all(c["object"] not in read(ROOT/"frozen.json")["excluded_assets"] for c in cases)
    write(ROOT/"source_selection.json",dict(cases=cases,new_recordings=n,reserve_note="new action and new physical asset, disjoint frame range in earlier recording"))
    import predict_scan_blind as raw,replay_scan_blind as build,recheck_compiled_ring as screen
    import warp as wp
    wp.set_device("cpu");fetch.configure();fetch.DATA=DATA;fetch.get=get
    for m in (raw,build,screen):m.ROOT=ROOT;m.DATA=DATA
    screen.OUT=OUT
    f=read(ROOT/"frozen.json");assert all(sha(Path(p))==h for p,h in f["hashes"].items())
    locks={}
    for c in cases:
        oid=c["object"];pf=ROOT/(oid+"_prediction.json")
        if not pf.exists():write(pf,raw.predict(c))
        build.prepare(c,read(pf));screen.prepare(c);locks[oid]=sha(OUT/oid/"prediction.json")
    write(ROOT/"predictions_lock.json",dict(files=locks,protocol=sha(ROOT/"frozen.json"),source=sha(ROOT/"source_selection.json"),category_amendment=sha(ROOT/"category_review.json")))
    driver.ROOT=ROOT;driver.DATA=DATA;driver.OUT=OUT
    driver.replay()

if __name__=="__main__":
    if sys.argv[1]=="intake":intake_reserve()
    else:finish()
