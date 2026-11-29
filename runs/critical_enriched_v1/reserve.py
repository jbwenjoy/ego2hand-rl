"""Separate reserve stratum of demonstrably unused actions in familiar recordings."""
import sys,time,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
sys.path.insert(0,"tools")
import numpy as np
import stage_critical_enriched as stage
import test_critical_enriched as test
from select_scan_minimax import sha,write
import compare_deodorant_depth_table as dt
import warp as wp

ROOT=stage.ROOT/"reserve";ROOT.mkdir(exist_ok=True)
def spans():
    intervals={}
    for p in stage.entries:
        if p.name=="export.json":
            try:d=stage.read(p);seq=d["original_sequence"];a,b=d["frame_range"]
            except (KeyError,ValueError):continue
            intervals.setdefault(seq,[]).append([a,b])
    for s in stage.read(Path("runs/critical_pose_blind_v1/supplement/lock.json"))["cases"]:
        c=s["case"];intervals.setdefault(c["sequence"],[]).append(c["frames"])
    return intervals


def prepare():
    intervals=spans();cat=stage.read(Path("runs/sdk_hand12_data_audit_v1/report.json"))["sequences"]
    # Use complete recorded pick/place sessions in which only a distinct earlier action was exported.
    scenarios=sorted((s for s in cat if s["sequence"] in intervals and s["task"]==1),key=lambda s:s["sequence"])
    reg=dict(sequences=scenarios,excluded_intervals=intervals,rule="Separate reserve, only when primary has <12 borderline windows per phase. Task 1 pick/place recordings; exclude entire candidate lift plus its 90-frame approaches on both sides if intersects any historical action range. Same eligibility, band, 7-frame detachment, caps and table method. No training outcomes used for decision to supplement. Report separately.")
    p=ROOT/"protocol.json"
    if p.exists():assert reg==stage.read(p)
    else:write(p,reg)
    # Put table files in the common staging scene tree; recordings are disjoint from primary.
    stage.fetch.configure();dt.DATA=stage.DATA
    for s in scenarios:
        seq=s["sequence"];stage.get(seq.split("/")[0],[seq+"/meta.yaml"])
    def work(s):
        try:stage.stage(s)
        except KeyError as e:write(stage.ROOT/"scenes"/s["sequence"].replace("/","_")/"table.json",dict(ok=False,error="missing archive member "+str(e)))
    with ThreadPoolExecutor(6) as pool:list(pool.map(work,scenarios))


def select():
    import yaml
    wp.set_device("cpu");stage.fetch.configure()
    primary=stage.read(stage.ROOT/"screen_lock.json")["rows"]
    count=Counter(x["phase"] for x in primary);reg=stage.read(ROOT/"protocol.json");rows=[];counts=Counter()
    if any(count[p]<12 for p in ("before","after")):
        # Share scan grids and source data. Isolate record selection/caps and output locks.
        original=test.runs
        for s in reg["sequences"]:
            seq=s["sequence"];folder=stage.ROOT/"scenes"/seq.replace("/","_");saved=folder/"reserve_rows.json"
            if saved.exists():
                prev=stage.read(saved);rows.extend(prev)
                for r in prev:counts[r["object"],r["phase"]]+=1;counts["all",r["phase"]]+=1
                continue
            table=stage.read(folder/"table.json");chosen=[]
            if table["ok"]:
                poses=np.load(stage.DATA/seq/"poses_o.npy")
                old=reg["excluded_intervals"][seq]
                test.runs=lambda m:[(a,b) for a,b in original(m) if all(b+90<x or a-90>y for x,y in old)]
                for j,oid in enumerate(s["objects"]):
                    chosen+=test.choose(s,oid,j,poses[j],np.array(table["coeff"]),rows,counts)
            rows.extend(chosen);write(saved,chosen);print(seq,len(chosen),"total",len(rows),flush=True)
        test.runs=original
    write(ROOT/"screen_lock.json",dict(rows=rows,protocol_sha=sha(ROOT/"protocol.json")))
    # Asset bytes live in the same immutable registry as primary; use the same functions and a separate result root.
    (ROOT/"assets").mkdir(exist_ok=True)
    import shutil
    for oid in {r["object"] for r in rows}:
        origin=stage.ROOT/"assets"/oid;target=ROOT/"assets"/oid
        target.mkdir(exist_ok=True)
        for name in ["asset.json","compiled.json"]:shutil.copyfile(origin/name,target/name)
        for name in stage.read(origin/"compiled.json"):shutil.copyfile(origin/name,target/name)
        choice=stage.read(origin/"asset.json")["selected"];shutil.copytree(origin/choice,target/choice,dirs_exist_ok=True)
    test.ROOT=ROOT;test.retest()
    print("RESERVE LOCKED",len(rows),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="stage":prepare()
    elif sys.argv[1]=="select":select()
    else:test.ROOT=ROOT;test.verify()
