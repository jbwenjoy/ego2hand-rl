"""Frozen compiled-support validation on distinct source recordings and object identities."""
import json
import shutil
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import warp as wp
import stage_scan_blind as stage
import predict_scan_blind as raw
import replay_scan_blind as build
import recheck_compiled_ring as screen
from select_scan_minimax import sha,write
from compare_deodorant_depth_table import passive

ROOT=Path("runs/compiled_new_objects_v1")
DATA=ROOT/"source"
OUT=ROOT/"compiled"
CACHED=Path("runs/multiskill_intake_v1/source")
PREVIOUS=Path("runs/scan_ring_blind_v1")
SCRIPTS=[Path("tools")/name for name in ("stage_scan_blind.py","predict_scan_blind.py","replay_scan_blind.py","recheck_compiled_ring.py","select_scan_minimax.py","screen_scan_coverage.py","compare_deodorant_depth_table.py")]
SCRIPTS.append(Path("src/supermimic_research/runtime/compiled_support_geometry.py"))
read=screen.read


def register():
    ROOT.mkdir(exist_ok=True,parents=True)
    used=set(stage.EXCLUDE);used_seq=set()
    for file in map(Path,(ROOT/"prior_exports.txt").read_text(encoding="utf-8-sig").splitlines()):
        if ROOT in file.parents:continue
        try:
            rec=read(file);oid=rec["object_id"];seq=rec["original_sequence"]
        except (KeyError,ValueError):continue
        if oid.startswith("G"):
            used.add(oid);used_seq.add(seq)
    prior=read(PREVIOUS/"source_selection.json")["cases"]
    used.update(c["object"] for c in prior);used_seq.update(c["sequence"] for c in prior)
    catalog=read(Path("runs/sdk_hand12_data_audit_v1/report.json"))["sequences"]
    eligible=[s["sequence"] for s in catalog if len(s["sides"])==1 and s["sequence"] not in used_seq and any(o not in used for o in s["objects"])]
    seqs=sorted(eligible,key=lambda seq:(not (CACHED/seq/"poses_o.npy").exists(),seq))
    contract=dict(sequences=seqs,excluded_assets=sorted(used),excluded_recordings=sorted(used_seq),
        hashes={str(p):sha(p) for p in SCRIPTS},selection="unchanged stage_scan_blind source eligibility, first three distinct objects and recordings",
        forecast="unchanged recheck_compiled_ring.prepare, nearest sampled direction, 0.2s peaks <=5mm AND <=5deg, compiled graph reset",
        acceptance="zero observed false admissions necessary for sole gate; three objects insufficient to establish deployment error bound")
    f=ROOT/"frozen.json"
    if f.exists():assert read(f)==contract
    else:write(f,contract)
    return contract


def intake():
    contract=register()
    stage.ROOT=ROOT;stage.DATA=DATA;stage.EXCLUDE=contract["excluded_assets"];stage.SEQUENCES=contract["sequences"]
    get=stage.fetch.get
    def cached(key,names):
        names=list(names)
        for name in names:
            target=DATA/name
            if target.exists():continue
            for cache in (CACHED,PREVIOUS/"source",Path("runs/sdk_hand12_data_audit_v1/source")):
                source=cache/name
                if source.is_file():
                    target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target);break
        return get(key,names)
    with patch.object(stage.fetch,"get",cached):stage.intake()


def predict():
    contract=read(ROOT/"frozen.json")
    assert all(sha(Path(p))==h for p,h in contract["hashes"].items())
    wp.set_device("cpu")
    for module in (raw,build,screen):
        module.ROOT=ROOT;module.DATA=DATA
    screen.OUT=OUT
    stage.fetch.DATA=DATA;stage.fetch.configure()
    cases=read(ROOT/"source_selection.json")["cases"]
    assert len(cases)==len({c["object"] for c in cases})==len({c["sequence"] for c in cases})==3
    locks={}
    for c in cases:
        oid=c["object"]
        assert oid not in contract["excluded_assets"] and c["sequence"] not in contract["excluded_recordings"]
        f=ROOT/(oid+"_prediction.json")
        if not f.exists():write(f,raw.predict(c))
        build.prepare(c,read(f))
        screen.prepare(c)
        locks[oid]=sha(OUT/oid/"prediction.json")
        print("Compiled forecast:",oid,flush=True)
    write(ROOT/"predictions_lock.json",dict(files=locks,protocol=sha(ROOT/"frozen.json"),source=sha(ROOT/"source_selection.json")))


def replay():
    wp.set_device("cpu")
    locks=read(ROOT/"predictions_lock.json")
    assert sha(ROOT/"frozen.json")==locks["protocol"] and sha(ROOT/"source_selection.json")==locks["source"]
    for c in read(ROOT/"source_selection.json")["cases"]:
        oid=c["object"];folder=OUT/oid;pf=folder/"prediction.json"
        assert sha(pf)==locks["files"][oid]
        forecast=read(pf);meta=read(ROOT/(oid+"_prediction.json"));pq,=(ROOT/oid/"flash").rglob("data.parquet")
        for k,v in meta["files"].items():assert sha(next((ROOT/oid/"flash").rglob(k)))==v
        results={}
        for ph,w in c["windows"].items():
            actual=passive(pq,np.array(meta["coeff"]),6,pose=np.array(w["pose"]),align=True,verify_support="box",compiled_support=True)
            pred=forecast["windows"][ph]
            assert abs(actual["initial_signed_gap_mm"])<.001 and abs(pred["reset_dz_mm"]-actual["reset_dz_mm"])<.001
            results[ph]=dict(prediction=pred,actual=actual,stable=max(actual["peak_drift_mm"],actual["peak_rotation_deg"])<=5)
        write(folder/"results.json",results)
        print("Finished:",oid,flush=True)


if __name__=="__main__":{"intake":intake,"predict":predict,"replay":replay}[sys.argv[1]]()

