"""Audit locked two-stage decisions and compare conditional and unconditional native replay costs."""
import hashlib,json
from pathlib import Path
import numpy as np
from zipfile import ZipFile
from xml.etree import ElementTree as E

ROOT=Path("runs/critical_pose_blind_v1")
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def names():
    out={}
    with ZipFile("runs/hocap_carton_catalog_v1/objects_info.xlsx") as z:
        ns={"x":"http://schemas.openxmlformats.org/spreadsheetml/2006/main"};ss=["".join(i.itertext()) for i in E.fromstring(z.read("xl/sharedStrings.xml"))]
        for r in E.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//x:row",ns):
            cells=[ss[int("".join(c.itertext()))] if c.get("t")=="s" else "".join(c.itertext()) for c in r]
            if len(cells)>=2:out[cells[0]]=cells[1]
    return out
lock=read(ROOT/"predictions_lock.json");assert sha(ROOT/"source_selection.json")==lock["source"] and sha(ROOT/"frozen.json")==lock["protocol"]
objects=names();rows=[];setup_s=run_s=conditional_s=0
for c in read(ROOT/"source_selection.json")["cases"]:
    oid=c["object"];f=ROOT/"compiled"/oid
    assert sha(f/"prediction.json")==lock["files"][oid] and sha(f/"decision.json")==lock["final"][oid]
    forecast=read(f/"prediction.json");dec=read(f/"decision.json");out=read(f/"results.json")
    setup_s+=dec["compile_seconds"];conditional_s+=dec["conditional_seconds"]
    for ph,g in forecast["windows"].items():
        r=dec["windows"][ph];a=out[ph]["actual"];stable=out[ph]["stable"]
        assert r["trigger"]==(g["stable"] and max(g["mm"],g["deg"])>=4)
        if r["exact"]:run_s+=r["exact"]["run_seconds"]
        rows.append(dict(object=oid,name=objects[oid],phase=ph,frames=[c["windows"][ph][k] for k in ("first","last")],sequence=c["sequence"],pred=[g["mm"],g["deg"]],exact=r["exact"],actual=[a["peak_drift_mm"],a["peak_rotation_deg"]],**{k:r[k] for k in ["initial","trigger","final"]},stable=stable))
alltime=read(ROOT/"posthoc_all.json")
allsetup=sum(o["setup_seconds"] for o in alltime);allrun=sum(x["run_seconds"] for o in alltime for x in o["windows"].values())
s=dict(windows=len(rows),initial_admit=sum(x["initial"] for x in rows),actual_unstable=sum(not x["stable"] for x in rows),initial_misses=sum(x["initial"] and not x["stable"] for x in rows),
       triggered=sum(x["trigger"] for x in rows),intercept=sum(x["initial"] and not x["final"] and not x["stable"] for x in rows),
       remaining_misses=sum(x["final"] and not x["stable"] for x in rows),new_false_reject=sum(x["initial"] and not x["final"] and x["stable"] for x in rows),initial_false_reject=sum(not x["initial"] and x["stable"] for x in rows),
       final_correct=sum(x["final"]==x["stable"] for x in rows),conditional_s=conditional_s,load_compile_s=setup_s,replay_s=run_s,all_load_compile_s=allsetup,all_replay_s=allrun)
(ROOT/"report.json").write_text(json.dumps(dict(stats=s,rows=rows),indent=2),encoding="utf8");print(s)
for r in rows: print(r["object"],r["name"],r["phase"],r["pred"],r["actual"],r["trigger"],r["final"])
