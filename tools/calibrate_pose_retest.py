"""Fit a one-sided retest band using only historical compiled-hull cohorts."""
from pathlib import Path
import json,math
import numpy as np
ROOT=Path("runs/critical_pose_blind_v1")
read=lambda p:json.loads(p.read_bytes())
rows=[]
for r in read(Path("runs/compiled_ring_recheck_v1/summary.json")):
    rows.append(dict(object=r["object"],phase=r["phase"],pred=r["predicted"],exact=r["exact"],actual=r["actual"]))
for name in ("compiled_new_objects_v1","compiled_geometry_stress_v1","nonbottle_compiled_blind_v1"):
    folder=Path("runs")/name
    exact={(r["object"],r["phase"]):[r["mm"],r["deg"]] for r in read(folder/"posthoc_exact.json")}
    for r in read(folder/"report.json")["rows"]:
        rows.append(dict(object=r["object"],phase=r["phase"],pred=r["pred"],exact=exact[r["object"],r["phase"]],actual=r["actual"]))
assert len({(r["object"],r["phase"]) for r in rows})==len(rows)
passed=[r for r in rows if max(r["pred"])<=5]
errors=np.maximum(0,np.array([r["actual"] for r in passed])-np.array([r["pred"] for r in passed]))
# A coarse, one-sided safety band based on the historical 90th percentile underprediction.
q=np.quantile(errors,.90,axis=0);width=np.maximum(.5,np.ceil(q/.5)*.5)
def evaluate(w):
    trigger=lambda r: max(r["pred"])<=5 and any(np.array(r["pred"])>=5-np.array(w))
    bad=lambda r:max(r["actual"])>5
    adm=lambda r:max(r["pred"])<=5 and (not trigger(r) or max(r["exact"])<=5)
    return dict(width=list(w),retests=sum(bool(trigger(r)) for r in rows),baseline_misses=sum(bad(r) for r in passed),
                intercepted=sum(bad(r) and not adm(r) for r in passed),misses=sum(bad(r) and adm(r) for r in rows),
                new_false_rejections=sum(not bad(r) and not adm(r) for r in passed))
stats=dict(n=len(rows),objects=len(rows)//2,initially_admitted=len(passed),q90=q.tolist(),band=evaluate(width),alternatives=[evaluate([v,v]) for v in (.1,.5,1.,1.5,2.)])
(ROOT/"calibration.json").write_text(json.dumps(dict(stats=stats,rows=rows),indent=2))
rule=dict(width_mm=float(width[0]),width_deg=float(width[1]),criterion="Initial admit only: if mm >= 5-width_mm OR deg >= 5-width_deg, replay exact compiled pose on measured plane for 240 native substeps. Admit if both peaks <=5. Initial rejects remain rejected.",source="historical admitted windows, one-sided 90th percentile actual minus predicted clipped at zero, round upward to half-unit with half-unit floor. No retuning after freeze.")
p=ROOT/"band_lock.json"
if p.exists():assert read(p)==rule
else:p.write_text(json.dumps(rule,indent=2))
print(stats)
