from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation as R
root=Path("runs/scan_coverage_v1")
prior=Path("runs/scan_minimax_v1")
stages=[["original"],["original","rings"],["original","rings","refine"]]
output={}
for f in sorted(root.glob("G*.json")):
 data=json.loads(f.read_bytes()); rows=data["rows"]
 audit=[r for r in rows if r["stage"]=="audit"]
 normals=np.array([r["down"] for r in audit]);actual=np.array([max(r["metrics"][:2])>5 for r in audit])
 summary=[]
 for stageset in stages:
  train=[r for r in rows if r["stage"] in stageset];ns=np.array([r["down"] for r in train])
  def lookup(n):
   dots=n@ns.T;ids=dots.argmax(axis=-1)
   return ids,np.rad2deg(np.arccos(np.clip(dots.max(axis=-1),-1,1)))
  ids,angles=lookup(normals);pred=np.array([max(train[i]["metrics"][:2])>5 for i in ids])
  entry=dict(n=len(train),seconds=sum(data["timing"][s] for s in stageset),synthetic=len(audit),positive=int(sum(actual)),
             miss=int(sum(actual&~pred)),false_alarm=int(sum(~actual&pred)),angle_p95=np.percentile(angles,95),
             worst=np.max([r["metrics"][2:] for r in train],axis=0).tolist(),ego={})
  for src in prior.glob("ego/*/result.json"):
   d=json.loads(src.read_bytes())
   if d["object"]!=f.stem:continue
   ref=np.load(next((src.parent/"baseline").rglob("reference_inputs.npz")))
   n=np.r_[-np.asarray(d["coeff"])[:2],1];n/=np.linalg.norm(n)
   for phase,w in d["windows"].items():
    i=list(ref["frames"]).index(w["source_frames"][0]);down=R.from_quat(ref["object_body_wxyz"][i,0,[1,2,3,0]]).inv().apply(-n)
    ix,deg=lookup(down); near=train[ix]
    entry["ego"][phase]=dict(distance_deg=deg,near_mm_deg=near["metrics"][:2],training_mm_deg=[w["selected"]["peak_drift_mm"],w["selected"]["peak_rotation_deg"]])
  summary.append(entry)
 output[f.stem]=summary
(root/"assessment.json").write_text(json.dumps(output,indent=2))
for k,v in output.items():
 print(k,[(r['n'],round(r['seconds'],2),r['positive'],r['miss'],r['false_alarm'],round(r['angle_p95'],2)) for r in v]);print([(phase,[(round(r['ego'][phase]['distance_deg'],2),np.round(r['ego'][phase]['near_mm_deg'],2).tolist()) for r in v]) for phase in v[0]['ego']])
