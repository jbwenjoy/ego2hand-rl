"""Post-lock comparison of the nearest sample, exact-pose native replay and training replay."""
import sys,json
from pathlib import Path
sys.path.insert(0,"tools")
import numpy as np,trimesh
from match_cards_backends import compile_table,native,summarize
from select_scan_minimax import sha
root=Path("runs/nonbottle_compiled_blind_v1")
read=lambda p:json.loads(p.read_bytes())
locks=read(root/"predictions_lock.json")
result=[]
for c in read(root/"source_selection.json")["cases"]:
 oid=c["object"];folder=root/"compiled"/oid
 assert sha(folder/"prediction.json")==locks["files"][oid]
 forecast=read(folder/"prediction.json");measured=read(folder/"results.json")
 coef=np.array(read(root/(oid+"_prediction.json"))["coeff"]);mesh=trimesh.load_mesh(root/"source/models"/oid/"cleaned_mesh_10000.obj",process=True).convex_hull
 files=[folder/k for k in forecast["files"]];m=compile_table(files,mesh,coef)
 for ph,w in c["windows"].items():
  pred=forecast["windows"][ph];a=measured[ph]["actual"]
  pose=np.array(w["pose"]);pose[2]+=a["reset_dz_mm"]/1000;pose=pose.astype(np.float32).astype(float)
  exact=summarize(native(m,pose,coef,240),pose)[0]
  result.append(dict(object=oid,phase=ph,mm=exact["drift_mm"],deg=exact["peak_deg"]))
(root/"posthoc_exact.json").write_text(json.dumps(result,indent=2))

