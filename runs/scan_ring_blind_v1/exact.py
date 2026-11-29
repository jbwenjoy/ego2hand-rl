import sys
sys.path.insert(0,"tools")
from stage_scan_blind import ROOT,DATA,json,np,trimesh,write
from match_cards_backends import compile_table,native,summarize
out=[]
for c in json.loads((ROOT/"source_selection.json").read_bytes())["cases"]:
 oid=c["object"];pred=json.loads((ROOT/(oid+"_prediction.json")).read_bytes())
 replay=json.loads((ROOT/oid/"replay.json").read_bytes())
 paths=[ROOT/oid/pred["selected"]/k for k in pred["files"]]
 hull=trimesh.load_mesh(DATA/"models"/oid/"cleaned_mesh_10000.obj",process=True).convex_hull
 coef=np.array(pred["coeff"])
 for phase,w in c["windows"].items():
  pose=np.array(w["pose"]);pose[2]+=replay[phase]["sim"]["reset_dz_mm"]/1000;pose=pose.astype(np.float32).astype(float)
  metrics,_,_=summarize(native(compile_table(paths,hull,coef),pose,coef,240),pose)
  out.append(dict(object=oid,phase=phase,native=metrics));print(oid,phase,metrics["drift_mm"],metrics["peak_deg"])
write(ROOT/"posthoc_exact.json",out)
