from pathlib import Path
import sys,time,json,numpy as np,trimesh
sys.path.insert(0,"tools")
from validate_pose_retest import ROOT,exact,corrected_pose
from match_cards_backends import compile_table
from select_scan_minimax import sha,write
read=lambda p:json.loads(p.read_bytes())
p=Path("runs/nonbottle_compiled_blind_v1");oid="G21_3";c=next(c for c in read(p/"source_selection.json")["cases"] if c["object"]==oid)
d=p/"compiled"/oid;pred=read(d/"prediction.json");src=read(p/(oid+"_prediction.json"))
pose=corrected_pose(c,"after",pred["windows"]["after"]);samples=[]
for _ in range(12):
 t=time.perf_counter();files=[d/k for k in pred["files"]];assert all(sha(f)==pred["files"][f.name] for f in files)
 hull=trimesh.load_mesh(p/"source/models"/oid/"cleaned_mesh_10000.obj",process=True).convex_hull
 m=compile_table(files,hull,np.array(src["coeff"]));t1=time.perf_counter()
 res=exact(m,pose);elapsed=time.perf_counter()-t
 assert abs(res["deg"]-6.663)<.001
 samples.append([t1-t,res["run_seconds"],elapsed])
write(ROOT/"historical_retest_timing.json",dict(repeats=len(samples),columns=["prepare_s","simulate_s","total_s"],samples=samples,median_ms=(np.median(samples,axis=0)*1000).tolist(),p90_ms=(np.quantile(samples,.9,axis=0)*1000).tolist()))
print(np.median(samples,axis=0)*1000)
