from pathlib import Path
import json, sys
from unittest.mock import patch
import numpy as np
sys.path.insert(0,"tools")
from compare_deodorant_contact_manifold import wp,flash_relations,plane_support,passive,BASE,OUT
wp.set_device("cpu")
for p in sorted(BASE.glob("subject*/results.json")):
 data=json.loads(p.read_bytes()); out={}
 for mode in ("split_hull","split_scan"):
  parquet,=(OUT/"compound"/p.parent.name/mode/"flash").rglob("data.parquet")
  a=np.load(parquet.with_name("reference_inputs.npz"))
  out[mode]={}
  for phase,row in data["windows"].items():
   i=list(a["frames"]).index(row["frames"][0])
   pose=np.r_[a["object_body_position"][i,0],a["object_body_wxyz"][i,0,[1,2,3,0]]]
   with patch.object(flash_relations,"orient_exported_table",plane_support):
    trace=[]
    r=passive(parquet,np.array(data["coeff"]),6,dz=row["depth_touch"]["reset_dz_mm"]/1000,pose=pose,trace=trace,verify_support="plane")
    r["loaded_count_histogram"]=np.bincount([sum(np.array(t["loads_N"])>.01) for t in trace]).tolist()
    r["stationary"]=r["peak_rotation_deg"]<=5 and r["peak_drift_mm"]<=5
    if phase=="before" and p.parent.name.startswith("subject_1_"):
     r["original_10_intervals"]=passive(parquet,np.array(data["coeff"]),10,dz=row["depth_touch"]["reset_dz_mm"]/1000,pose=pose)
    out[mode][phase]=r
 (OUT/"compound"/p.parent.name/"plane.json").write_text(json.dumps(out,indent=2))
