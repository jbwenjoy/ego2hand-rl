import sys,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,"tools")
from deodorant_scan_partition import BASE,DEST,wp,passive
from compare_deodorant_contact_manifold import flash_relations,plane_support
wp.set_device("cpu")
result=[]
for p in sorted(BASE.glob("subject*/results.json")):
 d=json.loads(p.read_bytes());folder=DEST/"end_rule"/p.parent.name
 pq,=(folder/"auto/flash").rglob("data.parquet");ref=np.load(pq.with_name("reference_inputs.npz"))
 for phase,row in d["windows"].items():
  i=list(ref["frames"]).index(row["frames"][0]);pose=np.r_[ref["object_body_position"][i,0],ref["object_body_wxyz"][i,0,[1,2,3,0]]]
  with patch.object(flash_relations,"orient_exported_table",plane_support):
   r=passive(pq,np.array(d["coeff"]),6,dz=row["depth_touch"]["reset_dz_mm"]/1000,pose=pose,verify_support="plane")
  result.append(dict(subject=p.parent.name,phase=phase,**r))
(DEST/"end_rule/plane.json").write_text(json.dumps(result,indent=2))
