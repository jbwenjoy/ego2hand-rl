import json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,"tools")
from deodorant_scan_partition import BASE,OUT,DEST,wp,passive
wp.set_device("cpu")
report=[]
for p in sorted(BASE.glob("subject*/results.json"))[1:]:
 study=json.loads(p.read_bytes());folder=DEST/p.parent.name
 for ph,row in study["windows"].items():
  for mode,directory in [("single",p.parent/"flash"),("four",OUT/"compound"/p.parent.name/"split_hull/flash")]:
   pq,=directory.rglob("data.parquet");a=np.load(pq.with_name("reference_inputs.npz"));i=list(a["frames"]).index(row["frames"][0]);pose=np.r_[a["object_body_position"][i,0],a["object_body_wxyz"][i,0,[1,2,3,0]]]
   tr=[];passive(pq,np.array(study["coeff"]),6,dz=row["depth_touch"]["reset_dz_mm"]/1000,pose=pose,trace=tr,verify_support="box")
   (folder/f"{ph}_{mode}.json").write_text(json.dumps(tr))
   work=[];vz=0.;q=Rotation.from_quat(pose[3:])
   for t in tr:
    r=Rotation.from_quat(t["pose"][3:]);rv=(r*q.inv()).as_rotvec();q=r
    f=np.asarray(t["forces_on_object"]).reshape(-1,3);pts=np.array(t["world_points"]).reshape(-1,3)
    torque=np.cross(pts-t["com"],f).sum(axis=0)
    work.append(float(torque@rv));vz+=f[:,2].sum()/1200
   assert vz>0
   report.append(dict(subject=p.parent.name,phase=ph,mode=mode,angular_work_mJ_by_50ms=(np.array(work).reshape(4,60).sum(1)*1000).tolist(),upward_impulse_Ns=vz))
 (DEST/"torque_work.json").write_text(json.dumps(report,indent=2))
