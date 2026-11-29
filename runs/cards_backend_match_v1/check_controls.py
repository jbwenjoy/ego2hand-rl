import sys,json
from pathlib import Path
import numpy as np
import mujoco,trimesh
from scipy.spatial.transform import Rotation as R
sys.path.insert(0,"tools")
from match_cards_backends import OUT,native,summarize
from select_scan_minimax import ROOT,MODELS,model_for
from unittest.mock import patch

result=json.loads((OUT/"result.json").read_bytes())
sel=json.loads((ROOT/"G21_2/selection.json").read_bytes());files=[ROOT/"G21_2"/sel["selected"]/k for k in sel["scores"][sel["selected"]]["hashes"]]
mesh=trimesh.load_mesh(MODELS/"G21_2/cleaned_mesh_10000.obj",process=True).convex_hull
coef=np.array(result["coef"]);n=np.r_[-coef[:2],1.];n/=np.linalg.norm(n);p=np.array(result["initial_pose"])
tilt=R.from_matrix(trimesh.geometry.align_vectors([0,0,1],n)[:3,:3]); real=R.from_quat(p[3:]); rel=tilt.inv()*real
samples=R.from_quat(sel["quats_xyzw"]); z=np.array([0,0,1])
idx=int(np.argmax(samples.inv().apply(z)@rel.inv().apply(z))); near=samples[idx]
# Preserve real in-plane yaw using the smallest rotation that changes the support direction.
near_rel=rel*R.from_matrix(trimesh.geometry.align_vectors(near.inv().apply(z),rel.inv().apply(z))[:3,:3])
rows=[]
for flat in (True,False):
 c=np.zeros(3) if flat else coef
 norm=z if flat else n
 for key,r0 in (("nearest",near_rel),("actual",rel)):
  r=r0 if flat else tilt*r0
  pose=np.r_[p[:3],r.as_quat()]
  gap=(r.apply(mesh.vertices)+pose[:3]-[0,0,c[2]])@norm
  pose[2]-=gap.min()/norm[2]
  if key=="actual" and not flat:pose=p.copy()
  # Independently compile the tilted box directly in MJCF; no transformed-static-geom cache.
  model_class=mujoco.MjModel
  center=np.array([0,0,c[2]])-.72*norm;quat=np.zeros(4);mujoco.mju_quatZ2Vec(quat,norm)
  fmt=lambda v:" ".join(map(str,v))
  class Build:
   @staticmethod
   def from_xml_string(xml):
    return model_class.from_xml_string(xml.replace('pos="0 0 -.72"',f'pos="{fmt(center)}" quat="{fmt(quat)}"'))
  with patch("select_scan_minimax.mujoco.MjModel",Build):
   m=model_for(files,mesh)
  tr=native(m,pose,c,400)
  info,_,_=summarize(tr[:240],pose)
  rows.append(dict(plane="flat" if flat else "tilted",pose=key,summary=info,full=summarize(tr,pose)[0]))
  if key=="actual" and not flat:np.testing.assert_allclose(info["peak_deg"],result["native"]["peak_deg"],atol=1e-5)
(OUT/"orientation_controls.json").write_text(json.dumps(dict(nearest_index=idx,rows=rows),indent=2))
print([(x["plane"],x["pose"],x["summary"]["peak_deg"]) for x in rows])
