"""Apply the frozen work-surface qualification to a recorded independent replay."""
import numpy as np
from scipy.spatial.transform import Rotation
from run_phase2_final_comparison import read,store
from supermimic_research.artifacts import file_pin

def score(path,pq,g):
 r=read(path);p=r['physics'];n=p['executed'];work=p['observed_stroke'];mask=p['intended_work_intervals']
 with np.load(path.with_name('trace.npz')) as tr,np.load(pq.with_name('reference_inputs.npz')) as ref:
  actual=tr['body_q'][:,r['contact_binding']['object_body'],3:];rot=np.rad2deg((Rotation.from_quat(actual).inv()*Rotation.from_quat(ref['object_body_wxyz'][:n+1,0],scalar_first=True)).magnitude())
  excursion=np.rad2deg(tr['substep_contacts'][:,5].max())
 gates=dict(complete=n==p['source_intervals'] and not p['stop']['failed'],replay=r['repeat_exact'],loaded=p['loaded_work_intervals']/mask>=g['minimum_loaded_work_fraction'],
  progress=p['observed_work_intervals']==mask and work is not None and g['minimum_directional_progress']<=work['directional_progress']<=g['maximum_directional_progress'],
  position=p['position_rms_prefix_mm']<=g['max_position_rms_mm'],angle=np.sqrt(np.mean(rot**2))<=g['max_rotation_rms_deg'],tips=p['human_tip_rms_prefix_mm']<=g['max_tip_rms_mm'],
  depth=p['max_object_penetration_mm']<=g['max_object_overlap_mm'],self_depth=p['max_self_penetration_mm']<=g['max_self_overlap_mm'],joint=excursion<=g['max_joint_excursion_deg'])
 store(path.with_name('qualification.json'),dict(qualified=bool(all(gates.values())),gates={k:bool(v) for k,v in gates.items()},executed=n,source_intervals=p['source_intervals'],
   intended_work=mask,seen=p['observed_work_intervals'],loaded=p['loaded_work_intervals'],report=file_pin(path),reference=file_pin(pq)))
