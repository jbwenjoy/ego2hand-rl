"""Score a right-hand pick and release on its original source clock from independent replay."""
import numpy as np
from scipy.spatial.transform import Rotation
from run_phase2_final_comparison import read,store
from supermimic_research.artifacts import file_pin


def score(res,eligible,manifest,out):
 limits=read(out/'frozen_recipe.json')['limits']
 r=read(res);p=r['physics'];b=r['contact_binding'];n=p['executed'];bw=9.81*b['mass_kg']
 with np.load(res.with_name('trace.npz')) as tr,np.load(manifest.with_name('reference_inputs.npz')) as ref,np.load(out/'stages.npz') as st:
  xyz=tr['body_q'][:,b['object_body'],:3];pose=ref['object_body_position'][:,0];obrot=tr['body_q'][:,b['object_body'],3:]
  err=np.linalg.norm(xyz-pose[:n+1],axis=1)*1000
  rot=np.rad2deg((Rotation.from_quat(obrot).inv()*Rotation.from_quat(ref['object_body_wxyz'][:n+1,0],scalar_first=True)).magnitude())
  contacts=tr['substep_contacts'].reshape(n,40,6);load=contacts.mean(1)
  z=tr['contact_rows'];a0,a1=z[:,:2].T;ob0=np.isin(a0,b['object_shapes']);ob1=np.isin(a1,b['object_shapes']);hh=(ob0&np.isin(a1,b['hand_shapes']))|(ob1&np.isin(a0,b['hand_shapes']))
  tick=np.repeat(np.arange(n*40),np.diff(tr['contact_offsets']))//40
  hand_fz=np.bincount(tick[hh],weights=z[hh,8]*np.where(ob0[hh],1.,-1.),minlength=n)/(40*bw)
  air=st['airborne'];full=n==len(air) and not p['stop']['failed']; seen=air[:n]
  nsupport=int((seen&(hand_fz>=limits['minimum_hand_mean_force_in_air_bodyweights'])&(load[:,1]<=limits['maximum_table_mean_force_in_air_bodyweights']*bw)).sum())
  support=nsupport/air.sum()
  peak_delta=abs(float((xyz[:,2]-xyz[0,2]).max()-(pose[:,2]-pose[0,2]).max()))*1000
  g=dict(eligible=eligible,complete=full,replay=r['repeat_exact'],position_rms=p['position_rms_prefix_mm']<=limits['maximum_position_rms_mm'],position_max=err.max()<=limits['maximum_position_error_mm'],orientation_rms=np.sqrt(np.mean(rot**2))<=limits['maximum_rotation_rms_deg'],orientation_max=rot.max()<=limits['maximum_rotation_error_deg'],endpoint=full and err[-1]<=limits['maximum_endpoint_error_mm'],peak_lift=peak_delta<=limits['maximum_peak_lift_error_mm'],airborne=support>=limits['minimum_supported_airborne_fraction'],
         released=full and (load[-limits['release_last_n_intervals']:,1]>=limits['minimum_final_table_support_bodyweights']*bw).all() and (load[-limits['release_last_n_intervals']:,0]<.05*bw).all(),finger=p['human_tip_rms_prefix_mm']<=limits['maximum_fingertip_rms_mm'],object_depth=p['max_object_penetration_mm']<=limits['maximum_carton_penetration_mm'],self_depth=p['max_self_penetration_mm']<=limits['maximum_self_penetration_mm'],joints=np.rad2deg(contacts[:,:,5].max())<=limits['maximum_joint_excursion_deg'])
 store(res.with_name('qualification.json'),dict(qualified=all(g.values()),gates={k:bool(v) for k,v in g.items()},executed=n,eligible=eligible,intended_airborne=int(air.sum()),observed_airborne=int(seen.sum()),supported_airborne=nsupport,report=file_pin(res)))
