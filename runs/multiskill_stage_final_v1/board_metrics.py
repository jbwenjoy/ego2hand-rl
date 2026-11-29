from pathlib import Path
import numpy as np,json,trimesh
from scipy.spatial.transform import Rotation
from supermimic_research.assets.proximity import SurfaceQuery
from supermimic_research.artifacts import verify_file_pin
from supermimic_research.strict_json import write_json
out=Path(__file__).resolve().parent;root=Path.cwd();raw=root/'runs/multiskill_oakink_whiteboard_eval_v1'
trim=root/'runs/multiskill_oakink_compact_v1';e,=(trim/'physical').rglob('export.json');m=json.loads(e.read_bytes());p=json.loads(verify_file_pin(m['raw_source']).read_bytes())
with np.load(verify_file_pin(p['source_poses'])) as z:o=z['world_from_carton'];board=z['world_from_native_board'][0];frames=z['frames']
with np.load(e.with_name('source_relations.npz')) as z:feat=z['features'];origin=z['support_origin'];basis=z['surface_basis']; intended=z['intended_work_intervals']
local=o[0,:3,:3].T@(origin+basis@feat[0,5,3:6]-o[0,:3,3])
eraser=trimesh.load_mesh(verify_file_pin(p['geometry']['source']),process=False).convex_hull.vertices
bm=trimesh.load_mesh(verify_file_pin(p['board_mesh']),process=False);query=SurfaceQuery(bm.vertices,bm.faces)
results=[]
for f in sorted((root/'runs/multiskill_oakink_wipe_adaptation_compact_v1').glob('*/qualification.json')):
 r=json.loads(f.with_name('result.json').read_bytes());phys=r['physics'];b=r['contact_binding'];bw=9.81*b['mass_kg'];n=phys['executed']
 with np.load(f.with_name('trace.npz')) as z:
  ob=z['body_q'][:,b['object_body']];R=Rotation.from_quat(ob[:,3:]);pos=ob[:,:3];pts=R.apply(local)+pos
  gap=query.nearest((pts-board[:3,3])@board[:3,:3],chunk=16)[1]
  bottom=(R.as_matrix()[:,2,:]@eraser.T).min(1)+pos[:,2]
  c=z['substep_contacts'].reshape(n,40,6).mean(1)
  data=z['contact_rows'];a,b_=data[:,:2].T;obj0=np.isin(a,b['object_shapes']);obj1=np.isin(b_,b['object_shapes']);mask=(obj0&np.isin(b_,b['hand_shapes']))|(obj1&np.isin(a,b['hand_shapes']))
  i=np.repeat(np.arange(n*40),np.diff(z['contact_offsets']))//40
  fz=np.bincount(i[mask],weights=data[mask,8]*np.where(obj0[mask],1.,-1.),minlength=n)/(40*bw)
  yes=(fz>=.1)&(c[:,1]<.05*bw);reach=phys['observed_work_intervals']
  s=np.flatnonzero(yes);longest=max([len(g) for g in np.split(s,np.flatnonzero(np.diff(s)!=1)+1)],default=0)
  results.append(dict(arm=f.parent.name,intervals=n,first_intended_interval=int(np.flatnonzero(intended)[0]),last_source_frame=int(frames[n]),
     source_lift_at_stop_mm=float((o[n,2,3]-o[0,2,3])*1000),max_simulated_origin_rise_mm=phys['peak_lift_mm'],
     max_simulated_scan_bottom_rise_mm=float(1000*(bottom-bottom[0]).max()),hand_upward_table_unloaded_intervals=int(yes.sum()),longest_contiguous_upward_support_intervals=int(longest),
     closest_workpoint_to_fixed_board_mm=float(gap.min()*1000),any_observed_frame_with_work_face_load=bool((z['brush_face_normal_load_N']>=.1*bw).any()),
     intended_work_seen=reach,loaded_work=phys['loaded_work_intervals'],qualified=json.loads(f.read_bytes())['qualified']))
write_json(out/'whiteboard_stage_metrics.json',dict(rows=results,scope='Vertical hand force on the eraser and actual support normal load per 30 Hz interval, transformed scan bottom and nearest workpoint-to-scan distances; no timing shifts.'))
print([r for r in results if r['arm'].endswith('279040_a1')])
