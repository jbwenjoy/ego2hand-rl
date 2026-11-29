"""Check source-clock support, tracking and morphology/collision limitations of G2 transfer."""
from pathlib import Path
import json,sys
from xml.etree import ElementTree as ET
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from supermimic_research.assets.g2_wuji import hand_frames,velocity_limits
from supermimic_research.strict_json import write_json
out=Path(sys.argv[1]);art=Path('runs/g2_wuji_asset_v1');src=Path('runs/multiskill_independent_pick_extra_2')
read=lambda p:json.loads(p.read_bytes());reference=np.load(out/'arm_hand_reference.npz');original=np.load(out/'independent_replay.npz')
m=mujoco.MjModel.from_xml_path(str(out/'ego_g2.xml'));d=mujoco.MjData(m);hand=hand_frames(m,g2=True);target=reference['arm_and_fingers']
jids=np.array([m.joint(str(n)).id for n in reference['joint_names']]);dofs=m.jnt_dofadr[jids]; adr=m.jnt_qposadr[jids]
act=np.array([int(np.flatnonzero(m.actuator_trnid[:,0]==j)[0]) for j in jids]);gobj=m.geom('ego_object_collision').id
table=m.geom('pickup_table').id;gb=m.body('ego_object').id;off=m.jnt_qposadr[m.joint('ego_object_free').id]
hand_geoms={i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.startswith('r_')};truth=reference['object_reference']
d.qpos[:]=original['qpos'][0];mujoco.mj_forward(m,d);fixed=d.qpos[m.jnt_qposadr[m.actuator_trnid[:,0]]].copy()
times=[];states=[d.qpos.copy()];loads=[];vmax=np.zeros(27);max_pen=0.;steps=0
for i in range(len(target)-1):
 end=int(round((i+1)/(30*m.opt.timestep)));count=end-steps;fz=np.zeros(3)
 for k in range(count):
  fixed[act]=(1-(k+1)/count)*target[i]+((k+1)/count)*target[i+1];d.ctrl[:]=fixed
  assert not d.xfrc_applied[gb].any() and not d.qfrc_applied[m.jnt_dofadr[m.joint('ego_object_free').id]:].any()
  mujoco.mj_step(m,d);vmax=np.maximum(vmax,abs(d.qvel[dofs]))
  for ci,c in enumerate(d.contact):
   a,b=map(int,c.geom)
   if gobj not in (a,b):continue
   other=a if b==gobj else b;w=np.zeros(6);mujoco.mj_contactForce(m,d,ci,w)
   world=c.frame.reshape(3,3).T@w[:3]*(1 if b==gobj else -1)
   if other in hand_geoms:fz[:2]+=[world[2],max(0.,w[0])]
   if other==table:fz[2]+=max(0.,w[0])
   max_pen=max(max_pen,-1000*float(c.dist))
 steps=end;mujoco.mj_kinematics(m,d);states.append(d.qpos.copy());loads.append(fz/count)
states=np.stack(states);np.testing.assert_array_equal(states,original['qpos']);loads=np.stack(loads)/(m.body_mass[gb]*9.81)
air=np.load(src/'stages.npz')['airborne'];yes=(loads[:,0]>=.1)&(loads[:,2]<.05)
pos=1000*np.linalg.norm(states[:,off:off+3]-truth[:,:3,3],axis=1);ang=np.rad2deg((Rotation.from_quat(states[:,off+3:off+7],scalar_first=True).inv()*Rotation.from_matrix(truth[:,:3,:3])).magnitude())
# Geometric diagnostic only: include potentially hazardous non-adjacent contacts hidden by the task filters.
tree=ET.parse(out/'ego_g2.xml');tree.find('compiler').set('meshdir',str((out/tree.find('compiler').get('meshdir')).resolve()))
excluded={frozenset((e.get('body1'),e.get('body2'))) for e in tree.findall('contact/exclude')}
tree.getroot().remove(tree.find('contact'))
unfiltered=mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding='unicode'));u=mujoco.MjData(unfiltered)
def pair_class(a,b):
 def side(n):
  if n.startswith('r_') or n.startswith('arm_r_') or n.endswith('_R'):return 'right'
  if n.startswith('l_') or n.startswith('arm_l_') or n.endswith('_L'):return 'left'
  return 'torso' if n.startswith(('body_link','head_link','base_link','arm_base_link')) else 'other'
 group={side(a),side(b)}
 if group=={'left','right'}:return 'between_arms'
 if group=={'right','torso'}:
  n=a if side(a)=='right' else b
  return 'right_distal_vs_torso' if n not in ('Link1_R','Link2_R') else None
 if group=={'right'}:
  if a.startswith('Link') and b.startswith('Link') and abs(int(a[4])-int(b[4]))>=3:return 'nonadjacent_arm_links'
  if a.startswith('Link') and b.startswith('r_') and int(a[4])<=5:return 'hand_vs_arm'
  if b.startswith('Link') and a.startswith('r_') and int(b[4])<=5:return 'hand_vs_arm'
  if a.startswith('r_') and b.startswith('r_') and a.split('_')[1]!=b.split('_')[1] and 'wrist' not in (a.split('_')[1],b.split('_')[1]):return 'different_digits'
 return None
unfiltered_r={}
for name in ['reference','realized']:
 frames_with=set();worst={}
 for i,state in enumerate(states):
  u.qpos[:]=state
  if name=='reference':u.qpos[adr]=target[i]
  mujoco.mj_kinematics(unfiltered,u);mujoco.mj_comPos(unfiltered,u);mujoco.mj_collision(unfiltered,u)
  for c in u.contact:
   a,b=[unfiltered.body(unfiltered.geom_bodyid[g]).name for g in c.geom];group=pair_class(a,b)
   if not group:continue
   depth=float(max(0,-c.dist)*1000)
   if depth>.5:frames_with.add(i)
   if group not in worst or depth>worst[group]['mm']:worst[group]=dict(mm=depth,bodies=[a,b],source_frame=int(reference['source_frames'][i]),explicitly_excluded=frozenset((a,b)) in excluded)
 unfiltered_r[name]=dict(frames_with_penetration_over_p5mm=len(frames_with),worst=worst)
lim=velocity_limits(art/'official_arm_limits.urdf')
r=dict(repeat_exact=True,source_high_intervals=int(air.sum()),upward_hand_table_unloaded_on_source_high=int((yes&air).sum()),
       hand_force_z_in_source_high_bodyweights_mean=float(loads[air,0].mean()),final_release=bool((loads[-3:,1]<.05).all() and (loads[-3:,2]>=.7).all()),
       worst_object_contact_depth_mm=max_pen,position_rms_mm=float(np.sqrt(np.mean(pos**2))),endpoint_position_error_mm=float(pos[-1]),rotation_rms_deg=float(np.sqrt(np.mean(ang**2))),
       max_realized_speed_ratio_arm=float((vmax/lim)[:7].max()),max_realized_speed_ratio_hand=float((vmax/lim)[7:].max()),simulated_substeps=steps,
       official_body_exclusions=len(excluded),additional_static_nonadjacent_diagnostic=unfiltered_r,
       scope='The forward dynamics retains official exclusions. The separate geometric audit removes them only on saved configurations. It checks selected nonadjacent/between-arm/digit classes, not hardware clearance or every possible mechanical pair.')
write_json(out/'physical_audit.json',r);print(out.name,r['upward_hand_table_unloaded_on_source_high'],r['final_release'],r['endpoint_position_error_mm'],unfiltered_r['realized']['frames_with_penetration_over_p5mm'])
