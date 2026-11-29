from pathlib import Path
import numpy as np,mujoco,json
from supermimic_research.ego.hand_frames import palm_frame
R=Path.cwd();o=R/'runs/g2_wuji_asset_v1/official'
gm=mujoco.MjModel.from_xml_path(str(o/'scene.xml'));nm=mujoco.MjModel.from_binary_path(str(R/'runs/multiskill_relation_pilot_v1/pick/kinematics.mjb'))
digits=('thumb','index_finger','middle_finger','ring_finger','pinky')
def hand(m,g):
 d=mujoco.MjData(m); jids=np.array([m.joint(f'r_{name}_joint{j}' if g else f'right_finger{i}_joint{j}').id for i,name in enumerate(digits,1) for j in range(1,5)])
 d.qpos[m.jnt_qposadr[jids]]=0.;mujoco.mj_kinematics(m,d);w=m.body('r_wrist' if g else 'right_palm_link').id
 rot=d.xmat[w].reshape(3,3);anc=(d.xanchor[jids]-d.xpos[w])@rot;axes=d.xaxis[jids]@rot;frame=palm_frame(np.zeros(3),anc[[4,8,12,16]])
 return jids,(anc-frame[:3,3])@frame[:3,:3],axes@frame[:3,:3],frame
gj,ga,gax,gf=hand(gm,True);nj,na,nax,nf=hand(nm,False)
for j,name in enumerate(digits):
 sl=slice(j*4,j*4+4); print(name,'anchor mm',np.round(1000*np.linalg.norm(ga[sl]-na[sl],axis=1),2),'axis dot',np.round((gax[sl]*nax[sl]).sum(1),3))
print('palm pose G2',gf,'palm pose current',nf)
