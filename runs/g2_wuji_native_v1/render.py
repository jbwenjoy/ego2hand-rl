from pathlib import Path
from itertools import product
import numpy as np,json,trimesh
from PIL import Image,ImageDraw,ImageFont
import mujoco,imageio.v2 as imageio
from supermimic_research.artifacts import verify_file_pin
from supermimic_research.strict_json import write_json
out=Path(__file__).resolve().parent;case=out/'coffee_fixed_placement_search';m=mujoco.MjModel.from_xml_path(str(case/'ego_g2.xml'));d=mujoco.MjData(m)
with np.load(case/'independent_replay.npz') as z:states=z['qpos'].copy()
with np.load(case/'arm_hand_reference.npz') as z:target=z['object_reference'].copy();frames=z['source_frames'].copy()
ref=json.loads(next(Path('runs/multiskill_independent_pick_extra_2/prepared/flash').rglob('export.json')).read_bytes());asset=next(p for p in ref['asset_pins'] if p['path'].endswith('collision.obj'));geo=trimesh.load_mesh(verify_file_pin(asset),process=False)
verts=np.array(list(product(*zip(*geo.bounds))));edges=[(i,j) for i in range(8) for j in range(i+1,8) if sum(verts[i]!=verts[j])==1]
opt=mujoco.MjvOption();opt.geomgroup[2]=0
wide=mujoco.MjvCamera();wide.lookat[:]=[.32,-.06,.96];wide.azimuth=125;wide.elevation=-14;wide.distance=2.3
close=mujoco.MjvCamera();close.azimuth=125;close.elevation=-20;close.distance=.61
font=ImageFont.truetype('msyh.ttc',17);small=ImageFont.truetype('msyh.ttc',14);w,h=416,290
video=out/'G2整机_右臂和舞肌手拿放.mp4'
with mujoco.Renderer(m,height=h,width=w) as rnd,imageio.get_writer(video,fps=15,codec='libx264',pixelformat='yuv420p',quality=8,macro_block_size=None) as writer:
 for i,state in enumerate(states):
  d.qpos[:]=state;mujoco.mj_kinematics(m,d);mujoco.mj_forward(m,d);actual=d.body('ego_object').xpos.copy()
  pose=target[i];close.lookat[:]=.5*(actual+pose[:3,3]);canvas=Image.new('RGB',(2*w,h+68),'#16212a');draw=ImageDraw.Draw(canvas)
  for j,(cam,label) in enumerate([(wide,'G2 crsB 整机'),(close,'自由物体回放 · 青框为源参考包围盒')]):
   rnd.update_scene(d,camera=cam,scene_option=opt)
   if j:
    positions=verts@pose[:3,:3].T+pose[:3,3]
    for a,b in edges:
     g=rnd.scene.geoms[rnd.scene.ngeom];rnd.scene.ngeom+=1
     mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array([.12,.9,.85,1.],np.float32))
     mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,.0011,positions[a],positions[b])
   canvas.paste(Image.fromarray(rnd.render()),(w*j,28));draw.text((w*j+6,2),label,font=font,fill='white')
  err=1000*np.linalg.norm(actual-pose[:3,3]);draw.text((6,h+33),f'源帧 {frames[i]}    ·    物体位置误差 {err:.1f} mm    ·    右臂 7 关节 + 手指 20 关节    ·    仿真半速',font=small,fill='white')
  writer.append_data(np.asarray(canvas))
with imageio.get_reader(video) as check:assert check.count_frames()==len(frames) and check.get_meta_data()['fps']==15;Image.fromarray(check.get_data(81)).save(out/'preview.jpg')
write_json(out/'render.json',dict(file=video.name,frames=len(frames),fps=15,source_fps=30,case=case.name))
