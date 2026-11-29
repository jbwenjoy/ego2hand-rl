from pathlib import Path
from itertools import product
import json
import numpy as np,trimesh,mujoco,imageio.v2 as im
from PIL import Image,ImageDraw,ImageFont
from supermimic_research.artifacts import verify_file_pin
out=Path(__file__).resolve().parent
def pin(p):
 s=p['path'];return verify_file_pin(dict(p,path='D:/'+s[7:]) if s.startswith('/mnt/d/') else p)
def read(p):return json.loads(p.read_bytes())
font=ImageFont.truetype('msyh.ttc',20);small=ImageFont.truetype('msyh.ttc',17)
for spoon in (False,True):
 if not spoon:
  case=Path('runs/g2_wuji_native_v1/coffee_fixed_placement_search');model=mujoco.MjModel.from_xml_path(str(case/'ego_g2.xml'))
  states=np.load(case/'independent_replay.npz')['qpos'];a=np.load(case/'arm_hand_reference.npz');target=a['object_reference'];frames=a['source_frames'];body='ego_object'
  src=read(Path('runs/multiskill_independent_pick_extra_2/source.json'));inputs=read(pin(src['input_frames'])); title='G2 右臂与舞肌手';name='咖啡容器_G2与真人同步回放'
 else:
  base=Path('runs/multiskill_independent_spoon_v1');folder=Path('runs/multiskill_spoon_adaptation_v1/within_209280_paired_279040_a1')
  model=mujoco.MjModel.from_binary_path(str(base/'kinematic/kinematics.mjb'));a=np.load(folder/'trace.npz');rep=read(folder/'result.json');assert rep['repeat_exact']
  q=a['joint_q'];ob=a['body_q'][:,rep['contact_binding']['object_body']];states=np.tile(model.qpos0,(len(q),1))
  for joint,xyz,quat in [('wrist_free',q[:,:3],q[:,3:7]),('carton_free',ob[:,:3],ob[:,3:])]:
   j=model.jnt_qposadr[model.joint(joint).id];states[:,j:j+3]=xyz;states[:,j+3:j+7]=quat[:,[3,0,1,2]]
  states[:,model.jnt_qposadr[model.actuator_trnid[:,0]]]=q[:,7:27];body='carton'
  src=read(base/'source/source.json');s=np.load(pin(src['source_poses']));target=s['world_from_carton'][:len(q)];frames=s['frames'][:len(q)]
  reader=im.get_reader('runs/multiskill_spoon_support_v1/exchange_068/ego.mp4');title='Wuji 灵巧手';name='木勺_Wuji与真人同步回放'
 mesh=trimesh.load_mesh(pin(src['geometry']['source']),process=False)
 corners=np.array(list(product(*zip(*mesh.bounds))));edges=[(i,j) for i in range(8) for j in range(i) if np.count_nonzero(corners[i]!=corners[j])==1]
 data=mujoco.MjData(model);cam=mujoco.MjvCamera();cam.azimuth=125 if not spoon else 100;cam.elevation=-18 if not spoon else -35;cam.distance=.70 if not spoon else .58
 opts=mujoco.MjvOption();opts.geomgroup[2]=0
 if spoon:
  opts.geomgroup[2]=0
  model.vis.headlight.active=1
  model.vis.headlight.ambient[:]=.65
  model.vis.headlight.diffuse[:]=.8
  model.geom_rgba[model.geom('carton_collision').id]=[.75,.38,.14,1.]
  cam.distance=.46
  title='Wuji 灵巧手（勺子碰撞体）'
 video=out/(name+'.mp4');w,h=480,320
 with mujoco.Renderer(model,height=h,width=w) as ren,im.get_writer(video,fps=15,codec='libx264',quality=8,pixelformat='yuv420p',macro_block_size=None) as writer:
  for i,fr in enumerate(frames):
   if spoon:pic=Image.fromarray(reader.get_data(int(fr)))
   else:
    assert inputs[i]['frame']==fr
    with Image.open(pin(inputs[i]['ego_rgb'])) as f:pic=f.convert('RGB')
   data.qpos[:]=states[i];mujoco.mj_forward(model,data);actual=data.body(body).xpos;cam.lookat[:]=(target[i,:3,3]+actual)/2
   ren.update_scene(data,camera=cam,scene_option=opts);points=corners@target[i,:3,:3].T+target[i,:3,3]
   for a,b in edges:
    g=ren.scene.geoms[ren.scene.ngeom];ren.scene.ngeom+=1
    mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array([.10,.98,.81,1],np.float32))
    mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,.0014,points[a],points[b])
   canvas=Image.new('RGB',(2*w,h+76),'#182127');draw=ImageDraw.Draw(canvas)
   pic.thumbnail((w,h),Image.Resampling.LANCZOS);canvas.paste(pic,((w-pic.width)//2,33+(h-pic.height)//2));canvas.paste(Image.fromarray(ren.render()),(w,33))
   draw.text((8,2),'真人头戴原片',font=font,fill='white');draw.text((w+8,2),title+' · 仿真回放',font=font,fill='white')
   err=np.linalg.norm(actual-target[i,:3,3])*1000
   draw.text((8,h+39),f'源帧 {fr}   ·   青框：同一时刻的 Ego 物体位姿   ·   位置误差 {err:.1f} mm   ·   半速',font=small,fill='white')
   writer.append_data(np.asarray(canvas))
 if spoon:reader.close()
 with im.get_reader(video) as chk:
  assert chk.count_frames()==len(states)==len(frames) and chk.get_meta_data()['fps']==15
  Image.fromarray(chk.get_data(len(frames)//2)).save(out/(name+'.jpg'))
 print(len(frames),video.stat().st_size)
