"""Project independently checked terminal target replays onto the original RGB clock."""
from pathlib import Path
import sys,json,io,tarfile,urllib.parse
import imageio.v2 as im
import numpy as np,trimesh
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from supermimic_research.artifacts import verify_file_pin
from supermimic_research.strict_json import write_json
from public_tar import PublicTar
out=Path(__file__).resolve().parent;root=Path.cwd();oakdata=root/'runs/multiskill_oakink_intake_v1'
mode=sys.argv[1];oak=mode=='board'
target=root/'runs'/('multiskill_oakink_whiteboard_eval_v1' if oak else 'multiskill_independent_spoon_v1')
src=json.loads((target/'source/source.json').read_bytes())
with np.load(verify_file_pin(src['source_poses'])) as z:truth=z['world_from_carton'];frames=z['frames']
mesh=trimesh.load_mesh(verify_file_pin(src['geometry']['source']),process=False).convex_hull.vertices
train=root/'runs'/('multiskill_oakink_wipe_adaptation_compact_v1' if oak else 'multiskill_spoon_adaptation_v1')
arms=['cold','within_837120'] if oak else ['cross_209280_paired','within_209280_paired']
labels=['从零适配','三技能共享权重适配'] if oak else ['源训练未见勺子','源训练含另一把勺子']
actors=[]
for a in arms:
 d=train/(a+'_279040_a1');r=json.loads((d/'result.json').read_bytes());assert r['repeat_exact']
 with np.load(d/'trace.npz') as t:x=t['body_q'][:,r['contact_binding']['object_body']].copy()
 actors.append((x[:,:3],Rotation.from_quat(x[:,3:]).as_matrix()))
n=max(len(x[0]) for x in actors);frames=frames[:n]
pics={}
if oak:
 row=json.loads((oakdata/'selected.json').read_bytes())[0];seq=row['seq'];z=np.load(oakdata/seq/'aligned.npz')
 ix=np.searchsorted(z['rgb_indices'],frames);np.testing.assert_array_equal(z['rgb_indices'][ix],frames)
 ids=z['source_frame_ids'][ix]
 rotation=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
 ext=z['world_to_ego'][ix];K=z['intrinsics'][ix]
 archive=PublicTar('https://huggingface.co/datasets/kelvin34501/OakInk-v2/resolve/21705616140d726607027e70d58b7837f442ffd8/'+urllib.parse.quote(row['files']['data']['path']),row['files']['data']['size'],block=1024*1024)
 cam='104422070969'
 def key(name):
  f=Path(name)
  if f.suffix=='.png' and f.stem.isdigit():return f.parent.name,int(f.stem)
 for batch in np.array_split(ids,3):
  _,a,_=archive.locate((cam,int(batch[0])),key);_,b,num=archive.locate((cam,int(batch[-1])),key)
  assert 0<b+num-a+512<65*1024**2
  payload=archive.read(a-512,b+num);at=0;wanted=set(map(int,batch))
  while at+512<=len(payload):
   m=tarfile.TarInfo.frombuf(payload[at:at+512],'utf8','strict');k=key(m.name)
   if k and k[0]==cam and k[1] in wanted:pics[k[1]]=payload[at+512:at+512+m.size]
   at+=512+((m.size+511)//512)*512
 assert set(pics)==set(ids)
else:
 rotation=np.eye(3);ids=frames;ext=np.load(out/'spoon_extrinsic.npy')[frames];K=np.repeat(np.loadtxt(out/'spoon_intrinsics.txt')[None],n,axis=0)
 reader=im.get_reader(root/'runs/multiskill_spoon_support_v1/exchange_068/ego.mp4')
big=ImageFont.truetype('msyh.ttc',18);small=ImageFont.truetype('msyh.ttc',14);w,h=408,256
file=out/('独立白板擦_末端回放.mp4' if oak else '独立木勺_等预训练预算末端回放.mp4')
with im.get_writer(file,fps=15,codec='libx264',pixelformat='yuv420p',quality=8,macro_block_size=None) as video:
 for i,(frame,ident) in enumerate(zip(frames,ids,strict=True)):
  rgb=Image.open(io.BytesIO(pics[int(ident)])).convert('RGB') if oak else Image.fromarray(reader.get_data(int(frame)))
  def project(points):
   xyz=(points@rotation@ext[i,:3,:3].T+ext[i,:3,3])@K[i].T
   assert (xyz[:,2]>0).all()
   uv=xyz[:,:2]/xyz[:,2,None];return uv[ConvexHull(uv).vertices]
  srcuv=project(mesh@truth[i,:3,:3].T+truth[i,:3,3]);curves=[]
  for pos,rot in actors:curves.append(project(mesh@rot[i].T+pos[i]) if i<len(pos) else None)
  cloud=np.concatenate([srcuv,*[c for c in curves if c is not None]]);ctr=(cloud.min(0)+cloud.max(0))/2;size=max(rgb.width*.44,np.ptp(cloud[:,0])+34,(np.ptp(cloud[:,1])+32)*w/h);height=size*h/w
  x,y=np.floor(ctr-[size/2,height/2]).astype(int);cw,ch=int(size),int(height)
  crop=rgb.crop((x,y,x+cw,y+ch)).resize((w,h),Image.Resampling.LANCZOS)
  canvas=Image.new('RGB',(2*w,h+94),'#182127');draw=ImageDraw.Draw(canvas)
  for j,c in enumerate(curves):
   l=w*j;canvas.paste(crop,(l,32));draw.text((l+6,3),labels[j],font=big,fill='white')
   for poly,color in [(srcuv,'#43edce'),(c,'#ffae55')]:
    if poly is None:continue
    uv=(poly-[x,y])*[w/cw,h/ch]+[l,32];points=[tuple(a) for a in uv];draw.line(points+[points[0]],fill=color,width=2)
   caption='回放已终止' if c is None else f'位置误差  {1000*np.linalg.norm(actors[j][0][i]-truth[i,:3,3]):.1f} mm'
   draw.text((l+7,h+35),caption,font=big,fill='white')
  draw.text((6,h+66),f'原片帧 {frame}  ·  青色为源物体凸轮廓，橙色为仿真物体凸轮廓  ·  两组各适配 279,040 步  ·  半速',font=small,fill='white')
  video.append_data(np.asarray(canvas))
if not oak:reader.close()
with im.get_reader(file) as r:assert r.count_frames()==n and r.get_meta_data()['fps']==15;Image.fromarray(r.get_data(max(1,n-7))).save(out/(mode+'_preview.jpg'))
write_json(out/(mode+'_video.json'),dict(file=file.name,frames=n,fps=15,source_frame_ids=frames.tolist(),arms=arms,sim_frames=[len(x[0]) for x in actors]))
