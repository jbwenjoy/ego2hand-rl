"""Compare whole-hand kinematic references using the measured source wrist and object poses."""
import argparse
import io
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation
import trimesh
import yaml

from compare_wuji_sdk_hocap import RUNS,SOURCES,pinned,read
from render_hocap_carton import WIDTH,HEIGHT,font,use_source_camera
from supermimic_research.ego.hand_frames import palm_frame
from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


BASE=np.array([5,9,13,17])
FINGERS=np.arange(1,21).reshape(5,4)
COLORS=["#e89a45","#49ab84","#408fc9","#a078c4","#d17488"]


def centered(points):
    poses=np.stack([palm_frame(p[0],p[BASE]) for p in points])
    return (points-poses[:,None,:3,3])@poses[:,:3,:3]


def reference(folder):
    report=read(folder/"report.json")
    model=mujoco.MjModel.from_binary_path(str(pinned(report["mjb"])))
    data=mujoco.MjData(model)
    sites=[model.site(f"right_finger{f}_tip").id for f in range(1,6)]
    anchors=np.array([[model.joint(f"right_finger{f}_joint{j}").id for j in (1,3,4)] for f in range(1,6)])
    palm=model.body("right_palm_link").id
    qids=model.jnt_qposadr[model.actuator_trnid[:,0]]
    with np.load(pinned(report["trace"])) as t:
        wrists,q,box=t["target_wrist"],t["target_finger_q"],t["world_from_carton_source"]
        truth,tip_expected,frames=t["source_right_hand21"],t["ik_tips"],t["source_frame_ids"]
    skeleton=[]; states=[]
    for w,a,o in zip(wrists,q,box,strict=True):
        data.qpos[:3]=w[:3,3]
        data.qpos[3:7]=Rotation.from_matrix(w[:3,:3]).as_quat(scalar_first=True)
        data.qpos[qids]=a
        data.qpos[-7:-4]=o[:3,3]
        data.qpos[-4:]=Rotation.from_matrix(o[:3,:3]).as_quat(scalar_first=True)
        mujoco.mj_kinematics(model,data)
        joints=np.concatenate((data.xanchor[anchors],data.site_xpos[sites,None,:]),axis=1)
        skeleton.append(np.vstack((data.xpos[palm], joints.reshape(20,3))))
        states.append(data.qpos.copy())
    robot=np.stack(skeleton)
    np.testing.assert_allclose(robot[:,FINGERS[:,-1]],tip_expected,rtol=0,atol=1e-9)
    return model,np.stack(states),robot,truth,box,frames


def surface_samples(vertices,n):
    """Deterministic farthest-point sampling of source scan vertices in object space."""
    chosen=[np.argmax(np.linalg.norm(vertices-vertices.mean(0),axis=1))]
    distance=np.full(len(vertices),np.inf)
    for _ in range(1,n):
        distance=np.minimum(distance,np.square(vertices-vertices[chosen[-1]]).sum(1))
        chosen.append(np.argmax(distance))
    return vertices[chosen]


def graph_rms(human,robots,objects,local_samples):
    samples=local_samples@objects[:,:3,:3].transpose(0,2,1)+objects[:,None,:3,3]
    energies=[[] for _ in robots]
    for i,(h,o) in enumerate(zip(human,samples)):
        source=np.vstack((h,o))
        tet=Delaunay(source).simplices
        weights=np.zeros((len(source),len(source)))
        for a,b in combinations(range(4),2):
            j,k=tet[:,a],tet[:,b]
            weights[j,k]=weights[k,j]=np.exp(-30*np.linalg.norm(source[j]-source[k],axis=1))
        weights/=weights.sum(1,keepdims=True)
        for energy,model in zip(energies,robots):
            displacement=np.vstack((model[i]-h,np.zeros_like(o)))
            error=displacement-weights@displacement
            energy.append(np.mean(np.square(error).sum(1)))
    return [1000*np.sqrt(np.mean(e)) for e in energies]


def angles(u,v):
    cosine=(u*v).sum(-1)/(np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1))
    return np.rad2deg(np.arccos(np.clip(cosine,-1,1)))


def shape_metrics(h,r,graph):
    h,r=centered(h),centered(r)
    hvec=np.diff(h[:,FINGERS],axis=2)
    rvec=np.diff(r[:,FINGERS],axis=2)
    return dict(palm_aligned_21point_rms_mm=1000*np.sqrt(np.square(r-h).sum(-1).mean()),
                finger_bone_direction_mean_deg=angles(hvec,rvec).mean(),
                finger_bend_mae_deg=abs(angles(hvec[:,:,:-1],hvec[:,:,1:])-angles(rvec[:,:,:-1],rvec[:,:,1:])).mean(),
                hand_object_laplacian_rms_mm=graph)


def bones(draw,p,color=None):
    def line(points,c,w):
        draw.line([tuple(k) for k in points],fill=c,width=w,joint="curve")
    line(p[[0,5,9,13,17,0]],color or "#727f87",2)
    for f,ids in enumerate(FINGERS):
        c=color or COLORS[f]
        line(p[np.r_[0 if f==0 else ids[0],ids]],c,3 if color is None else 2)
        for x,y in p[ids]:
            draw.ellipse((x-2,y-2,x+2,y+2),fill=c)


def camera_pixels(pts,pose,lens):
    cam=(pts-pose[:3,3])@pose[:3,:3]
    assert np.all(cam[:,2]>0)
    return (cam[:,:2]/cam[:,2,None]*[lens["fx"],lens["fy"]]+[lens["ppx"],lens["ppy"]])*[WIDTH/lens["width"],HEIGHT/lens["height"]]


def video(out,source,models,states,robot,h,objects,frames,cameras):
    w,top_h,shape_h=380,276,210
    labels=["人手示范","自有 IK","Wuji SDK"]
    points=[h,*robot]
    aligned=[centered(p) for p in points]
    # Two orthonormal image axes: oblique across the palm and distal direction.
    basis=np.array([[0,-.94,.342],[-.94,-.117,-.321]]).T
    uv=[p@basis for p in aligned]
    flat=np.concatenate([u.reshape(-1,2) for u in uv])
    lo,hi=flat.min(0),flat.max(0)
    origin=(lo+hi)/2
    scale=min((w-56)/(hi[0]-lo[0]),(shape_h-20)/(hi[1]-lo[1]))
    uv=[(p-origin)*scale+[w/2,shape_h/2] for p in uv]
    src=read(source)
    bundle=RUNS/"phase2_source_selection_v1/subject_9/source_window.zip"
    with ZipFile(bundle) as z:
        seq=src["sequence"]
        serial=yaml.safe_load(z.read(seq+"/meta.yaml"))["hololens"]["serial"]
        lens=yaml.safe_load(z.read("calibration/intrinsics/"+serial+".yaml"))["color"]
        pixel=[np.stack([camera_pixels(p[i],cameras[i],lens) for i in range(len(frames))]) for p in points]
        box_mesh=trimesh.load_mesh(pinned(src["geometry"]["hull"]),process=False)
        corners=trimesh.bounds.corners(box_mesh.bounds)@objects[:,:3,:3].transpose(0,2,1)+objects[:,None,:3,3]
        pix_obj=np.stack([camera_pixels(v,c,lens) for v,c in zip(corners,cameras)])
        combined=np.concatenate([*pixel,pix_obj],axis=1)
        low,high=combined.min(1),combined.max(1)
        zoom=min(WIDTH, max((high-low)[:,0].max()+24,((high-low)[:,1].max()+20)*w/top_h))
        zoom=min(zoom,HEIGHT*w/top_h)
        center=np.clip((high+low)/2,[zoom/2,zoom*top_h/w/2],[WIDTH-zoom/2,HEIGHT-zoom*top_h/w/2])
        height=48+38+top_h+38+shape_h+42
        dest=out/"whole_hand.mp4"
        font_main,font_label,font_small=font(24),font(20),font(16)
        from contextlib import ExitStack
        with ExitStack() as stack:
            renders=[];datas=[]
            for model in models:
                model.vis.global_.offwidth=max(WIDTH,model.vis.global_.offwidth)
                model.vis.global_.offheight=max(HEIGHT,model.vis.global_.offheight)
                model.vis.headlight.ambient[:]=.53
                model.vis.headlight.diffuse[:]=.77
                model.geom_rgba[model.geom_bodyid==model.body("carton").id]=[.18,.53,.76,1]
                renders.append(stack.enter_context(mujoco.Renderer(model,height=HEIGHT,width=WIDTH)))
                datas.append(mujoco.MjData(model))
            writer=stack.enter_context(imageio.get_writer(dest,fps=30,codec="libx264",quality=8,macro_block_size=1,
                output_params=["-threads","1","-movflags","+faststart"]))
            for i,frame in enumerate(frames):
                canvas=Image.new("RGB",(w*3,height),"#f6f6f2");draw=ImageDraw.Draw(canvas)
                draw.text((16,8),"可可粉罐  /  整手运动学重定向",font=font_main,fill="#192c33")
                draw.text((w*3-236,13),f"源帧 {frame}   ·   {i/30:.2f} s",font=font_small,fill="#42585e")
                rgb=Image.open(io.BytesIO(z.read(f"{seq}/{serial}/color_{frame:06}.jpg"))).convert("RGB").resize((WIDTH,HEIGHT))
                images=[rgb]
                for m,d,ren,q in zip(models,datas,renders,states):
                    d.qpos[:]=q[i];mujoco.mj_forward(m,d);ren.update_scene(d)
                    use_source_camera(ren.scene,cameras[i],lens)
                    images.append(Image.fromarray(ren.render().copy()))
                cx,cy=center[i];dh=zoom*top_h/w
                crop=(int(round(cx-zoom/2)),int(round(cy-dh/2)),int(round(cx+zoom/2)),int(round(cy+dh/2)))
                for col,(label,img) in enumerate(zip(labels,images)):
                    x=col*w;draw.text((x+16,52),label,font=font_label,fill="#192c33")
                    canvas.paste(img.crop(crop).resize((w,top_h),Image.Resampling.LANCZOS),(x,86))
                    y=86+top_h
                    draw.text((x+16,y+7),"掌部对齐  ·  21 点骨架" if col==0 else "灰线为同帧人手",font=font_small,fill="#42585e")
                    shift=[x,y+38]
                    if col:bones(draw,uv[0][i]+shift,"#a8afb0")
                    bones(draw,uv[col][i]+shift)
                draw.text((16,height-32),"同一腕位姿、同一源物体位姿   ·   拇 / 食 / 中 / 环 / 小指依次为橙、绿、蓝、紫、粉",font=font_small,fill="#42585e")
                writer.append_data(np.asarray(canvas))
                if frame==887: canvas.save(out/"whole_hand_grasp.png")
    with imageio.get_reader(dest) as decoder:
        assert decoder.count_frames()==len(frames) and abs(decoder.get_meta_data()["fps"]-30)<.001
    return file_pin(dest)


def main(run,out):
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for name,(source,_) in SOURCES.items():
        dirs=[run/"paired_final"/name/k for k in ("local_ik","wuji_sdk")]
        variants=[reference(p) for p in dirs]
        h,obj,frames=variants[0][3:]
        for a,b in zip(variants[0][3:],variants[1][3:]):np.testing.assert_array_equal(a,b)
        robots=[v[2] for v in variants]
        mesh=trimesh.load_mesh(pinned(read(source)["geometry"]["source"]),process=False)
        graph=graph_rms(h,robots,obj,surface_samples(np.asarray(mesh.vertices),50))
        rows.extend(dict(source=name,method=p.name,frames=len(frames),**shape_metrics(h,r,g)) for p,r,g in zip(dirs,robots,graph))
        if name=="cocoa":
            with np.load(pinned(read(source)["source_poses"])) as z: cameras=z["world_from_egocamera"]
            movie=video(out,source,[v[0] for v in variants],[v[1] for v in variants],robots,h,obj,frames,cameras)
    write_json(out/"whole_hand_scores.json",dict(rows=rows,video=movie,tool=file_pin(__file__),
        mapping="Wrist body origin; each finger joint anchors 1,3,4 and tip site. Palm axes from nonthumb bases; no scale fit.",
        graph="Delaunay of 21 source landmarks + 50 deterministic farthest source mesh vertices; source-normalized exp(-30*d_m) neighbor weights. RMS over all 71 nodes and frames, same source object pose both arms. Diagnostic inspired by Eq. 5-7, not SDK loss."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    main(a.run,a.out)
