"""Overlay source and retargeted fingertip positions on the same S9 ego frames."""
import argparse
import io
from pathlib import Path
from zipfile import ZipFile

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import yaml

from compare_wuji_sdk_hocap import RUNS,SOURCES,pinned,read
from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


def render(run):
    source,_=SOURCES["cocoa"]
    with np.load(pinned(read(source)["source_poses"])) as data:
        frames=data["frames"];camera=data["world_from_egocamera"];human=data["world_right_hand21"]
    target=human[:,[4,8,12,16,20]]
    panels=[("HO-Cap 人手标注",target)]
    for title,folder in (("自有 IK · 同一腕位姿","paired_final/cocoa/local_ik"),
                         ("Wuji SDK · 同一腕位姿","paired_final/cocoa/wuji_sdk"),
                         ("Wuji SDK · 固定腕偏移校准","registered_final/cocoa/wuji_sdk")):
        with np.load(run/folder/"trace.npz") as z:
            np.testing.assert_array_equal(z["source_frame_ids"],frames)
            np.testing.assert_array_equal(z["ik_tip_targets"],target)
            panels.append((title,z["ik_tips"]))
    bundle=RUNS/"phase2_source_selection_v1/subject_9/source_window.zip"
    if file_pin(bundle)["sha256"]!=read(bundle.parent/"reservation.json")["source_bundle"]["sha256"]:
        raise ValueError("Source package mismatch")
    seq=read(source)["sequence"]
    out=run/"ego_fingertips.mp4"
    font=ImageFont.truetype("msyh.ttc",17)
    colors=["#ffcb4c","#66ed9a","#51d9ff","#ff8cc9","#bf9bff"]
    w,h=480,270
    def project(pts,pose,lens):
        view=(pts-pose[:3,3])@pose[:3,:3]
        if np.any(view[:,2]<=0): raise ValueError("Unexpected camera depth")
        return np.column_stack(((lens["fx"]*view[:,0]/view[:,2]+lens["ppx"])*w/lens["width"],
                                (lens["fy"]*view[:,1]/view[:,2]+lens["ppy"])*h/lens["height"]))
    with ZipFile(bundle) as archive, imageio.get_writer(out,fps=30,codec="libx264",quality=8,
            macro_block_size=1,output_params=["-threads","1","-movflags","+faststart"]) as writer:
        serial=yaml.safe_load(archive.read(seq+"/meta.yaml"))["hololens"]["serial"]
        lens=yaml.safe_load(archive.read("calibration/intrinsics/"+serial+".yaml"))["color"]
        for i,frame in enumerate(frames):
            rgb=Image.open(io.BytesIO(archive.read(f"{seq}/{serial}/color_{frame:06}.jpg"))).convert("RGB").resize((w,h),Image.Resampling.LANCZOS)
            img=Image.new("RGB",(w*2,(h+32)*2+32),"#18242c");draw=ImageDraw.Draw(img)
            for j,(name,tips) in enumerate(panels):
                x,y=(j%2)*w,(j//2)*(h+32)
                draw.text((x+8,y+3),name,font=font,fill="white")
                y+=32;img.paste(rgb,(x,y))
                for a,b,col in zip(project(target[i],camera[i],lens),project(tips[i],camera[i],lens),colors):
                    ax,ay=a+[x,y];bx,by=b+[x,y]
                    draw.line((ax,ay,bx,by),fill="#ffffff",width=1)
                    draw.ellipse((ax-5,ay-5,ax+5,ay+5),outline="white",width=2)
                    draw.ellipse((bx-3,by-3,bx+3,by+3),fill=col,outline="#222222")
            draw.text((9,(h+32)*2+3),f"源帧 {frame}   白圈：人手指尖标注    彩点：各栏的运动学指尖",font=font,fill="white")
            writer.append_data(np.asarray(img))
    with imageio.get_reader(out) as decoder:
        assert decoder.count_frames()==len(frames) and decoder.get_meta_data()["fps"]==30
        Image.fromarray(decoder.get_data(70)).save(run/"ego_fingertips_preview.jpg",quality=93)
    write_json(run/"visual.json",dict(video=file_pin(out),source=file_pin(bundle),frames=len(frames),fps=30,
        scope="Source-camera kinematic fingertip projection; free-object physics is scored separately."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    render(p.parse_args().run)
