"""Align a measured early/late checkpoint pair with the source video around table recontact."""
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh

from render_hocap_heldout_score import read,render_recorded,verify
from supermimic_research.artifacts import file_pin


def render():
    runs=Path(__file__).resolve().parents[1]/"runs"
    study=runs/"s9_torque_slip_recovery_v1"
    origin=runs/"phase2_final_comparison_v1"
    source_dir=origin/"subject_9/input/source"
    source_path=source_dir/"source.json"
    source=read(source_path)
    bundle=verify(runs/"phase2_source_selection_v1/subject_9/source_window.zip",
                  read(origin/"freeze.json")["subjects"]["subject_9"]["bundle"]["sha256"])
    mesh=trimesh.load_mesh(verify(source_dir/"carton_collision.obj",source["geometry"]["hull"]["sha256"]),process=False)
    visuals=study/"visual"
    loads=[]
    for k in (837120,920832):
        folder=study/f"{k}_{k}_at0_xy0_0"
        result=read(folder/"result.json")
        trace=folder/"actor.npz"
        record=dict(steps=k,score=file_pin(folder/"result.json"),trace_sha256=file_pin(trace)["sha256"])
        render_recorded(origin,bundle,visuals/str(k),source_path,source,
                verify(source_dir/"source_carton.npz",source["source_poses"]["sha256"]),
                verify(source_dir/"kinematics.mjb",read(source_dir/"direct_ik.json")["mjb"]["sha256"]),
                mesh,trace,record,phase2_result=dict(source_intervals=result["requested"],executed=result["executed"],
                                                    metrics=result["metrics"]),title_label="纯力矩策略")
        with np.load(trace) as z:
            loads.append(z["substep_contacts"].reshape(-1,40,6).mean(1)[:,1]/(.15*9.81))
    font=ImageFont.truetype("msyh.ttc",17)
    first,last=47,106
    movie=visuals/"source_and_checkpoints.mp4"
    with imageio.get_reader(visuals/"837120/ego_vs_policy.mp4") as early, imageio.get_reader(visuals/"920832/ego_vs_policy.mp4") as late, imageio.get_writer(movie,fps=10,codec="libx264",pixelformat="yuv420p",macro_block_size=1,output_params=["-threads","1","-movflags","+faststart"]) as writer:
        for i in range(first,last+1):
            e,l=Image.fromarray(early.get_data(i)),Image.fromarray(late.get_data(i))
            canvas=Image.new("RGB",(480,912),"#13232a")
            draw=ImageDraw.Draw(canvas)
            for j,(pic,box,title) in enumerate([
                (e,(0,36,640,396),f"原片  ·  局部帧 {i}  ·  三分之一速"),
                (e,(640,36,1280,396),f"837,120 步   桌面载荷 {loads[0][i-1]:.2f} 倍物重"),
                (l,(640,36,1280,396),f"920,832 步   桌面载荷 {loads[1][i-1]:.2f} 倍物重")]):
                y=j*302
                draw.text((9,y+3),title,font=font,fill="white")
                canvas.paste(pic.crop(box).resize((480,270),Image.Resampling.LANCZOS),(0,y+29))
            writer.append_data(np.asarray(canvas))
    with imageio.get_reader(movie) as decoder:
        assert decoder.count_frames()==last-first+1
        Image.fromarray(decoder.get_data(91-first)).save(visuals/"recontact.jpg",quality=93)


if __name__=="__main__":
    render()
