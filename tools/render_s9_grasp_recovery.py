"""Render an S9 handover trace in the source camera with the switch recorded in the caption."""
import argparse
from pathlib import Path
import trimesh

from render_hocap_heldout_score import read,verify,render_recorded
from supermimic_research.artifacts import file_pin


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("at",type=int)
    p.add_argument("--receiver",choices=("original","fitted"),help="Render a receiver-training handback instead of a rescue-policy switch")
    p.add_argument("--from-start",action="store_true",help="Render a single receiver from the original scene reset")
    a=p.parse_args()
    if a.from_start and (a.at!=0 or a.receiver is None):
        p.error("Choose a receiver and frame 0 for the standalone reset study")
    parent=a.run.resolve().parent/"phase2_final_comparison_v1"
    folder=parent/"subject_9/input/source"
    source_path=folder/"source.json"
    src=read(source_path)
    receipt=a.run/(f"{a.receiver}_{a.at}.json" if a.receiver else f"{a.at:03d}_full.json")
    if a.from_start:
        receipt=a.run/a.receiver/"actor_result.json"
    r=read(receipt)
    trace=receipt.with_name("actor.npz") if a.from_start else receipt.with_suffix(".npz")
    bundle=verify(parent.parent/"phase2_source_selection_v1/subject_9/source_window.zip",
                  read(parent/"freeze.json")["subjects"]["subject_9"]["bundle"]["sha256"])
    mesh=trimesh.load_mesh(verify(folder/"carton_collision.obj",src["geometry"]["hull"]["sha256"]),process=False)
    record=dict(subject="subject_9",method=a.receiver or "shared_then_cold",steps=418560 if a.receiver else 209280,switch_frame=a.at,
        status="functional_lift_recovered" if r.get("recovered",r.get("lift_recovered")) else "no_functional_recovery",
        source_sha256=file_pin(source_path)["sha256"],score=file_pin(receipt),trace_sha256=file_pin(trace)["sha256"])
    out=a.run/(f"visual_{a.receiver}_{a.at}" if a.receiver else f"visual_{a.at:03d}")
    label={"original":"原共享策略","fitted":"微调共享策略"}.get(a.receiver,"逐条策略")
    if a.from_start:
        record["status"]="qualified" if r["formal"]["qualified"] else "failed"
        record["switch_frame"]=None
    render_recorded(parent,bundle,out,source_path,src,
        verify(folder/"source_carton.npz",src["source_poses"]["sha256"]),
        verify(folder/"kinematics.mjb",read(folder/"direct_ik.json")["mjb"]["sha256"]),mesh,trace,record,
        phase2_result=dict(executed=r["executed"],source_intervals=154,metrics=r["metrics"]),
        title_label=f"{label}从首帧独立执行" if a.from_start else f"局部第 {a.at} 帧切换到{label}")
