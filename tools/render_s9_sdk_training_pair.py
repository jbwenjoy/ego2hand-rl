"""Render the first load-bearing checkpoint per arm, or its final checkpoint if none passed."""
import argparse
from pathlib import Path
import trimesh

from render_hocap_heldout_score import read,render_recorded,verify
from supermimic_research.artifacts import file_pin


def render(study,continuation=False):
    r=read(study/("progress.json" if continuation else "comparison.json"))
    original=study.parent/"phase2_final_comparison_v1"
    target=original/"subject_9/input/source"
    source_path=target/"source.json"
    src=read(source_path)
    bundle=verify(study.parent/"phase2_source_selection_v1/subject_9/source_window.zip",
                  read(original/"freeze.json")["subjects"]["subject_9"]["bundle"]["sha256"])
    mesh=trimesh.load_mesh(verify(target/"carton_collision.obj",src["geometry"]["hull"]["sha256"]),process=False)
    for arm in ("cold","warm"):
        if continuation:
            usable=[x for review in r[arm]["reviews"] for x in review["scores"] if not x.get("unusable")]
            endpoint=usable[-1]
            selected=dict(steps=endpoint["step"],qualified=endpoint["qualified"],score=endpoint["score"])
        else:
            rows=[x for x in r["rows"] if x["arm"]==arm and "score" in x]
            selected=next((x for x in rows if x["grasp"]),rows[-1])
        pin=selected["score"]
        directory=Path(pin["path"]).parent.name
        score=verify(study/directory/"actor_result.json",pin["sha256"])
        trace=score.with_name("actor.npz")
        meta=dict(subject="subject_9",method=arm,steps=selected["steps"],status="qualified" if selected["qualified"] else "failed",
            source_sha256=file_pin(source_path)["sha256"],score=file_pin(score),trace_sha256=file_pin(trace)["sha256"])
        render_recorded(original,bundle,study/("visual_"+arm),source_path,src,
            verify(target/"source_carton.npz",src["source_poses"]["sha256"]),
            verify(target/"kinematics.mjb",read(target/"direct_ik.json")["mjb"]["sha256"]),mesh,trace,meta,
            phase2_result=read(score),title_label="SDK 冷启动" if arm=="cold" else "SDK 共享权重微调")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("--continuation",action="store_true",help="Render the last usable endpoint from each resumed lineage.")
    a=p.parse_args()
    render(a.study.resolve(),a.continuation)
