"""Render the full-budget cold and model-assisted replays for each sealed subject."""
import argparse
from pathlib import Path

import trimesh

from render_hocap_heldout_score import read,render_recorded,verify
from supermimic_research.artifacts import file_pin


def render(study,subject,stream,method,label):
    freeze=read(study/"freeze.json")
    job,=[j for j in read(study/"jobs.json") if j["status"]=="completed"
          and j["job"]==f"{subject}_{stream}_418560_eval"]
    folder=study/Path(job["receipt"]["path"]).parent.name
    receipt=folder/(method+"_result.json")
    verify(receipt,job["receipt"]["sha256"])
    result=read(receipt)
    source_dir=study/subject/"input/source"
    original=source_dir/"source.json"
    src=read(original)
    bundle=verify(study.parent/"phase2_source_selection_v1"/subject/"source_window.zip",freeze["subjects"][subject]["bundle"]["sha256"])
    trace=folder/(method+".npz")
    meta=dict(subject=subject,method=method,steps=418560,status="qualified" if result["formal"]["qualified"] else "failed",
              source_sha256=file_pin(original)["sha256"],score=file_pin(receipt),trace_sha256=file_pin(trace)["sha256"])
    mesh=trimesh.load_mesh(verify(source_dir/"carton_collision.obj",src["geometry"]["hull"]["sha256"]),process=False)
    render_recorded(study,bundle,study/"visual"/f"{subject}_{method}",original,src,
        verify(source_dir/"source_carton.npz",src["source_poses"]["sha256"]),
        verify(source_dir/"kinematics.mjb",read(source_dir/"direct_ik.json")["mjb"]["sha256"]),mesh,trace,
        meta,phase2_result=result,title_label=label)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    a=p.parse_args()
    for s in ("subject_8","subject_9"):
        render(a.study.resolve(),s,"cold_single","actor","逐条冷启动")
        render(a.study.resolve(),s,"shared_actor","world_model","共享策略与世界模型")
