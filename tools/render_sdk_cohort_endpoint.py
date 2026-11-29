"""Render the measured physical prefix with original cohort frames at source speed."""
import argparse
from pathlib import Path

import trimesh

from render_hocap_heldout_score import read, render_recorded, verify
from supermimic_research.artifacts import file_pin


def render(folder, score_path, out, steps, label):
    source_path=folder/"source.json"
    src=read(source_path)
    src_data=verify(Path(src["source_poses"]["path"]),src["source_poses"]["sha256"])
    kinematics=read(folder/"kinematics.json")
    model=verify(folder/"kinematics.mjb",kinematics["mjb"]["sha256"])
    hull=verify(Path(src["geometry"]["hull"]["path"]),src["geometry"]["hull"]["sha256"])
    score=read(score_path)
    method=score["method"]
    trace=score_path.with_name(method+".npz")
    root=Path(__file__).resolve().parents[1]
    record=dict(method=method,steps=steps,source_sha256=file_pin(source_path)["sha256"],score=file_pin(score_path),
                trace_sha256=file_pin(trace)["sha256"],source_role=src["role"])
    render_recorded(root/"runs/sdk_shared_cohort_table_v2",root/"runs/sdk_hand12_data_audit_v1/source",
                    out,source_path,src,src_data,model,trimesh.load_mesh(hull,process=False),trace,
                    record,phase2_result=score,title_label=label)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("folder","score","out"):
        p.add_argument(name,type=Path)
    p.add_argument("steps",type=int)
    p.add_argument("label")
    a=p.parse_args()
    render(a.folder.resolve(),a.score.resolve(),a.out.resolve(),a.steps,a.label)
