"""Audit handback outcomes on executed intervals, including vertical force and causal inputs."""
import argparse
from pathlib import Path
import json
import numpy as np

from report_s9_grasp_recovery import vertical_load
from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


def read(p):
    return json.loads(p.read_bytes())


def streak(mask):
    edges=np.diff(np.r_[False,mask,False].astype(int))
    return int(max(np.flatnonzero(edges==-1)-np.flatnonzero(edges==1),default=0))


def audit(folder):
    inputs=read(folder/"inputs.json")
    cfg=read(Path(inputs["config"]["path"].replace("/mnt/d/","D:/")))
    parent=Path(cfg["parent"])
    target=parent/cfg["subject"]
    with np.load(target/"stages/source_intervals.npz") as z:
        air=z["airborne_intervals"]
        source=z["source_poses"]
    with np.load(next((target/"input").rglob("reference_inputs.npz"))) as z:
        wrist_ref=z["robot_root_position"]
        tip_distance=z["tip_to_scan_m"].min(1)
    mapping=read(parent.parent/"hocap_subject1_learned_native_visual_v1/body_mapping.json")
    palm=mapping["body_labels"].index("right_palm_link")
    src_lift=source[:,2,3]-source[0,2,3]
    weight=.15*9.81
    rows=[]
    for path in sorted(folder.glob("[0-9]*.json")):
        case=read(path)
        mode=case["mode"]
        at=case.get("start",case["at"])
        end=case.get("end",case.get("handback"))
        with np.load(path.with_suffix(".npz")) as trace:
            n=case["executed"]
            b=trace["body_q"]
            obj,=np.flatnonzero(np.linalg.norm(b[0,:,:3]-source[0,:3,3],axis=-1)<1e-6)
            lift=b[:,obj,2]-source[0,2,3]
            hand,table=vertical_load(trace)
            loads=trace["substep_contacts"].reshape(n,40,6).mean(1)
            normal_support=air[:n] & (loads[:,0]>=.1*weight) & (loads[:,1]<.05*weight)
            np.testing.assert_equal(np.sum(normal_support),case["supported_air"])
            if "signals" in case:
                sig=case["signals"]
                assert len(sig)==n
                expected=dict(hand_bw=np.r_[0.,hand/weight][:n],table_bw=np.r_[0.,table/weight][:n],
                    relative_wrist_error=np.linalg.norm((b[:-1,palm,:3]-b[:-1,obj,:3])-
                        (wrist_ref[:n]-source[:n,:3,3]),axis=1),tip_distance=tip_distance[:n],lift=lift[:-1])
                for k,values in expected.items():
                    np.testing.assert_allclose([v[k] for v in sig],values,atol=4e-6,rtol=2e-5,err_msg=k)
            if end is not None:
                post=np.arange(n)>=end
                strong=post & normal_support & (lift[1:]>=.5*src_lift.max())
                assert streak(strong)==case["longest_recovery_streak"]
                true_support=strong & (hand>=.7*weight) & (np.abs(table)<=.1*weight)
            else:
                strong=true_support=np.zeros(n,bool)
            after_peak_mm=float(1000*lift[end:].max()) if end is not None and end<=n else None
        rows.append(dict(case=path.stem,group=folder.name,prefix=cfg["prefix"],mode=mode,start=at,handback=end,
            executed=n,complete=n==len(air) and not case["stop"]["failed"],rescue_cycles=case.get("rescue_cycles"),
            post_return_shared=case.get("shared_cycles_after_return"),post_return_air_intervals=case.get("supported_air_after_return"),
            remaining_source_air=int(air[end:].sum()) if end is not None else None,peak_mm=case["metrics"]["peak_observed_lift_mm"],
            post_return_peak_mm=after_peak_mm,post_return_streak=streak(strong),post_return_vertical_streak=streak(true_support),
            lift_recovered=case["lift_recovered"],release=case["physical"]["heldout_gates"]["release"],
            box_pen_mm=case["metrics"]["max_carton_penetration_mm"],self_pen_mm=case["metrics"]["max_self_penetration_mm"],
            strict=case["physical"]["numerical_pass"],exact_repeat=case["exact_repeat"],result=file_pin(path)))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("folders",nargs="+",type=Path)
    a=p.parse_args()
    write_json(a.output,dict(tool=file_pin(__file__),rows=[r for d in a.folders for r in audit(d)]))
