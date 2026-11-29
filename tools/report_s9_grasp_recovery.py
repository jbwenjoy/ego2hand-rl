"""Summarize actual load transfer and draw the measured S9 switch outcomes."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np

from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


def vertical_load(trace):
    rows=trace["contact_rows"]
    a,b=rows[:,0],rows[:,1]
    obj=trace["object_shape_ids"]
    sign=np.isin(a,obj).astype(float)-np.isin(b,obj).astype(float)
    boundaries=trace["contact_offsets"][::40]
    if len(boundaries)!=len(trace["body_q"]):
        raise ValueError("Substep/frame alignment")
    def force(ids):
        signed_z=rows[:,8]*sign*(np.isin(a,ids)|np.isin(b,ids))
        return np.diff(np.r_[0.,np.cumsum(signed_z)][boundaries])/40
    return force(trace["hand_shape_ids"]),force(trace["support_shape_ids"])


def report(run):
    raw=json.loads((run/"results.json").read_bytes())
    cases=[raw["baseline"],*raw["by_switch"],*raw["partials"]]
    summaries=[]
    for r in cases:
        trace_path=run/f"{r['at']:03d}_{r['mode']}.npz"
        with np.load(trace_path) as t:
            hand,table=vertical_load(t)
        records={str(i):dict(hand_N=hand[i],table_N=table[i]) for i in (25,32,40,47,54,60) if i<len(hand)}
        summaries.append(dict(switch=r["at"],source_frame=r["source_frame"],mode=r["mode"],load_samples=records,
            executed=r["executed"],peak_mm=r["metrics"]["peak_observed_lift_mm"],air=r["supported_air"],
            streak=r["longest_recovery_streak"],lift_recovered=r["lift_recovered"],
            box_penetration_mm=r["metrics"]["max_carton_penetration_mm"],
            self_penetration_mm=r["metrics"]["max_self_penetration_mm"],
            fingertip_rms_mm=r["metrics"]["prefix_fingertip_rms_mm"],
            release=r["physical"]["heldout_gates"]["release"],strict=r["physical"]["numerical_pass"],
            trace=file_pin(trace_path)))
    write_json(run/"load_and_outcomes.json",dict(source=file_pin(run/"results.json"),rows=summaries))
    selected=[r for r in summaries if r["mode"]=="full"]
    font=Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
    fig,axes=plt.subplots(2,1,figsize=(8,5.8),sharex=True,layout="constrained")
    for success,marker,color,label in [(True,"o","#14705b","恢复承重抬升"),(False,"x","#a34c2d","未达到恢复门限")]:
        group=[r for r in selected if r["lift_recovered"]==success]
        if group:
            for ax,field in zip(axes,("peak_mm","air")):
                ax.scatter([r["switch"] for r in group],[r[field] for r in group],c=color,marker=marker,label=label)
    axes[0].axhline(raw["baseline"]["metrics"]["peak_source_lift_mm"],linestyle="--",color="#69727b",label="源示范峰值")
    axes[0].set_ylabel("罐体峰值抬升（mm）")
    axes[1].set_ylabel("由手承重的腾空区间数")
    axes[1].set_xlabel("首次由接手策略发出动作的局部帧（30 Hz）")
    axes[0].legend(frameon=False)
    fig.suptitle("S9 可可粉罐：从共享策略切换到逐条策略")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
    fig.savefig(run/"recovery_by_switch.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    report(p.parse_args().run)
