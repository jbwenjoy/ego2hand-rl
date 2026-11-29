"""Show the measured consequence of handing control back at the 60 mm height trigger."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np

from report_s9_grasp_recovery import vertical_load


def plot(root,out):
    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams["font.family"]=font_manager.FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name()
    plt.rcParams["axes.unicode_minus"]=False
    folder=root/"s9_rule_primary_v1"
    paths=[root/"s9_grasp_recovery_v1/012_full.npz", next(folder.glob("*_raised.npz"))]
    event=json.loads(paths[1].with_suffix(".json").read_bytes())
    start,end=event["start"],event["end"]
    with np.load(root/"phase2_final_comparison_v1/subject_9/stages/source_intervals.npz") as f:
        source=f["source_poses"][:,:3,3]
    fig,(top,lower)=plt.subplots(2,1,figsize=(8.6,6),layout="constrained")
    top.plot(np.arange(len(source)),(source[:,2]-source[0,2])*1000,ls="--",c="#777777",label="源示范")
    for path,label,color in zip(paths,["持续由逐条策略控制","状态触发后交还共享策略"],["#16735e","#a34623"]):
        with np.load(path) as t:
            obj,=np.where(np.linalg.norm(t["body_q"][0,:,:3]-source[0],axis=1)<1e-6)[0]
            z=t["body_q"][:,obj,2]
            h,_=vertical_load(t)
        top.plot(np.arange(len(z)),1000*(z-source[0,2]),color=color,label=label,lw=2)
        if path==paths[1]:
            top.scatter([len(z)-1],[1000*(z[-1]-source[0,2])],color=color,marker="x",s=65)
        lower.plot(np.arange(len(h))+.5,h,color=color,marker=".",label=label)
    top.axvspan(start,end,color="#ddebe8",alpha=.4,zorder=-1)
    for ax in (top,lower):
        ax.axvline(end,color="#423633",lw=1,ls=":")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        ax.set_xlabel("局部帧（源起始帧 811）")
    top.set_ylabel("罐体抬升（mm）")
    top.legend(frameon=False,fontsize=9)
    lower.set_xlim(end-6,end+8)
    lower.set_xticks(np.arange(end-6,end+9,2))
    lower.set_ylabel("手对罐的向上合力（N）")
    lower.axhline(.15*9.81,color="#777777",ls="--",label="罐体自重")
    lower.legend(frameon=False,fontsize=9)
    fig.suptitle(f"S9 抓握恢复：第 {start} 帧介入，第 {end} 帧交还")
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=150)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    plot(a.runs,a.output)
