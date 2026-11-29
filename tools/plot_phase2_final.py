"""Plot coverage and cumulative qualified yield directly from the audited Phase 2 cost ledger."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def plot(summary, output):
    font=Path("C:/Windows/Fonts/msyh.ttc")
    if not font.is_file():
        font=Path("/mnt/c/Windows/Fonts/msyh.ttc")
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams["axes.unicode_minus"]=False
    arms=summary["arms"]
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout="constrained",sharey=True)
    colors=["#226b4e","#225a94","#ac5127"]
    labels=["逐条冷启动","共享策略","共享策略＋世界模型"]
    for ax,s,title in zip(axs,["subject_8","subject_9"],["S8 · 262 个控制区间","S9 · 154 个控制区间"]):
        for (key,a),color,name,marker in zip(arms.items(),colors,labels,["o","s","^"]):
            rows=[r for r in a["endpoint_scores"] if r["subject"]==s]
            ax.plot([r["endpoint"]/1e4 for r in rows],[100*r["executed"]/r["requested"] for r in rows],
                    marker=marker,color=color,label=name,lw=2,ms=6,fillstyle="none" if key=="shared_actor" else "full")
        ax.set(title=title,xlabel="目标适配环境步（万）",xticks=[0,10.464,20.928,31.392,41.856],xticklabels=["0","10.46","20.93","31.39","41.86"],ylim=(0,105))
        ax.grid(axis="y",alpha=.25)
        ax.spines[["top","right"]].set_visible(False)
    axs[0].set_ylabel("从首帧实际执行的轨迹比例（%）")
    axs[0].legend(loc="upper left",frameon=False)
    fig.suptitle("留出动作的执行长度",fontsize=16)
    output.mkdir(exist_ok=True,parents=True)
    fig.savefig(output/"heldout_coverage.png",dpi=155)
    plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(9,5.2),sharex=True,layout="constrained")
    xmax=max(a["allocated_wall_bounds_s"][1] for a in arms.values())/60
    for ax,a,color,label in zip(axes,arms.values(),colors,labels):
        pts=a["cumulative_points"]
        times=[0,*[p["wall_s"]/60 for p in pts]]
        counts=[0,*[p["passed"] for p in pts]]
        ax.step(times,counts,where="post",color=color,lw=2)
        ax.scatter(times[2:],counts[2:],s=20,color=color)
        lo,hi=np.asarray(a["allocated_wall_bounds_s"])/60
        ax.plot([lo,hi],[counts[-1]]*2,color=color,ls="--",lw=1.5)
        ax.text(.98,.66,f"{label}    {lo:.1f}–{hi:.1f} 分钟",transform=ax.transAxes,ha="right",color=color)
        ax.set(ylim=(-.2,2.2),yticks=[0,1,2],xlim=(0,xmax+3))
        ax.spines[["top","right"]].set_visible(False)
    axes[1].set_ylabel("累计合格轨迹数")
    axes[-1].set_xlabel("计入共享预训练与失败评测的单方案分配墙钟（分钟）")
    fig.suptitle("相同物理验收下的累计产出",fontsize=16)
    fig.savefig(output/"qualified_vs_wall.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    plot(json.loads(args.summary.read_bytes()),args.output)
