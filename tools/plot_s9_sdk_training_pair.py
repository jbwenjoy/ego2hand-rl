"""Plot original-time physical coverage and sustained grasp for the two SDK training arms."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def plot(summary,out):
    face="C:/Windows/Fonts/msyh.ttc"
    font_manager.fontManager.addfont(face)
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=face).get_name()
    fig,axes=plt.subplots(1,2,figsize=(10,4.1),layout="constrained")
    rows=json.loads(summary.read_bytes())["rows"]
    for arm,label,color,marker in (("cold","从零训练","#236a60","o"),("warm","旧共享权重微调","#b55525","s")):
        data=[r for r in rows if r["arm"]==arm and "executed" in r]
        steps=[r["steps"]/10000 for r in data]
        for ax,field in zip(axes,("executed","longest_streak")):
            ax.plot(steps,[r[field] for r in data],color=color,marker=marker,ms=6,
                    markerfacecolor="white" if arm=="warm" else color,label=label)
    axes[0].set_title("从首帧走了多远")
    axes[0].set_ylabel("实际执行区间数（全程 154）")
    axes[0].set_ylim(0,166)
    axes[1].set_title("举起后能连续承重多久")
    axes[1].set_ylabel("连续合格承重区间数（30 Hz）")
    axes[1].axhline(6,c="#555555",ls=":",lw=1.2,label="抓稳门限（6 个区间）")
    axes[1].set_ylim(0,45)
    for ax in axes:
        ax.set_xticks([0,10.464,20.928,31.392,41.856],["0","10.46","20.93","31.39","41.86"])
        ax.set_xlabel("可可粉罐 SDK 参考训练步数（万）")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
    axes[1].legend(frameon=False)
    fig.savefig(out,dpi=150)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args();plot(args.summary,args.output)
