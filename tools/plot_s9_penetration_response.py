"""Compare depth and actual normal load in the two recorded contact windows."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt,font_manager


def plot(source,dest):
    data=json.loads(source.read_bytes())["runs"]
    plt.rcParams["font.family"]=font_manager.FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name()
    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams["axes.unicode_minus"]=False
    fig,axes=plt.subplots(2,2,layout="constrained",figsize=(9,5.6))
    names={"recorded":"原指令","half_dt":"步长减半","hold_fingers":"手指目标暂时保持","both_geoms_6ms":"涉事几何均改为 6 ms"}
    for col,category in enumerate(("box","self")):
        for r in [x for x in data if x["category"]==category]:
            rows=r["rows"];dt=r["dt_ms"]
            t=[(x["tick"]-r["contact_onset"])*1000/1200+x["sub"]*dt for x in rows]
            if r["variant"]=="recorded":
                axes[1,col].plot(t,[x["normal_N"] for x in rows],marker=".",color="#245677")
            axes[0,col].plot(t,[x["depth_mm"] for x in rows],label=names[r["variant"]])
        axes[0,col].set_title(("拇指指垫与罐体","食指末节与中指末节")[col])
        axes[1,col].set_xlabel("相对原轨迹首次穿入（ms）")
        for ax in axes[:,col]:
            ax.axvline(0,c="#888888",ls=":",lw=1)
            ax.grid(axis="y",alpha=.2);ax.spines[["top","right"]].set_visible(False)
    axes[0,0].set_ylabel("几何穿透深度（mm）")
    axes[1,0].set_ylabel("原指令的法向载荷（N）")
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.savefig(dest,dpi=150)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("dest",type=Path)
    a=p.parse_args();plot(a.source,a.dest)
