import json, numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc");plt.rcParams["font.family"]="Microsoft YaHei"
root=Path("runs/critical_enriched_v1");report=json.loads((root/"report.json").read_bytes())
fig,axs=plt.subplots(1,len(report),figsize=(5.2*len(report),4.2),layout="constrained",squeeze=False)
for ax,(k,s) in zip(axs[0],report.items()):
 for ph,marker in [("before","o"),("after","s")]:
  for truth,color in [(True,"#297a60"),(False,"#ba4935")]:
   rows=[r for r in s["rows"] if r["stable"]==truth and r["phase"]==ph]
   if not rows:continue
   ax.scatter([max(r["first_stage"])/5 for r in rows],[max(r["exact"]["mm"],r["exact"]["deg"])/5 for r in rows],marker=marker,color=color,s=45,alpha=.82,edgecolors="white",linewidths=.5,label=("抓前" if ph=="before" else "放后")+" · "+("实测稳定" if truth else "实测超限"))
 ax.axhline(1,ls="--",color="#444",lw=1);ax.set(xlim=(.79,1.01),xlabel="初筛峰值 / 门限",ylabel="真实初态复验峰值 / 门限",title=("全新录像" if k=="new_recordings" else "旧录像中的全新动作"));ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.savefig(root/"critical_scatter.png",dpi=165)
