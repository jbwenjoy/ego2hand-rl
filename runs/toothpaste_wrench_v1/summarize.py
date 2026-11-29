from pathlib import Path
import json,numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.spatial.transform import Rotation
font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc");plt.rcParams["font.family"]="Microsoft YaHei"
root=Path("runs/toothpaste_wrench_v1")
fig,axes=plt.subplots(3,2,figsize=(10,8),layout="constrained",sharex=True)
rows={}
for j,phase in enumerate(("before","after")):
 d=json.loads((root/(phase+".json")).read_bytes());rows[phase]={}
 for label,color,name,ls in [("native","#2f67ac","原生筛选器","-"),("training","#ae4132","训练后端","-"),("training_multi","#257b61","训练侧开启多点","--")]:
  trace=d["traces"][label];t=np.arange(1,241)/1.2
  tau=np.array([x["torque"] for x in trace])*1000
  truth=np.array([x["torque_constraint_Nm"] for x in trace])*1000
  rms=np.sqrt(np.mean(np.sum(tau[120:]**2,axis=1)))
  err=float(np.linalg.norm(tau-truth,axis=1).max())
  counts=np.array([sum(c["load"]>.01 for c in x["contacts"]) for x in trace])
  angle=np.array([x["deg"] for x in trace]);f=int(np.where(counts>0)[0][0])
  c=max(trace[f]["contacts"],key=lambda c:c["load"])
  firstmulti=np.flatnonzero(counts>=2);cross=np.flatnonzero(angle>5)
  rows[phase][label]=dict(peak=float(angle.max()),peak_step=int(1+angle.argmax()),first_load=f+1,
      first_local_mm=c["point_local_mm"],first_load_N=c["load"],first_tau_mNm=float(np.linalg.norm(tau[f])),
      multi_steps=int(sum(counts>=2)),first_multi_step=int(firstmulti[0]+1) if len(firstmulti) else None,
      first_cross=int(cross[0]+1) if len(cross) else None,late_torque_rms_mNm=rms,max_constraint_check_error_mNm=err,
      mean_up_force_N=float(np.mean([sum(c['force'][2] for c in x['contacts']) for x in trace])))
  axes[0,j].plot(t,angle,ls,label=name,color=color,lw=1.6);axes[1,j].step(t,counts,ls=ls,color=color,alpha=.75,lw=.9)
  axes[2,j].plot(t,np.linalg.norm(tau,axis=1),ls,color=color,alpha=.8,lw=.9)
 axes[0,j].axhline(5,ls=":",color="black",lw=1);axes[0,j].set_title("抓前 · 源帧 309" if phase=="before" else "放手后 · 源帧 1634");axes[2,j].set_xlabel("时间 (ms)")
for i,lab in enumerate(["相对初态转角 (°)","承重点数 (>0.01 N)","绕质心力矩幅值 (mN·m)"]):
 axes[i,0].set_ylabel(lab)
 for ax in axes[i]:ax.grid(alpha=.2)
axes[0,0].legend(fontsize=8);fig.savefig(root/"comparison.png",dpi=160)
(root/"metrics.json").write_text(json.dumps(rows,indent=2))
for phase,v in rows.items():print(phase,{k:(round(x["peak"],3),round(x["max_constraint_check_error_mNm"],5)) for k,x in v.items()})
