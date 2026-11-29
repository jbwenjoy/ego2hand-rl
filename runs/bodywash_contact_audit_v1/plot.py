import numpy as np,json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.spatial.transform import Rotation
root=Path("runs/bodywash_contact_audit_v1")
def read(k):return json.loads((root/(k+".json")).read_bytes())
names=["native","training","native_exact_training_graph","training_bottom_full"];ds=[read(k) for k in names]
colors=["#206bb2","#b64028","#954f99","#278061"]; labels=["原生 · 原凸包","训练 · 64 点","原生 · 导入训练侧 64 点","训练 · 仅恢复瓶底"]
font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc");plt.rcParams["font.family"]="Microsoft YaHei"
fig,axes=plt.subplots(2,1,figsize=(7.6,5.8),layout="constrained");ms=np.arange(1,241)/1.2
for j,d in enumerate(ds):
 sty="--" if j>=2 else "-"
 axes[0].plot(ms,[t["angle_deg"] for t in d["steps"]],sty,color=colors[j],label=labels[j])
 tau=np.array([t["torque_Nm"] for t in d["steps"]])*1000
 axes[1].plot(ms[:60],np.linalg.norm(tau[:60],axis=1),sty,color=colors[j])
axes[0].set(ylabel="相对初始转角 (°)",title="同一初态下，交换瓶底凸包会交换摇摆结果");axes[0].legend(ncol=2,fontsize=8)
axes[1].set(xlabel="时间 (ms)",ylabel="接触力矩幅值 (mN·m)",title="首 50 ms 内，桌面对瓶体质心的力矩")
for ax in axes:ax.grid(alpha=.2)
fig.savefig(root/"comparison.png",dpi=175)
for k,d in zip(names,ds):
 ts=d['steps']; print(k,[(s,np.round(np.sum([x['torque_Nm'] for x in ts[:s]],axis=0)/1200*1000,3).tolist()) for s in [60,120]],d['metrics']['first_5deg'])
