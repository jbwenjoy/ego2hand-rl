from pathlib import Path
import json,sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy.spatial.transform import Rotation
import trimesh
sys.path.insert(0,"tools")
from measure_deodorant_bottom import lower_surface

base=Path("runs/deodorant_table_validation_v1");out=Path("runs/deodorant_scan_partition_v1")
font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
plt.rcParams["font.family"]="Microsoft YaHei"
res=[]
for phase,title in [("before","抓前"),("after","放手后")]:
 fig,axs=plt.subplots(2,2,figsize=(8.4,7.2))
 for ri,folder in enumerate(sorted(out.glob("subject*"))[1:]):
    source=json.loads((base/folder.name/"results.json").read_bytes())
    ref=np.load(next((base/folder.name).rglob("reference_inputs.npz")))
    i=list(ref["frames"]).index(source["windows"][phase]["frames"][0])
    p=ref["object_body_position"][i,0].astype(float); p[2]+=source["windows"][phase]["depth_touch"]["reset_dz_mm"]/1000
    r=Rotation.from_quat(ref["object_body_wxyz"][i,0,[1,2,3,0]])
    coef=np.array(source["coeff"]);n=np.r_[-coef[:2],1];n/=np.linalg.norm(n)
    mesh=trimesh.load_mesh(next((base/folder.name).rglob("collision.obj")),process=False)
    v=mesh.vertices*1000;vv=np.column_stack((v[:,0],v[:,2],v@r.inv().apply(n)))
    x=np.arange(-33,34,.4);y=np.arange(-22,24,.4)
    h=lower_surface(vv[mesh.faces],x,y)-vv[:,2].min()
    scan=trimesh.load_mesh("runs/sdk_hand12_data_audit_v1/source/models/G19_3/cleaned_mesh_10000.obj",process=False)
    sv=scan.vertices*1000; ss=np.column_stack((sv[:,0],sv[:,2],sv@r.inv().apply(n)))
    scan_gap=lower_surface(ss[scan.faces],x,y)-ss[:,2].min()
    for ci,mode in enumerate(["single","four"]):
        ax=axs[ri,ci];trace=json.loads((folder/f"{phase}_{mode}.json").read_bytes())
        metrics=json.loads((folder/"metrics.json").read_bytes())[phase][mode]
        init_com=np.array(trace[0]["com"]); gp=init_com.copy();gp[2]=coef[:2]@gp[:2]+coef[2]
        g=r.inv().apply(gp-p)[[0,2]]*1000
        ax.contourf(x,y,np.ma.masked_invalid(h),levels=[-1,1,3,300],colors=["#68b69c","#bfe2d2","#edf0ef"])
        ax.contour(x,y,np.ma.masked_invalid(scan_gap),levels=[1.],colors=["#0d5951"],linewidths=.9)
        if ci:
            ax.axhline(0,color="#666",lw=.7,ls="--");ax.axvline(0,color="#666",lw=.7,ls="--")
        points=[];ts=[];mom=[];load=[];active=[]
        for step in trace:
            f=np.asarray(step["loads_N"]);mask=f>.01
            if not mask.any():continue
            l=np.array(step["local_points"])[mask]*1000;w=np.array(step["world_points"])[mask]*1000
            points.extend(l[:,[0,2]]);ts.extend([step["time_s"]*1000]*len(l))
            force=f[mask].sum(); cop=np.average(w[:,:2],axis=0,weights=f[mask])
            mom.append(cop-np.array(step["com"])[:2]*1000);load.append(force);active.append(step["time_s"])
        mom=np.array(mom);load=np.array(load);t=np.array(active)
        early=t<=.05
        row=dict(subject=folder.name,phase=phase,mode=mode,initial_com_xz=g.tolist(),end_sign=int(-np.sign(r.inv().apply(n)[1])),
                 near_1mm_area_mm2=float((h<=1).sum()*.16),first_contact_xz=points[0].tolist(),
                 initial_50ms_bias_mm=float(np.linalg.norm(np.average(mom[early],axis=0,weights=load[early]))),
                 full_bias_mm=float(np.linalg.norm(np.average(mom,axis=0,weights=load))))
        res.append(row)
        sc=ax.scatter(*np.array(points).T,c=ts,s=12,cmap="plasma",vmin=0,vmax=200,linewidths=0)
        ax.scatter(*g,marker="*",s=165,color="black",edgecolors="white",linewidths=.65,zorder=6)
        ax.set(xlim=(-34,34),ylim=(-23,23),aspect="equal",xlabel="物体系 X (mm)",ylabel="物体系 Z (mm)")
        ax.set_title(("开发 2" if ri==0 else "独立示范")+" · "+("单凸包" if ci==0 else "等外形四块")+f"   {metrics['peak_rotation_deg']:.1f}°")
 fig.suptitle(title+" 0.2 秒内，物体由哪里承重？",fontsize=16,y=.99)
 fig.subplots_adjust(top=.90,bottom=.20,left=.09,right=.98,hspace=.46,wspace=.30)
 fig.text(.5,.11,"★ 初始质心沿重力投影     填色：凸包 ≤1 / 1–3 mm     深色轮廓：扫描 ≤1 mm     虚线：切面",ha="center",fontsize=9)
 cax=fig.add_axes([.27,.062,.46,.015]);fig.colorbar(sc,cax=cax,orientation="horizontal",ticks=[0,50,100,150,200]);cax.set_xlabel("实际承重点出现时间 (ms)，每点法向力 > 0.01 N",fontsize=9)
 fig.savefig(out/(phase+".png"),dpi=160);plt.close(fig)
(out/"support_metrics.json").write_text(json.dumps(res,indent=2))
for a in res: print(a["subject"][:9],a["phase"],a["mode"],a["end_sign"],round(a["near_1mm_area_mm2"]),np.round([a["initial_50ms_bias_mm"],a["full_bias_mm"]],2))

