"""Final paired report; recompute descriptive footprint in the measured table frame."""
import sys
from pathlib import Path
sys.path.insert(0,"tools")
import json
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as R
from validate_geometry_stress import footprint
from validate_nonbottle_compiled import ROOT,DATA,read

def main():
    cases={c["object"]:c for c in read(ROOT/"source_selection.json")["cases"]}
    d=read(ROOT/"report.json"); geom={r["object"]:r for r in read(ROOT/"geometry_rank.json")}
    lines=["# 非瓶类滚动与侧翻风险物体的静置准入盲测","","源几何排名只使用扫描网格及估计质心。对各可支撑方向，将距底部最低点 1 mm 内扫描顶点的投影凸包面积除以整个物体投影面积；候选最低占比须 ≤20%，在缓存优先的各层中按面积占比中位数升序。源示范至少一个端点在标定世界竖直方向的近底面积占比 ≤30%。该面积估计表示近桌面的几何区域，不等于真实载荷面积。六个窗口使用完全相同的筛查规则、编译凸包、贴桌复位和 5 mm / 5° 门限。物体源窗口动态验证之前先锁六个预测。","",
        "|物体|录像 / 帧|阶段|实测桌面法向近底面积占比|预测 mm / °|训练后端 mm / °|判定|","|---|---|---|---:|---:|---:|---|"]
    for r in d["rows"]:
        oid=r["object"];case=cases[oid];w=case["windows"][r["phase"]];pose=R.from_quat(w["pose"][3:])
        coef=np.array(read(ROOT/(oid+"_prediction.json"))["coeff"]);n=np.r_[-coef[:2],1.];n/=np.linalg.norm(n)
        orient=R.from_matrix(trimesh.geometry.align_vectors(n,[0,0,1])[:3,:3])*pose
        mesh=trimesh.load_mesh(DATA/"models"/oid/"cleaned_mesh_10000.obj",process=True)
        frac=footprint(mesh,orient)
        r["measured_table_footprint"]=frac
        label=("抓前" if r["phase"]=="before" else "放手后")
        verdict=("误放" if r["admit"] and not r["stable"] else "误拒" if not r["admit"] and r["stable"] else "正确放行" if r["stable"] else "正确拦截")
        fmt=lambda a:" / ".join(f"{v:.2f}" for v in a)
        lines.append(f"|{r['name']} ({oid})|{case['sequence']} / {w['first']}–{w['last']}|{label}|{frac:.1%}|{fmt(r['pred'])}|{fmt(r['actual'])}|{verdict}|")
    stats=d["all"];lines+=["",f"一致 {stats['correct']}/6；筛查放行 {stats['admit']} 个窗口，其中实际超限 {stats['unsafe_admit']} 个。实际稳定 {stats['stable']} 个，误拒 {stats['false_reject']} 个。窗口成对来自三条示范，几何定向样本不可用于估算全部 Ego 数据的总体误差率。","",
        "[预登记](../runs/nonbottle_compiled_blind_v1/frozen.json) · [扫描排序](../runs/nonbottle_compiled_blind_v1/geometry_rank.json) · [源记录](../runs/nonbottle_compiled_blind_v1/source_selection.json) · [预测锁](../runs/nonbottle_compiled_blind_v1/predictions_lock.json) · [逐窗结果](../runs/nonbottle_compiled_blind_v1/report.json)"]
    (ROOT/"report.json").write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding="utf8")
    Path("docs/nonbottle-compiled-blind.md").write_text("\n".join(lines)+"\n",encoding="utf8")
if __name__=="__main__":main()
