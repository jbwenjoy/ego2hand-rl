from pathlib import Path
import json
import hashlib
root=Path("runs/scan_ring_blind_v1")
read=lambda p:json.loads(p.read_bytes())
cases=read(root/"source_selection.json")["cases"]
names={"G18_1":"绿茶拿铁浓缩液容器","G15_1":"沐浴露瓶","G06_2":"燕麦奶精容器"}
rows=[];preds=[];actual=[];locks=read(root/"predictions_lock.json")
for case,digest in zip(cases,locks["predictions"],strict=True):
 oid=case["object"];pf=root/(oid+"_prediction.json");assert hashlib.sha256(pf.read_bytes()).hexdigest()==digest
 pred=read(pf);replay=read(root/oid/"replay.json")
 for ph in ["before","after"]:
  guess=pred["windows"][ph];r=replay[ph];sim=r["sim"]
  assert guess["stable"]==r["predicted"]
  rows.append(dict(object=oid,name=names[oid],window=ph,source_frames=[case["windows"][ph]["first"],case["windows"][ph]["last"]],parts=len(pred["files"]),
       predicted=[guess["mm"],guess["deg"]],observed=[sim["peak_drift_mm"],sim["peak_rotation_deg"]],distance=guess["direction_error_deg"],
       reset_shift_mm=sim["reset_dz_mm"],predicted_stable=r["predicted"],observed_stable=r["stable"]))
  preds.append(r["predicted"]);actual.append(r["stable"])
summary=dict(agreement=sum(x==y for x,y in zip(preds,actual)),miss=sum(x and not y for x,y in zip(preds,actual)),false_alarm=sum(not x and y for x,y in zip(preds,actual)),rows=rows)
(root/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8")
lines=["# 多方向静置筛查的新物体盲测","","规则冻结为 1、2、4、6° 四圈、每圈八个方向及中心，未做局部加密。每个物体按已冻结的原始最差姿态选择流程生成一次碰撞资产。预测取与示范初始支撑方向最接近的样本，使用前 240 步的峰值；训练后端在同一资产与实测桌面上从真实初态无手回放，采用同一个 5 mm / 5° 判据。六条预测保存并锁定后才启动训练后端。本次固定质量 150 g、均匀凸包估算惯量、滑动摩擦 0.7、1,200 Hz。沿桌面贴合调整初始物体高度，自由运动。","",
"按历史运动导出记录排除已用资产，从未导出过的新录像中按冻结顺序选择三件新物体。三条源示范均为左手，来自两位参与者；评估用移开的固定机器人手作无手静置实验，未运行抓取策略。源窗口分别持续 0.2 s，最小指尖到扫描距离 ≥30 mm，并要求物体本身源位姿稳定。","","|物体|阶段|已选块数|最近采样方向误差|预测 mm / °|实测 mm / °|判定|","|---|---|---:|---:|---:|---:|---|"]
for r in rows:
 x,y=r["predicted_stable"],r["observed_stable"]
 fmt=lambda v:" / ".join(f"{a:.2f}" for a in v)
 lines.append(f"|{r['name']}|{('抓前' if r['window']=='before' else '放后')}|{r['parts']}|{r['distance']:.2f}°|{fmt(r['predicted'])}|{fmt(r['observed'])}|"+("一致，稳定" if x and y else "一致，超限" if not x and not y else "漏报" if x else "误报")+"|")
lines+=["",f"判断一致 {summary['agreement']}/6，漏报 {summary['miss']}，误报 {summary['false_alarm']}。同一物体的两个窗口相关，不能视作六个独立物体。","",
"[冻结协议](../runs/scan_ring_blind_v1/protocol.json) · [源窗口与排除记录](../runs/scan_ring_blind_v1/source_selection.json) · [回放前预测锁](../runs/scan_ring_blind_v1/predictions_lock.json) · [逐窗口指标](../runs/scan_ring_blind_v1/summary.json)"]
Path("docs/scan-ring-blind-validation.md").write_text("\n".join(lines)+"\n",encoding="utf8")
print(summary)
