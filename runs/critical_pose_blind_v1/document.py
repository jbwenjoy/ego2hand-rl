import json
from pathlib import Path
root=Path("runs/critical_pose_blind_v1");read=lambda p:json.loads(p.read_bytes())
d=read(root/"report.json");cal=read(root/"calibration.json")["stats"];tim=read(root/"historical_retest_timing.json")
names=dict(G22_4="灰色硅胶锅铲",G01_4="防反弹锤",G02_3="巧克力冲饮粉罐",G04_1="Kodiak 松饼粉摇瓶")
lines=["# 距静置门限的复验区间与新物体盲测","","第一阶段沿用已冻结的多半径八方向筛查。位移或转角超过 5 mm、5° 时直接拦截；二者均通过且任一达到 4 mm、4° 时，使用实测桌面、贴桌后的真实初态和编译凸包运行原生 MuJoCo 240 步。复验仍以 5 mm、5° 为限。低于两个触发值的初筛通过窗口直接通过本级诊断。","","## 历史标定","","12 件物体、24 个窗口，同一窗口只取一个编译凸包版本。17 个初筛通过窗口中，实际相对预测的单侧低估量第 90 百分位分别为 0.69 mm、0.51°，向上取整至半个单位，得到两项均为 1 的余量。这是经验规则，不提供置信覆盖保证。对已通过的窗口做单侧复核，原先拒绝的窗口不在此规则中翻转。","","|距门限的复验宽度（mm / °）|触发数 / 24|原误放中拦住|新增误拒|","|---:|---:|---:|---:|"]
for v in cal["alternatives"]:lines.append(f"|{v['width'][0]:g}|{v['retests']}|{v['intercepted']}/{v['baseline_misses']}|{v['new_false_rejections']}|")
lines+=["","## 主盲测","","四件此前未用于动力学试验的资产和四段动作；三段取自此前研究过其他物体的录像，所选源动作帧区间与先前导出区间严格不重叠。一段来自未用录像。松饼粉实物是瓶形包装。源窗口和对象在预测前确定；两级决策均先锁定，再运行训练后端。","","|新物体|阶段|源帧|初筛 mm / °|实测 mm / °|复验触发|","|---|---|---|---:|---:|---|"]
for r in d["rows"]:
 fmt=lambda a:" / ".join(f"{v:.2f}" for v in a)
 lines.append(f"|{names[r['object']]}|{('抓前' if r['phase']=='before' else '放后')}|{r['frames'][0]}–{r['frames'][1]}|{fmt(r['pred'])}|{fmt(r['actual'])}|{('是' if r['trigger'] else '否')}|")
s=d["stats"]
lines+=["",f"主盲测初筛实际误放 {s['initial_misses']}，触发 {s['triggered']}/{s['windows']}，拦回 {s['intercept']}，事后两级判断与实际一致 {s['final_correct']}/{s['windows']}。若把所有窗口都复验（事后另计），共准备 4 次模型，准备耗时 {s['all_load_compile_s']*1000:.1f} ms，8 次回放耗时 {s['all_replay_s']*1000:.1f} ms。以上为依赖已载入的单进程本机测量，不含数据准备、采集、训练后端或进程启动开销。历史锅铲复验重复 12 次，准备+运行中位数 {tim['median_ms'][2]:.1f} ms，模型已准备时回放中位数 {tim['median_ms'][1]:.2f} ms。","","## 追加真实录像","","在主盲测无触发之后另行登记，用同四件新物体的其他未重叠真实动作补充验证，按预测触发数停止（上限 6 段录像或 2 个触发窗口），不与主盲测合并估计自然触发比例。"]
extra=read(root/"supplement/outcomes.json")
for x in extra:
 g=x["decision"];e=g["exact"];lines.append(f"- {names[x['object']]} {x['sequence']} "+("抓前" if x["phase"]=="before" else "放后")+f"，初筛 {g['mm']:.2f} mm / {g['deg']:.2f}°，"+(f"复验 {e['mm']:.2f} mm / {e['deg']:.2f}°，" if e else "未触发复验，")+f"训练后端 {x['actual'][0]:.2f} mm / {x['actual'][1]:.2f}°。")
lines+=["","[临界区间锁](../runs/critical_pose_blind_v1/band_lock.json) · [历史标定](../runs/critical_pose_blind_v1/calibration.json) · [主盲测决策锁](../runs/critical_pose_blind_v1/predictions_lock.json) · [主盲测结果](../runs/critical_pose_blind_v1/report.json) · [追加预测锁](../runs/critical_pose_blind_v1/supplement/lock.json) · [追加回放结果](../runs/critical_pose_blind_v1/supplement/outcomes.json) · [历史复验计时](../runs/critical_pose_blind_v1/historical_retest_timing.json)"]
Path("docs/critical-pose-retest.md").write_text("\n".join(lines)+"\n",encoding="utf8")
