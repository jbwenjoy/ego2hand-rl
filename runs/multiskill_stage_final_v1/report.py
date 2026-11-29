from pathlib import Path
import json
root=Path.cwd();folder=Path(__file__).resolve().parent;r=json.loads((folder/'final_audit.json').read_bytes());assert len(r['source_skill_exclusion'])==3
c=r['costs'];names={'pick':'拿放','spoon':'手内调整','wipe':'擦拭'};targets={'pick':'咖啡容器','spoon':'木勺','wipe':'白板擦'}
def money(k,arm):return (c[k][arm]['target_training_seconds']+c[k][arm]['target_evaluation_seconds'])/60
base=c['pick']['within_837120']['source_training_to_actor_seconds']/60
text=['# Ego → Wuji 三技能独立回放结项报告','',
'2026-11-27。按相同数据和评分目标，未观察到共享权重降低首次严格合格的成本。三类各有一条通过物理预检的独立采集；冷启动与共享权重适配后，合格产量均为 **0/3**。拿放的部分技能明确学会了，白板擦的冷启动也学会了拿起工具。三个样本和一次训练种子只能说明当前配方在这组任务上的表现。','',
'## 实验单位与实际进展','',
'开发集为 HO-Cap 糖果盒、HO-Cap 刷桌和 TACO 勺子连续重定位各一条。独立采集为另一参与者拿取另一件咖啡容器、另一记录与型号的木勺、OakInk2 右手持白板擦擦倾斜白板。开发勺子提供连续的掌内重定位示范；稳定夹持之间的换指仅在独立木勺中有源几何证据。木勺的跨人身份未经核实。场景、阈值、留出角色与指标可追溯至各次评测之前的源收据。[核验清单](../runs/multiskill_stage_final_v1/final_audit.json)','',
'| 技能 | 通过复位检查 / 进入物理预检 | 直接 SDK | 三技能共享、零目标更新 | 从零适配末端 | 共享权重适配末端 |',
'|---|---:|---:|---:|---:|---:|']
for k in names:
 z=r['zero_target'][k];v=r['adaptation'][k];cov=r['coverage'][k];n=v['cold'][-1]['total']
 def covered(numer):return f'{numer}/{n}'
 text.append(f"| {names[k]}，{targets[k]} | {cov['eligible']}/{cov['preflighted']} | {covered(z['direct']['executed'])} | {covered(z['shared']['executed'])} | {covered(v['cold'][-1]['coverage'])} | {covered(v['within_837120'][-1]['coverage'])} |")
text+=['','回放列为从源首帧实际执行的区间数 / 源区间数。每组目标适配预算均为 279,040 步，评测关掉物体辅助并独立重放低层指令。拿放要求跟踪、承重与放稳离手；换指另测掌内转动和两端指头承载转换；擦拭只对标记的手–擦具有载、擦具工作面–板正面有载且切向方向正确的区间计分。','',
'- **拿放。** 冷启动和共享微调首次在 139,520 目标步的检查点同时达到 161/161、49/49 个高位承重区间及稳定放手，但位置与指尖等精度门限未通过。高位段物体相对腕部的位置 RMS 分别为 29.1、55.4 mm。减去平均偏移后的波动只有 2.1、2.3 mm。[同步回放 MP4](../runs/multiskill_pick_phase_review_v1/咖啡容器_同一步数回放对照.mp4)',
'- **木勺。** 四种目标适配各评五个端点，全部在第 47 帧换指窗口前终止。等源预算的含勺预训练末端一度使物体原点升高 15.48 mm，但勺底只升高 0.051 mm，桌面仍有载荷。[两组回放 MP4](../runs/multiskill_stage_final_v1/独立木勺_等预训练预算末端回放.mp4) · [勺底核验](../runs/multiskill_spoon_adaptation_v1/final_lift_check.json)',
'- **白板擦。** 冷启动末端的擦具原点升高 92.7 mm，扫描网格底部升高 65.0 mm，手的向上载荷与桌面卸载连续维持 46 个区间，约 1.53 秒。仅在终止前一个区间有提前的工作面法向接触。共享微调末端的网格底部最高只升高 0.32 mm。两组都未进入第 144 个控制区间开始的源工作时段，合格有载擦拭均为 0/284。板在源数据中的倾角约 70°；四条固定水平面候选均因静置漂移超限。[两组回放 MP4](../runs/multiskill_stage_final_v1/独立白板擦_末端回放.mp4) · [力与几何核验](../runs/multiskill_stage_final_v1/whiteboard_stage_metrics.json)','',
'## 同技能复用与整类技能留出','',
'下面两列都用 209,280 个总预训练步，目标更新为零。排除目标技能的模型从其余两条开发源采样；包含目标技能的模型从全部三条采样。各比较对内初始 actor、critic 和初始计数一致。总训练样本相同，每条源分得的样本数随训练源数量改变。','',
'| 独立目标 | 源含同技能，执行区间 | 整类技能留出，执行区间 | 两组完整合格数 |','|---|---:|---:|---:|']
for k in names:
 f=r['source_skill_exclusion'][k];a=f['with_skill'];b=f['without_skill']
 text.append(f"| {targets[k]} | {a['coverage']}/{a['total']} | {b['coverage']}/{b['total']} | {int(a['qualified'])}/1，{int(b['qualified'])}/1 |")
text+=['','另外，三个单源演员各训练 279,040 步，均在三个合格目标上独立评分，同技能单源迁移和异技能单源迁移均无严格合格。跨技能适配的额外配对在木勺上完成，两组分别执行 41/112 与 39/112，未进入换指。拿放同时换物体与参与者，本实验无法把这两个因素独立归因。[逐技能共享留出对照](../runs/multiskill_shared_leave_one_out_v1/outcomes.json) · [全部单源结果](../runs/multiskill_stage_final_v1/final_audit.json)','',
'## 时间与产量','',
'开发共享策略的有效预算是 837,120 步，三个独训策略各 279,040 步。开发训练样本上的最终回放均未完成各自源片。共享源训练累计 30.03 分钟，含前四次中止的 10.06 分钟；三次独训累计 23.67 分钟。实际尝试步数分别为 1,036,032 和 837,632。[开发训练成本](../runs/multiskill_matched_review_v1/production_cost.json)','',
'| 独立目标 | 冷启动目标训练及评分，分钟 | 共享末端权重的目标训练及评分，分钟 | 首次严格合格 |','|---|---:|---:|---|']
for k in names:text.append(f"| {targets[k]} | {money(k,'cold'):.2f} | {money(k,'within_837120'):.2f} | 两组均未在已评分预算内观察到 |")
tot=sum(money(k,'cold') for k in names);warm=sum(money(k,'within_837120') for k in names)
text+=['',f'三目标的主比较合计，冷启动为 **{tot:.2f} 分钟**，共享复用为 **{base+warm:.2f} 分钟**（预训练只计一次）。合格分子均为零，因此单位合格轨迹成本和等质量加速比均无可定义的实测值。以上为对应训练作业与五次目标评测的墙钟之和。源预处理、人工审核、共享诊断和并行运行的日历时间单列，不将未计时的数据准备视为零成本。',
f"白板共用的两次失败构建按进程消失核对时间保守计为 {r['prior_whiteboard_setup_seconds_upper_bound']/60:.2f} 分钟，另有内存定位、资产等价性复验及正常 GPU 合同检查；该共用额外成本不重复加在两组上。木勺一次初值不匹配的跨技能适配另耗 8.11 分钟，保留成本并排除比较。逐技能留出的额外预训练与回放在专门的账本中，不归入主两臂的单目标成本。[咖啡容器](../runs/multiskill_pick_adaptation_v1/qualification_cost.json) · [木勺](../runs/multiskill_spoon_adaptation_v1/qualification_cost.json) · [白板擦](../runs/multiskill_oakink_wipe_adaptation_compact_v1/qualification_cost.json) · [额外作业](../runs/multiskill_shared_leave_one_out_v1/jobs.json)",'',
'## 结论边界与后续','',
'可可粉罐的前置实验有两个抓姿前缀，每个前缀 8 种腕平移、腕旋转和手指组合。与各自原始前缀逐值核对到干预前，短窗后均交还同一策略，每支独立复放两次。较好前缀的 8 组均保持 43/43 个承重区间，较差前缀为 24–35/43。仅用于解释已训练罐子的局部失败。[同状态因果实验](../runs/multiskill_channel_factorial_v1/factorial.json)',
'目前最有证据的改进点是抓姿建立与物体相对手掌的对齐。糖果盒参考中只移手腕可以增加拇指接触，但两种开发物体都没有一帧同时满足对指接触和 2 mm 穿透要求。后续应保留 SDK 手形先验，联合优化腕指并在带臂模型上检验工作空间及接触承载。多帧固定桌面估计保留为单独待办；这些后续修改须以新版本、独立数据重验。[几何诊断](../runs/multiskill_matched_review_v1/translation_result.json) · [后续计划](current-research-goal.md)']
(root/'docs/multiskill-stage-final.md').write_text('\n'.join(text)+'\n',encoding='utf8')
