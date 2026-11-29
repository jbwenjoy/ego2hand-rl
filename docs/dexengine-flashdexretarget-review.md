# DexEngine 与 FlashDexRetarget 对 Wuji 修轨的参考价值

2026-11-27。DexEngine 值得用作同源示范的外部基线。已有证据最直接地支持两件事：能以一次训练摊销一批已知示范的成本；当输出要求带臂执行时，提前求整段可达的手臂参考，比浮腕修正完成后再补 IK 更可靠。对未见示范的零样本修复、对真实关节电流观测的适配、对我们严格门限下的单位成功成本，还需本地对照。[DexEngine 论文](https://arxiv.org/html/2611.33579v1) · [作者的实验说明](https://github.com/wongyun-yu/DexEngine/blob/v0/experiments/README.md)

## 同基准比较

作者从已通过源数据与运动学筛查的 520 条 CHORD 双手 TACO 片段中抽取 64 种不同的动作、工具、目标组合，每种一条，使用 SharpA。下表的 GPU·分钟为一张 L40S 上的 RL 训练时间除以同包片段数。ADD-AUC 衡量物体网格顶点轨迹。最优列从每条 64 次 rollout 中取最优，平均列衡量随机执行一次的预期表现。[表 2 与附录 E.2–E.3](https://arxiv.org/html/2611.33579v1#A5.SS2)

| 配置 | 每条 GPU·分钟 | 最优 ADD-AUC | 平均 ADD-AUC |
|---|---:|---:|---:|
| FlashDexRetarget 浮腕，64 条一组 | 44.7 | 0.86 | 0.77 |
| DexEngine 浮腕，64 条一组 | 2.8 | 0.93 | 0.89 |
| DexEngine 带臂，64 条一组 | 3.9 | 0.90 | 0.83 |
| DexEngine 带臂，单条独训 | 290 | 0.97 | 0.96 |

浮腕对浮腕约 16 倍，其中训练步数约差 2.4 倍，每步开销约差 6.7 倍。不同网络、输入、算法和课程共同改变了结果。方法的得分在选优与平均两种口径下都领先。FlashDexRetarget 原论文用 RTX 3090、来自三个数据集的 50 条动作，并另做 200、500、1,000 条规模试验，回答的是不同的比较问题。[FlashDexRetarget 原论文](https://arxiv.org/html/2610.01849v1#S4)

## 对接本项目

- **数据入口与分母。** DexEngine 提供 HO-Cap、TACO 读取和 RB-Y1＋Wuji Hand 2 资产。论文附表 S4 中，Wuji 2 在 HO-Cap 有 234 条通过手臂可达检查、204 条通过物理修正。实际配对要逐条核验源序列、对象、切段和时间映射；未入库也需要计数。[作者数据接口](https://github.com/wongyun-yu/DexEngine/blob/v0/docs/datasets.md) · [附表 S4](https://arxiv.org/html/2611.33579v1#A5.SS1)
- **手臂。** 该管线先搜索整段场景摆位和连续 IK 分支，再用 PPO 修正腕平移、腕旋转、手指关节，在线差分 IK 驱动真实仿真臂。若先研究纯抓握，可用浮腕分支隔离修正配方；若研究机械臂可执行的示教数据，再在同参考上比较带臂和事后补 IK。[方法](https://arxiv.org/html/2611.33579v1#S3.SS3)
- **观测和物理条件。** 原法 actor 使用指尖接触力和物体物性等特权观测。其 Wuji 2 配置采用 beta2 手模型并将实际驱动力矩上限设为额定值的 2.14 倍以匹配目标指尖力。比较时记录模型版本和力限，把原配方与本项目的纯关节力矩观测分组。另记录重定时、人工支撑、复位保持和碰撞过滤。[Wuji 手配置](https://github.com/wongyun-yu/DexEngine/blob/v0/configs/robots/hands/wuji2.yaml) · [附录 C](https://arxiv.org/html/2611.33579v1#A3)
- **技能验收。** DexEngine 的 Sweep 要求手有载握持且工具接触目标时实际移动，我们的刷头工作面、有符号切向进展和握柄滑移可提供互补证据。FlashDexRetarget 的表面点几何和未来 10 帧参考编码，适合作为提前区分抓紧、换指、工具接触阶段的独立消融。[Sweep 验收](https://arxiv.org/html/2611.33579v1#A5.SS10) · [未来参考编码](https://arxiv.org/html/2610.01849v1#S3)

建议先挑一条已证实能抓起的可可粉罐和一条当前失败的刷具开发示范，固定模型与对象初态，用同一台 5090 报从首帧一次执行和多次采样选优两种产量。依次核对抓握建立、手/桌承重、工作面接触、方向、跟踪、穿透和释放，分别报告源原速与重定时。计入筛片、摆位、IK、训练、采样、失败和独立复算。若在已知示范上确有优势，再做同包批量修复及独立采集留出。本文为原始资料评估，未在本机复现两种外部方法。

**比从头重训更便宜的第一步已找到。** 逐行核对官方 Wuji 2 E5 清单，与我们已取回的四段 TACO 原片精确交集为两条：`brush_eraser_plate__20231027_045`（219 个记录步）和 `brush_eraser_plate__20231103_049`（206 步）。两行均为 `keep=1 / Sweep / bi-2obj`。这些是真实的双手扶靶对照；重定时、切段和摆位需通过源帧映射对齐。该清单不能证明我们的单手 HO-Cap S4 刷具或 TACO 勺子候选有通过记录，也不能证明两条正例通过我们的门限。建议先按数据访问条款取这两段机器人记录，使用已审过的原片评估工作面和握柄，再决定是否启动同卡修正实验。[固定版本的 E5 清单](https://github.com/wongyun-yu/DexEngine/blob/c1d631d08be288b099fc23822fe5f0394ddac00e/experiments/sim_eval/split/wuji2_e5_clips.tsv) · [本地源片和目标运动审核](../runs/multiskill_intake_v1/taco_target_motion.json)
