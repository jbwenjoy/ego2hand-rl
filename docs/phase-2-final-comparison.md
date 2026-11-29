# 第二阶段留出评测

**2026-11-23 19:33:59（北京时间），全部正式训练与评分结束。** 在两个新参与者、两个新物体、每条 418,560 个目标适配步及一个目标训练种子的条件下，三种方案各产出 **0/2 条严格合格轨迹**。共享策略加入经过开发筛选的可微模型后，没有增加合格条数，无法估算达标加速比。逐条冷启动在 S9 上两次学会完整拿放，仍有跟踪和接触误差。[逐端点结果、原生步数与成本曲线数据](../runs/phase2_final_comparison_v1/outcomes_and_costs.json)

正式比较使用 S8 的 G06_1 及 S9 的 G07_2。每个对象都在单独的源窗口中，源示范、原始扫描、评测规则和三份世界模型权重在生成目标动作前一起登记。比较的世界模型干预是推理时的局部候选筛选。两个共享组复用完全相同的适配策略检查点，因此两者的差异可归于动作选择。逐条冷启动提供独立的从零训练对照。[冻结方案](../configs/phase2_final_comparison.json) · [输入与模型摘要](../runs/phase2_final_comparison_v1/freeze.json)

| 留出动作 | 源控制区间 | 需接触的运动区间 | 明确腾空区间 | 首帧几何超限 |
|---|---:|---:|---:|---|
| S8，G06_1 | 262 | 126 | 112 | 盒–桌穿透 3.61 mm，门限 2 mm |
| S9，G07_2 | 154 | 91 | 43 | 手自碰穿透 1.15 mm，门限 0.5 mm |

两条示范按各自原始手、物体和桌面复位，在发出动作前即观察到上述超限。正式分数以原生积分期间的实际物理子步为准，结果按源阶段同时记录跟踪、承重和离手。两个 150 g 物体在 6 ms 配置上分别通过 CPU 和 CUDA 的静置及 50 mm 落桌力平衡检查。[首帧检查](../runs/phase2_final_comparison_v1/initial_geometry.json) · [S8 源阶段](../runs/phase2_final_comparison_v1/subject_8/stages/contract.json) · [S9 源阶段](../runs/phase2_final_comparison_v1/subject_9/stages/contract.json)

零目标更新时评测共享 actor 及其加世界模型的版本。目标学习采用 192 个环境，训练种子 42、复位种子 43，四个端点为 104,640、209,280、313,920、418,560 环境步。两种训练初始化都使用相同的空回放和新 critic。每个端点重新加载 actor，从源首帧无物体辅助评分。只有通过整段源阶段及数值门限，并通过两次独立实际指令重放和载荷校验的轨迹，才计入合格产出。失效检查点和未通过样本保留在分母中。[逐作业账本](../runs/phase2_final_comparison_v1/jobs.json)

## 零目标更新结果

| 留出动作 | 共享 actor 执行区间 | 加模型执行区间 | 两组最高抬升（mm） |
|---|---:|---:|---:|
| S8 | 66/262 | 73/262 | 0.00 / 2.11 |
| S9 | 18/154 | 19/154 | 3.26 / 3.09 |

两组均为 0/2，四次实际控制前缀在独立复算中的最大状态差均为零。S8 多执行的 7 个区间只说明终止较晚，抬升仍很小。[S8 共享策略](../runs/phase2_final_comparison_v1/subject_8_shared_actor_0_eval_a1/actor_result.json) · [S8 加模型](../runs/phase2_final_comparison_v1/subject_8_shared_actor_0_eval_a1/world_model_result.json) · [S9 共享策略](../runs/phase2_final_comparison_v1/subject_9_shared_actor_0_eval_a1/actor_result.json) · [S9 加模型](../runs/phase2_final_comparison_v1/subject_9_shared_actor_0_eval_a1/world_model_result.json)

## 适配后的动作

| 示范与方法 | 104,640 步 | 209,280 步 | 313,920 步 | 418,560 步 | 全预算最高抬升 |
|---|---:|---:|---:|---:|---:|
| S8 冷启动 | 66 | 65 | 66 | 66/262 | 0.53 mm |
| S8 共享策略 | 66 | 65 | 65 | 72/262 | 21.08 mm |
| S8 共享策略＋世界模型 | 66 | 65 | 66 | 72/262 | 4.11 mm |
| S9 冷启动 | 68 | **154** | 57 | **154/154** | 127.40 mm |
| S9 共享策略 | 67 | 65 | 67 | 67/154 | 0.71 mm |
| S9 共享策略＋世界模型 | 67 | 66 | 66 | 67/154 | 3.71 mm |

表中为从源首帧实际执行的控制区间数。S8 源动作最高抬升 259.73 mm，三种方案都在抬升阶段因物体跟踪误差提前终止。S9 共享组也在举起阶段失去跟踪。S9 冷启动首次走完全段出现在 209,280 步，纸盒抬高 145.74 mm，源动作为 137.97 mm，43 个明确腾空区间全部由手承重，末段放稳离手。位置 RMS 26.17 mm、指尖 RMS 34.44 mm、末帧误差 29.92 mm，分别超过 20、20、15 mm 门限。该检查点盒体最大穿透 2.02 mm，手自碰 1.15 mm。相同方法在 313,920 步提前终止，训练步数增加时完整性没有单调改善。[首次完整拿放](../runs/phase2_final_comparison_v1/subject_9_cold_single_209280_eval_a1/actor_result.json)

S9 冷启动在全预算端点的位置与姿态 RMS 为 23.65 mm、3.56°，末帧位置误差 13.83 mm；40/43 个明确腾空区间由手支撑，指尖 RMS 为 34.68 mm，盒体和手自碰穿透分别为 2.73、2.35 mm。即使单列首帧自碰，其他门限仍有独立失败。全部 28 个推理端点都重放了实际低层指令，独立复算的前缀状态最大差为零。未出现需要额外第二次完整合格复验的端点。[全预算冷启动记录](../runs/phase2_final_comparison_v1/subject_9_cold_single_418560_eval_a1/actor_result.json)

![分预算的源轨迹执行比例](figures/phase2/heldout_coverage.png)

四段全预算视频以源相机逐帧对齐，画面止于各自实际执行的末帧。两种共享方案的全预算逐指标对照与视频使用同一来源，所有完整动作和提前终止都纳入分母。[S8 冷启动](../runs/phase2_final_comparison_v1/visual/subject_8_actor/ego_vs_policy.mp4) · [S8 加世界模型](../runs/phase2_final_comparison_v1/visual/subject_8_world_model/ego_vs_policy.mp4) · [S9 冷启动](../runs/phase2_final_comparison_v1/visual/subject_9_actor/ego_vs_policy.mp4) · [S9 加世界模型](../runs/phase2_final_comparison_v1/visual/subject_9_world_model/ego_vs_policy.mp4)

## 墙钟和合格产出

| 独立部署方案，两条目标合计 | 共享 actor 预训练（分） | 接触模型采集、拟合及开发验证（分） | 目标阶段有逐项计时部分（分） | 总分配墙钟（分） | 占用 5090（小时） |
|---|---:|---:|---:|---:|---:|
| 逐条冷启动 | 0 | 0 | 20.21 | 20.21–24.87 | 0.232 |
| 共享策略 | 54.20 | 0 | 20.08 | 74.28–78.94 | 1.133 |
| 共享策略＋局部世界模型 | 54.20 | 8.37 | 19.62 | 82.19–86.85 | 1.133 |

每种方案分配了 837,120 个目标适配环境步。两个共享方案使用相同的目标策略检查点；实际研究去重后，16 段训练共采集 1,674,240 步。38 个正式作业全部正常退出，4 次被动物理检查、16 次训练、18 次评分作业（合计 28 个策略端点）共占用 5090 **0.451 小时**，正式批次自首个作业开始到末个作业结束共 **43 分 15 秒**。此前共享预训练和世界模型 CPU 实验在正式批次前完成。

成本以已有源包及开发回放为起点，包含失败端点。共享策略承担第一阶段该训练流的全部预训练成本。为了让比较包含模型选择的代价，模型方案承担整批 6 ms 的五次采集、12 个模型拟合和开发评分，共 502.05 秒。只计两个训练源的新增采集和全套拟合为 219.74 秒。目标阶段中，两个共享端点在同一进程评分，各自扣除另一个端点的实测评分时间，并各自承担启动开销。目标耗时相差约 27 秒，受提前终止和进程计时影响。两种部署合计成本相差 **7.91 分钟**，成功数相同。

墙钟下界计入实测源准备、加载、独立力校验、训练和评分。共同区间的上界把源方案冻结到首个正式作业之间剩余的全部墙钟也分配给准备阶段，其中含空闲及其他开发活动。采集原始视频、历史人工开发和较早 20 ms 方案的探索另计。由于三组在所有观测点的合格条数均为零，首条合格耗时、每成功一条的 GPU 小时与同质量加速比均无法估计。下图实点为实际评分点，虚线为共同准备成本的不确定区间。

![三种方案的累计合格条数与分配墙钟](figures/phase2/qualified_vs_wall.png)

## 接触响应与结论边界

原生 MuJoCo 的开发纸盒还做了同一起点的抓取时序干预。三组的腕参考、指令及实际状态在第 20 帧前后开始分叉前已逐值核对至第 20 帧。以载荷大于 0.01 N 的手盒接触点为样本，按法向冲量加权计算切向相对速度 RMS。在下降段（区间 81–111），原时序、最多延后半帧、最多提前半帧分别为 **28.0、72.9、28.2 mm/s**。延后方案末帧偏离 115.5 mm。这说明仅核对峰值抬升会遗漏明显的相对滑动。此项为开发纸盒原生控制器证据，与留出训练计时单列。[时序、接触冲量和切向滑动复算](../runs/phase2_final_comparison_v1/development_timing_slip.json)

FlashCHORD 开发阶段已按示范、动作阶段、观测、模型宽度和种子展开三步扰动响应。以新开发示范人工抓姿、种子 318、宽度 192 为例，48 个可分辨方向的余弦中位数从原观测的 0.365 提升到增强观测的 0.724，幅值比中位数从 0.134 提升到 0.208。这些人工抓姿的候选没有通过局部联合物理门限。正式使用的 512 宽模型在新动作上有小幅角点排序收益，但部署时面对更大的 actor 残差，而且在已有的 13 个候选中可能没有能建立抓握的动作。原生穷举在开发动作上也未恢复抓取。[分阶段方向、幅值和排序误差](../runs/phase2_final_comparison_v1/stage_response.json) · [开发对照](phase-2-contact6-online.md)

本轮负结论适用于已测试的两条留出动作、一个适配种子和冻结的三步候选筛选方案。它直接回答了新增世界模型推理能否在同一共享 actor 上提高这批数据的产出。完整训练与同动作比较也说明，局部接触预测有改善的场景，与能够从首帧独立建立夹持的策略之间，仍然存在实测差距。

另在用于开发的 S1 离线纸盒姿态上，复核共享 actor 周围的局部动作。分别从抬升、保持、下降阶段的第 48、70、94 帧初始化，清零速度，执行一个无辅助物理子步，随后对 13 个候选分别积分三步，并重复零修正核对。原生穷举相对 actor 的角点 RMS 最多可减少 0.331、0.092、0.038 mm。模型在三个起点都选择了第 2 个非零编号的候选，其实际角点 RMS 与原 actor 在 0.001 mm 精度下一致。三个 actor 窗口都出现手盒载荷、桌面载荷为零，峰值盒体穿透在 1.42–1.78 mm 之间。第 70 帧起点本身尚无手盒载荷；这组检验评估的是从指定姿态开始的局部响应，不能用于声称策略可以自行建立稳定抓握。[三种局部方法的原生逐候选记录](../runs/phase2_final_comparison_v1/development_loaded_actor.json)

## 复现

1. 在仓库根目录按[本地环境](environment.md)准备原生和 WSL FlashCHORD 环境。[源准备工具](../tools/prepare_phase2_final_sources.py)读取冻结配置及 S8/S9 源包，生成新目录中的源参考和 IK 输入；Windows 与 WSL 共用同一工作目录。
2. 对两个目标使用 `stage_frozen_hocap_evaluation.py verify` 生成 Parquet，再用 `fetch_heldout_depth_frames.py` 获取预先规定的两个机位、三个时间点，按目视审阅的首末桌面支撑用 `freeze_hocap_source_stages.py evidence` 和 `freeze` 生成独立区间掩码。原始材料及摘要随[正式冻结记录](../runs/phase2_final_comparison_v1/freeze.json)登记。
3. [正式驱动](../tools/run_phase2_final_comparison.py)在 WSL 下接受 `--out`、`--config configs/phase2_final_comparison.json`、`--upstream`、`--bulk`。逐作业的精确命令、运行时间、退出码和结果摘要保存在 [jobs.json](../runs/phase2_final_comparison_v1/jobs.json)。
4. 在 WSL 的仿真环境中执行 `python tools/summarize_phase2_final.py runs/phase2_final_comparison_v1 runs/phase2_final_comparison_v1/outcomes_and_costs.json`。该工具核查 16 个训练收据、28 个推理端点、原始物体轨迹和实际检查点摘要。Windows 原生环境运行 `render_phase2_final.py` 生成视频、`plot_phase2_final.py` 生成图，并可用 `phase2_stage_response.py` 和 `phase2_contact_timing_slip.py` 重算分阶段诊断。两个后端版本与冻结物理配置均见[方案及输入清单](phase-2-world-model-retargeting.md)。
