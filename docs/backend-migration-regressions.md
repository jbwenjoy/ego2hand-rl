# 仿真与训练后端迁移回归

保留 `main@b092aca` 的历史输入和原验收阈值。回归分别验证旧实验可复现、新环境能够执行正确的阶段、以及记录的低层控制可以独立再积分。不同设备或求解器产生的数值差异要在这一口径下单独核对。

## 纸盒

| 对照 | 位置 RMS | 腾空承重 | 独立重放 |
| --- | --- | --- | --- |
| Windows 原生 MuJoCo 3.11.0 重放旧低层控制 | 6.596 mm | 51/51 | 141 帧的状态逐值一致 |
| WSL 原生 MuJoCo 3.11.0 重放相同低层控制 | 59.13 mm | 见回放证据 | 相同输入及版本号下，平台仍改变了数值轨迹 |
| CPU Warp 3.11.0 重放旧低层控制 | 169.31 mm | 51/51 | 物体跟踪及独立一致性均超限 |
| CPU Warp 3.11.0 读取已修正的腕指目标、实时计算控制 | 6.606 mm | 51/51 | 状态逐值一致，所有冻结门限通过 |
| RTX 5090 Warp 3.11.0 读取相同腕指目标、实时计算控制 | 6.504 mm | 51/51 | 现场状态通过物理门限，低层指令在独立 GPU 重放中失稳 |

两种闭环运行使用存档中已修正的腕位姿与手指目标，同一模型和首帧。GPU 现场采集采用 `nconmax=512` 和 `njmax=1536`。默认容量的独立 GPU 重放曾在第 4,086 子步达到容量门限。提高容量后，一次独立重放仍出现位姿分叉，另一次出现非有限状态。容量超限与数值分叉分别记账。

在锁定的 Warp 1.17.0 / MuJoCo Warp 3.11.0 上，GPU 方盒静置正对照默认产生 4 个接触点，末端高度约 0.300 m。开启 `DeterministicMode.RUN_TO_RUN` 后产生 0 个接触点，末端高度降到 −0.499 m。这一组合下不能以该选项取代独立回放校验。[上游已记录的凸碰撞问题](https://github.com/google-deepmind/mujoco_warp/issues/1635)

沿用已调好的闭环目标可以复现动作阶段。依赖同一平台、物理实现和完整初始化的低层指令需要在对应的配置中验收。当前训练环境按照每个物理子步检查异常时钟与 Warp 容量，验收会拒绝出现这些异常的轨迹。测试也覆盖了原生 MuJoCo 在失稳后自动重置、仍返回有限位置且首步时钟正常的情况。

## G2 带臂拿放

`prepare-g2` 读取源关节目标、原首帧、源腾空掩码与对应步长的原生回放状态。转换后的相对路径摘要包可以在 Windows 与 WSL 间拷贝。编译发生在资产原路径可读取的环境中，重放直接读取编译包。

```text
ego2hand prepare-g2 --scene <ego_g2.xml> --reference <arm_hand_reference.npz>
  --initial <independent_replay.npz> --airborne <stages.npz> --baseline <coffee_1.npz>
  --subdivide 1 --out <bundle>
ego2hand replay-g2 <bundle> --engine native --out <native-evidence>
ego2hand replay-g2 <bundle> --engine warp --device cpu --disable-noslip --out <warp-evidence>
```

半步长用 `coffee_2.npz` 和 `--subdivide 2`。两个包复现相同原始指令摘要，并保留 30 Hz 累计边界的 33/34 子步节奏。Windows 原生两档状态逐值一致。载荷的归并顺序改变造成舍入误差，按 1e-12 倍自重核验。

原生场景启用 5 次 NoSlip 迭代，Warp 3.11.0 在导入时明确拒绝。以 `--disable-noslip` 单独将其置零，可使 CPU Warp 和 GPU Warp 使用同一输入完成对照。原生关闭 NoSlip、两档 CPU Warp 和两档 GPU Warp 均为 49/49 个高位区间承重并完成释放。CPU Warp 的位置 RMS 分别为 37.47 和 37.48 mm，GPU Warp 分别为 38.08 和 37.99 mm。全部仍高于历史位置 RMS 门限 20 mm。包内模型及原生回归仍保留 NoSlip 配置。

## 回归入口

`tests/test_ego_tracking_contract.py` 使用小型程序化场景覆盖指令限制、物体被动、时间连续性、部分复位、Warp 容量以及 G2 的指令插值。真实实验测试使用 `EGO2HAND_REGRESSION_INPUTS` 指定外部数据清单。无需提交资产、检查点或录像。

```json
{
  "legacy_root": "<main checkout including the frozen runs>",
  "carton_reference": "<prepared qualified carton reference directory>",
  "g2_bundles": {"1": "<original timestep bundle>", "2": "<half timestep bundle>"},
  "ppo_reference": "<prepared kinematic carton reference directory>",
  "ppo_run": "<original develop PPO run directory>",
  "ppo_v1_controls": "<original develop CPU inference controls.npz>",
  "ppo_resume_run": "<original smoke run directory>",
  "ppo_resume_config": "<original smoke TOML>",
  "ppo_v1_continuation_state": "<original runner continuation model.pt>",
  "flash_python": "<frozen FlashCHORD v0.4.0 WSL Python>",
  "flash_newton15_overlay": "<optional Newton 1.5.2 package directory>",
  "flash_upstream": "<optional frozen FlashCHORD v0.4.0 source checkout>",
  "flash_checkpoint_directory": "<paired FlashSAC state and replay checkpoint directory>",
  "flash_checkpoint_steps": 279040,
  "flash_resume_ledger": "<optional frozen whiteboard adaptation jobs.json>"
}
```

在各环境运行 `python -m pytest tests/test_ego_tracking_contract.py tests/test_ego_tracking_regressions.py`。原生实验的逐值对照使用 Windows，Warp 和原 FlashCHORD 对照使用各自 WSL 环境。未提供清单时，真实实验用例标为跳过。

用 `EGO2HAND_GPU_REGRESSION=1` 加跑纸盒现场物理评分，以及配置了 `flash_resume_ledger` 时的历史 FlashSAC 断点实跑。GPU 评分使用独立的现场门限，重放存档时仍单独核查独立积分误差。

首版 `develop` PPO 的 CPU 推理继续支持原检查点，控制、初态和状态序列逐值一致。相同起始检查点和配置在 CPU Warp 上续训 32 个环境步，按原实验使用一个 PyTorch 计算线程时，新旧 runner 的 actor、critic 和优化器状态逐值一致。改变 CPU 线程配置会影响训练更新。

冻结的 FlashSAC 白板擦检查点包含 43,691 条可恢复经验。旧校验模板只分配上游 11 个奖励项，该检查点还包含第 12、13 列指–物关系和工具面推进。按原采集顺序恢复后，同一 JAX 环境分别导入 `main` 与 `develop` 的代码，均完成更新 8,686 → 8,687。原始 learner、更新后的状态与优化器、更新指标的摘要均一致。采用原求解器的 CUDA 训练入口从同一检查点成功恢复，继续采样 64 个环境步并完成 2 次更新。检查点加载仍验证数据、模型、训练课程与配对文件标识。求解器源文件的新旧摘要仅在已核验的 Newton 1.2.0 与 MuJoCo Warp 3.8.1 依赖组合中允许转换。

二阶段汇总可用 `python tools/summarize_phase2_final.py --artifact-root "$LEGACY"` 从原工作区读取材料。`main` 与 `develop` 对同一批材料生成的汇总 JSON 一致。已有的三个 `contact6` 宽度 512 的 Torch 模型也在两个版本分别导出并重放，轨迹状态和终止信号逐值一致。历史拟合评分脚本仍校验实际拟合器源摘要，遇到不同版本直接拒绝。

## 白板擦的物理模型

冻结的 FlashCHORD 环境通过 1/1200 秒和 1/2400 秒的回归。已从 Newton 的实际子步接口记录有效控制，擦具的广义外力和笛卡尔外力均为零。原场景的 MJCF 单独重编译后，支撑面会在重力下下落。旧运行中支撑面固定，实际 Warp 模型还改写了关节 armature、碰撞几何、约束参数及求解惯量统计量。

固定支撑面后，直接重放 MJCF 在 Warp 3.8.1 和 3.11.0 上仍未抬起擦具。恢复旧运行时模型字段后，首次超过 1 mm 的物体位置差从第 22 子步推迟到第 2,892 子步，末端仍偏离约 106 mm。使用同一有效模型、同一状态和 warm-start 的 13 次单步对照全部逐值一致。补齐 Newton 的状态往返转换和关节限速后，两版分别用独立的数据对象重放自己记录的 5,040 个物理子步，积分前后的广义位置与速度均逐值一致。

Newton 1.2.0 搭配 MuJoCo Warp 3.11.0 时会调用已移除的 `ls_parallel`。Newton 1.5.2 可初始化同一场景。其 builder 里的关节目标采用关节坐标布局，球关节带有四元数填充。迁移配置先投影到旧的自由度顺序，再保留 FlashCHORD 对球关节腕力矩的局部坐标约定，以及旧版零碰撞 `gap` 和直接刚度／阻尼形式的关节限位 `solref`。接触容量显式设为 4,096，超限时终止回归。[Newton 依赖变更](https://github.com/newton-physics/newton/releases/tag/v1.5.0)

在 1/1200 秒的原策略控制对照中，提供容量后仍为 0 个腾空承重区间。只恢复腕力矩坐标后为 40 个，进一步恢复模型字段后为 41 个，历史值为 46 个。半步长时，新旧分别为 43 和 47 个承重区间。修正后首子步的 `qpos`、`qvel`、`ctrl`、广义和笛卡尔外力输入一致。首步积分输出的 `qvel` 最大差为约 `4.17e-7`，后续接触演化仍出现分叉。用旧 actor 在新版重新闭环推理时，两次 CPU 运行逐值一致，均执行 119/538 个区间、承重 41 个区间、抬升约 76.14 mm，并在接触工作面之前终止。

二阶段修正指令在冻结环境中执行 163/538 个区间，双侧达载 18 个区间，连续 0.60 秒。首次推进的有向投影比为 0.912，第一次换向为 −0.149。新版执行同一存档时，在第 117 个区间触发物体跟踪终止，源工作面区间从 144 开始，终止前双侧达载为 0。相邻三个区间 116、117、118 的手部法向载荷依次为 4.52、0.76、0 倍自重；旧版约为 7.66、7.68、7.67 倍自重。区间 118 的载荷来自终止后的诊断重放。用相同位姿目标实时重算腕反馈的诊断在区间 118 终止。旧版保留了原工作面结果，新版仍需恢复抓稳和带载接触。

冻结环境里运行 `python tools/check_ego_tracking_legacy.py wipe --legacy-root "$LEGACY" --out "$WORK/wipe"` 可核查两档步长。以 `wipe-bridge` 重积分记录的低层控制并检查物体外力为零。以 `wipe-corrected` 核查修正轨迹、载荷和换向。新版可在原 Python 旁安装覆盖包并显式选择配置。

```bash
uv pip install --no-deps --python "$FLASH_PY" --target "$WORK/flash-warp311" \
  -r environments/flash_warp311_overlay.txt
PYTHONPATH="$WORK/flash-warp311:$PWD/src" "$FLASH_PY" tools/check_ego_tracking_legacy.py \
  wipe-bridge --physics-profile warp311 --legacy-root "$LEGACY" --out "$WORK/wipe-new-bridge"
```

这两种配置均使用冻结的 `V2D_ASSETS_DIR` 数据路径。`tools/eval_multiskill_relation_pilot.py` 和 `tools/run_wuji_multiref_flashsac.py` 也接受 `--physics-profile warp311`。新版 FlashSAC 以显式留出内单条适配模式验证了混合训练入口，采样 24 步，完成 9 次原生 critic、10 次世界模型、9 次想象 actor 更新。

## SAC 对照入口

在现有 PPO 环境旁为 RSL-RL 6.0.0 安装独立目录。仅对 SAC 命令设置模块搜索路径，PPO 继续使用锁文件中的 5.4.2。mjlab 1.6.0 的 Python 依赖声明仍锁定 5.4.2，SAC 复用它的仿真层与本项目的环境接口。

```bash
uv pip install --no-deps --target "$WORK/rsl6" 'rsl-rl-lib==6.0.0'
PYTHONPATH="$WORK/rsl6" ego2hand train-sac --reference "$REF" \
  --config configs/ego_tracking_sac.toml --out "$WORK/sac"
PYTHONPATH="$WORK/rsl6" ego2hand infer --reference "$REF" --run "$WORK/sac" \
  --device cpu --out "$WORK/sac-infer"
```

训练结果包括模型、已填充的回放槽和仿真续训状态。`train-sac --resume <run>` 从上一个训练分段的末尾恢复。可以调整本次 `iterations`，其余配置、参考、设备和依赖版本须匹配。续训回归在 CPU Warp 上覆盖预热、环形缓冲区回绕和部分复位，连续跑与分三段恢复所得的模型、优化器、经验池、仿真状态、探索噪声和随机数状态逐值一致。只包含模型和经验池的早期 SAC 检查点仍可推理。

回归也检查真实末帧观测进入经验池、critic 更新次数、actor 加载与独立回放。此入口用于在相同 mjlab 任务上比较 PPO 与 RSL-RL 6.0.0 SAC。它采用 RSL-RL 自己的实现，旧 FlashSAC 检查点由冻结的 JAX 环境读取。CPU 分段续训的逐值结论适用于所测模拟配置，GPU 回放已有独立数值分叉用例。

在首版 PPO 使用过的原始纸盒运动学参考上，SAC 以相同环境步预算完成 139,520 步及 436 次 critic 更新，保存 131,072 条经验。CPU Warp 独立回放逐值一致。PPO 和 SAC 均只执行 52/140 个控制区间，两种学习器在这条示范上均未抬起纸盒。

可用 `configs/ego_tracking_sac_imagination.toml` 启用 Torch 世界模型。同权重的 JAX/Torch 对照覆盖先验预测、奖励、终止与截断、掩码损失及想象 actor 梯度。混合 SAC 在 CPU Warp 的连续训练和分段续训所得状态逐值一致。CUDA 上也验证了经验池、辅助模型状态和随机数状态可恢复，实际继续采样、学习并保存。纸盒的同预算 CUDA 试验完成 538 次世界模型和 522 次想象 actor 更新，CPU Warp 独立回放逐值一致，仍停在 52/140 区间。
