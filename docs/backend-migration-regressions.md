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
  "flash_checkpoint_directory": "<paired FlashSAC state and replay checkpoint directory>",
  "flash_checkpoint_steps": 279040
}
```

在各环境运行 `python -m pytest tests/test_ego_tracking_contract.py tests/test_ego_tracking_regressions.py`。原生实验的逐值对照使用 Windows，Warp 和原 FlashCHORD 对照使用各自 WSL 环境。未提供清单时，真实实验用例标为跳过。

首版 `develop` PPO 的 CPU 推理继续支持原检查点，控制、初态和状态序列逐值一致。相同起始检查点和配置在 CPU Warp 上续训 32 个环境步，新旧 runner 的 actor、critic 和优化器状态逐值一致。

冻结的 FlashSAC 白板擦检查点包含 43,691 条可恢复经验。旧校验模板只分配上游 11 个奖励项，该检查点还包含第 12、13 列指–物关系和工具面推进。按原采集顺序恢复该模板后，同一 JAX 环境分别导入 `main` 与 `develop` 的代码，均完成更新 8,686 → 8,687。原始 learner、更新后的状态与优化器、更新指标的摘要均一致。世界模型的后端迁移仍需单独核对。

## 白板擦的物理模型

冻结的 FlashCHORD 环境通过 1/1200 秒和 1/2400 秒的回归。已从 Newton 的实际子步接口记录有效控制，擦具的广义外力和笛卡尔外力均为零。原场景的 MJCF 单独重编译后，支撑面会在重力下下落。旧运行中支撑面固定，实际 Warp 模型还改写了关节 armature、碰撞几何、约束参数及求解惯量统计量。

只将支撑面改成固定刚体解决了其下落，擦具在直接回放中仍未抬升。旧版本 3.8.1 和新版本 3.11.0 均观察到这一现象。恢复旧运行时模型字段后，首次超过 1 mm 的物体位置差从第 22 子步推迟到第 2,892 子步，末端仍偏离约 106 mm。使用同一有效模型、同一状态和 warm-start 的 13 次单步对照，全部逐值一致。完整保留 Newton 的状态往返转换和关节限速后，旧版模型以记录的低层指令完成 5,040 个子步，每步积分前后的广义位置和速度逐值一致。Warp 3.11.0 上仍需保留并核对相同语义。

在冻结的 FlashCHORD 环境中运行 `python tools/check_ego_tracking_legacy.py wipe-bridge --legacy-root <main> --out <dir>` 可复跑这一对照。它通过独立的 MuJoCo Warp 数据对象重新积分，逐子步核查状态转换前后的广义状态，并检查物体外力为零。

Newton 1.2.0 搭配 MuJoCo Warp 3.11.0 时，在方盒场景初始化中调用了已移除的 `ls_parallel`。独立的 Newton 1.5.2 环境通过同一静置接触检查，末端高度为 0.09989 m。导入真实白板擦时已定位到下一处兼容性差异：旧 `joint_target_pos` 采用自由度布局，新 builder 的 `joint_target_q` 采用关节坐标布局，包含球关节四元数填充位。真实模型需要明确转换腕部和手指目标，随后复跑工作面载荷与换向用例。 [Newton 对 MuJoCo Warp 3.11 的依赖更新](https://github.com/newton-physics/newton/releases/tag/v1.5.0)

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
