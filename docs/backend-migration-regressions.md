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
  "flash_python": "<frozen FlashCHORD v0.4.0 WSL Python>"
}
```

在各环境运行 `python -m pytest tests/test_ego_tracking_contract.py tests/test_ego_tracking_regressions.py`。原生实验的逐值对照使用 Windows，Warp 和原 FlashCHORD 对照使用各自 WSL 环境。未提供清单时，真实实验用例标为跳过。

首版 `develop` PPO 的 CPU 推理继续支持原检查点，控制、初态和状态序列逐值一致。相同起始检查点和配置在 CPU Warp 上续训 32 个环境步，新旧 runner 的 actor、critic 和优化器状态逐值一致。这项对照验证 PPO 的迁移。本仓库原先的 FlashSAC 及世界模型更新还需单独做学习器对照。
