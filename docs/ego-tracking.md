# Ego 轨迹的 PPO 修正与回放

`ego2hand` 接通了 Wuji Hand 2 浮腕拿放的 `prepare`、`train`、`infer`、`replay` 和 `score`。输入是完成重定向的 HO-Cap 手物参考和编译场景。推理以有界残差驱动腕和手指，自由物体由重力和接触积分。回放从首帧只读实际下发的控制，评分读取新产生的状态和接触载荷。

已有输入可从[实验脚本](../tools/README.md)和[本地环境](environment.md)定位。当前导入器接受 `run_hocap_carton_baseline.py` 及其纸盒控制派生实验的运行报告。报告附有原始源轨迹、重定向轨迹和模型的摘要。准备命令用这些摘要核对源帧、手物位姿和输入文件。原报告由 Windows 生成时，在 Windows 运行一次准备命令即可。生成的参考包可直接在 WSL 读取。

## 运行

Windows 原生回放需要 Python 3.12 环境和 `pip install -e ".[mechanics]"`。参数 `$Report` 指向已有重定向运行的 `report.json`，`$Ref` 指向新参考包目录。

```powershell
ego2hand prepare --retarget-report $Report --out $Ref
```

WSL 的训练环境使用 Python 3.12、mjlab 1.6.0、RSL-RL 5.4.2、MuJoCo/MuJoCo Warp 3.11.0 和 PyTorch 2.11.0 CUDA 13.0。在仓库根目录运行以下命令，在指定目录创建独立环境。`$WORK` 指向仓库外的实验输出目录，`$REF` 指向上述参考包。

```bash
uv venv --python 3.12 "$WORK/venv"
uv pip sync --torch-backend cu130 --python "$WORK/venv/bin/python" environments/tracking-linux.lock
uv pip install --python "$WORK/venv/bin/python" --no-deps .
source "$WORK/venv/bin/activate"

ego2hand train --reference "$REF" --config configs/ego_tracking_ppo.toml --out "$WORK/ppo"
ego2hand infer --reference "$REF" --run "$WORK/ppo" --device cpu --out "$WORK/ppo-infer"
ego2hand replay "$WORK/ppo-infer" --reference "$REF" --out "$WORK/ppo-replay"
ego2hand score "$WORK/ppo-replay" --reference "$REF" \
  --protocol configs/hocap_carton_evaluation.json --out "$WORK/ppo-score.json"
```

将 `infer --run ...` 换成 `infer --zero --config configs/ego_tracking_ppo.toml` 可运行零残差对照。训练可重复传入 `--reference` 组成参考组，同组共享编译模型、关节表、时钟和腕控制器。训练按片段记录实际分配的环境步。训练课程可从随机帧初始化，正式推理始终从源首帧开始。首次留出评分应使用全新的参考和事前冻结的评分门限。

原生纸盒存档通过 `replay "$ARCHIVE" --carton-archive --reference "$REF" --out "$WORK/carton-replay"` 读取。该参考须由与存档相同的编译模型准备，例如 `margin_8mm_rate_40cm_s/report.json`。加 `--engine warp` 可在同一模型、初态和控制下比较 GPU 引擎。G2 和白板擦原有两档步长对照可分别在其 Python 环境调用 `tools/check_ego_tracking_legacy.py g2` 或 `tools/check_ego_tracking_legacy.py wipe`，并给出 `--legacy-root` 和新 `--out`。白板擦需要原 FlashCHORD 环境及其 `V2D_ASSETS_DIR`。

## 物理契约

- 参考包保存相对路径校验、具名关节、世界坐标的腕和物体位姿、目标关节角、源帧与源时钟。30 Hz 纸盒场景的每个控制区间包含 40 个物理步。位姿四元数用 `wxyz`。
- 任务使用 `mjlab.Simulation` 上传已编译的 `MjModel`。复位、观测、奖励和残差动作集中在同一个 RSL 向量环境内。这样可以直接使用旧实验的编译场景核对求解器迁移。
- 推理记录每个物理步的手指控制和腕广义力，以及控制区间端点的状态。腕平移力用世界轴，腕力矩用局部轴。回放后的手物法向载荷、桌面载荷、穿透和关节限位以实际物理步为单位统计。完整源窗口和独立回放是通过评分所需的条件之一。
- `train --resume` 从同一配置、参考组、训练接口和依赖版本的 actor、critic、归一化器和优化器继续。新的训练进程重新开始仿真采样。推理只加载 actor 和其归一化状态。检查点和回执记录源代码摘要，保存在仓库外。
- `score --live` 用推理时逐子步记录的接触证据评分。独立控制回放另行验证，现场评分单独报告物理门限。回放和训练均检查物理时钟，Warp 还逐子步跟踪接触和约束容量。

## 迁移验收

| 对照 | 复跑范围 | 实测结果 |
| --- | --- | --- |
| HO-Cap 开发纸盒 | 新入口重放原生 MuJoCo 存档的 5,600 个物理步 | 141 帧的关节位置和速度逐值一致。物体 RMS 为 6.596 mm、3.838°，源腾空阶段 51/51 区间手部承重，末段松手和放置通过。 |
| G2 咖啡容器 | 原生 MuJoCo，1 ms 与 0.5 ms 同指令回放 | 两档已存状态、接触数组和指标逐值一致。各为 49/49 个高位区间承重并在末段松手，位置 RMS 分别为 39.54 和 37.44 mm。 |
| 白板擦原策略 | FlashCHORD v0.4.0，冻结权重推理和两档步长回放 | 权重重新推理复现原动作、状态与接触。从首帧执行 126/538 段。1/1200 和 1/2400 秒的同指令段分别连续承重 46 和 47 段，源工作时段载荷皆为 0/284。 |
| 白板擦修正轨迹 | FlashCHORD v0.4.0，用二阶段的记录指令独立回放 | 163/538 段、双侧达载 18/284、连续 0.60 秒。前 11 个有载区间同向推进，第一次换向失败。输出指标与信号逐值一致。 |

同一纸盒存档在 RTX 5090 的 MuJoCo Warp 3.11.0 重积分后，位置 RMS 为 **350.57 mm**，手部承重为 **13/51**，未通过原门限。两次 GPU 独立重放同一条新指令也出现数值分歧，按推理顺序对齐复位后仍可观察到差异。GPU 用于训练和探索，原生存档沿用其物理后端，新的逐值复核采用上面命令中的 CPU Warp。

新 PPO 用未经轨迹修正的纸盒运动学参考训练了 **139,520 个环境步**，在 RTX 5090 上进程内耗时 **261 秒**。CPU Warp 上，零残差和 PPO 都因物体跟踪超限止于 **52/140 个区间**，未抬起纸盒。位置 RMS 按各自已执行前缀为 **66.27 / 64.45 mm**，姿态 RMS 为 **6.03° / 5.12°**。两次推理的实际控制都通过 CPU Warp 独立逐值复算，严格任务评分均未通过。这是一条开发示范和一个种子的结果。

继续迁移的同输入对照、G2 回放和测试入口见[后端迁移回归](backend-migration-regressions.md)。

同一仿真任务也可用 RSL-RL 6.0.0 的 `train-sac`。`configs/ego_tracking_sac.toml` 与 `configs/ego_tracking_sac_imagination.toml` 分别用于 SAC 和带世界模型的 SAC。两者使用相同的 `infer`、`replay`、`score` 入口，独立依赖和续训方法见[后端迁移回归](backend-migration-regressions.md#sac-对照入口)。
