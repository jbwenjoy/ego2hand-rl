# 任务、场景与训练工作流

一个实验用 TOML 选择任务、参考包或场景、仿真后端和学习器。任务包说明学习目标、观测、动作、奖励和终止。场景配方说明实体、初始位姿和物理设置。装配从 `workflows.py` 进入，由 `TaskRun` 把输入交给任务环境工厂。RSL-RL 接收向量环境，仿真后端负责物理步进。

```text
src/ego2hand_rl/
├── tasks/
│   ├── tracking/                 参考复位、帧推进、奖励、课程与控制记录
│   │   ├── floating_hand/        tracking
│   │   └── arm_hand_object/      tracking.arm_hand_object
│   └── in_hand/
│       ├── reorient/             in_hand.reorient
│       ├── spin/                 in_hand.spin
│       └── bottle_cap/           in_hand.bottle_cap
├── assets/                       机器人、物体及场景装配
├── controllers/                  低层动作转换
├── data/                         命名轨迹和冻结参考包
├── envs/                         物理后端、重放和渲染
└── rl/                           学习器、训练存档及独立策略
```

内置任务由 `tasks/<family>/<task>/__init__.py` 导出 `TASK`。任务配置、环境工厂和评测入口通常在包内的 `task.py`。新增内置任务时，在 `tasks/__init__.py` 的内置表加上它的 ID 和包路径。下游项目也可以使用 Python 入口点。

浮动腕和带臂共用 `ReferenceTrackingEnv` 及跟踪奖励，有各自的动作、状态和观测。两项方块任务共用一个场景配方、手指控制和物理接口。瓶盖通过 mjlab 的 `ManagerBasedRlEnv` 组合动作、观测、复位、奖励和终止，再适配同一个 PPO 入口。

`TaskSpec` 声明支持的算法和评测后端。场景任务提供 `load_scene(recipe, robot_model, *, engine)` 与 `evaluate(...)`。实现 Warp 和原生 MuJoCo 评测的任务可以声明 `sim2sim_episode_keys`，工作流会按回合顺序核对种子及这些字段。任务回执定义自己的指标。

跟踪批量采样校验编译模型、布局、控制和时钟。独立 actor 校验命名观测与动作顺序、单位、尺度和控制周期。兼容场景可以使用不同的执行器排列和物理子步。变更策略语义时更新 `policy_interface`，保持同一任务的旧 ID 用于读取历史产物。

## 新增跟踪任务

在一个下游 Python 包中导出 `TaskSpec`，并注册到 `ego2hand_rl.tasks` 入口点。下面的任务复用跟踪环境并增加动作惩罚。

```python
from ego2hand_rl.tasks.tracking.environment import TrackingEnv
from ego2hand_rl.tasks import TaskSpec
from ego2hand_rl.tasks.tracking import TrackingCfg, evaluate, observations


def evaluate_smooth(env, actions, rate, load):
    reward, failed, log = evaluate(env, actions, rate, load)
    smoothness = -0.01 * rate
    if env.training:
        log["reward_terms"]["extra_smoothness"] = smoothness
    return reward + smoothness, failed, log


def make_env(references, worlds, device, config, **kwargs):
    return TrackingEnv(
        references, worlds, device, config,
        observe=observations, evaluate=evaluate_smooth,
        curriculum=config.curriculum, **kwargs,
    )


SMOOTH = TaskSpec(
    "smooth_tracking", TrackingCfg, make_env, "smooth_tracking.v1",
    training_defaults={"ppo": {"iterations": 200}},
)
```

在下游包的 `pyproject.toml` 中注册并安装该包。

```toml
[project.entry-points."ego2hand_rl.tasks"]
smooth_tracking = "my_tasks.smooth:SMOOTH"
```

`ego2hand tasks` 会显示新任务。训练时选择 `--task smooth_tracking`，推理时从检查点的任务信息选择相同的工厂。任务的配置类型为 dataclass，TOML 的 `[task]` 内容传给它。变更策略的观测或动作语义时为任务设置新的 `policy_interface`。

省略 `--config` 时，`train` 使用所选任务的 `training_defaults` 中对应算法的配置，并补齐学习器和环境的默认字段。给出 `--config` 时，该文件按原有方式解析。训练回执保存解析后的完整配置，检查点推理直接读取该回执。

工厂可以复用 `TrackingEnv` 或提供兼容的向量环境。PPO 和 SAC 都使用名为 `policy` 的观测组。训练环境报告各参考真实采样步数，推理环境可记录初态与子步控制。SAC 的环境续训状态由环境自己的 `continuation_state` 和 `restore_continuation` 管理。

## 奖励和复位课程

`[task.rewards]` 支持 `position`、`orientation`、`support`、`action_cost`、`action_rate_cost` 和 `failure_cost`。前三项为正向奖励权重，后三项为惩罚幅值，设为零即可关闭对应贡献。TensorBoard 的 `EpisodeReward/*` 记录完成回合的累计有符号贡献。自定义 `evaluate` 可以在 `log["reward_terms"]` 中提供一世界一项的贡献张量，环境会在各世界复位时独立清空其累计值。

`configs/tracking/curriculum_ppo.toml` 演示如何先从较窄的参考窗口采样，再扩大窗口并增加首帧复位比例。每个 `[[task.curriculum.stages]]` 定义 `random_start_fraction`、归一化的 `start_progress` 窗口、评估最少回合数 `min_episodes` 和晋级所需的 `success_rate`。窗口仅用于随机起点，剩余概率从源首帧开始。课程只统计本阶段启动的回合，按实际走到参考终点且没有触发任务失败的比例晋级。

有腾空阶段的示范可以在阶段中添加 `min_airborne_support_fraction = 0.8`。这会额外要求已执行回合内至少 80% 的示范腾空区间在控制周期末端测到手部承重且支撑面卸载。该回合须含至少一个示范腾空区间。自定义任务通过 `log["airborne_support"]` 提供逐世界的布尔张量对，分别指示当前区间要求腾空承重以及测量是否达标。

课程只在训练中生效，推理从首帧开始。`Curriculum/*` 记录阶段和晋级评估，`run.json` 保存阶段进度。PPO 续训在已保存阶段启动新回合，SAC 同时恢复正在采样的各世界阶段和奖励累计值。

## 长训练与产物

`train` 在输出目录写入 `launch.json` 和 `progress.json`。训练在第一个学习更新、配置的存档周期和最后一个更新保存完整检查点。之后才原子更新 `latest.json`。使用同一训练输入和配方继续训练，输出指向新的目录。

```bash
ego2hand train --config configs/in_hand/reorient_ppo.toml --robot-model "$WUJI_HAND2_MJCF" \
  --checkpoint-every 50 --out runs/cube-base
ego2hand train --config configs/in_hand/reorient_ppo.toml --robot-model "$WUJI_HAND2_MJCF" \
  --resume runs/cube-base --worlds 256 --iterations 100 --out runs/cube-continued
```

`--resume` 可传训练目录、具体的 `checkpoints/00000050` 目录或该目录的 `model.pt`。每段 `iterations` 是新增学习更新数。回执的 `environment_steps` 是本段采样量，`total_environment_steps` 是跨段累计。早期 SAC 回执只在 `environment_steps` 中存储累计量。PPO 恢复学习器和任务进度，然后开启新回合。PPO 可调整总环境数，重定向和持续旋转还允许调整任务声明的目标、奖励和回合限制。SAC 从完整检查点恢复学习器、经验池、环境状态和随机数状态，采样规模保持一致。

内置任务的每个完整检查点包含 `policy/actor.pt` 和 `policy/policy.json`，可以用 `infer --policy` 加载。使用 `--onnx` 在最后一个检查点同时生成动态批量的 `actor.onnx`。旧训练目录中的 `model.pt` 和 `run.json` 仍可通过 `infer --run` 读取。安装可选依赖 `.[train,onnx,render,wandb]` 可使用全部训练工具。运行环境见 [依赖与设备](../environments/README.md)。

`[run]` 支持 `checkpoint_every`、`logger`、`wandb_project`、`action_diagnostics`、`video_every` 和 `onnx`，也可传对应命令行选项。默认写 TensorBoard。指定 `--logger wandb --wandb-project PROJECT` 可同步指标。动作诊断记录原始动作峰值、归一化边界内的峰值和被裁剪的分量比例。周期录像用当前存档另起评测，产物写入训练目录的 `videos/`。场景录像使用原生 MuJoCo。WSL 无窗口渲染可设置 `MUJOCO_GL=egl`。

单机多 GPU PPO 使用 `torchrun`。下面的命令中，`--worlds 512` 表示每卡 256 个环境。RSL-RL 同步梯度，每轮更新后合并本轮新增观测统计，跟踪课程按各卡汇总的回合推进。仅主进程写训练产物。

```bash
torchrun --standalone --nproc-per-node=2 -m ego2hand_rl.cli train \
  --config configs/in_hand/reorient_ppo.toml --robot-model "$WUJI_HAND2_MJCF" \
  --device cuda:0 --worlds 512 --out runs/cube-twogpu
```
