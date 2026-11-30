# 新增任务和训练器配置

`envs/tracking.py` 维护仿真状态、手腕和手指执行器、各世界的参考进度以及复位。`tasks/tracking.py` 定义该任务的观测、奖励和终止条件。两者用观测和评价回调连接。`rl` 的训练代码通过任务工厂建环境，并在回执中记录任务名和策略接口。

## 新增跟踪任务

在一个下游 Python 包中导出 `TaskSpec`，并注册到 `ego2hand_rl.tasks` 入口点。下面的任务复用跟踪环境并增加动作惩罚。

```python
from ego2hand_rl.envs.tracking import TrackingEnv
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

`configs/tracking_curriculum_ppo.toml` 演示如何先从较窄的参考窗口采样，再扩大窗口并增加首帧复位比例。每个 `[[task.curriculum.stages]]` 定义 `random_start_fraction`、归一化的 `start_progress` 窗口、评估最少回合数 `min_episodes` 和晋级所需的 `success_rate`。窗口仅用于随机起点，剩余概率从源首帧开始。课程只统计本阶段启动的回合，按实际走到参考终点且没有触发任务失败的比例晋级。

有腾空阶段的示范可以在阶段中添加 `min_airborne_support_fraction = 0.8`。这会额外要求已执行回合内至少 80% 的示范腾空区间在控制周期末端测到手部承重且支撑面卸载。该回合须含至少一个示范腾空区间。自定义任务通过 `log["airborne_support"]` 提供逐世界的布尔张量对，分别指示当前区间要求腾空承重以及测量是否达标。

课程只在训练中生效，推理从首帧开始。`Curriculum/*` 记录阶段和晋级评估，`run.json` 保存阶段进度。PPO 续训在已保存阶段启动新回合，SAC 同时恢复正在采样的各世界阶段和奖励累计值。

## 训练环境

默认使用 `environments/tracking-linux.lock`，其中包括 mjlab 1.6.0、MuJoCo Warp 3.11.0、Torch 2.11.0 和 RSL-RL 5.4.2。PPO 使用 `ego2hand train --algorithm ppo`。

SAC 使用 RSL-RL 6.0.0。由于 mjlab 1.6.0 的依赖声明锁定 5.4.2，将 SAC 装在独立环境。下列命令有意只在该环境切换 RSL-RL。

```bash
uv venv --python 3.12 .venv-sac
uv pip sync --python .venv-sac/bin/python --torch-backend cu130 environments/tracking-linux.lock
uv pip install --python .venv-sac/bin/python --no-deps . 'rsl-rl-lib==6.0.0'
.venv-sac/bin/ego2hand train --algorithm sac --reference data/demo-reference \
  --config configs/ego_tracking_sac.toml --out runs/sac
```

`configs/ego_tracking_sac_imagination.toml` 启用可选的 PyTorch 世界模型。`infer` 读取训练回执确定学习器及配置。`train --resume` 从匹配的训练目录继续。PPO 恢复学习器后开始新的采样分段。SAC 同时恢复经验池、仿真状态和随机数状态。
