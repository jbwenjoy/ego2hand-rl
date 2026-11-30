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
    return reward - 0.01 * actions.square().mean(dim=-1), failed, log


def make_env(references, worlds, device, config, **kwargs):
    return TrackingEnv(
        references, worlds, device, config,
        observe=observations, evaluate=evaluate_smooth, **kwargs,
    )


SMOOTH = TaskSpec("smooth_tracking", TrackingCfg, make_env, "smooth_tracking.v1")
```

在下游包的 `pyproject.toml` 中注册并安装该包。

```toml
[project.entry-points."ego2hand_rl.tasks"]
smooth_tracking = "my_tasks.smooth:SMOOTH"
```

`ego2hand tasks` 会显示新任务。训练时选择 `--task smooth_tracking`，推理时从检查点的任务信息选择相同的工厂。任务的配置类型为 dataclass，TOML 的 `[task]` 内容传给它。变更策略的观测或动作语义时为任务设置新的 `policy_interface`。

工厂可以复用 `TrackingEnv` 或提供兼容的向量环境。PPO 和 SAC 都使用名为 `policy` 的观测组。训练环境报告各参考真实采样步数，推理环境可记录初态与子步控制。SAC 的环境续训状态由环境自己的 `continuation_state` 和 `restore_continuation` 管理。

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
