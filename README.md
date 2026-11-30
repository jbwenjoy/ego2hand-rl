# ego2hand-rl

把世界坐标系下的手物示范编译成仿真参考，用强化学习修正机器人腕指轨迹，再用实际下发的控制独立积分和评分。训练使用 mjlab、MuJoCo Warp 和 RSL-RL，原生 MuJoCo 也可用于回放。

## 目录

| 路径 | 职责 |
| --- | --- |
| `src/ego2hand_rl/assets` | 编译 MJCF，绑定模型里的刚体、关节、碰撞体和指尖 |
| `src/ego2hand_rl/data` | 读取手物轨迹，连接重定向器，读写可移动的参考包 |
| `src/ego2hand_rl/envs` | 被动物体仿真、批量复位、控制、时钟检查和独立回放 |
| `src/ego2hand_rl/tasks` | 任务注册、观测、奖励、终止和评价协议 |
| `src/ego2hand_rl/rl` | PPO、SAC、可选世界模型、检查点和推理 |
| `src/ego2hand_rl/utils` | 文件校验、序列化和数值工具 |

## 快速开始

使用 Python 3.12。训练环境使用 Linux 或 WSL。下例使用小型程序化示范，适合先检查安装和数据链路。

```bash
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python --torch-backend cu130 environments/tracking-linux.lock
uv pip install --python .venv/bin/python --no-deps .
source .venv/bin/activate

python examples/make_demo.py --out data/demo
ego2hand prepare --scene data/demo/scene.xml --trajectory data/demo/trajectory.npz \
  --layout data/demo/layout.json --out data/demo-reference
ego2hand tasks
ego2hand train --task tracking --algorithm ppo --reference data/demo-reference \
  --config configs/tracking_smoke.toml --device cpu --out runs/demo/ppo
ego2hand infer --reference data/demo-reference --run runs/demo/ppo \
  --device cpu --out runs/demo/rollout
ego2hand replay runs/demo/rollout --reference data/demo-reference --out runs/demo/replay
```

实际训练可换成 `configs/ego_tracking_ppo.toml` 和 `--device cuda:0`，并重复传入 `--reference` 组成共享场景和时钟的参考组。推理从源首帧开始。回放从首帧只读取实际下发的腕指控制。物体通过求解器中的重力和接触运动。

仅做数据准备或原生回放时安装基础包即可。`ego2hand replay --engine native` 可在 Windows 上运行。环境、数据和训练产物放在 Git 工作树之外或忽略的本地目录。

- [轨迹和参考包](docs/reference.md)
- [新增任务和训练器设置](docs/development.md)
- [回归测试和历史实验](docs/validation.md)
