# ego2hand-rl

在仿真中训练灵巧操作策略。跟踪任务用手物示范修正浮动腕或固定基座的臂指轨迹。无示范任务包括方块重定向、持续旋转和拧瓶盖。训练使用 mjlab、MuJoCo Warp 和 RSL-RL。原生 MuJoCo 支持冻结控制的独立回放，以及方块任务的闭环评测。重定向还可使用 Isaac Sim PhysX 评测。

## 目录

| 路径 | 职责 |
| --- | --- |
| `assets/robots`、`assets/objects`、`assets/scenes` | 机器人模型版本、命名绑定和场景装配 |
| `data` | 命名手物轨迹、重定向和跟踪参考包 |
| `controllers` | 浮动腕伺服和命名关节位置控制 |
| `envs/backends` | 原生 MuJoCo、Warp 和 Isaac Sim PhysX 的运行时适配 |
| `tasks/<family>/<task>` | 任务包、家族共享环境和各自的评测 |
| `rl` | PPO、SAC、世界模型、训练存档和独立策略产物 |
| `configs` | 跟踪与手内训练配方、评测协议 |

## 带示范的跟踪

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
  --config configs/tracking/smoke.toml --device cpu --out runs/demo/ppo
ego2hand infer --reference data/demo-reference --run runs/demo/ppo \
  --device cpu --out runs/demo/rollout
ego2hand replay runs/demo/rollout --reference data/demo-reference --out runs/demo/replay
```

实际训练可省略 `--config`，由任务和算法选择默认配置，或传入自己的 TOML。重复传入 `--reference` 可组成共享场景和时钟的参考组。推理从源首帧开始。回放从首帧只读取实际下发的腕指控制。物体通过求解器中的重力和接触运动。

## 无示范的 Wuji Hand 2 方块重定向

使用已有的右手 MJCF 和相邻的网格目录。下方路径对应 [wuji-description 固定版本](https://github.com/wuji-technology/wuji-description/tree/829c9aa27cb12c3a49d5b8d63c9869dd8f656702)。场景配方提供方块、抓持初态和 50 Hz 控制周期。

```bash
HAND_XML=data/wuji-description/hand2/hand2_2/body/mjcf/right.xml
ego2hand train --task in_hand.reorient --algorithm ppo \
  --config configs/in_hand/reorient_ppo.toml --robot-model "$HAND_XML" --out runs/reorient
ego2hand sim2sim --run runs/reorient --scene configs/in_hand/wuji_hand2_cube.toml \
  --robot-model "$HAND_XML" --seed 2027 --episodes 32 --out runs/reorient-comparison
```

`sim2sim` 在 Warp 和原生 MuJoCo 中闭环执行相同的 actor，并用相同种子生成目标姿态。`infer --policy runs/reorient/policy --backend native` 可在具备 CPU Torch 的独立环境中执行单个后端。数据、模型、训练和评测产物放在 Git 工作树之外或忽略的本地目录。

- [运行环境](environments/README.md)
- [重定向、持续旋转、瓶盖和自定义 MJCF](docs/in_hand.md)
- [轨迹和参考包](docs/reference.md)
- [任务包、存档恢复、部署和训练工具](docs/development.md)
- [回归测试和历史实验](docs/validation.md)
