# 运行环境

各配置档可用独立虚拟环境。Python 3.12 用于以下框架入口。

| 用途 | 引擎和依赖 |
| --- | --- |
| 轨迹准备、冻结控制回放 | 原生 MuJoCo 3.11.0，基础安装 |
| 原生闭环推理 | 原生 MuJoCo 3.11.0 和 CPU Torch，`native-policy` |
| Warp PPO | `tracking-linux.lock`，mjlab 1.6.0 与 RSL-RL 5.4.2 |
| Warp SAC | 同一物理环境和隔离的 RSL-RL 6.0.0 覆盖 |
| Isaac Sim PhysX 单手推理 | Isaac Sim 5.0 的 Windows 运行时、Isaac Lab 2.2 的 headless Kit、CPU Torch |

## 原生 MuJoCo

```bash
python -m pip install ".[test]"
python -m pytest -q
# 可移植 actor 推理使用独立环境
uv pip install --torch-backend cpu ".[native-policy]"
```

以 MuJoCo 4.0.1 重新评测手内策略时，用单独的版本覆盖目录，保留训练锁文件。示例中的 `PYTHONPATH` 将覆盖目录放在训练虚拟环境之前。

```bash
uv pip install --python .venv/bin/python --target runs/native-401 --no-deps \
  "mujoco==4.0.1" "mujoco-core==4.0.1"
PYTHONPATH=runs/native-401:src .venv/bin/python -m ego2hand_rl.cli infer \
  --policy runs/reorient/policy --backend native --scene configs/in_hand/wuji_hand2_cube.toml \
  --robot-model "$HAND_XML" --seed 2027 --episodes 32 --out runs/reorient-native-401
```

## Warp PPO

```bash
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python --torch-backend cu130 environments/tracking-linux.lock
uv pip install --python .venv/bin/python --no-deps "."
uv pip install --python .venv/bin/python pytest
.venv/bin/python -m pytest -q tests/test_workflow.py tests/test_in_hand.py
```

## Warp SAC

mjlab 1.6.0 声明 RSL-RL 5.4.2。SAC 所需的 6.0.0 使用显式覆盖，并用冻结回归验证。

```bash
uv venv --python 3.12 .venv-sac
uv pip sync --python .venv-sac/bin/python --torch-backend cu130 environments/tracking-linux.lock
uv pip install --python .venv-sac/bin/python --no-deps "." "rsl-rl-lib==6.0.0"
uv pip install --python .venv-sac/bin/python pytest
.venv-sac/bin/python -m pytest -q -k "sac or imagination"
```

评测回执的 `physics` 记录实际 MuJoCo 库版本、求解器、物理步长和后端特定配置。完整的冻结输入与 GPU 回归见 [验证指南](../docs/validation.md)。

## Isaac Sim PhysX

在 Windows 的 Isaac Sim 5.0.0-rc.45、Python 3.11.13 和 Torch 2.7.0 CPU 上验证。使用已安装的 Isaac Sim 与相容的 Isaac Lab headless Kit 文件。命令从框架源码启动，Torch 装入单独的覆盖目录。

```powershell
$sim = 'C:\isaacsim'
$experience = 'D:\workspace\IsaacLab\apps\isaaclab.python.headless.kit'
$deps = Join-Path (Get-Location) 'runs/isaac-deps'
uv pip install --python "$sim\kit\python\python.exe" --target $deps 'torch==2.7.0'
$env:PYTHONPATH = "$deps;$(Resolve-Path -LiteralPath src)"
$env:OMP_NUM_THREADS = '1'
$handXml = 'data/wuji-description/hand2/hand2_2/body/mjcf/right.xml'
& "$sim\python.bat" -m ego2hand_rl.cli infer --backend isaac --isaac-experience $experience `
  --policy runs/reorient/policy --scene configs/in_hand/wuji_hand2_cube.toml --robot-model $handXml `
  --seed 2027 --episodes 32 --out runs/reorient-isaac
```

成功完成后读取 `runs/reorient-isaac/evaluation.json`。Isaac 进程可能写出 Kit 扩展或 USD 材质转换日志，闭环结果和实际物理参数以评测回执为准。
