# 可可粉罐的手部接触刚度全段对照

2026-11-25。沿用 SDK 参考上冷启动训练到 920,832 步的 Wuji Hand 2 策略。从源帧 811 独立闭环执行同一条 154 区间拿放动作，对全部 21 个可碰撞手部几何体改变 `solref`。仅比较手部时间常数的试验保持阻尼比 1.5，另单列 6 ms、阻尼比 1。四组均保留盒与桌的 6 ms、阻尼比 1、统一摩擦 0.7、150 g 名义质量及 1,200 Hz 物理频率。模型检查和每个实际活动接触的 `solref` 读数均写入单组报告；手–桌也随手几何改变。四组复位关节和刚体位姿/速度与原评测逐值相同。每组都按实际状态重新推理，不施加任何物体辅助，并在新场景中独立重放全部低层指令。原参数组另核对了原存档的全部状态和逐子步接触量。

| 手部时间常数 / 阻尼比 | 盒体最大穿透 mm | 手自碰最大穿透 mm | 手–桌最大穿透 mm | 手–盒法向合载荷峰值 N | 最高抬升 mm | 全程位置 RMS mm | 末帧位置误差 mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| [20 ms / 1.5](../runs/s9_hand_stiffness_rollouts_v2/baseline/report.json) | 4.751 | 1.384 | 3.636 | 47.93 | 129.69 | 22.88 | 8.63 |
| [12 ms / 1.5](../runs/s9_hand_stiffness_rollouts_v2/medium/report.json) | 1.941 | 0.861 | 2.040 | 45.14 | 127.78 | 23.16 | 9.38 |
| [6 ms / 1.5](../runs/s9_hand_stiffness_rollouts_v2/hard/report.json) | 0.800 | 0.642 | 0.776 | 41.14 | 123.41 | 22.78 | 16.75 |
| [6 ms / 1](../runs/s9_hand_stiffness_rollouts_v2/hard_d1/report.json) | 0.751 | 0.737 | 0.617 | 57.13 | 128.88 | 21.68 | 7.51 |

四组均完成 154/154 个控制区间，源示范的 43 个腾空区间全部有手部承重并卸除桌面载荷，末段稳定离手。盒体穿透门限 2 mm 在 12 和 6 ms 条件下均达到；手自碰 0.5 mm 和位置 RMS 20 mm 门限在四组中均有超限。只改时间常数基本保留了拿放行为，同时显著减少该动作的穿透。6 ms、阻尼比 1.5 的末帧位置误差超过 15 mm；6 ms、阻尼比 1 在本例中保住末端精度，但峰值法向合载荷比原组高约 19%。法向合载荷是单个子步中手–盒接触点的压缩法向力之和，不能等同于净竖直支撑或实物力值。

这项诊断使用同一动作、同一策略、同一台 CPU 后端，是已训练策略对物理假设的敏感性证据。它与原[局部时间步及控制干预](s9-collision-and-bad-successor.md)互补。原接触在峰值前已产生反力；局部步长减半对峰值影响很小。MuJoCo 使用时间常数和阻尼比参数化约束恢复速度，在不同材料的几何体之间还遵循优先级和混合规则。[数值接触与参数混合](https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters)

复现使用 WSL FlashCHORD 环境，在仓库根目录以 `CUDA_VISIBLE_DEVICES=-1 JAX_PLATFORMS=cpu PYTHONPATH=src` 执行 `python tools/s9_hand_contact_stiffness.py <新输出目录> <preset>`。四个 preset 分别为 `baseline`、`medium`、`hard` 和 `hard_d1`。[实验脚本](../tools/s9_hand_contact_stiffness.py)
