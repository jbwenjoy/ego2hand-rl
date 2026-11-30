# 无示范的单手重定向

内置任务 `in_hand.reorient` 使用固定掌座，按命名通道控制手指位置。物体由重力和接触运动。每个回合从场景的抓持初态开始，以种子生成目标朝向。越过下坠或位移门槛记为掉落，连续满足姿态阈值记为成功，达到时限记为超时。

## Wuji Hand 2 和方块

使用独立右手资产的 `hand2/hand2_2/body/mjcf/right.xml`。将 MJCF 和网格保持在原来的相对目录。已验证的上游 revision 为 `829c9aa27cb12c3a49d5b8d63c9869dd8f656702`。G2 安装版的关节与执行器由自己的资产记录定义。 [wuji-description](https://github.com/wuji-technology/wuji-description/tree/829c9aa27cb12c3a49d5b8d63c9869dd8f656702)

```bash
git init data/wuji-description
git -C data/wuji-description fetch --depth 1 https://github.com/wuji-technology/wuji-description.git 829c9aa27cb12c3a49d5b8d63c9869dd8f656702
git -C data/wuji-description checkout --detach FETCH_HEAD
HAND_XML=data/wuji-description/hand2/hand2_2/body/mjcf/right.xml

ego2hand train --task in_hand.reorient --algorithm ppo --config configs/in_hand/reorient_ppo.toml \
  --robot-model "$HAND_XML" --device cuda:0 --out runs/reorient

ego2hand infer --policy runs/reorient/policy --backend native --device cpu \
  --scene configs/in_hand/wuji_hand2_cube.toml --robot-model "$HAND_XML" --out runs/reorient-native

ego2hand sim2sim --run runs/reorient --scene configs/in_hand/wuji_hand2_cube.toml \
  --robot-model "$HAND_XML" --episodes 32 --seed 2027 --out runs/reorient-comparison
ego2hand sim2sim --zero --task in_hand.reorient --config configs/in_hand/reorient_ppo.toml \
  --robot-model "$HAND_XML" --episodes 32 --seed 2027 --out runs/reorient-zero
```

`run.json` 保存学习配置、物理版本、资产摘要和预算。策略目录包含 actor、观测顺序、关节顺序、动作尺度和控制周期，归一化状态嵌在 actor 内。两个后端分别按种子复位和采样目标，写出逐回合数据。比较报告使用成功率、掉落率、超时率和最终姿态误差。

## 自定义场景

复制 `configs/in_hand/wuji_hand2_cube.toml` 可修改物体尺寸、质量、摩擦和初态。设置 `robot.mjcf` 可把本地资产路径放进场景文件，路径相对场景文件解析。`robot.controller` 的默认值为 `joint_position`。

完整自定义 MJCF 通过场景配方顶层的 `mjcf = "scene.xml"` 加载。配置 `[robot]` 的 `id`、`palm`、有序 `joints` 和等长的 `home`，以及 `[object]` 的 `body`、世界坐标 `position` 和可选 `orientation`。当前任务需要固定的掌体、每个手指 hinge 的一个限位位置执行器、一个独立的被动自由物体。物体和手的接触几何及其他固定几何保存在 MJCF 中。`[physics]` 的 `timestep` 和 `substeps` 确定控制周期，可用 `integrator` 显式选择后端支持的积分器。

训练配置的 `[experiment]` 可以记录 `scene`、`robot_model`、`backend` 和 Warp 容量。命令行显式路径优先。场景和关节规范在训练与评测前校验，同一 actor 可以用于关节语义与时钟兼容的不同场景。

## Isaac Sim PhysX

用 [Isaac 运行环境](../environments/README.md#isaac-sim-physx) 启动同一个 `infer` 入口。设置与 MuJoCo 相同的 `--seed` 和 `--episodes`。报告记录实际 PhysX 配置、actor 摘要和每回合目标。该适配器支持单个 CPU 仿真世界，使用官方右手 MJCF 导入的 articulation 和 USD 方块。基座位姿在动态初始化后核验。接触、摩擦组合与求解使用 PhysX 的语义。
