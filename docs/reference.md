# 轨迹和参考包

## 准备输入

`ego2hand prepare --scene scene.xml --trajectory motion.npz --layout layout.json --out reference` 读取 MJCF 或 MJB。编译 MJCF 时保留模型资源的原始相对路径。输出的 `scene.mjb` 包含编译后的场景。

`layout.json` 的例子由 `examples/make_demo.py` 生成。它包含 `source_id`、`object_id`、`world_frame`、`layout` 和 `wrist_servo`。`layout` 按名称指定两个独立的自由关节、一个固定支撑面几何体、指尖 sites 和手指关节。手指列表按执行器顺序填写。单条参考使用一个被动物体、一个浮动腕和带限位的手指执行器。腕控制使用文件中的速度上限、增益和力矩上限。

轨迹用以下数组。长度 `N` 至少为 2，`D` 是执行器数量，`K` 是指尖 site 数量。

| 数组 | 形状和内容 |
| --- | --- |
| `frames` | `(N,)`，递增的整数源帧 ID |
| `time_s` | `(N,)`，从 0 开始的秒数，每个控制周期包含整数个物理步 |
| `wrist`、`object` | `(N,7)`，世界坐标位置和 `wxyz` 四元数 |
| `fingers` | `(N,D)`，按执行器顺序的关节目标，单位 rad |
| `finger_names` | 可选的 `(D,)` Unicode 关节名。提供后按场景布局绑定，可使用任意源通道顺序 |
| `keypoints` | 可替代 `fingers`，`(N,21,3)`，世界坐标下的腕和五指关键点，单位 m |
| `tips` | 可选，`(N,K,3)`，世界坐标的逐帧指尖参考 |
| `tip_names` | 可选的 `(K,)` Unicode site 名。与 `tips` 一起提供时按布局绑定 |
| `initial_qpos`、`initial_qvel`、`initial_ctrl` | 可选，三者同时给出，维度与编译场景一致 |

只提供关键点时，安装 `ego2hand-rl[retarget]`，并使用右手 Wuji Hand 2 的关节命名。关键点顺序为腕、拇指、食指、中指、无名指、小指，每指四个点由根部到指尖。本入口需要已经确定的腕和物体世界位姿。图像姿态估计和场景标定可以在数据导入之前独立完成。

缺省初态用首帧腕、物体和手指位姿及模型默认速度生成。缺省指尖参考优先取五指关键点，其余情况由模型正解生成。参考清单记录指尖来源。

## 便携产物

源轨迹由 `data/trajectory.py` 加载，再由准备阶段将命名字段和源时间绑定到编译场景。已准备的 `ego2hand.reference.v1` 参考包由 `reference.json`、`reference.npz`、`scene.mjb` 组成。读取时核对文件长度和 SHA256，可以整体拷贝到相同运行环境。多个参考用于同一训练时，共享编译模型、布局、腕控制器和控制周期。

推理保存 `rollout.json`、`controls.npz` 和 `observed.npz`。控制包含每个子步实际下发的指角目标和腕广义外力。回放将这些控制从首帧积分，并在 `replay.json` 中报告重新生成的物体、手指和接触指标。`ego2hand score` 可用显式拿放协议进一步验收。
