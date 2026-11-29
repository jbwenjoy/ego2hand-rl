# Wuji 官方 SDK 与现有指尖 IK 的同输入比较

2026-11-24。在蓝色纸盒、DVD 盒和可可粉罐三段 HO-Cap 右手示范上，直接调用 PyPI 的 `wuji-sdk==2026.11.23`。三条轨迹共 559 帧。以同一腕位姿比较时，本地 IK 的世界坐标指尖误差更小；两种直接参考均未通过完整拿放验收。官方 SDK 在可可粉罐上给出的手形与本地 IK 有明显区别。[源片与两种指尖参考的同帧投影](../runs/wuji_sdk_hocap_v1/ego_fingertips.mp4)

## 输入与公平性

使用 HO-Cap 已标注的 21 点世界坐标（米），腕点在前，其余按拇、食、中、环、小指依次排列，每指四点。每条示范新建一个 `RetargetSession.for_hand(HandModel.WujiHand2, Handedness.Right)`，按顺序调用 `step`，沿用内置配置、热启动和滤波。得到 20 个固件顺序关节角（弧度），按手指、关节名称映射到本地模型。六组原始轨迹都没有触发控制范围裁剪。相同输入新建 session 后输出逐值一致；另将所有输入点整体旋转平移，用新 session 重算，轨迹角度差 RMS 为 0.003–0.004 rad，最大约 0.037 rad。[官方无设备示例](https://github.com/wuji-technology/wuji-sdk/blob/main/examples/python/retargeting/0_retarget_session.py) · [HO-Cap 手指编号](https://github.com/IRVLUTD/HO-Cap/blob/576c63ebf3b84dfec8744ba0f021234213bf0dab/hocap_toolkit/utils/mano_info.py) · [SDK 版本与输入输出摘要](../runs/wuji_sdk_hocap_v1/angles/sdk.json)

主对照固定已有的掌部注册、腕位姿、物体源初态、几何、质量、摩擦和低层控制。每组用各方法的第一帧指关节角初始化手。自由物体靠接触和重力运动。此处为原生 MuJoCo 直接参考回放，未加离线预载、专用策略或世界模型。蓝色纸盒采用原始直接 IK 基线的水平桌；此前拿放成功的斜桌离线优化轨迹不参与本表。

| 动作 | 源抬升 mm | 五指尖世界位置 RMS mm，本地 / SDK | 自由物体最高抬升 mm，本地 / SDK | 物体全程位置 RMS mm，本地 / SDK |
|---|---:|---:|---:|---:|
| 蓝色纸盒，141 帧 | 244.2 | 3.10 / 29.15 | 0.00 / 0.00 | 144.47 / 142.12 |
| DVD 盒，263 帧 | 259.7 | 0.20 / 27.77 | 0.51 / 0.70 | 146.1 / 150.4 |
| 可可粉罐，155 帧 | 138.0 | 0.36 / 32.23 | 2.17 / 7.12 | 59.8 / 194.7 |

所有已登记腾空区间在两组直接回放中合格承重比例都为零。每组计算完后在重新加载的模型中重放真实低层指令，状态最大差均为零。指尖位置正是本地 IK 的主要优化目标，单独这一项无法评判整手姿态、主观自然度或抓取质量。[原始 6 组逐阶段评分](../runs/wuji_sdk_hocap_v1/paired_final/comparison.json)

## 指尖偏差从哪里来

**补充：整手形态。** [整手视频（155 帧）](../runs/wuji_sdk_hocap_v1/whole_hand_v1/whole_hand.mp4) 上排显示真实动作及两种 IK 的 Wuji 手网格。机器人使用相同腕位姿和源物体位姿。下排对齐各自的掌部坐标系，按同一比例画出 21 点骨架，灰线是源手。机器人 21 个对应点取腕根、每指第 1、3、4 个关节锚点和指尖 site；人和机器人骨长、关节类型存在差异。画面是运动学参考，不能由罐子的运动判断承重。[持罐帧高清图](../runs/wuji_sdk_hocap_v1/whole_hand_v1/whole_hand_grasp.png)

| 源动作 | 手指骨段方向平均误差（度），本地 / SDK | 相邻骨段弯曲角平均绝对误差（度），本地 / SDK | 手物交互图拉普拉斯 RMS（mm），本地 / SDK |
|---|---:|---:|---:|
| 蓝色纸盒 | 35.71 / 14.07 | 40.73 / 6.55 | 8.89 / 8.65 |
| DVD 盒 | 31.36 / 14.86 | 41.66 / 4.83 | 7.97 / 8.67 |
| 可可粉罐 | 34.61 / 14.94 | 43.55 / 8.35 | 8.46 / 9.51 |

方向统计按每指三根连续骨段计算；弯曲统计按每指两个相邻骨段夹角计算。把每指的基部代理点改为第 2 关节后，三个示范中两项角度误差仍都是 SDK 较小。掌部对齐后的 21 点位置 RMS 在可可粉罐上则为 19.09 / 24.78 mm。位置和角度提供不同信息。现有本地 IK 对每指只直接优化指尖及一个中间点的位置，同量纲残差系数分别为 100 和 22；该目标没有显式匹配骨段方向、指尖姿态或手物图拓扑。[逐组指标](../runs/wuji_sdk_hocap_v1/whole_hand_v1/whole_hand_scores.json) · [基点选择敏感性](../runs/wuji_sdk_hocap_v1/whole_hand_v1/base_joint_sensitivity.json) · [可视化与计分脚本](../tools/visualize_hocap_whole_hand.py)

交互图指标参照 TopoRetarget 的式 (5)–(7)：对源 21 点和 50 个物体表面代表点构建 Delaunay 四面体邻接，在源、机器人之间复用边和按距离归一化的指数权重。本实验通过最远点采样从扫描网格顶点确定 50 点，物体保持同一源姿态，取 71 个点在全程的加权拉普拉斯坐标误差 RMS。这个指标借鉴论文来评价已有输出；没有运行该论文的完整优化器。SDK 内置 `RetargetSession.step` 在本实验中只接收手关键点。其内部目标与完整手物方法是否一致，现有公开接口无法证实。[论文 §3.2–3.4 与附录表 3](https://arxiv.org/html/2606.16272v1#S3) · [SDK 接口](https://github.com/wuji-technology/wuji-sdk/blob/main/examples/python/retargeting/0_retarget_session.py)

1. 以官方开源重定向项目所用的 Hand 2 beta1 右手 URDF 做独立正运动学，将同一套 SDK 角度同时送入官方关节链和本地 MuJoCo 手。在腕坐标系中，两套模型的指尖 RMS 差约 4.28–5.02 mm，最大 5.79 mm。此检查针对公开 URDF 与本地手，SDK 内置模型版本仍以发行包为准。[官方模型](https://github.com/wuji-technology/wuji-description/blob/8271644a78d69ed9a4adcf9165d882c64ad33dfa/hand2/hand2_beta1/body/urdf/right.urdf) · [关节链与逐组结果](../runs/wuji_sdk_hocap_v1/joint_and_shape_audit.json)
2. 在可可粉罐上，SDK 五个指尖中心相对人手标注的位移 RMS 为 28.10 mm；不依赖腕部平移旋转的十组两两指尖间距误差 RMS 为 8.06 mm。两者表明既有整组指尖的放置偏差，也有手形差异，无法从这一次比较唯一确定成因。
3. 为检验常量注册偏移，对每个方法只在蓝色纸盒上拟合一个腕局部坐标平移。SDK 的偏移向量为（−11.44、−14.28、+15.81）mm。在另外两段原样使用该常量后，SDK 的指尖 RMS 在 DVD 盒上由 27.77 降到 **12.93 mm**，在可可粉罐上由 32.23 降到 **18.54 mm**。本地 IK 用同一校准方法分别为 1.34、1.23 mm。这六组新增回放也没有完成接触承重拿放。该校准是误差来源诊断，不代表厂商建议。[固定偏移](../runs/wuji_sdk_hocap_v1/wrist_offset.json) · [校准后的 6 组评分](../runs/wuji_sdk_hocap_v1/registered_final/comparison.json)

## 接入既有训练管线

可可粉罐的原始 SDK 输出已导出为 FlashCHORD 的 Parquet，并核对加载后的 155 帧关节角。与原参考逐元素对比了帧号、腕目标、物体位姿和接触代理。再用同一套 209,280 步的可可粉罐专用策略，从首帧关闭物体辅助执行。原本地 IK 参考下运行 154/154 区间、最高抬升 145.74 mm，换成未作腕偏移校准的 SDK 参考后运行 17/154，最高抬升 4.52 mm，因物体跟踪终止。两者均有独立指令复算。**策略是在本地 IK 参考上训练的**；这个试验测了换参考的兼容性。在 SDK 参考上重新训练后的表现尚未测量。[SDK 参考加载核验](../runs/wuji_sdk_hocap_v1/loader_verification.json) · [换参考后的策略评分](../runs/wuji_sdk_hocap_v1/policy_on_sdk/actor_result.json) · [原参考的策略评分](../runs/phase2_final_comparison_v1/subject_9_cold_single_209280_eval_a1/actor_result.json)

后续新示范使用 Wuji SDK 生成手指关节参考。预处理环境可安装本仓库的 `retarget` 可选依赖（`wuji-sdk==2026.11.23`）；在已装齐原生仿真依赖的环境中运行 `tools/run_hocap_carton_baseline.py --source <源报告> --out <新目录>` 默认采用 SDK。腕部继续由掌部坐标系注册得到。历史本地 IK 对照可显式选 `--local-ik`，冻结实验沿用归档参考。FlashCHORD 导出包含每帧腕位姿、20 维手指关节参考、手部 FK 参考、物体及接触代理，训练时直接读取。也可将 SDK 和 MuJoCo 分开运行：

1. 在 SDK 环境运行 `tools/compare_wuji_sdk_hocap.py export-sdk <角度目录>`。本轮的 SDK 安装在独立 WSL 目录。
2. 在原生 MuJoCo 环境运行 `tools/compare_wuji_sdk_hocap.py compare <角度目录> <新结果目录>`，或给常用基线入口传 `--sdk-angles <角度目录>/cocoa.npz`。输入源及导出的角度均有摘要核验。本次通过基线入口得到的可可粉罐腕指轨迹、实际状态和速度与主对照逐值相同。
3. 可选的 `calibrate-wrist <主结果目录> <校准文件>` 仅使用蓝色纸盒，随后在另一结果目录执行 `compare` 并传入 `--calibration <校准文件>`。输出的每个方法都有可供既有 `prepare_hocap_flashchord.py` 读取的 report、腕指目标和 FK。[SDK 适配](../src/supermimic_research/ego/wuji_sdk_retarget.py) · [实验入口](../tools/compare_wuji_sdk_hocap.py)
