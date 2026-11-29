# FlashSAC 入池前的异常拦截与现场记录

2026-11-25。HO-Cap 单参考、多参考 FlashSAC 的 `run_wuji_multiref_flashsac.py train` 路径默认在 transition hook 起点执行有限性检查。它在原生 n-step 队列、奖励归一化、actor/critic 更新和可选世界模型更新之前同步完成。检查当前观测与额外状态、动作、奖励分量与加权单步奖励，以及复位前后两份下一观测和额外状态。正常终止或截断只要字段有限，仍按原规则处理。

发现坏值时拒绝整个并行批次，保留原始 NaN/Inf 值，并停止该次训练。在运行目录 `first_bad_transition/` 下保存原始向量、终止标志、复位后状态、异常世界与字段、参考序列和写入前计数。已有现场不覆盖。开销较高的子步取证通过 `--capture-failure-substeps` 启用：用 CUDA 图在设备上滚动记录一个控制周期的真实子步，异常时导出求解前后状态、实际控制、加速度、热启动缓存，以及各子步的接触几何对、带符号距离、法向与位置。每个分片最多详存前 8 个异常世界，每个世界每个子步最多 64 个接触，记录超出的数量。基础 transition 仍保存整个批次。恢复历史检查点前，须另查已有经验池的健康状况。

## 验证结果

1. 取原训练首次可定位的坏终止样本（源帧 839、原世界 147），独立进入生产钩子即被拒绝。另从 pending 中取后续一批 192 世界的完整单步数据，定位同一世界的 78 个坏观测分量及 6 个坏上下文分量。有限真终止对照正常进入原生回放和世界模型历史；坏批次的消费次数未增加，原生回放和辅助学习器状态哈希不变。[历史真实样本回归](../runs/s9_guard_archived_pending_v2/report.json)
2. 用独立的 2 世界 CUDA 场景执行一个真实、有限的控制周期，经复制在测试 transition 的 1 号世界注入一个 NaN。验证捕获正确世界的 40 个子步、30 条实际接触、各子步接触计数以及相邻热启动缓存。该次验证的是文件保存路径。[CUDA 现场写入复验](../runs/s9_guard_capture_smoke_v1/verified.json)
3. 从原来 920,832 步的相同学习器及经验池、相同训练配置和种子，在同卡的新进程中开启上述生产守卫与子步取证，另起目录重跑到 1,171,968 步。本次检查了 251,136 个实际环境步，**未自然复现 NaN**。初始学习器与回放有限，三个保存端点的 9 份策略、学习器和回放文件也都有限。上一次独立诊断复跑也未出现该故障。GPU 接触轨迹可发生细微分歧，这些结果不能确定原始 NaN 的第一原因。[输入健康检查](../runs/s9_production_guard_repeat_v1/input_health.json) · [本次完整复跑](../runs/s9_production_guard_repeat_v1/outcome.json) · [全部检查点终检](../runs/s9_production_guard_repeat_v1/all_saved_tensor_health.json)

本次复跑的实际源码摘要在 `inputs.json` 中。启动后守卫只新增了失败档案摘要和全局奖励权重/时间步异常字段的报告信息，判据与正常或异常批次的处理逻辑一致。实际的生产命令、原始检查点摘要和源码摘要可从[重跑收据](../runs/s9_production_guard_repeat_v1/inputs.json)核对。[训练入口守卫](../src/supermimic_research/runtime/flash_transition_guard.py) · [子步取证](../src/supermimic_research/runtime/flash_failure_capture.py)
