# 共享策略坏后继的硬件事件核对

2026-11-25。瞬态硬件错误理论上可能出现。对这次可可粉罐训练，当前没有指向显卡、显存或主机硬件故障的正证据。已确认异常后继足以污染学习器；最初生成 NaN 的底层运算仍未定位。[生成端复查与传播实验](s9-collision-and-bad-successor.md)

**时间对齐。** 原作业在北京时间 11 月 24 日 21:24:45.559 至 21:28:35.817 执行。原始数据定位的首个异常动作落在累计 1,086,720 环境步。1,004,544 步的策略文件在 21:26:12.266 落盘，已经包含坏回放行的 1,088,256 步检查点，其策略文件在 21:27:00.735 落盘。训练数据能够定位并行世界、源帧和采样批次；故障动作缺少逐步的主机壁钟时间戳。[原作业与实际退出状态](../runs/s9_sdk_convergence_v1/jobs.json)

| 证据 | 实际读数 |
|---|---|
| Windows System、Application | 查询整个作业并向前、向后各扩十分钟。System 留存覆盖事发日期，窗口内只有 5 条 Hyper-V 虚拟网络交换机信息事件。Application 留存也覆盖该日期，仅有 2 条授权服务信息事件。未查到 WHEA、显示驱动超时/复位或崩溃事件。 |
| Windows Kernel-WHEA | Operational 和 Errors 两个通道均启用，窗口内均为 0 条。Operational 留存 650 条，最新一条为 11 月 22 日；Errors 通道总计 0 条。 |
| WSL journal | 作业期间记录了 336 条同一文本的内核消息 `dxgkio_escape: Ioctl failed: -22`，恰好 112 组，每组 3 条。这段有 112 个 nvidia-smi 利用率、显存占用和功耗采样。未见 Xid、GPU reset、machine check 或不可纠正内存错误的匹配记录。 |
| 只读复验 | 在同机 WSL 重复训练当时的 nvidia-smi 查询三次，三次均正常退出，并在各次查询期间或其后 200 ms 内各记录 3 条相同的 ioctl 消息；之前 1 秒空闲对照为 0 条。这提供了不需要数值故障也能生成该日志模式的实测解释。 |
| ECC | Windows 主机 NVIDIA 工具在本次审查时对 RTX 5090 的 ECC 模式、已纠正/未纠正的易失及累计计数全部返回 N/A。事发时训练监控也没有采集温度或 ECC。无法据此判定历史上是否发生显存位错误。 |

非确定性与静默硬件瞬态都可能在重跑时消失。原动作重放已观察到有限浮点差异以及后续接触/复位时刻偏离，所以单凭同卡重跑未复现，无法区分这些解释。冷启动策略上的穿透峰值可用同一指令稳定复现；热启动坏后继发生在另一条训练流，目前缺少把两件事连接起来的同一事件记录。

[本机原始审计数据](../runs/s9_hardware_window_v1/host_guest_audit.json) · [复核工具](../tools/audit_s9_hardware_window.py) · [Microsoft WHEA 硬件错误源说明](https://learn.microsoft.com/en-us/windows-hardware/drivers/whea/hardware-errors-and-error-sources) · [NVIDIA nvidia-smi 查询与 N/A 语义](https://docs.nvidia.com/deploy/nvidia-smi/index.html) · [NVIDIA Xid 说明](https://docs.nvidia.com/deploy/xid-errors/latest/index.html)
