# 验证与历史实验

## 跑当前框架

```bash
python -m pytest -q
```

基础套件覆盖参考准备、命名轨迹、独立原生积分和物理时钟。CPU Warp 测试使用程序化资产跑带示范任务与自定义场景训练，检查 PPO actor 导出、同种子闭环和原生推理。GitHub PR 使用这两组验证。

原实验数据存放在各自的实验盘。可以通过 `EGO2HAND_REGRESSION_INPUTS` 提供本地清单，复验现有模型和数据包。

```json
{
  "legacy_root": "<checkout containing the archived experiments>",
  "carton_reference": "<qualified carton reference bundle>",
  "g2_bundles": {"1": "<original timestep bundle>", "2": "<half timestep bundle>"},
  "ppo_reference": "<kinematic carton reference bundle>",
  "ppo_run": "<previous PPO run>",
  "ppo_v1_controls": "<previous CPU inference controls.npz>",
  "ppo_resume_run": "<previous smoke PPO run>",
  "ppo_resume_config": "<previous smoke PPO TOML>",
  "ppo_v1_continuation_state": "<previous PPO continuation model.pt>"
}
```

使用 Windows 验证原生纸盒和 G2 的逐值结果。使用 Linux 或 WSL 验证 CPU Warp 闭环、RSL-RL 5 PPO 和 RSL-RL 6 SAC。`EGO2HAND_GPU_REGRESSION=1` 启用 GPU 实际闭环验收。`ego2hand prepare --retarget-report` 保留已校验的 HO-Cap 数据导入。`prepare-g2` 和 `replay-g2` 保留已校验的原生和 Warp G2 回放。

框架拆分已从安装后的 wheel 验证程序化示范的 16 个训练步、16 帧推理和逐值一致的独立 CPU Warp 回放。一个独立安装的下游任务通过入口点完成了训练，并由检查点自动选择任务进行推理。原纸盒导入重新生成了相同的编译模型字节和参考数组。WuJi SDK 的关键点入口使用实际示范片段验证了 20 个手指目标的生成。

## 查历史研究

重构前的三套研究源码、旧实验脚本、配置、研究报告和测试随提交 `68a5aa1` 保存在 Git 历史中。本地标签为 `research-before-framework`。工作树只保留现在的训练框架、活动配置和回归入口。

白板擦的 FlashCHORD/Newton 复跑与摩擦随机化、旧论文对照和二阶段拟合仍使用该历史版本与各自的锁定环境。可以在独立工作树检出 `68a5aa1`。例如 `git show 68a5aa1:docs/whiteboard-warp-feedback.md` 读取白板擦记录和历史执行入口。

从该快照独立复跑了修正后的白板擦存档。冻结求解器仍得到 18 个双侧达载区间，3.11 迁移配置下的同一存档仍在第 117 区间终止。后续闭环与摩擦随机化的配置和报告均在同一快照中。
