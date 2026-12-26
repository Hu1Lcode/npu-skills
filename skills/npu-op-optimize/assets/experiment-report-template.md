# 实验报告 · `<item_id>` · `<优化点名称>`

> 每个 `optimization_analysis.items[]` 一项实验、一个 Agent、一张独占空闲卡、一份报告。没有报告视为实验未完成。
> 对应机器可读记录写入 `<out_dir>/artifacts/experiment_reports.json`。
> 完整的单点验证流程：**P5a 单点实验 → P6 安全红线 → P4 实验复核 → P5b 串行叠加**。

## 1. 基本信息

- **状态**：`completed` / `failed` / `blocked`
- **实验类型**：`env_group` / `fusion_op` / `attention_backend` / `code_logic` / `invasive`
- **分析轨道**：`both` / `code_logic` / `profiling`
- **专家与层级**：`<cpu_host / npu_compute / comm_parallel / memory_graph>` / `Layer <0..4>`
- **评测档位**：`tier=screen`（快筛，复核最高 `promote_to_full`） / `tier=full`（完整 E2E，P5b 强制）
- **改动位置**：`<file:line>`（必须具体）
- **patch / commit**：`<patches/NNN-*.patch 或 commit hash>`
- **实验环境**：NPU 卡号、CANN/torch_npu 版本、模型与输入 shape、随机种子
- **独占卡证据**：`<artifacts/tests/<item_id>/cards_before.json>` / `cards_after.json`，要求单卡 `process_count == 0`
- **worktree / 代码副本**：`<绝对路径>`
- **起点**：Warm-start 后的同一冻结基线（不是开箱基线，也不是其他候选的临时结果）

## 2. 实验目标与预期

- **预期收益**：`<expected_gain_pct 或“待测量”>`
- **收益依据**：`<profiling_share_x_elimination / experience / theoretical / pending_measurement>`
- **测量方案**：`<measurement_plan 原文>`
- **精度要求**：`cosine >= 0.999`（或用户指定阈值）
- **判定阈值**：性能提升必须大于抖动，且重复可复现

## 3. 改动内容

- 改了什么：`<具体描述>`
- 是否可开关：`<是/否；如何开启>`
- 是否改变模型语义：`<否 / 是（说明）>`
- 依赖：`<CANN/torch_npu 版本、其他 patch、环境变量>`

## 4. 性能结果

| 指标 | 基线（当前冻结） | 候选 | 变化 |
|---|---:|---:|---:|
| 主指标（推理 `e2e_ms` / 训练 `s_per_step`） | `<...>` | `<...>` | `<gain_pct>` |
| 抖动 `(max-min)/mean` | `<...>%` | `<...>%` | — |
| 重复次数 / 原始值 | `<3 次或 10 步>` | `<...>` | — |

- **`standalone_gain`（P5a 单点增益）**：`<gain_pct>%`
- **`unit_gain_pct`（单测/快筛收益，可选）**：`<gain_pct 或 null>`
- **`stacked_gain`（P5b 串行叠加增量）**：`<gain_pct 或 未进入叠加>`
- **`retention_role`（留存角色，可选）**：`direct_gain` / `enabler`（`enabler` 须填 `enables_item_ids` 与正向 `compound_e2e_gain_pct`）
- **统计口径**：推理 1 warmup + 3 次测量取平均；训练 20 step、前 10 warmup、后 10 步取平均；同一实验 control/candidate 同卡同输入

## 5. 精度结果

| 指标 | 结果 |
|---|---|
| 主判据 `cosine` | `<值>` |
| 阈值 | `>= 0.999` |
| 是否通过 | `pass` / `fail` |
| 辅助指标 | `max_abs_diff` / `mean_abs_diff` / `rmse` / `psnr` / `ssim` |

## 6. P6 安全实施红线

> 每个优化点 P5a 完成后立即执行；`p6_gate.passed=false` 不得进入 P4 `accept`，也不得进入 P5b 叠加。

| 检查项 | 结果 | 说明 |
|---|---|---|
| 精度 `cosine >= 0.999` | `pass` / `fail` | `<...>` |
| 显存峰值 / OOM | `pass` / `fail` | `<峰值变化与是否 OOM>` |
| AICPU fallback / 编译 | `pass` / `fail` | `<是否回退、是否新增重编译>` |
| 运行时错误 / 日志 | `pass` / `fail` | `<报错、异常日志>` |
| 依赖 / 回退可用性 | `pass` / `fail` | `<版本兼容、开关关闭、patch 回滚>` |

- **`p6_gate.passed`**：`true` / `false`
- **备注**：`<不能通过时的原因与建议>`

## 7. 预期符合性

- **预期收益**：`<expected_gain_pct 或 null>`
- **实际收益**：`<gain_pct>`
- **是否达到预期**：`yes` / `no` / `partial` / `not_quantified`
- **理由**：`<...>`

## 8. 结论与建议

- **实验结论**：`<一句话>`
- **建议**：`accept` / `promote_to_full` / `retry` / `rollback` / `replan` / `compound_replan` / `inconclusive`（仅建议，最终由 P4 独立裁判判定）
- **可复现性**：`<重复实验是否稳定复现>`
- **建议下一步**：`<进入 P5b 叠加 / 重测 / 回退 / 回 P4 重分析>`
- **备注 / 异常**：`<...>`

## 9. 回退

- **回退方式**：`<关闭开关 / git revert / patch -R / 恢复备份>`
- **回退验证**：`<回退后基线是否恢复>`
