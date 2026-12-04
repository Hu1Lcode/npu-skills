# 实验报告 · `<item_id>` · `<优化点名称>`

> 每个 `optimization_analysis.items[]` 一项实验、一个 Agent、一份报告。没有报告视为实验未完成。
> 对应机器可读记录写入 `<out_dir>/artifacts/experiment_reports.json`。

## 1. 基本信息

- **状态**：`completed` / `failed` / `blocked`
- **实验类型**：`env_group` / `fusion_op` / `attention_backend` / `code_logic` / `invasive`
- **分析轨道**：`both` / `code_logic` / `profiling`
- **改动位置**：`<file:line>`（必须具体）
- **patch / commit**：`<patches/NNN-*.patch 或 commit hash>`
- **实验环境**：NPU 卡号、CANN/torch_npu 版本、模型与输入 shape、随机种子
- **起点**：当前固化基线（不是开箱基线）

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

| 指标 | 基线（当前固化） | 候选 | 变化 |
|---|---:|---:|---:|
| 主指标（推理 `e2e_ms` / 训练 `s_per_step`） | `<...>` | `<...>` | `<gain_pct>` |
| 抖动 `(max-min)/mean` | `<...>%` | `<...>%` | — |
| 重复次数 / 原始值 | `<3 次或 10 步>` | `<...>` | — |

- **实测收益**：`<gain_pct>%`
- **统计口径**：推理 1 warmup + 3 次测量取平均；训练 20 step、前 10 warmup、后 10 步取平均

## 5. 精度结果

| 指标 | 结果 |
|---|---|
| 主判据 `cosine` | `<值>` |
| 阈值 | `>= 0.999` |
| 是否通过 | `pass` / `fail` |
| 辅助指标 | `max_abs_diff` / `mean_abs_diff` / `rmse` / `psnr` / `ssim` |

## 6. 预期符合性

- **预期收益**：`<expected_gain_pct 或 null>`
- **实际收益**：`<gain_pct>`
- **是否达到预期**：`yes` / `no` / `partial` / `not_quantified`
- **理由**：`<...>`

## 7. 结论与建议

- **实验结论**：`<一句话>`
- **建议**：`accept` / `retry` / `rollback` / `replan`（仅建议，最终由 P4 复核判定）
- **可复现性**：`<重复实验是否稳定复现>`
- **备注 / 异常**：`<...>`

## 8. 回退

- **回退方式**：`<关闭开关 / git revert / patch -R / 恢复备份>`
- **回退验证**：`<回退后基线是否恢复>`
