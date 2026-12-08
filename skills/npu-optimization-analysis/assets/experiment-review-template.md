# P4 · 实验复核报告（`experiment_review.md`）

> P4 消费 P5 的逐项实验小报告，对照 `optimization_analysis.json` 判断是否符合预期。
> P4 只复核，不重跑实验、不修改 P5 报告。机器可读结果见 `artifacts/experiment_review.json`。

## 1. 复核口径与输入

- 运行模式：`inference` / `training`
- 优化点清单：`artifacts/optimization_analysis.json`
- 实验报告：`artifacts/experiment_reports.json`（`<N>` 份）
- 复核时间：`<YYYY-MM-DD HH:MM>`
- 判定口径：实际收益 ≥ 预期下限且精度与 P6 安全门通过 → `accept`；0 ≤ 实际收益 < 预期下限或 P6 非精度项未通过 → `retry`；实际收益 < 0 或精度失败 → `rollback`；报告缺失/阻塞/方案不可行 → `replan`

## 2. 逐项复核结论

| 优化点 | 实验状态 | P6 安全门 | 预期收益 | 实际收益 | 精度 | 复核结论 | 理由 |
|---|---|---|---|---:|---:|---|---|---|
| `OA-01` | completed | pass/fail | `<a>% ~ <b>%` | `<x>%` | pass/fail | accept/retry/rollback/replan | `<...>` |
| `OA-02` | blocked | — | 待测量 | — | — | replan | `<...>` |

## 3. 汇总

- `accept`：`<N>` 项
- `retry`：`<N>` 项
- `rollback`：`<N>` 项
- `replan`：`<N>` 项
- P6 安全门未通过：`<N>` 项
- 未产出报告的 item：`<N>` 项

## 4. 后续动作

- `accept`：进入 **P5b 串行叠加候选**；每叠加一个点都要重新跑 P2 性能与 P6 安全门，最终以全栈复测为准；
- `retry`：按修改后的实验方案返回 P5a 再测；P6 非精度项失败的先修复影响；
- `rollback`：恢复原实现，记录到 `optimization_ledger.md`；
- `replan`：回到 P4 优化点分析，修正或替换该优化点。
