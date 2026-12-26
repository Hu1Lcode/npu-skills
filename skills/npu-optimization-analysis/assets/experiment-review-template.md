# P4 · 实验复核报告（`experiment_review.md`）

> P4 消费 P5 的逐项实验小报告，对照 `optimization_analysis.json` 判断是否符合预期。
> P4 只复核，不重跑实验、不修改 P5 报告。机器可读结果见 `artifacts/experiment_review.json`。

## 1. 复核口径与输入

- 运行模式：`inference` / `training`
- 优化点清单：`artifacts/optimization_analysis.json`
- 实验报告：`artifacts/experiment_reports.json`（`<N>` 份）
- 复核时间：`<YYYY-MM-DD HH:MM>`
- 判定口径：完整 `tier=full` E2E 实际收益 ≥ 预期下限且精度与 P6 安全门通过 → `accept`；`tier=screen` 快筛通过强制降级 `promote_to_full`；显著正收益达重试上限 → `accept`（`partial_accept=true`）；高潜耦合项（预期上限 `>=10%` 或 `unit_gain_pct>=5%` 且显式 `coupling_detected`）命中 OOM/碎片/边界 offload/`TransData`/`Cast`/同步抵消 → `replan`（`next_action=compound_replan`）；0 ≤ 收益 < 预期下限或 P6 非精度项未通过 → `retry`；实际收益 < 0 或精度失败 → `rollback`；端到端不显著达重试上限 → `inconclusive`（`next_action=drop_no_e2e_gain`）；报告缺失/阻塞 → `replan`

## 2. 逐项复核结论

| 优化点 | 档位 (`tier`) | 实验状态 | P6 安全门 | 预期收益 | 实际收益 | 精度 | 复核结论 | 下一步 (`next_action`) / 理由 |
|---|---|---|---|---|---:|---:|---|---|
| `OA-01` | full | completed | pass/fail | `<a>% ~ <b>%` | `<x>%` | pass/fail | accept/promote_to_full/retry/rollback/replan/inconclusive | `<...>` |
| `OA-02` | — | blocked | — | 待测量 | — | — | replan | `<...>` |

## 3. 汇总

- `accept`：`<N>` 项（其中 `partial_accept`：`<M>` 项）
- `promote_to_full`：`<N>` 项
- `retry`：`<N>` 项
- `rollback`：`<N>` 项
- `replan`：`<N>` 项（其中 `compound_replan`：`<M>` 项）
- `inconclusive`：`<N>` 项（其中 `drop_no_e2e_gain`：`<M>` 项）
- P6 安全门未通过：`<N>` 项
- 未产出报告的 item：`<N>` 项

## 4. 后续动作

- `accept`：进入 **P5b `manage_stack_p5b.py` 串行叠加**（跨层 Layer 0→4、同层按 P5a 实测降序，禁 `tier=screen`；冲突走 Tier 1/Tier 2 专家分诊与实测胜者置换）；
- `promote_to_full`：补跑完整 `tier=full` E2E 与 P6 后重新复核；
- `retry`：按修改后的实验方案返回 P5a 再测；P6 非精度项失败的先修复影响；
- `rollback`：恢复原实现，记录到 `optimization_ledger.md`；
- `replan` / `compound_replan`：回到 P4 优化点分析，高潜耦合项随 `compound_replan_candidates[]` 进入下一轮配对派生；
- `inconclusive`（`drop_no_e2e_gain`）：默认回滚避免维护负担，**严禁写死为全局 `anti_pattern`**（换模型/形状/上游瓶颈消除后仍须实测）。
