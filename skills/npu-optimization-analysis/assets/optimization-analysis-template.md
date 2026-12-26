# P4 · 优化点分析报告（`optimization_analysis.md`）

> 固定五节。每个优化点必须能回指代码事实或 profiling 证据；只有代码证据时收益写“待测量”（`null`），不能编造区间。

## 1. 分析口径与输入

- 运行模式：`inference` / `training`
- 目标代码：`<repo>`（版本 `<git_commit 或 unknown>`）
- 基线：`baseline.json`（`baseline.valid=true`）
- Profiling 证据：`prof/baseline/`、`profiling_analysis.md`
- 调用链与模型结构：`pipeline_breakdown.md`
- 分析轨道：`both` `<N1>` 条 / `code_logic` `<N2>` 条 / `profiling` `<N3>` 条
- 经验召回：`agent/experience_recall.json`（命中 `<N>` 条，采用 `<M>` 条）
- 用户约束：`allow_invasive=<true|false>`、`forbidden_techniques=<...>`、`time_budget=<...>`

## 2. 优化点总表

| 优先级 | ID | 来源 | 优化点 | 类别 | 阶段/组件 | 预期收益区间 | 收益依据 | 置信度 | 侵入程度 | 工作量 |
|---:|---|---|---|---|---|---:|---|---|---|---|---|
| 1 | OA-01 | both | `<...>` | env/fusion/... | `<stage>` / `<component>` | `<a>% ~ <b>%` | profiling_share_x_elimination | high/medium/low | none/low/medium/high | low/medium/high |
| 2 | OA-02 | code_logic | ... | ... | ... | 待测量 | pending_measurement | ... | ... | ... |

> `来源` 只能写 `both` / `code_logic` / `profiling`；`待测量` 项必须排在所有已量化项之后。环境变量组作为 P5 Warm-start 基础项时，在 JSON item 标 `warmstart=true`，P5 先成组测量、不参与后续 `priority_rank` 排队。

## 3. 组件覆盖矩阵与逐项依据

| 组件 | 阶段 | 占比 (%) | 覆盖状态 (`has_candidates` / `verified_clean`) | 候选 ID / 已核验 `file:line` 证据 |
|---|---|---:|---|---|
| `<component>` | `<stage>` | `<pct>%` | `<status>` | `<item_ids or file:line>` |

### OA-01 · `<优化点名称>`

- **来源**：`both`（代码逻辑审查 + profiling 热点）
- **代码证据**：`<file:line>` — `<代码事实，如每层重复 2 次 transpose + contiguous>`
- **Profiling 证据**：`<E-xx / 算子占比 / Task Type>` — `<具体观察，如某 kernel 占 18.2%>`
- **收益计算**：`<hotspot share × elimination range = a%~b%>`；无 profiling 证据时写 `null`，并说明待测量
- **测量方案**：`<小实验怎么跑、对比哪个指标、判定阈值>`（`pending_measurement` 时必填）
- **改动位置**：`<file:line>`
- **风险 / 精度影响**：`<...>`（必须写清是否可能影响 `cosine >= 0.999` 精度门）
- **依赖**：`<...>`
- **回退方式**：`<...>`

### OA-02 · ...

## 4. 暂不推进项（`do_not_pursue`）

| 优化点 | 不推进原因 | 证据/备注 |
|---|---|---|
| `<...>` | `<...>` | `<...>` |

## 5. 汇总与执行建议

- 候选优化点数量：`<N>`（`both` `<N1>` / `code_logic` `<N2>` / `profiling` `<N3>`）
- 待测量项数量：`<N>`
- 最高优先级：`<OA-01>`
- 预期总收益区间：`<a>% ~ <b>%`（只汇总已量化项，不可简单相加；全部待测量时写“待测量”）
- 建议执行顺序：`<OA-01 → OA-02 → ...>`；每项由 P5 `npu-op-optimize` 建立独立实验（一项实验 = 一个 Agent = 一个变量），待测量项也进入 P5 实验队列
- 交接说明：P5 只能从本清单 `items[]` 中选择优化点；`do_not_pursue[]` 不得执行；P5a 并行单点实验后先做 P6 安全红线，再由 P4 按 `experiment_review.md` 复核并给出 `accept`（含 `partial_accept`）/ `promote_to_full` / `retry` / `rollback` / `replan`（含 `compound_replan`）/ `inconclusive`；只有 `accept` 项进入 P5b `manage_stack_p5b.py` 串行叠加，每步复测 P2 完整 E2E + P6；仅属有损、改分布式启动拓扑或自定义 C++ 算子的项写入 `invasive_candidates.md` 交用户决策；其余无损可开关项由 P5a 4-Expert 自动实测。
