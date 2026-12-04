# P3 · SLO 可行性分析报告（`slo_feasibility.md`）

> 固定四节。所有数字必须与 `artifacts/slo_feasibility.json` 一致；`T_emp` 缺失不得出报告，`T_hw` 缺失时必须明确写 `undetermined`。

## 1. 分析口径

- 运行模式：`inference` / `training`
- 权威基线：`baseline.json`，指标 `<e2e_ms / s_per_step>`，基线值 `<...>`，基线有效性 `<valid=true>`
- Profiling 快照：`prof/baseline/`，来源文件 `<step_trace_time.csv / kernel_details.csv>`，分析 rank/范围 `<single_rank / multi_rank>`
- 用户 SLO：`<= <target_value> <unit>`（绝对时间，不接受相对加速比）
- 分析范围：`slo` / `both`

## 2. 两层下界

| 下界 | 数值 | 方法 | 状态 | 置信度 | 说明 |
|---|---:|---|---|---|---|
| `T_emp`（实测经验下界） | `<... ms>` | `computing_plus_communication` / `kernel_total` | measured | high/medium/low | Computing `<...>` + Communication `<...>`；训练按有效 step 平均，推理按一次完整 pipeline 汇总；若 profile 总耗时高于 baseline，写归一后数值并注明 `raw_value_ms` 与 `profiler_overhead_pct` |
| `T_hw`（硬件 Roofline 下界） | `<... ms / null>` | `roofline` / `utilization_normalized` / `null` | measured / estimated / undetermined | high/medium/low | `<FLOPs / peak TFLOPS 与 bytes / peak GB/s 的计算过程，或缺失原因>` |

## 3. SLO 判定

- 判定：`feasible` / `marginal` / `infeasible` / `undetermined`
- 达到 SLO 所需加速比：`<baseline / target = ...x>`
- 相对经验下界的加速上限：`<baseline / T_emp = ...x>`
- 限制资源：`compute` / `memory` / `communication` / `free` / `unknown`
- 限制阶段：`<stage name>`
- 判定理由：
  1. `<...>`
  2. `<...>`

## 4. 假设、限制与后续动作

- 假设：
  - `<...>`
- 未解决项：
  - `<...>`
- 后续动作：
  - `feasible` → 进入 P5 执行；
  - `marginal` → 写 `agent/slo_decision.json` 并请用户确认；
  - `infeasible` / `undetermined` → 阻断 P5，先调整 SLO 或补齐证据。
