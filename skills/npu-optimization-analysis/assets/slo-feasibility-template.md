# P3 · SLO 可行性分析报告（`slo_feasibility.md`）

> 固定四节。所有数字必须与 `artifacts/slo_feasibility.json`（Roofline v2.0）一致；`T_emp` 缺失不得出报告，`T_hw` 缺失时必须明确写 `undetermined`。

## 1. 分析口径

- 运行模式：`inference` / `training`
- 权威基线：`baseline.json`，指标 `<e2e_ms / s_per_step>`，基线值 `<...>`，基线有效性 `<valid=true>`，抖动 `<...% <= 5%>`
- Profiling 快照：`prof/baseline/`，来源文件 `<step_trace_time.csv / kernel_details.csv>`，分析 rank/范围 `<single_rank / multi_rank>`
- 硬件规格与实测校准：`assets/hardware_specs.json` + `calibrate_hardware.py`（比值正常区间 `0.50–1.35`，异常 `exit 3`）
- 用户 SLO：`<= <target_value> <unit>`（绝对时间，不接受相对加速比；无 SLO 时写 `best_effort`）
- 分析范围：`slo` / `both`

## 2. Roofline v2.0 三层下界与硬件校准

| 下界 | 数值 | 方法 | 状态 | 置信度 | 说明 |
|---|---:|---|---|---|---|
| `T_emp`（实测经验下界） | `<... ms>` | `computing_plus_communication` / `kernel_total` | measured | high/medium/low | Computing `<...>` + Communication `<...>`；训练按有效 step 平均，推理按一次完整 pipeline 汇总；若 profile 总耗时高于 baseline，写归一后数值并注明 `raw_value_ms` 与 `profiler_overhead_pct` |
| `T_hw_achievable`（工程可达下界） | `<... ms / null>` | `piecewise_roofline` | estimated / undetermined | high/medium/low | 分段可加（`text_encoder` + `dit` + `vae` + `optimizer` + `cpu_framework_overhead`），计入工程可达效率与 CPU 调度开销，`>= T_hw` |
| `T_hw`（理论硬件 Roofline 下界） | `<... ms / null>` | `roofline` / `utilization_normalized` / `null` | estimated / undetermined | high/medium/low | `<FLOPs / peak TFLOPS 与 bytes / peak GB/s 的计算过程，或缺失原因>` |

- **6 桶 Kernel 诊断**：`cube_compute` / `vector_compute` / `memory_bound` / `launch_or_latency_bound` / `comm` / `eliminable_overhead`（`AI_CPU`/`TransData`/`Cast`/`Transpose` 的 `floor_ms=0`）

## 3. SLO 判定

- 判定：`feasible` / `marginal` / `infeasible` / `undetermined` / `best_effort`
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
  - `feasible` → 进入 P4/P5 无损优化执行；
  - `marginal` → 写 `agent/slo_decision.json` 并请用户确认；
  - `infeasible` / `undetermined` → 阻断 P5，先调整 SLO 或补齐证据。
