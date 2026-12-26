# 分析方法：Roofline v2.0 三层下界、SLO 判定与收益区间

本文件定义 `npu-optimization-analysis` P3 的算法口径。所有中间计算统一使用 **毫秒（ms）**；训练报告展示时再换算为秒。数字必须可回溯到 `baseline.json`、`prof/baseline/` 与 `model_info.json` / `hardware_spec.json`。

## 1. 输入与优先级

| 输入 | 用途 | 缺失处理 |
|---|---|---|
| `baseline.json` | 权威基线值与阶段拆解 | `baseline.valid != true` → 停止，回 P2 重测 |
| `prof/baseline/step_trace_time.csv` | `T_emp` 主来源 | 缺失时推理可回退 `kernel_details.csv`；训练无法回退 → P3 阻断 |
| `model_info.json` 的 `theoretical_flops_per_step` / `theoretical_bytes_per_step` | `T_hw` Roofline 主来源 | 缺失则尝试 profiler pipe 利用率估算 |
| `hardware_spec.json` 的 `peak_tflops` / `peak_hbm_bandwidth_gbps` | Roofline 峰值 | 缺失时 `T_hw=undetermined`（不得用未知规格猜测） |

## 2. `T_emp`：实测经验下界

### 2.1 推理

一次完整 pipeline 的 `T_emp`：

```text
T_emp_ms = (total_computing_us + total_communication_us) / 1000
```

- 直接对 `step_trace_time.csv` 中属于该次 profile 的所有 step 行求和；`Free` 不计入。
- 若 `step_trace_time.csv` 缺失，回退 `kernel_details.csv` 全部设备 kernel 的 `Duration(us)` 总和：
  `T_emp_ms = total_kernel_us / 1000`，`method=kernel_total`，置信度 `medium`。

### 2.2 训练

训练不看 E2E 任务时间，只看单 step：

```text
T_emp_ms = mean_over_valid_steps((computing_us + communication_us) per step) / 1000
```

- 必须按有效 step 取平均，**不能把多个 step 直接求和**。
- `Free` 不计入；若 `step_trace_time.csv` 缺失，训练不使用 `kernel_details` 回退，直接判定 `T_emp` 缺失并阻断 P3。

### 2.3 输出字段

```json
{
  "value_ms": 0.0,
  "raw_value_ms": 0.0,
  "profile_total_ms": 0.0,
  "profiler_overhead_pct": 0.0,
  "normalization": "baseline/profile_total",
  "method": "computing_plus_communication | kernel_total",
  "confidence": "high | medium | low"
}
```

同时在 `components` 中保留 `computing_ms`、`communication_ms`、`free_ms`，并记录 `profile.source_files`。`raw_value_ms` / `profile_total_ms` / `profiler_overhead_pct` / `normalization` 仅在触发 2.4 的归一化时出现。

### 2.4 Profiler 采集开销归一

若 `profile_total_ms`（该次 profile 的 Computing + Communication + Free）高于无打点 `baseline.value_ms`，说明 profiler 本身让运行变慢，此时不能直接用 profile 的 Computing + Communication 与 baseline 比较：

```text
scale = baseline_ms / profile_total_ms
T_emp_ms = raw_T_emp_ms × scale
profiler_overhead_pct = (profile_total_ms / baseline_ms - 1) × 100
```

- `raw_value_ms` 保留归一前的 T_emp，`profile_total_ms` 记录 profile 总耗时；
- `T_emp.value_ms` 使用归一后的值，SLO 判定与 `speedup_ceiling` 都基于该值；
- 报告必须同时写出原始 profile 总耗时、profiler 开销百分比与归一后的 T_emp；
- 归一只能修正采集开销的量级偏差，不能修正采集期间的调度扰动；占比与排序仍以原始 profile 为准。

## 3. `T_hw`：硬件 Roofline 理论下界

### 3.1 主路径：Roofline

```text
T_compute_ms = theoretical_flops_per_step / (peak_tflops × 1e12) × 1000
T_memory_ms  = theoretical_bytes_per_step / (peak_hbm_bandwidth_gbps × 1e9) × 1000
T_hw_ms      = max(T_compute_ms, T_memory_ms)
```

- `theoretical_flops_per_step`：按 step 统计的总 FLOPs（前向 + 反向如适用，含重计算则计入重计算）；
- `theoretical_bytes_per_step`：按 step 统计的总访存量（权重 + 激活 + KV/中间张量，注明口径）；
- `peak_tflops`：目标 dtype 的稠密峰值，不使用稀疏/理论峰值；
- `peak_hbm_bandwidth_gbps`：HBM 峰值带宽（GB/s）。
- 结果：`method=roofline`，`status=estimated`（模型理论量可能含估算），`confidence=medium`；若理论量由厂商/实测标定且可追溯，可提升为 `high`。
- `limiting_resource`：`T_compute_ms >= T_memory_ms` 时为 `compute`，否则为 `memory`。

### 3.2 回退路径：profiler pipe 利用率估算

当没有理论 FLOPs/bytes，但 `kernel_details.csv` 含 pipe 利用率列（如 `aic_mac_ratio`、`aiv_vec_ratio`、`mte2_ratio`）时：

```text
T_hw_est_ms ≈ Σ_kernel (duration_us × max(利用率列)) / 1000
```

- 利用率支持 0–1 或 0–100，脚本自动归一化；只取数值有效且 >0 的 kernel；
- 结果：`method=utilization_normalized`，`status=estimated`，`confidence=low`；
- 这只是**由当前实现反推的粗略下界**，不能替代真实 Roofline；报告中必须注明 fallback 与局限。

### 3.3 两者都缺失

```json
{"value_ms": null, "method": null, "status": "undetermined", "confidence": "low"}
```

不得用经验值或拍脑袋的硬件参数填充。`verdict` 仍可基于 `T_emp` 判定为 `undetermined`。

## 4. SLO 判定

### 4.1 归一化

- 推理：`metric=e2e_ms`，`unit=ms`，`target_value` 直接使用；
- 训练：`metric=s_per_step`，`unit=s`，内部换算为 `target_ms = target_value × 1000`；
- `comparison` 固定为 `<=`。用户给出 `>= 1.20x` 这类相对加速比时必须拒绝并请用户改填绝对时间目标。

### 4.2 判定表

| 条件 | `verdict.state` | 含义 |
|---|---|---|
| `target_ms >= T_emp_ms` | `feasible` | 现有实现下可达，优化空间充足 |
| `T_hw_ms <= target_ms < T_emp_ms` | `marginal` | 需要提升 kernel/算子效率或减少计算；需用户决策 |
| `target_ms < T_hw_ms` | `infeasible` | 低于硬件物理下界，不可达 |
| `T_hw` 缺失且 `target_ms < T_emp_ms` | `undetermined` | 证据不足，先补充理论量/硬件峰值 |
| `T_hw` 缺失且 `target_ms >= T_emp_ms` | `feasible` | 以经验下界判定即可 |
| 无 SLO（`--target best_effort` / `--no-slo`） | `best_effort` | 仍强制完成硬件标定与 Roofline v2.0 计算，按 `T_hw_achievable < 10%` / 停滞 / 3 轮上限收敛 |

> **与 `T_hw_achievable` 的分工**：Hard `infeasible` 门禁仍锚定物理极限 `T_hw`；工程可达下界 `T_hw_achievable`（`>= T_hw`，含分段效率因子与不可消除 CPU 调度开销）用于工程达成率展示与 `sop_state.py next-round` 剩余空间停机判定。

派生指标：

```text
required_speedup = baseline_ms / target_ms
speedup_ceiling  = baseline_ms / T_emp_ms
```

- `speedup_ceiling` 是“消除全部 Free / 调度空泡”后的经验加速上限，不代表可全部实现；若触发 2.4 的 profiler 开销归一，此处使用归一后的 `T_emp_ms`，`raw_value_ms` 仅用于追溯；
- `limiting_stage` 取 `baseline.stage_breakdown.stages` 中 `mean_ms` 最大的阶段；缺失各阶段理论结构参数时阶段分析仅作归因；具备阶段参数时按第 7 节 Roofline v2.0 分段可加计算 `stage_bounds` 与 `T_hw_achievable`。

### 4.3 置信度

- `high`：`T_emp` 来自 step_trace 且 `T_hw` 来自可追溯的理论量/峰值；
- `medium`：`T_emp` 来自 step_trace 但 `T_hw` 为估算，或 `T_emp` 回退 kernel_total；
- `low`：`T_hw` 为 pipe 利用率 fallback 或 `undetermined`。

## 5. 优化点收益区间

对每个优化点：

```text
expected_gain_pct = evidence_hotspot_share_pct × estimated_elimination_ratio
```

- `evidence_hotspot_share_pct`：来自 profiling 的 kernel/op/Task Type 占比，或阶段占比；
- `estimated_elimination_ratio`：预计能消除的比例范围（如 0.3–0.7），必须给出来源或经验依据；
- 结果写成区间 `[lower, upper]`，保留 1 位小数；
- `gain_basis`：
  - `profiling_share_x_elimination`：有当前任务 profiling 热点占比；
  - `experience`：来自经验库且注明经验 ID/适用条件；
  - `theoretical`：只有理论推导，必须标“待验证”；
  - `pending_measurement`：只有代码逻辑证据、当前没有可量化 hotspot；`expected_gain_pct=null`，必须写 `measurement_plan`，不能编造区间；
- `confidence`：
  - `high`：热点占比 ≥ 10% 且消除比例有实测/强经验依据；
  - `medium`：热点占比可见但消除比例来自经验或类比；
  - `low`：只有理论、代码假设或弱证据。

**禁止**把多个优化点的收益直接相加作为总收益；`summary.expected_total_gain_pct` 只是已量化项的区间提示，全部为 `pending_measurement` 时写 `null`；执行后必须按单点增量实测更新。

## 6. 输出自检

- `T_emp` 为 `null` → 不得生成 `slo_feasibility.md`，P3 阻断；
- `T_hw.status=undetermined` → JSON 仍合法，报告必须写清缺失原因与 `verdict=undetermined`（当 target < T_emp）；
- 所有 `source_file` / `source_files` 必须是相对 `out_dir` 的路径或明确的 `prof/baseline/...`；
- 报告中的每个数字必须能在 JSON 中找到对应字段。


## 7. Roofline v2.0 升级补充（Ascend 四维 + 硬件标定 + 分段可加）

1. **内置芯片规格表与上板实测异常检测**：
   - 规格表位于 `assets/hardware_specs.json`，记录 `cube_peak_tflops`、`vector_peak_tflops`、`peak_hbm_bandwidth_gbps`、`interconnect_bandwidth_gbps` 与默认 `achievable_factors`。
   - 计算 Roofline 前优先运行 `scripts/calibrate_hardware.py` 实测 Cube GEMM / HBM Copy / Vector 算子并对比规格表：任一指标 `ratio < 0.50`（怀疑降频/功耗墙/抢卡/故障）或 `ratio > 1.35`（怀疑芯片型号/die 口径不符）返回退出码 `3`，并在 `slo_feasibility.json` 的 `hardware.calibration.hardware_anomaly` 与 `verdict.reasons` 显式上报用户。
2. **分段可加 Roofline（Additive Piecewise）**：
   - 当 `model_info.json` 提供 `dit` / `text_encoder` / `vae` / `optimizer` / `cpu_overhead` 结构参数时，按阶段分别计算 Cube / Vector / HBM / Comm 耗时并串行相加，杜绝单点全局 `max` 低估 DiT 下界；
   - 推理包含 `text_encoder + dit + vae + cpu_framework_overhead`；训练包含 `forward + backward + recompute + optimizer + comm + dataloader/cpu_framework_overhead`；
   - `T_hw` 保留物理下界（`<= T_hw_achievable`），`T_hw_achievable` 反映工程可达上限（含不可消除 CPU 调度下界）。
3. **修复版 `kernel_details.csv` 6 桶诊断**：
   - 训练模式按有效 `step_divisor` 平均（不再跨 step 直接求和）；
   - 按 `scale = baseline_ms / profile_total_ms` 扣除 profiler 采集开销；
   - `AICPU` / `AI_CPU` / `TransData` / `Cast` / `Transpose` 统一归入 `eliminable_overhead`，计入可消除空间，绝不计入硬件物理下界；
   - `roofline_diagnosis.recommended_directions` 按主导 Bound 直接为 P4 推荐优化策略方向。
