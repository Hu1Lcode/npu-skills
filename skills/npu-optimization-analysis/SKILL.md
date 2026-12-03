---
name: npu-optimization-analysis
description: >-
  Use when judging Ascend NPU SLO feasibility (T_hw/T_emp bounds) or ranking
  evidence-backed optimization points for DiT/world models. 触发词：SLO
  可行性、理论上限、优化点分析。
metadata:
  author: Hu1Lcode
  tags:
    - ascend-npu
    - performance-analysis
    - slo-feasibility
    - optimization-analysis
    - roofline
    - dit
    - world-model
---

# NPU Optimization Analysis（SLO 可行性与优化点分析）

## Purpose

本技能负责优化执行前的两件分析工作，可单独调用，也可作为 `npu-model-tuning` SOP 的 P3 + P4 阶段：

1. **SLO 可行性分析（P3）**：基于 P2 的权威无打点基线、P2 采集的 `prof/baseline/`、模型理论计算量/访存量与硬件峰值，计算两层下界：
   - `T_hw`：硬件 Roofline 理论下界（优先 `theoretical_flops_per_step` / `theoretical_bytes_per_step` + 真实峰值；缺失时可用 profiler pipe 利用率估算并标注 `estimated`；两者都缺失时 `undetermined`）；
   - `T_emp`：实测经验下界（`step_trace_time.csv` 的 Computing + Communication；训练按有效 step 取平均，推理取一次完整 pipeline 的总和；推理缺失时可回退 `kernel_details.csv` 设备 kernel 总耗时）。
   然后判断用户 SLO（推理绝对 `e2e_ms`，训练绝对 `s_per_step`）属于 `feasible` / `marginal` / `infeasible` / `undetermined`。

2. **优化点分析（P4）**：消费 P4 的 `profiling_analysis.md`、P1 的 `pipeline_breakdown.md`、P2 的 `baseline.json` 与 R2 经验召回结果，输出按优先级排序的优化点清单。每个优化点必须带证据、收益区间、收益依据、置信度、侵入程度、工作量、风险、依赖与回退方式；没有证据的猜测只能进 `do_not_pursue` 或标为待验证。

本技能**只做分析，不执行优化、不改代码、不重新采集 profiling**。优化执行属于 P5 `npu-op-optimize`。SLO 结论不改变分析结果本身，但会作为 P5 的执行门禁：`infeasible` / `undetermined` 阻断执行；`marginal` 必须由用户显式决策后才能进入 P5。

## Input / Output Contract

统一输入定义见 [docs/task-input-contract.md](../../docs/task-input-contract.md)。独立调用时先运行：

```bash
python <skills_root>/npu-model-tuning/scripts/check_task_inputs.py \
  --task optimization_analysis --mode <mode> --out-dir <out_dir> \
  --analysis-scope <slo|optimization_points|both> \
  --metric <e2e_ms|s_per_step> --target "<= <绝对值>"
```

缺失必填项时按 `<out_dir>/agent/input_request.md` 询问用户，禁止猜测。`analysis_scope` 缺省为 `both`；当 scope 为 `slo` 或 `both` 时 `metric`、`target` 必填，当 scope 为 `optimization_points` 时可省略。

### Required Inputs
- **L1**：`task=optimization_analysis`、`mode`（inference/training）、`out_dir`（需用户确认）；
- **L2（标准产物，SOP 模式下自动复用）**：
  - `<out_dir>/baseline.json`（P2 权威无打点基线，必须 `baseline.valid=true`）；
  - `<out_dir>/prof/baseline/`（P2 采集的原始 profiling 快照，含 `step_trace_time.csv`；推理可回退 `kernel_details.csv`）；
  - `<out_dir>/pipeline_breakdown.md`（P1 调用链与模型结构，用于优化点回指 `file:line`）；
  - `<out_dir>/profiling_analysis.md`（P4 瓶颈诊断，用于优化点证据）。
- **L3**：当 `analysis_scope` 为 `slo` 或 `both` 时，`metric` 与 `target` 必填；`target` 必须是绝对时间目标（如 `<= 800`，推理单位 ms；训练如 `<= 2.5`，单位 s），不接受 `>= 1.20x` 这类相对加速比。

### Optional Inputs
- `<out_dir>/artifacts/model_info.json`：读取 `theoretical_flops_per_step`、`theoretical_bytes_per_step` 计算 `T_hw`；
- `<out_dir>/artifacts/hardware_spec.json`：记录芯片真实峰值计算能力与 HBM 带宽（模板见 `assets/hardware-spec-template.json`）；
- `<out_dir>/agent/experience_recall.json`：R2 强制召回的 `optimization` / `device` 经验；
- `analysis_scope=optimization_points` 时不要求 SLO 输入，只产出优化点分析。

### Standardized Outputs
- `<out_dir>/slo_feasibility.md`：SLO 可行性人类可读报告（固定四节，模板见 `assets/slo-feasibility-template.md`）；
- `<out_dir>/artifacts/slo_feasibility.json`：机器可读 SLO 分析结果（由 `scripts/compute_slo_bounds.py` 生成）；
- `<out_dir>/optimization_analysis.md`：优化点分析人类可读报告（固定五节，模板见 `assets/optimization-analysis-template.md`）；
- `<out_dir>/artifacts/optimization_analysis.json`：机器可读优化点清单；
- `<out_dir>/agent/slo_decision.json`：仅当 SLO 判定为 `marginal` 时生成，状态先写 `pending_user_decision`，用户决策后更新为 `approved` / `rejected`；
- `<out_dir>/agent/result_summary.md`：R4 统一结果摘要（可选，SOP 模式由总控统一生成）；
- `<out_dir>/agent/experience_candidates.json`、`<out_dir>/agent/experience_harvest.json`：R5 经验回收候选与沉淀结果（无经验时候选为 `[]`）。

## Instructions

按需阅读：`references/analysis-method.md`（两层下界公式、SLO 判定、收益区间估算）、`references/optimization-points.md`（从 profiling/阶段/经验到优化点的映射）。

0. **Recall prior experience（Step 0 · 经验召回，强制）**：在任何分析动作之前运行
   `python <skills_root>/npu-model-tuning/scripts/route_task.py --task optimization_analysis --out-dir <out_dir> --query "<模型/阶段/SLO/优化点>"`。
   该脚本读取 `agent/input_check.json`，按 task 映射召回 `optimization` 与 `device` 经验，写入 `<out_dir>/agent/experience_recall.json` 与 `agent/route.json`；上游已有召回结果时复用（`--force-recall` 可刷新）。无命中写 `[]` 并标记 `no_match`，不得跳过。经验只作候选假设，必须与当前 profiling/阶段证据交叉验证。
1. **校验上游产物**：读取 `<out_dir>/baseline.json`、`<out_dir>/prof/baseline/`、`<out_dir>/pipeline_breakdown.md` 与 `<out_dir>/profiling_analysis.md`。若 `baseline.valid != true`，停止并回到 P2 重测；若 `prof/baseline/` 缺失，停止并说明不能在 P4 重新采集替代 P2 快照（P4 默认只分析 P2 快照，补充采集必须经用户确认并记录原因）。
2. **SLO 可行性分析（`analysis_scope` 包含 `slo` 时）**：
   - 运行 `python scripts/compute_slo_bounds.py --baseline <out_dir>/baseline.json --profile-dir <out_dir>/prof/baseline --model-info <out_dir>/artifacts/model_info.json --hardware-spec <out_dir>/artifacts/hardware_spec.json --metric <metric> --target "<= <值>" --unit <ms|s> --out <out_dir>/artifacts/slo_feasibility.json`；
   - `T_emp` 缺失时脚本非零退出，P3 阻断，必须补齐 `step_trace_time.csv`（推理可回退 `kernel_details.csv`）；
   - `T_hw` 缺失时仍写 JSON，`status=undetermined`，并在报告中说明缺少的理论计算量/访存量或硬件峰值；
   - 按 `assets/slo-feasibility-template.md` 写 `<out_dir>/slo_feasibility.md`，数字必须与 JSON 一致。
3. **优化点分析（`analysis_scope` 包含 `optimization_points` 时）**：
   - 以 `profiling_analysis.md` 的 Top-N 热点、Task Type 占比与阶段归属为主证据，以 `baseline.json` 的 `stage_breakdown` 做阶段占比交叉验证，以 `pipeline_breakdown.md` 回指 `file:line`；
   - 每个优化点写入 `artifacts/optimization_analysis.json` 的 `items[]`：`expected_gain_pct` 必须是区间 `[下限, 上限]`，`gain_basis` 使用 `profiling_share_x_elimination` / `experience` / `theoretical`，并记录 `confidence`、`intrusion`、`effort`、`risk`、`dependencies`、`rollback`；未实测的收益必须写明“待验证”；
   - 无法落地的猜测、与当前证据冲突的方案、收益过小或风险不可接受的方案放入 `do_not_pursue[]` 并写原因；
   - 按 `assets/optimization-analysis-template.md` 写 `<out_dir>/optimization_analysis.md`，逐项展开证据与计算依据；排序只按预期收益区间与可行性，不按主观偏好。
4. **SLO 决策门禁（P3 → P5 接口）**：
   - `feasible`：可直接进入 P5；
   - `marginal`：写 `<out_dir>/agent/slo_decision.json`，`status=pending_user_decision`，把 `required_speedup`、`speedup_ceiling`、限制资源与限制阶段发给用户确认；用户批准后改为 `approved`，拒绝则改为 `rejected` 并停止；
   - `infeasible` / `undetermined`：P5 阻断；向用户说明物理不可达或证据不足，并建议调整 SLO、模型/算法或补充硬件/理论数据，不得擅自开始优化执行。
5. **Summarize（R4 结果摘要，独立调用时必做）**：写 `<out_dir>/agent/result_summary.md`，汇总 SLO 判定、优化点数量与优先级、经验使用情况、输出件路径与限制。
6. **Harvest experience（R5 经验回收，独立调用或 SOP 收尾时必做）**：把可复用的 SLO 判定口径、下界计算经验、优化点收益估算经验写入 `<out_dir>/agent/experience_candidates.json`；无经验写 `[]`。运行 `python <skills_root>/npu-model-tuning/scripts/harvest_experience.py --out-dir <out_dir>`，生成 `<out_dir>/agent/experience_harvest.json`（`updated` / `partial` / `no_update`；`rejected` 必须修正后重跑），并把结果补进 `agent/result_summary.md` 第 6 节，不得跳过。

## Available Scripts

| Script | Purpose | Arguments |
|---|---|---|
| `scripts/compute_slo_bounds.py` | 计算 `T_hw` / `T_emp` 下界并判定 SLO 可行性，输出 `slo_feasibility.json` | `--baseline <json>`, `--profile-dir <dir>`, `--model-info <json>`, `--hardware-spec <json>`（可选）, `--metric <e2e_ms\|s_per_step>`, `--target "<= <值>"`, `--target-value <num>`（可选）, `--unit <ms\|s>`, `--out <json>`, `--analysis-scope <scope>`, `--profile-scope <single_rank\|multi_rank>` |
| `scripts/check_slo_feasibility.py` | 校验 `slo_feasibility.json` 与 `slo_feasibility.md` 的字段、阈值与判定一致性 | `--out-dir <dir>`, `--json <out>` |
| `scripts/check_optimization_analysis.py` | 校验 `optimization_analysis.json` 与 `optimization_analysis.md` 的字段、收益区间与证据 | `--out-dir <dir>`, `--json <out>` |
| `<skills_root>/npu-model-tuning/scripts/route_task.py` | Step 0：读取 `input_check.json` 并强制召回任务相关经验 | `--task optimization_analysis`, `--out-dir <dir>`, `--query`, `--force-recall` |
| `<skills_root>/npu-model-tuning/scripts/harvest_experience.py` | R5：读取经验候选，去重后沉淀并生成 `experience_harvest.json` | `--out-dir <dir>`, `--candidates <json>`, `--store <dir>` |

调用示例（`run_script` 或终端执行）：
```bash
# 只做 SLO 可行性
python scripts/compute_slo_bounds.py \
  --baseline <out_dir>/baseline.json \
  --profile-dir <out_dir>/prof/baseline \
  --model-info <out_dir>/artifacts/model_info.json \
  --hardware-spec <out_dir>/artifacts/hardware_spec.json \
  --metric e2e_ms --target "<= 800" --unit ms \
  --out <out_dir>/artifacts/slo_feasibility.json

python scripts/check_slo_feasibility.py --out-dir <out_dir>
python scripts/check_optimization_analysis.py --out-dir <out_dir>
```

## Examples

### Example 1：端到端 SOP 中的 P3 + P4
```text
输入：P2 已完成 baseline.json 与 prof/baseline/，P4 已生成 profiling_analysis.md。
执行：
1) route_task.py --task optimization_analysis（复用 R2 召回）
2) compute_slo_bounds.py → slo_feasibility.json / slo_feasibility.md
3) 结合 profiling_analysis.md + pipeline_breakdown.md → optimization_analysis.json / optimization_analysis.md
4) SLO=feasible → 交给 P5 npu-op-optimize 执行；SLO=marginal → 写 agent/slo_decision.json 请用户确认；SLO=infeasible/undetermined → 阻断 P5。
```

### Example 2：只做优化点分析（不判 SLO）
```bash
python <skills_root>/npu-model-tuning/scripts/check_task_inputs.py \
  --task optimization_analysis --mode inference --out-dir <out_dir> \
  --analysis-scope optimization_points
python <skills_root>/npu-model-tuning/scripts/route_task.py \
  --task optimization_analysis --out-dir <out_dir>
# 基于已有 profiling_analysis.md 与 pipeline_breakdown.md 写 optimization_analysis.json / md
```

### Example 3：SLO 物理不可达
```text
compute_slo_bounds 输出 verdict.state=infeasible，required_speedup=2.00，speedup_ceiling=1.18。
执行：在 slo_feasibility.md 写明 T_hw > target，建议用户把 SLO 放宽到 >= <T_hw 对应值> 或调整模型/算法；P5 不启动。
```

## Prerequisites

- Python 3 标准库即可运行分析脚本，不依赖 Ascend NPU；
- 必须已有 P2 的 `baseline.json`、`prof/baseline/`、P1 的 `pipeline_breakdown.md` 与 P4 的 `profiling_analysis.md`；
- 计算 `T_hw` 时建议提供 `artifacts/model_info.json` 的理论计算量/访存量与 `artifacts/hardware_spec.json` 的真实峰值；缺失时允许降级为 profiler 利用率估算或 `undetermined`，不得编造硬件参数。

## Limitations

- 只做分析，不执行任何优化、不修改模型代码、不重新采集 profiling；
- `T_emp` 只反映设备侧 Computing + Communication，不含 host 侧预处理/后处理，因此是经验下界而非完整 E2E 预测；
- 阶段级分析只用于解释与归因，不构造“每阶段理论下界”；
- `expected_gain_pct` 是证据区间，不是承诺值；执行后必须由 P5/P7 实测验证。

## Troubleshooting

| Error / 现象 | Cause | Solution |
|---|---|---|
| `compute_slo_bounds.py` 报 `T_emp 缺失` | `prof/baseline/` 中没有 `step_trace_time.csv`，推理也没有 `kernel_details.csv` | 回到 P2 检查 profiler 产物；P4 不得默认重采，补充采集需用户确认并记录 `supplement_reason` |
| `T_hw.status=undetermined` | `model_info.json` 缺 `theoretical_flops_per_step` / `theoretical_bytes_per_step`，或 `hardware_spec.json` 缺峰值 | 补齐模型理论量或硬件峰值；无法补齐时在报告中注明，不要填假值 |
| SLO 判定 `infeasible` 但用户坚持 | 目标低于硬件 Roofline 下界 | 说明物理不可达，建议放宽 SLO 或改变模型/精度/算法；不得进入 P5 |
| `optimization_analysis.json` 校验失败 | 优化点缺证据、收益不是区间或 `summary` 计数不一致 | 按 `check_optimization_analysis.py` 输出逐项修正；无证据的猜测放入 `do_not_pursue` |
| 用户给了 `>= 1.20x` | 相对加速比不是 SLO 输入 | 要求用户提供绝对时间目标（`e2e_ms` 或 `s_per_step`）；加速比在报告中派生 |
