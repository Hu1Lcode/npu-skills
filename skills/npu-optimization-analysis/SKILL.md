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

1. **SLO 可行性分析（P3）**：基于 P2 的权威无打点基线、P2 采集的 `prof/baseline/`、模型理论计算量/访存量与硬件峰值，先运行 `calibrate_hardware.py` 做硬件实测校准，再计算 **Roofline v2.0 三层下界**：
   - `T_hw`：理论硬件下界（纯 Roofline 物理极限；缺失时可用 profiler 利用率估算并标注 `estimated`，否则 `undetermined`）；
   - `T_hw_achievable`：工程可达下界（分段可加并计入 CPU 框架调度开销，`>= T_hw`）；
   - `T_emp`：实测经验下界（`step_trace_time.csv` 的 Computing + Communication；训练按有效 step 取平均，推理取一次完整 pipeline 的总和；推理缺失时可回退 `kernel_details.csv` 设备 kernel 总耗时）。若 profile 总耗时高于无打点基线，脚本按 `baseline/profile_total` 归一以扣除 profiler 采集开销，`raw_value_ms` 保留原始值并记录 `profiler_overhead_pct`。
   然后判断用户 SLO（推理绝对 `e2e_ms`，训练绝对 `s_per_step`）属于 `feasible` / `marginal` / `infeasible` / `undetermined`；若暂无 SLO，可传 `--target best_effort`（或 `--no-slo`），仍强制完成硬件校准与 Roofline v2.0 三层下界计算，输出 `verdict.state=best_effort`。

2. **优化点分析（P4）**：消费 `npu-profiling` 产出的 `profiling_analysis.md`、P1 的 `pipeline_breakdown.md`、P2 的 `baseline.json`、目标代码目录与 R2 经验召回结果，按**双轨**找候选并合并成**一份**排序清单：
   - **代码逻辑审查**：按 P1 调用链逐阶段读源码，围绕“减少冗余操作、修正 NPU 不亲和操作、制造并行机会”三条原则找候选（见 `references/code-optimization-playbook.md`）；
   - **Profiling 热点审查**：从 `profiling_analysis.md` 的 `E-xx` 证据出发，核对热点算子、通信暴露、AICPU/下发问题；
   - **合并规则**：代码 + profiling 双证据的 item 优先级最高并给收益区间；只有代码证据的 item 标 `gain_basis=pending_measurement`，交给 P5 逐项实验；只有 profiling 热点但无法定位代码的放 `do_not_pursue`。每个优化点必须带具体 `file:line`、证据、收益依据、置信度、侵入程度、工作量、风险、依赖与回退方式；没有证据的猜测只能进 `do_not_pursue`。

3. **P4 实验复核（P5 → P4 回流）**：消费 P5 `npu-op-optimize` 产出的逐项实验小报告，对照 `optimization_analysis.json` 中对应 item 的 `expected_gain_pct` / `confidence` / `measurement_plan`，并核对实验报告中的 `p6_gate` 安全门，判断是否符合预期，给出 `accept`（含 `partial_accept`）/ `promote_to_full` / `retry` / `rollback` / `replan`（含 `compound_replan`）/ `inconclusive` 结论，输出 `experiment_review.md` 与 `artifacts/experiment_review.json`。`accept` 只表示进入 P5b 串行叠加候选，不代表最终固化。

本技能**只做分析与复核，不执行优化、不改代码、不重新采集 profiling**。优化执行属于 P5 `npu-op-optimize`：P4 负责“确定优化点 + 复核实验结果”，P5 负责“P5a 多 Agent 单点实验 + P5b 串行叠加 + 返回每项小报告”。SLO 结论不改变分析结果本身，但会作为 P5 的执行门禁：`infeasible` / `undetermined` 阻断执行；`marginal` 必须由用户显式决策后才能进入 P5。

## Input / Output Contract

统一输入定义见 [docs/task-input-contract.md](../../docs/task-input-contract.md)。独立调用时先运行：

```bash
python <skills_root>/npu-model-tuning/scripts/check_task_inputs.py \
  --task optimization_analysis --mode <mode> --out-dir <out_dir> \
  --repo <repo> --analysis-scope <slo|optimization_points|both|experiment_review> \
  --metric <e2e_ms|s_per_step> --target "<= <绝对值>"
```

缺失必填项时按 `<out_dir>/agent/input_request.md` 询问用户，禁止猜测。`analysis_scope` 缺省为 `both`；当 scope 为 `slo` 或 `both` 时 `metric`、`target` 必填；当 scope 为 `optimization_points` 时可省略 SLO 输入，但 `repo` 必填；`experiment_review` 只要求上游已产出 `artifacts/optimization_analysis.json` 与 `artifacts/experiment_reports.json`。

### Required Inputs
- **L1**：`task=optimization_analysis`、`mode`（inference/training）、`out_dir`（需用户确认）；
- **L2（标准产物，SOP 模式下自动复用）**：
  - `repo`（目标代码目录）：`analysis_scope` 含 `optimization_points`（即 `optimization_points` 或 `both`）时必填，用于逐阶段代码逻辑审查与 `file:line` 回指；只做 `slo` 时不需要；
  - `<out_dir>/baseline.json`（P2 权威无打点基线，必须 `baseline.valid=true`）；
  - `<out_dir>/prof/baseline/`（P2 采集的原始 profiling 快照，含 `step_trace_time.csv`；推理可回退 `kernel_details.csv`）；
  - `<out_dir>/pipeline_breakdown.md`（P1 调用链与模型结构，用于优化点回指 `file:line`）；
  - `<out_dir>/profiling_analysis.md`（P4 瓶颈诊断，用于优化点证据）；
  - `<out_dir>/artifacts/optimization_analysis.json`、`<out_dir>/artifacts/experiment_reports.json`（仅 `analysis_scope=experiment_review`：P4 复核的优化点清单与 P5 逐项实验报告）。
- **L3**：当 `analysis_scope` 为 `slo` 或 `both` 时，`metric` 与 `target` 必填；`target` 必须是绝对时间目标（如 `<= 800`，推理单位 ms；训练如 `<= 2.5`，单位 s），不接受 `>= 1.20x` 这类相对加速比。

### Optional Inputs
- `<out_dir>/artifacts/model_info.json`：读取 `theoretical_flops_per_step`、`theoretical_bytes_per_step` 计算 `T_hw`；
- `<out_dir>/artifacts/hardware_spec.json`：记录芯片真实峰值计算能力与 HBM 带宽（模板见 `assets/hardware-spec-template.json`）；
- `<out_dir>/agent/experience_recall.json`：P3 隔离召回的 `roofline_profiling` 或 P4 隔离召回的 `optimization`（`common` + 4 专家）经验；
- `analysis_scope=optimization_points` 时不要求 SLO 输入，只产出优化点分析。

### Standardized Outputs
- `<out_dir>/slo_feasibility.md`：SLO 可行性人类可读报告（固定四节，模板见 `assets/slo-feasibility-template.md`）；
- `<out_dir>/artifacts/slo_feasibility.json`：机器可读 SLO 分析结果（由 `scripts/compute_slo_bounds.py` 生成）；
- `<out_dir>/optimization_analysis.md`：优化点分析人类可读报告（固定五节，模板见 `assets/optimization-analysis-template.md`）；
- `<out_dir>/artifacts/optimization_analysis.json`：机器可读优化点清单；
- `<out_dir>/experiment_review.md`：P4 对 P5 逐项实验报告的复核结论（含 `p6_gate` 安全门；`accept` / `promote_to_full` / `partial_accept` / `retry` / `rollback` / `replan` / `compound_replan` / `inconclusive`，模板见 `assets/experiment-review-template.md`，仅 `analysis_scope=experiment_review`）；
- `<out_dir>/artifacts/experiment_review.json`：机器可读复核结果（由 `scripts/review_experiment_reports.py` 生成）；
- `<out_dir>/agent/slo_decision.json`：仅当 SLO 判定为 `marginal` 时生成，状态先写 `pending_user_decision`，用户决策后更新为 `approved` / `rejected`；
- `<out_dir>/agent/result_summary.md`：R4 统一结果摘要（可选，SOP 模式由总控统一生成）；
- `<out_dir>/agent/experience_candidates.json`、`<out_dir>/agent/experience_harvest.json`：R5 经验回收候选与沉淀结果（无经验时候选为 `[]`）。

## Instructions

按需阅读：`references/analysis-method.md`（Roofline v2.0 三层下界公式、SLO 判定、收益区间估算）、`references/optimization-points.md`（双源证据模型、类别、收益与排序）、`references/code-optimization-playbook.md`（按阶段的代码逻辑审查清单）。

0. **Recall prior experience（Step 0 · P3/P4 分阶段隔离召回，强制）**：P3 算 SLO/Roofline 前运行 `--stage P3`（仅召回 `roofline_profiling`，隔离环境与优化噪音）；P4 分析优化点前运行
   `python <skills_root>/npu-model-tuning/scripts/route_task.py --task optimization_analysis --stage P4 --out-dir <out_dir> --world-size <N> --query "<模型/阶段/SLO/优化点>"`（仅召回 `optimization` 域的 `common` + 4 专家配额 + `anti_pattern`，并由 `plan_p4_scouts.py` 内联 `effective_experience_cards` 注入 `scout_plan.json`）。无命中写 `[]` 并标记 `no_match`，不得跳过。经验只作候选假设，必须与当前 profiling/阶段证据交叉验证。
1. **校验上游产物**：读取 `<out_dir>/baseline.json`、`<out_dir>/prof/baseline/`、`<out_dir>/pipeline_breakdown.md` 与 `<out_dir>/profiling_analysis.md`。若 `baseline.valid != true`，停止并回到 P2 重测；若 `prof/baseline/` 缺失，停止并说明不能在 P4 重新采集替代 P2 快照（P4 默认只分析 P2 快照，补充采集必须经用户确认并记录原因）。
2. **SLO 可行性分析（`analysis_scope` 包含 `slo` 时）**：
   - 先运行 `python scripts/calibrate_hardware.py --chip auto --dtype bf16 --device <id> --out <out_dir>/artifacts/hardware_calibration.json`（或 `--measured-json <json>`）完成硬件微基准标定与规格异常检测（退出码 `3` 表示 `hardware_anomaly=true`，阻断 P5 优先排查频率/算力异常）；
   - 运行 `python scripts/compute_slo_bounds.py --baseline <out_dir>/baseline.json --profile-dir <out_dir>/prof/baseline --model-info <out_dir>/artifacts/model_info.json --hardware-spec <out_dir>/artifacts/hardware_spec.json --calibration <out_dir>/artifacts/hardware_calibration.json --metric <metric> --target "<= <值>" --unit <ms|s> --out <out_dir>/artifacts/slo_feasibility.json`；
   - `T_emp` 缺失时脚本非零退出，P3 阻断，必须补齐 `step_trace_time.csv`（推理可回退 `kernel_details.csv`）；
   - 若 JSON 中出现 `bounds.T_emp.raw_value_ms` / `profiler_overhead_pct`，说明 profile 总耗时高于 baseline，已按 `baseline/profile_total` 归一；报告中必须同时写原始值、开销百分比与归一值，`speedup_ceiling` 以归一值为准；
   - `T_hw` 缺失时仍写 JSON，`status=undetermined`，并在报告中说明缺少的理论计算量/访存量或硬件峰值；
   - 按 `assets/slo-feasibility-template.md` 写 `<out_dir>/slo_feasibility.md`（数字必须与 JSON 一致），并运行 `python scripts/check_slo_feasibility.py --out-dir <out_dir>` 校验 JSON 与 Markdown 一致性。
3. **优化点分析（`analysis_scope` 包含 `optimization_points` 时）**：
   - **4-Expert 并发只读侦察 & 边分析边入队**：先运行 `python scripts/plan_p4_scouts.py plan --out-dir <out_dir> --world-size <N>` 生成 `artifacts/p4_scouts/scout_plan.{json,md}`，并行派发 4 个只读侦察专家（`cpu_host` / `npu_compute` / `comm_parallel` / `memory_graph`），逐一覆盖占比 `>=5%` 的全部组件并输出 `artifacts/p4_scouts/scout_<role>.json`；异步队列模式下每发现 1 项无损优化即调用 `npu-op-optimize/scripts/opt_queue.py enqueue` 入 FIFO 队列（入队即拦截有损），完结跑 `mark-scout-done`；再运行 `python scripts/plan_p4_scouts.py merge --out-dir <out_dir> --write-md` 校验覆盖矩阵并合并成 `optimization_analysis.json`；
   - **Profiling 热点与算子族审查**：以 `profiling_analysis.md` 与 `profile_summary.py` 输出的 `op_families`（`layout_format`/`dtype_cast`/`host_sync`/`aicpu`）长尾聚合为证据，按 `baseline.json` 的 `stage_breakdown` 交叉验证；Round 2/3（最多 3 轮）自动消费 `prof/round_<k>/` 迁移新热点与 `compound_replan_candidates`；
   - **双轨立项阈值**：量化项满足 **全局上限 `>= max(2.0%, noise_floor_pct)`** **或** **占比 `>=5%` 组件内阶段收益 `>=10%`** 即可立项；代码-only 项标 `gain_basis=pending_measurement`、`expected_gain_pct=null`、必填 `measurement_plan` 且 `confidence>=medium`；无法定位 `file:line` 或低于双轨门槛的放入 `do_not_pursue[]`；
   - 每个优化点记录 `confidence`、`intrusion`、`effort`、`risk`、`dependencies`、`rollback` 与精度影响/验证方式；环境变量、融合算子、注意力后端等类别仍沿用原分类；
   - 按 `assets/optimization-analysis-template.md` 写 `<out_dir>/optimization_analysis.md`，逐项分别展开“代码证据”与“Profiling 证据”；排序按收益上限与可行性（`priority_rank=1` 为最高优先级），不按主观偏好；完成后运行 `python scripts/check_optimization_analysis.py --out-dir <out_dir> --require-component-coverage` 校验格式与组件覆盖矩阵。
4. **SLO 决策门禁（P3 → P5 接口）**：
   - `feasible`：可直接进入 P5；
   - `best_effort`：无 SLO 压榨模式，不设目标门槛，直接放行进入 P4/P5（仍保留 `hardware_anomaly=true` 硬件异常阻断），多轮循环按 `T_hw_achievable < 10%` / 停滞 / 3 轮上限自然收敛；
  - `marginal`：写 `<out_dir>/agent/slo_decision.json`，`status=pending_user_decision`，把 `required_speedup`、`speedup_ceiling`、限制资源与限制阶段发给用户确认；用户批准后改为 `approved`，拒绝则改为 `rejected` 并停止；
   - `infeasible` / `undetermined`：P5 阻断；向用户说明物理不可达或证据不足，并建议调整 SLO、模型/算法或补充硬件/理论数据，不得擅自开始优化执行。
5. **P4 实验复核 / 阶段七原专家复核（支持传统裁判与异步 FIFO 四权分离）**：
   - 异步队列模式下：每项经阶段六完成后，由**独立一次性 Hard-Gate Verifier Worker** 跑 `opt_queue.py gate-check` 落盘不可绕过的 `hard_gate`；原提出专家基于客观 `hard_gate` 并发提交 `opt_queue.py review-commit`（`accept` / `discard` / `revise`，硬门禁锁死禁止越权 `accept`、`screen` 强制重入队补跑 `full`、`revise` 受 `max_revisions=2` 与 `delta_from_prev` 去重熔断）。
   - 传统批量模式下：读取 `<out_dir>/artifacts/optimization_analysis.json` 与 `<out_dir>/artifacts/experiment_reports.json`，逐 item 对照 `expected_gain_pct`、`confidence`、`measurement_plan` 与 P5 小报告中的实际收益、抖动、精度结论与 `p6_gate`；
   - 判定规则（由架构师/独立裁判执行，与提案/实施方解耦）：实际收益 ≥ 预期下限且精度与 P6 安全门通过 → `accept`（若 `tier=screen` 快筛则强制降级为 `promote_to_full`，须补跑完整 `tier=full` E2E 后才进 P5b）；显著正收益（≥ `--min-accept-gain-pct`）但低于预期下限，且标记 `partial` 或达到 `--max-retries` → `accept`（`partial_accept=true`）；**高潜耦合派生（Compound Replan）**：预期上限 `>=10%`（或 `unit_gain_pct>=5%` 且显式 `coupling_detected`）且非精度失败、命中 OOM/碎片/边界 offload/`TransData`/`Cast`/同步抵消耦合的项，判定 `verdict=replan`、`next_action=compound_replan` 并写入 `compound_replan_candidates[]`；普通实际收益 < 0 或精度失败 → `rollback`；端到端不显著达重试上限 → `inconclusive`（`next_action=drop_no_e2e_gain`，默认回滚且**不写死为全局 `anti_pattern`**）；
   - 运行 `python scripts/review_experiment_reports.py --out-dir <out_dir>` 生成 `artifacts/experiment_review.json`，按 `assets/experiment-review-template.md` 写 `experiment_review.md`；复核只判定是否达标，不重跑实验、不修改 P5 报告；
   - `accept` 项交回 P5b 做串行叠加；叠加每步重新跑 P2 性能与 P6 安全门，最终以全栈复测为准。
6. **Summarize（R4 结果摘要，独立调用时必做）**：写 `<out_dir>/agent/result_summary.md`，汇总 SLO 判定、优化点数量与优先级、实验复核结论、经验使用情况、输出件路径与限制。
7. **Harvest experience（R5 经验回收，独立调用或 SOP 收尾时必做）**：把可复用的 SLO 判定口径、下界计算经验、优化点收益估算经验写入 `<out_dir>/agent/experience_candidates.json`；无经验写 `[]`。运行 `python <skills_root>/npu-model-tuning/scripts/harvest_experience.py --out-dir <out_dir>`，生成 `<out_dir>/agent/experience_harvest.json`（`updated` / `partial` / `no_update`；`rejected` 必须修正后重跑），并把结果补进 `agent/result_summary.md` 第 6 节，不得跳过。

## Available Scripts

| Script | Purpose | Arguments |
|---|---|---|
| `scripts/calibrate_hardware.py` | Roofline 前置上板实测标定与规格一致性异常检测（退出码 3=硬件异常） | `--chip <name\|auto>`, `--dtype <dt>`, `--device <id>`, `--measured-json <json>`, `--out <json>` |
| `scripts/compute_slo_bounds.py` | Roofline v2.0：四维规格 + 分段可加（DiT/TE/VAE/CPU）+ 三层下界与 P4 诊断 | `--baseline`, `--profile-dir`, `--model-info`, `--hardware-spec`, `--calibration`, `--chip`, `--metric`, `--target`, `--unit`, `--out` |
| `scripts/check_slo_feasibility.py` | 校验 `slo_feasibility.json` 与 `slo_feasibility.md` 的字段、阈值与判定一致性 | `--out-dir <dir>`, `--json <out>` |
| `scripts/plan_p4_scouts.py` | P4 4-Expert 并发只读侦察计划、组件覆盖矩阵校验、双轨阈值合并与 Round 2/3 增量去重 | `plan/merge --out-dir <dir>`, `--world-size`, `--round 1..3`, `--write-md` |
| `scripts/check_optimization_analysis.py` | 校验 `optimization_analysis.json`（含可选 `component_coverage`）与 `optimization_analysis.md` | `--out-dir <dir>`, `--require-component-coverage`, `--json <out>` |
| `scripts/review_experiment_reports.py` | 按 `optimization_analysis.json` 逐项复核 P5 `experiment_reports.json`，输出 `experiment_review.json` / `experiment_review.md`（支持 `inconclusive`、`partial_accept` 与重试上限） | `--out-dir <dir>`, `--json <out>`, `--max-retries <n>`, `--min-accept-gain-pct <pct>` |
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
1) route_task.py --task optimization_analysis --stage P3（仅召回 roofline_profiling）→ calibrate_hardware.py → compute_slo_bounds.py → slo_feasibility.{json,md}
2) route_task.py --task optimization_analysis --stage P4 --world-size <N>（仅召回 optimization）→ plan_p4_scouts.py plan/merge --write-md → optimization_analysis.{json,md}
4) SLO=feasible → 交给 P5 npu-op-optimize 执行；SLO=marginal → 写 agent/slo_decision.json 请用户确认；SLO=infeasible/undetermined → 阻断 P5。
```

### Example 2：只做优化点分析（不判 SLO）
```bash
python <skills_root>/npu-model-tuning/scripts/check_task_inputs.py \
  --task optimization_analysis --mode inference --out-dir <out_dir> \
  --repo /path/to/model --analysis-scope optimization_points
python <skills_root>/npu-model-tuning/scripts/route_task.py \
  --task optimization_analysis --out-dir <out_dir>
# 逐阶段代码审查 + profiling_analysis.md 热点核对，合并写 optimization_analysis.json / md
```

### Example 3：SLO 物理不可达
```text
compute_slo_bounds 输出 verdict.state=infeasible，required_speedup=2.00，speedup_ceiling=1.18。
执行：在 slo_feasibility.md 写明 T_hw > target，建议用户把 SLO 放宽到 >= <T_hw 对应值> 或调整模型/算法；P5 不启动。
```

### Example 4：P4 复核 P5 实验报告
```bash
python <skills_root>/npu-model-tuning/scripts/check_task_inputs.py \
  --task optimization_analysis --mode training --out-dir <out_dir> \
  --analysis-scope experiment_review
python scripts/review_experiment_reports.py --out-dir <out_dir>
# 输出 artifacts/experiment_review.json + experiment_review.md：
# accept / promote_to_full / partial_accept / retry / rollback / replan / compound_replan / inconclusive（含 p6_gate 安全门）
# 仅 accept 项进入 P5b manage_stack_p5b.py 串行叠加（同层降序 + Tier1/2 专家冲突分诊与实测胜者置换），最终进入 P7
```

## Prerequisites

- Python 3 标准库即可运行分析脚本，不依赖 Ascend NPU；
- SLO/优化点分析必须已有 P2 的 `baseline.json`、`prof/baseline/`、P1 的 `pipeline_breakdown.md` 与 P4 的 `profiling_analysis.md`；
- 实验复核模式必须已有 P4 的 `artifacts/optimization_analysis.json` 与 P5 的 `artifacts/experiment_reports.json`；
- 计算 `T_hw` 时建议提供 `artifacts/model_info.json` 的理论计算量/访存量与 `artifacts/hardware_spec.json` 的真实峰值；缺失时允许降级为 profiler 利用率估算或 `undetermined`，不得编造硬件参数。

## Limitations

- 只做分析与实验报告复核，不执行任何优化、不修改模型代码、不重新采集 profiling、不重跑 P5 实验；
- 代码逻辑审查是静态源码审查：不运行代码、不做动态验证；代码证据只能提出假设，`pending_measurement` 项必须交给 P5 逐项实验验证，P4 只根据 P5 小报告判定是否符合预期；
- `T_emp` 只反映设备侧 Computing + Communication，不含 host 侧预处理/后处理，因此是经验下界而非完整 E2E 预测；
- 缺失各阶段理论结构参数时阶段级分析仅用于解释与归因；当 `model_info.json` 提供 DiT/TE/VAE/Optimizer/CPU 结构参数时，Roofline v2.0 按分段可加构造 `stage_bounds` 与 `T_hw_achievable`；
- `expected_gain_pct` 是证据区间，不是承诺值；执行后必须由 P5/P7 实测验证。

## Troubleshooting

| Error / 现象 | Cause | Solution |
|---|---|---|
| `compute_slo_bounds.py` 报 `T_emp 缺失` | `prof/baseline/` 中没有 `step_trace_time.csv`，推理也没有 `kernel_details.csv` | 回到 P2 检查 profiler 产物；P4 不得默认重采，补充采集需用户确认并记录 `supplement_reason` |
| `T_hw.status=undetermined` | `model_info.json` 缺 `theoretical_flops_per_step` / `theoretical_bytes_per_step`，或 `hardware_spec.json` 缺峰值 | 补齐模型理论量或硬件峰值；无法补齐时在报告中注明，不要填假值 |
| SLO 判定 `infeasible` 但用户坚持 | 目标低于硬件 Roofline 下界 | 说明物理不可达，建议放宽 SLO 或改变模型/精度/算法；不得进入 P5 |
| `optimization_analysis.json` 校验失败 | 优化点缺证据、收益不是区间或 `summary` 计数不一致 | 按 `check_optimization_analysis.py` 输出逐项修正；无证据的猜测放入 `do_not_pursue` |
| `experiment_review.json` 无法生成 | `artifacts/experiment_reports.json` 缺失/格式错误，或报告 id 与 `optimization_analysis.items[]` 对不上 | 先跑 `npu-op-optimize/scripts/check_experiment_reports.py` 校验 P5 报告；补齐缺失 item 的实验或标记 `blocked` 后重跑复核 |
| 用户给了 `>= 1.20x` | 相对加速比不是 SLO 输入 | 要求用户提供绝对时间目标（`e2e_ms` 或 `s_per_step`）；加速比在报告中派生 |
