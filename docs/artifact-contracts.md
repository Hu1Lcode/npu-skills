# Artifact Contracts（阶段产物契约）

所有子 Skill 与总控 SOP（`npu-model-tuning`）统一通过目标模型代码目录下的 `perf_reports/<YYYYMMDD>/`（以下简称 `<out_dir>`，支持用户通过参数覆盖）交换标准化产物。每个子 Skill 均支持**单点独立运行**与**SOP 串联运行**。

## 1. 统一目录布局

```text
<out_dir>/                           # 默认: <repo>/perf_reports/<YYYYMMDD>/
├── artifacts/
│   ├── env_info.json                # [SOP P0] 硬件/CANN/驱动/torch_npu/git 自检
│   ├── frozen_files.json            # [SOP P0] 只读锚点文件 SHA-256 冻结清单（防篡改硬校验）
│   ├── model_info.json              # [SOP P0] 模型类型、结构、参数量、输入规格、理论 FLOPs/bytes（可选）
│   ├── hardware_spec.json           # [npu-optimization-analysis] 芯片峰值算力/HBM 带宽（可选，用于 T_hw）
│   ├── hardware_calibration.json    # [npu-optimization-analysis P3] 上板微基准实测校准与异常检测结果
│   ├── slo_feasibility.json         # [npu-optimization-analysis P3] Roofline v2.0 三层下界与 SLO 判定
│   ├── p4_scouts/                   # [npu-optimization-analysis P4] 4-Expert 并发只读侦察计划与分域结果
│   ├── profile_summary.json         # [npu-profiling P4] profile_summary.py --json 结构化指标与长尾算子族
│   ├── optimization_analysis.json   # [npu-optimization-analysis P4] 优化点清单（证据/收益区间/置信度）
│   ├── expert_plan.json             # [npu-op-optimize P5] 4-Expert 无损动态路由、layer0_warmstart 与冲突组
│   ├── opt_queue.json               # [npu-op-optimize 阶段五-七] 异步 FIFO 队列、hard_gate 与原专家复核账本
│   ├── opt_queue_p5b_export.json    # [npu-op-optimize] 队列排空导出的 accepted 项（供 P5b 双源兼容）
│   ├── experiment_reports.json      # [npu-op-optimize P5] 逐项实验报告汇总（执行/性能/精度/P6 安全门/预期符合性）
│   ├── experiment_review.json       # [npu-optimization-analysis P4] 对 P5 实验报告的复核结论（含 p6_passed）
│   ├── p5b_stack.json               # [npu-op-optimize P5b] 串行叠加状态机、Tier1/2 分诊与高价值冲突对
│   ├── cost_ledger.json             # [SOP 可选] 全口径 NPU 卡时与 LLM Token 成本账本
│   ├── probes.patch                 # [npu-baseline-benchmark] 可开关分段打点补丁
│   ├── stages.instrumented.json     # [npu-baseline-benchmark] 打点拆解原始 records/summary
│   ├── baseline_stats.json          # [npu-baseline-benchmark] 无打点基线平均值与抖动校验
│   ├── npu_smi.csv                  # [npu-profiling] npu-smi 遥测采样
│   ├── fusion_ops.json              # [npu-op-optimize] 本机可用 npu_* 算子清单
│   ├── env.applied.sh               # [npu-op-optimize] 已固化环境变量脚本
│   ├── optimization_candidates.json # [npu-op-optimize] 优化候选清单（non_invasive / invasive_pending_decision）
│   ├── pipeline_scan.json           # [npu-pipeline-analysis] 静态扫描候选（仅作线索）
│   ├── pipeline_breakdown.skeleton.md # [npu-pipeline-analysis] 扫描器生成的报告骨架（内部工作文件）
│   ├── pipeline_map.json            # [npu-pipeline-analysis] 可选：人工核实后的结构化映射
│   ├── pipeline_breakdown_check.json # [npu-pipeline-analysis] 报告结构校验结果
│   ├── precision/                   # [npu-precision-compare] 精度对比报告与逐层 dump
│   ├── profile_compare.json         # [npu-profiling P7.5] baseline vs final profile 结构化对比
│   ├── tests/<opt_id>/result.json   # [SOP/测试] 单点成对测试结果
│   └── backups/                     # [SOP P6] 非 git 仓库文件级备份
├── env_intake_report.md             # [SOP P0] 环境/卡状态/模型信息/口径/召回经验可读摘要
├── pipeline_breakdown.md            # [npu-pipeline-analysis] 调用链、模型映射、打点位（主交付）
├── baseline.json                    # [npu-baseline-benchmark] 无打点基线 + 打点阶段拆解（机器可读）
├── baseline_report.md               # [npu-baseline-benchmark] 无打点基线、抖动与阶段拆解分析报告
├── prof/
│   ├── baseline/                    # [npu-baseline-benchmark P2] P7.5 对照基线 Profiling（含 manifest.json）
│   ├── round_<k>/                   # [npu-profiling P4 Round 2/3] 瓶颈迁移增量重采（最多 3 轮）
│   ├── warmstart/                   # 历史兼容（可选）；含早期 warm-start 优化，不能当原始基线
│   └── final/                       # [npu-profiling P7.5] 最终全栈 Profiling（含 manifest.json）
├── slo_feasibility.md               # [npu-optimization-analysis P3] SLO 可行性与 Roofline v2.0 三层下界报告
├── profiling_analysis.md            # [npu-profiling] 瓶颈分型、热点算子与优化方向
├── optimization_analysis.md         # [npu-optimization-analysis P4] 优化点分析（逐项证据/收益/回退）
├── experiment_reports/              # [npu-op-optimize P5] 每项实验一份 <item_id>.md 小报告
├── experiment_review.md             # [npu-optimization-analysis P4] P5 实验报告复核（accept/promote_to_full/retry/rollback/replan/inconclusive）
├── final_profiling_analysis.md      # [npu-profiling P7.5] baseline vs final 瓶颈迁移分析
├── optimization_ledger.md           # [npu-op-optimize / SOP] 优化实验台账
├── optimization_verification.md     # [SOP P7.5] 优化点生效矩阵（verified/mechanism_verified/time_only/failed）
├── invasive_candidates.md           # [npu-op-optimize] 侵入性候选清单（按预期收益降序）
├── precision_report.md              # [npu-precision-compare] 精度对比结论与逐层定位可读报告
├── stack_verification.md            # [SOP P7] Patch 栈集成验证与全栈复测可读报告
├── patches/                         # [SOP P7/P8] 001-*.patch、all.patch、index.json、stack_verify.json
├── agent/                           # [SOP] plan.md、state.json、running_notes.md(<=50行)、context_packs/、handoffs/；[所有任务] route.json、experience_recall.json、experience_recall_history.json、input_check.json、input_request.md、result_summary.md、experience_candidates.json、experience_harvest.json；[SLO marginal] slo_decision.json
├── final_summary.json               # [SOP P8] 机器可读汇总（与 final_report.md 数字一致）
├── final_report.md                  # [SOP P8] 固定 8 节交付报告（prune 前源稿）
└── final_report.html                # [SOP P8] 离线自包含 HTML 总报告（finalize_deliverables.py 生成）
```

## 2. 子 Skill 衔接矩阵

> 下表是各子 Skill 单点最小输入摘要；完整 L1–L4 字段、任务矩阵、默认值与缺失输入处理以 [task-input-contract.md](./task-input-contract.md) 为准。所有 Skill 独立调用时先运行 `npu-model-tuning/scripts/check_task_inputs.py`，SOP 模式复用 `state.json` 的 `input`。

| 子 Skill | 最小必需输入（单点可用） | 可选上游输入（存在则自动复用） | 标准产出 |
|---|---|---|---|
| `npu-pipeline-analysis` | `task=pipeline_analysis` + `mode` + `out_dir` + 代码目录 + 启动脚本 | `<out_dir>/artifacts/model_info.json`、`agent/experience_recall.json` | `<out_dir>/pipeline_breakdown.md`（**唯一交付物**，含调用链 + Pipeline 拆解 + 模型结构）；`artifacts/pipeline_scan.json` 等仅为内部工作文件 |
| `npu-baseline-benchmark` | 代码目录 + 启动脚本 | `<out_dir>/pipeline_breakdown.md` | `<out_dir>/baseline_report.md`、`<out_dir>/baseline.json`（无打点基线 + `stage_breakdown`）、`<out_dir>/artifacts/probes.patch`、`<out_dir>/artifacts/baseline_stats.json`、`<out_dir>/artifacts/stages.instrumented.json`；SOP 模式下另产出 `<out_dir>/prof/baseline/` + `manifest.json` |
| `npu-profiling` | 已有 `prof/` 目录 **或**（代码目录 + 启动脚本） | `<out_dir>/baseline.json`、`<out_dir>/pipeline_breakdown.md`、`<out_dir>/prof/baseline/`（SOP P4 默认直接分析，不重采） | `<out_dir>/prof/`、`<out_dir>/artifacts/npu_smi.csv`、`<out_dir>/profiling_analysis.md`；P7.5 模式另产出 `<out_dir>/final_profiling_analysis.md`、`<out_dir>/artifacts/profile_compare.json` |
| `npu-optimization-analysis` | `baseline.json` + `prof/baseline/`（SLO）；`profiling_analysis.md`（优化点）；`experiment_reports.json`（实验复核） | `<out_dir>/pipeline_breakdown.md`、`<out_dir>/artifacts/model_info.json`、`<out_dir>/artifacts/hardware_spec.json`、`<out_dir>/baseline.json`、`<out_dir>/agent/experience_recall.json` | `<out_dir>/slo_feasibility.md`、`<out_dir>/artifacts/slo_feasibility.json`（scope 含 slo）；`<out_dir>/optimization_analysis.md`、`<out_dir>/artifacts/optimization_analysis.json`（scope 含 optimization_points）；`<out_dir>/experiment_review.md`、`<out_dir>/artifacts/experiment_review.json`（scope=experiment_review）；`marginal` 时 `<out_dir>/agent/slo_decision.json` |
| `npu-op-optimize` | 代码目录 + 启动脚本 | `<out_dir>/artifacts/slo_feasibility.json`、`<out_dir>/artifacts/optimization_analysis.json`、`<out_dir>/profiling_analysis.md`、`<out_dir>/pipeline_breakdown.md`、`<out_dir>/baseline.json` | `<out_dir>/artifacts/experiment_reports.json`、`<out_dir>/experiment_reports/<item_id>.md`、`<out_dir>/artifacts/fusion_ops.json`、`<out_dir>/artifacts/env.applied.sh`、`<out_dir>/artifacts/optimization_candidates.json`、`<out_dir>/optimization_ledger.md`、`<out_dir>/invasive_candidates.md` |
| `npu-precision-compare` | 参考输出 vs 候选输出（文件/目录）**或** 两组运行命令 | `<out_dir>/pipeline_breakdown.md` | `<out_dir>/precision_report.md`、`<out_dir>/artifacts/precision/precision_report.json`（及可选逐层 dump） |

> **Step 0 经验召回约定（强制）**：所有 6 个子 Skill 在执行任何业务动作前都必须完成 Step 0 经验召回——运行 `<skills_root>/npu-model-tuning/scripts/route_task.py --task <task> --out-dir <out_dir>`；该脚本读取 `agent/input_check.json`，按 task 与 `--stage P0/P3/P4` 隔离检索 `roofline_profiling` / `optimization`（`common` + 4 专家）/ `env_setup` 经验，并写入 `<out_dir>/agent/experience_recall.json` 与 `agent/route.json`。SOP 模式下上游已召回时直接复用；独立调用同样必须执行，**无命中时写入空数组 `[]` 并标记 `no_match`，不得跳过或静默省略该环节**。

## 3. 关键 JSON Schema 约定

### `baseline.json`
基线分为两段：**无打点基线（权威数字）** + **打点阶段拆解（解释性数据）**，不得混为同一份测量。

- **公共字段**：`schema_version`、`mode`、`device`、`command`、`protocol`、`baseline`、`stage_breakdown`。
- **无打点门槛**：`protocol.probe_enabled` 必须为 `false`，即测量期间未启用 `StageTimer`/profiler；打点拆解记录在 `stage_breakdown`，其 `probe_enabled` 必须为 `true`。
- **推理模式 (`mode: "inference"`)**：`protocol` 含 `warmup_runs: 1`、`measured_runs: 3`、实际 `denoise_steps`、`jitter_threshold_pct`；`runs` 必须恰好 3 项，每项含 `run`、`e2e_ms`；`baseline` 含 `metric: "e2e_ms"`、`mean_ms`（3 次算术平均）、`min_ms`、`max_ms`、`jitter_pct`、`valid`。
- **训练模式 (`mode: "training"`)**：`protocol` 含 `total_steps: 20`、`warmup_steps: 10`、`measure_steps: 10`；`step_times` 必须恰好 10 项（step 11–20），每项含 `step`、`time_ms`；`baseline` 含 `metric: "s_per_step"`、`mean_s_per_step`（10 步算术平均）、`min_s_per_step`、`max_s_per_step`、`jitter_pct`、`valid`。
- **打点拆解**：`stage_breakdown.stages` 至少一项，每项含 `name`、`mean_ms`（可附 `share_pct`、`parent`）；**阶段最小粒度为模型组件维度**。推理覆盖 `preprocess` / `prompt_encode` / `image_encode`（如有）/ `dit_denoise` / `vae_decode` / `postprocess` 等 pipeline 阶段；训练一级阶段覆盖 `dataloader` / `forward` / `backward` / `optimizer` / `scheduler` / `zero_grad`，若前处理、后处理或落盘计入 `s_per_step`，还必须增加 `preprocess` / `postprocess` / `save_io` 行的实测耗时（不计入计时边界的不立项），且 `forward` 必须继续拆出 `forward.text_encode` / `forward.vae_encode`（或 `forward.vae_decode`）/ `forward.dit` / `forward.loss` 等模型组件子阶段（带 `parent: "forward"`，子阶段 `share_pct` 以 `forward` 均值为分母），不能只报 `forward` 总数；不得继续拆组件内部（如 `forward.dit.attention`），更细粒度热点交给 profiling。
- **有效性门禁**：抖动 `(max - min) / mean * 100% <= jitter_threshold_pct`（默认 5%）；`baseline.valid` 必须为 `true`，否则该性能不能作为基线。`baseline_stats.py` 退出码 0 表示有效。
- 完整结构与示例见 `skills/npu-baseline-benchmark/references/instrumentation.md`。

### `slo_feasibility.json`（Roofline v2.0）
- v2.0 新增：`hardware`（四维规格与 `calibration` 异常检测状态）、`bounds.T_hw_achievable`（工程可达下界，含 CPU 框架调度，且 `>= T_hw`）、`stage_bounds`（DiT / Text Encoder / VAE / Optimizer / CPU 分段可加）、`kernel_roofline`（6 桶，训练除 step 数、剔除 AICPU/AI_CPU/TransData/Cast 可消除开销）、`roofline_diagnosis`（Bound 画像与 P4 推荐方向）。
- 顶层必备：`schema_version`、`mode`、`analysis_scope`（`slo` / `both`）、`profile_scope`（`single_rank` / `multi_rank`）、`slo`、`baseline`、`profile`、`components`、`bounds`、`verdict`、`assumptions`、`unresolved`。
- `slo`：`mode`（`target` / `best_effort`）、`metric`（推理 `e2e_ms` / 训练 `s_per_step`）、`comparison`（`target` 模式固定 `<=`，`best_effort` 为 `null`）、`target_value`（正值；`best_effort` 为 `null`）、`unit`（`ms` / `s`）。
- `baseline`：`value`、`unit`、`source="baseline.json"`、`protocol="p2_baseline"`。
- `bounds.T_emp`：`value_ms`、`method`（`computing_plus_communication` / 推理回退 `kernel_total`）、`confidence`、`detail`；训练不允许 `kernel_total` 回退。若 `profile_total_ms > baseline.value_ms`，额外包含 `raw_value_ms`、`profile_total_ms`、`profiler_overhead_pct`、`normalization="baseline/profile_total"`：`value_ms` 为按 `baseline/profile_total` 归一后的 T_emp，`raw_value_ms` 为归一前原值，`speedup_ceiling` 与 SLO 判定必须基于归一值。
- `bounds.T_hw`：`value_ms`、`method`（`roofline` / `utilization_normalized`）、`status`（`estimated` / `undetermined`；无实测峰值来源时不写 `measured`）、`confidence`、`detail`。
- `verdict`：`state`（`feasible` / `marginal` / `infeasible` / `undetermined` / `best_effort`；`best_effort` 模式仍强制产出有效 `bounds.T_emp` 与 Roofline 诊断）、`required_speedup`、`speedup_ceiling`、`limiting_resource`、`limiting_stage`、`confidence`、`reasons`；判定映射为 `target >= T_emp` → `feasible`，`T_hw <= target < T_emp` → `marginal`，`target < T_hw` → `infeasible`，`T_hw` 缺失且 `target < T_emp` → `undetermined`。
- 校验器：`npu-optimization-analysis/scripts/check_slo_feasibility.py`。

### `optimization_analysis.json`
- 顶层必备：`schema_version`、`mode`、`baseline_ref`、`profile_ref`、`pipeline_ref`、`profiling_analysis_ref`、`summary`、`items`、`do_not_pursue`、`assumptions`、`unresolved`。
- `items[]` 必备：`id`、`priority_rank`（唯一正整数）、`name`、`analysis_track`（`code_logic` / `profiling` / `both`）、`category`（`env` / `fusion` / `attention_backend` / `parallel` / `graph` / `quantization` / `memory` / `dataloader` / `io` / `other`）、`stage`、`component`、`file_line`、`evidence`（`profiling` / `stage` / `experience` / `code`，含 `ref`、`detail`）、`expected_gain_pct`（已量化项为 `[下限, 上限]`，0–100；仅有代码证据时为 `null`）、`gain_basis`（`profiling_share_x_elimination` / `experience` / `theoretical` / `pending_measurement`）、`confidence`、`intrusion`、`effort`、`risk`、`dependencies`、`rollback`。
- `file_line` 必须是具体 `file:line`（如 `model/norm.py:42`），不接受 `unknown`；无法定位到具体代码的发现只能进入 `do_not_pursue[]`。
- `analysis_track=code_logic` / `both` 的 item 必须包含 `evidence.type=code`；`gain_basis=pending_measurement` 时 `expected_gain_pct` 必须为 `null`、必须写非空 `measurement_plan`、`confidence` 至少为 `medium`，并排在所有已量化项之后。
- 可选扩展字段：`round`（`1..3`）、`component_coverage`（组件覆盖矩阵：`has_candidates` 含 `item_ids` / `verified_clean` 含 `file:line` 或 `external:`）、item 级 `expert_role` / `stage_gain_pct` / `compound_of` / `auto_execute`；由 `plan_p4_scouts.py plan/merge` 生产，双轨阈值（全局 `>= max(2.0%, noise_floor_pct)` 或 `>=5%` 组件内阶段收益 `>=10%`）。
- `do_not_pursue[]` 记录不推进项，每项含 `name`、`reason`、`evidence`（数组）；低于双轨门槛且无法按 `op_families` 聚合的微优化、默认被拦截的有损项、无法定位 `file:line`、预计无法通过精度门的项都放这里。
- `summary` 必须与 `items` / `do_not_pursue` 数量一致，`top_priority` 等于 `priority_rank=1` 的 `id`；全部 item 都待测量时 `expected_total_gain_pct` 允许为 `null`。
- 校验器：`npu-optimization-analysis/scripts/check_optimization_analysis.py`。

### `experiment_reports.json`
- 顶层必备：`schema_version`、`mode`、`optimization_analysis_ref`、`reports`（数组）。
- `reports[]` 必备：`id`（对应 `optimization_analysis.items[].id`）、`status`（`completed` / `failed` / `blocked` / `inconclusive`）、`experiment_type`（`env_group` / `fusion_op` / `attention_backend` / `code_logic` / `invasive`）、`analysis_track`（`both` / `code_logic` / `profiling`）、`change_summary`、`change_scope`（非空数组）、`rollback`；可选字段：`retry_count`（`>=0` 整数）、`tier`（`screen` / `full`）、`paired_stats`（`baseline_stats.py --control --candidate` 输出对象）、`expert_role`（`cpu_host` / `npu_compute` / `comm_parallel` / `memory_graph`）、`edit_layer`（`0..4` 整数）。
- `status=completed` 时另需：
  - `execution`：`phase`（`screening`=P5a / `stacking`=P5b）、`device`（`npu_id` 为 >=0 整数、`ascend_rt_visible_devices` 非空、`exclusive` 必须为 `true`）、`worktree`、`cards_before`、`cards_after`（卡门禁证据路径，要求单卡 `process_count == 0`）；
  - `performance`（`metric` 为 `e2e_ms` / `s_per_step`，`baseline_value`、`candidate_value`、`gain_pct`、`jitter_pct`、`jitter_threshold_pct`、`repeat_count`、`significant`；`gain_pct` 在 P5a 即 `standalone_gain`，P5b 为 `stacked_gain`）；
  - `precision`（`checked`、`metric`（`cosine` / `max_abs_diff` / `psnr` / `ssim` / `tiered`）、可选 `gate_tier`（`lossless` / `op_approx` / `algorithmic`）、`threshold`、`passed`；`passed` 必须为 `true` 才能固化）；
  - `p6_gate`：`passed`、`precision_passed`（必须与 `precision.passed` 一致）、`other_impacts`（非空数组，每项含非空 `name`、`detail`、布尔 `passed`，覆盖显存峰值/OOM、AICPU fallback/编译、运行时错误/日志、依赖/回退可用性）、`notes`；`p6_gate.passed` 必须等于“精度通过且其他影响全部通过”，`false` 不得进入 P4 `accept`；
  - `expectation`（`expected_gain_pct` 为 `[下限, 上限]` 或 `null`、`met` 为 `yes` / `no` / `partial` / `not_quantified`、`reason`）。
- `status=failed` / `blocked` 时必须写 `failure_reason`；`status=inconclusive` 时必须写 `failure_reason`、`notes` 或 `recommendation`，不得静默跳过。
- 每个 `reports[]` 必须对应一份 `experiment_reports/<id>.md` 小报告（模板：`skills/npu-op-optimize/assets/experiment-report-template.md`），且含 `## 6. P6 安全实施红线`、`## 8. 结论与建议`、`## 9. 回退`；覆盖率要求为 `optimization_analysis.items[]` 全覆盖，`do_not_pursue[]` 不执行。
- 校验器：`npu-op-optimize/scripts/check_experiment_reports.py`。

### `expert_plan.json` / `expert_plan.md`（4-Expert 无损规划）
- 顶层必备：`schema_version`（`"2.0"`）、`mode`、`world_size`、`devices`、`lossless_only`（默认 `true`）、`allow_lossy`、`inputs`、`roofline_signals`、`experts`、`active_experts`、`pruned_experts`、`waves`、`stack_order`、`deferred_lossy_items`、`unassigned_items`、`summary`。
- `experts` 固定 4 键：`cpu_host`（Layer 1）、`npu_compute`（Layer 2）、`comm_parallel`（Layer 3）、`memory_graph`（Layer 4）；每项含 `active`、`edit_layer`、`lease_mode`、`precision_gate`、`activation_reason`/`prune_reason`、`item_ids`。
- `waves`：Wave 1 为 `parallel_single_card`（单卡独占，卡少拆子波次）；Wave 2 为 `exclusive_multi_card`（`devices[:world_size]` 独占）。
- `stack_order`：初始按 `(edit_layer, priority_rank)` 升序（Layer 0→4）；进入 P5b 时由 `manage_stack_p5b.py init` 保持跨层 Layer 0→4 并将同层改按 P5a 实测 `standalone_gain_pct` 降序排列。
- `conflict_groups`：同文件（剥离 `:line`）多补丁冲突组预检，P5b 叠加前须先 `git apply --check`。
- `deferred_lossy_items`：默认拦截量化/DiT Cache/剪枝等有损项并注明原因；`check_experiment_reports.py` 自动豁免该集合并反向禁止越权执行。
- 托管工具：`npu-op-optimize/scripts/manage_worktree_lease.py`（P5a）、`npu-op-optimize/scripts/manage_stack_p5b.py`（P5b 状态机：`init`/`extend`/`record`/`escalate`/`resolve`/`status`，`artifacts/p5b_stack.json` 含 `queue`、`active_stack`、`swaps`、`pending_triage`、`stack_conflict_pairs[]`；`swap` 默认保护仍被活跃项依赖的 `enabler`）；生成器：`npu-op-optimize/scripts/plan_experts.py`；Round 2/3 归档目录 `artifacts/rounds/round_<k>/`。

### `experiment_review.json`
- 顶层必备：`schema_version`、`mode`、`optimization_analysis_ref`、`experiment_reports_ref`、`generated_at`、`summary`、`reviews`。
- `reviews[]` 必备：`id`、`name`、`report_status`、`tier`、`requires_full_e2e`、`expected_gain_pct`、`actual_gain_pct`、`precision_passed`、`p6_passed`、`partial_accept`、`retry_count`、`verdict`（`accept` / `promote_to_full` / `retry` / `rollback` / `replan` / `inconclusive`）、`reason`、`next_action`（`drop_no_e2e_gain` 表示当前场景 E2E 无收益默认回滚，但不写死为全局 `anti_pattern`）。
- 可选字段（`experiment_reports.json`）：`unit_gain_pct`、`retention_role`（`direct_gain` / `enabler`）、`enables_item_ids`、`compound_e2e_gain_pct`；P5b `phase=stacking` 禁止 `tier=screen`，且零收益项仅在 `retention_role=enabler` + 正向 `compound_e2e_gain_pct` 下可留存；P7.5 `mechanism_verified` 行须附前置 `enabler` 依赖或 P7/全栈 E2E 净收益证据。
- `summary` 含 `total`、`accept`、`promote_to_full`、`partial_accept`、`retry`、`rollback`、`replan`、`compound_replan`、`inconclusive`、`drop_no_e2e_gain`、`non_completed`、`p6_failed`，计数必须与 `reviews[]` 一致；顶层含 `compound_replan_candidates[]`（记录预期上限 `>=10%` 且命中 OOM/碎片/边界 offload 耦合的派生项，自动输入下一轮 P4 侦察）。
- 判定口径：完整 `tier=full` E2E 实际收益 ≥ 预期下限且精度与 P6 安全门通过 → `accept`（仅代表可进入 P5b）；`tier=screen` 快筛通过强制降级 `promote_to_full`；显著正收益达重试上限 → `accept`（`partial_accept=true`）；高潜耦合项命中 OOM/碎片/边界 offload/`TransData`/`Cast`/同步抵消 → `replan`（`next_action=compound_replan`）；0 ≤ 实际收益 < 预期下限或 P6 非精度项未通过 → `retry`；实际收益 < 0、精度失败或抖动超阈值 → `rollback`；端到端不显著达重试上限 → `inconclusive`（`next_action=drop_no_e2e_gain`，不写死为全局 `anti_pattern`）；报告缺失/阻塞/方案不可行 → `replan`。
- 由 `npu-optimization-analysis/scripts/review_experiment_reports.py` 生成；人类可读报告为 `<out_dir>/experiment_review.md`（模板：`skills/npu-optimization-analysis/assets/experiment-review-template.md`）。

### `optimization_ledger.md`（P5a/P5b 台账）
- 每项至少记录：`id`、`stage`（`P5a` / `P5b`）、`device`（`npu_id` / `ascend_rt_visible_devices` / `exclusive`）、`stack_order`、`standalone_gain`、`stacked_gain`、`cumulative_gain`、`p6_gate`、`p4_verdict`、`precision`、`experience_id`、`experience_result`、`status`。
- P5a 每项从 Warm-start 后的同一冻结基线出发，`standalone_gain` 只用于筛选；P5b 由 `manage_stack_p5b.py` 托管，只接受 P4 `accept` 项（跨层 Layer 0→4、同层实测降序、禁 `tier=screen`、零收益仅限合规 `enabler`），冲突走 Tier 1/Tier 2 专家分诊与实测胜者置换，每步复测 P2 + P6 并记录 `stacked_gain`；最终报告以全栈复测为准。

### `agent/slo_decision.json`
- 仅在 `slo_feasibility.json` 的 `verdict.state=marginal` 时生成：`status` 取 `pending_user_decision` / `approved` / `rejected`，并记录 `required_speedup`、`speedup_ceiling`、`limiting_resource`、`limiting_stage`、用户决策时间与备注。
- `validate_artifacts.py --stage P5` 要求该文件存在且 `status=approved` 才能进入 P5 执行；同理，当 `hardware.calibration.hardware_anomaly=true` 时，P5 要求存在 `agent/hardware_decision.json`（`status=approved`）经用户显式放行。

### `precision_report.json`
- 分级门禁（`compare_outputs.py --gate-tier`）：`lossless`（无损改动：张量 `max_abs_diff <= 1e-6` + `cosine >= 0.999999`，图像/视频 `max_abs_diff == 0`）、`op_approx`（算子近似：`cosine >= 0.999` + 张量 `rel_l2 <= 0.05` 或图像/视频 `PSNR >= 35` / `SSIM >= 0.99`）、`algorithmic`（用户批准的侵入性算法改动：张量 `cosine >= 0.98` 或图像/视频 `PSNR >= 28` / `SSIM >= 0.92`）。
- 训练语义不变量：配套 `check_training_invariants.py` 校验 `global_batch_size` 守恒、`optimizer_steps`/`effective_steps` 守恒、`dtype`/`amp_enabled` 一致、loss 有限且偏差受控、`grad_norm` 有限。
- 必备字段：`type`（tensor/image/video）、`shape`、`element_count`、`cosine_defined`；启用 `--gate-tier` 时附 `gate` 与 `pass`。

### `pipeline_scan.json`
- 由 `npu-pipeline-analysis/scripts/scan_pipeline.py` 生成；顶层含 `schema_version`、`repo`、`entry`、`mode`、`mode_suggestion`、`mode_confidence`、`mode_evidence`、`framework_hints`、`candidates`、`unresolved`、`stats`；
- `candidates` 含 `pipelines`、`components`、`functions`、`call_sites`、`constructions`，每项至少含 `file` 与 `line`；
- `unresolved` 每项含 `kind`、`file`、`line`、`reason`、`suggested_fallback`；
- 该文件只是扫描候选，**不能替代** `pipeline_breakdown.md`；`mode_suggestion` 必须经用户确认后才能写入 `mode`。

### `pipeline_map.json`（可选）
- 人工核实后的结构化映射；不提供时 `pipeline_breakdown.md` 仍然有效；
- 必备字段：`schema_version`、`repo`、`mode`、`entry`、`pipeline`、`components`、`stages`、`probes`、`unresolved`、`evidence`；
- `components[]` 含 `name`、`model_class`、`definition`、`construction`、`call_site`、`forward`、`operators`、`evidence`、`confidence`；
- `stages[]` 含 `name`、`component`、`file_line`、`input`、`output`、`probes`、`hotspot_prior`；
- 与 `pipeline_breakdown.md` 的组件名、阶段名、打点 id 必须一致，`check_pipeline_breakdown.py` 会检查。

### `pipeline_breakdown.md`
- 固定五节：启动入口与运行模式、阶段切分表、模型结构拆解（结构图 + 映射表）、调用流程图与打点位置、未解决项与假设；第 3 节使用 Markdown 纯文本（`text`）模型结构图，第 4 节使用 Markdown 纯文本流程图，不使用 Mermaid；
- 阶段表列：`阶段`、`模型/模块`、`源码 file:line`、`输入 → 输出`、`打点位置`、`先验热点`；阶段切分止于**模型组件维度**（推理 `preprocess` / `prompt_encode` / `image_encode`（如有）/ `dit_denoise` / `vae_decode` / `postprocess`；训练 `dataloader` / `forward` / `backward` / `optimizer` / `scheduler` / `zero_grad`，`forward` 内为 `forward.text_encode` / `forward.vae_encode`（或 `forward.vae_decode`）/ `forward.dit` / `forward.loss` 等模型组件），不继续拆组件内部；
- 映射表列：`组件`、`模型类/函数`、`定义 file:line`、`构造/加载点`、`pipeline 调用点`、`forward 入口`、`关键算子/融合候选`、`证据/置信度`；关键算子仅作静态定位信息，不参与阶段拆解/计时粒度；
- 每个阶段必须有 `T<n>` 打点位；`file:line` 必须可回指真实文件与行号，外部包用 `external:<package>==<version>`；
- 模板：`skills/npu-pipeline-analysis/assets/pipeline-breakdown-template.md`。

### `profile_compare.json`
- `baseline` / `final`：各自包含 `dir` 与可用的 `step_trace_time`、`kernel_details`、`op_statistics`（或回退的 `op_summary`）汇总；
- `delta`：`computing_pct` / `communication_pct` / `free_pct` 的 final−baseline 差值（两份均有时才出现）；
- `task_type_share_pct`：`{baseline: {task: pct}, final: {task: pct}}`；
- `new_top_kernels` / `missing_top_kernels` / `new_top_ops` / `missing_top_ops`：元素含 `name`、`total_us`、`share_pct`（算子另含 `count`）。

### `manifest.json`（每份 `prof/{baseline,final}/`）
- 必备字段：`purpose`（baseline/final）、`command`、`env`、`warmup`、`active`/`denoise_steps`、`profiler_config`（Level1 + PipeUtilization）、`versions`、`model`、`rank`、`input_spec`、`timestamp`。
- `prof/baseline/manifest.json` 与 `prof/final/manifest.json` 的 profiler 配置、rank、warmup、active/denoise steps、输入规格必须一致，否则 `profile_compare.json` 只能作趋势参考。

### `stack_verify.json`
- 必备字段：`repo`、`base`、`patches`（数组，元素含 `patch`、`applied`、`error`）、`command`、`command_returncode`、`ok`。
- 可选字段：`commands`（数组，元素含 `name`、`command`、`returncode`、`ok`、`skipped`），用于 smoke/full 两条命令的逐条结果；`command`/`command_returncode` 保留兼容。

### `patches/index.json`
- 数组；每个元素含 `number`（整数或 `"all"`）、`commit`、`subject`、`patch`（相对 `patches/` 的文件名）；`probe_free` 为可选的打点检查标记。

### `optimization_candidates.json`
- 顶层：`mode`（inference/training）、`items`（数组）。
- 每项必备：`id`、`category`（`non_invasive` / `invasive_pending_decision`）、`priority_rank`（唯一，按预期收益升序）、`name`、`why`、`change`、`expected_gain`、`expected_gain_basis`、`change_scope`、`rollback`；`intrusion`（none/low/medium/high）。
- `non_invasive` 项必须附 `experiment_spec`（patch、command、protocol、repeats、jitter_threshold_pct、precision_threshold）；来自经验的项填 `experience_id`。

### `final_summary.json`
- 必备字段：`schema_version`、`model`、`mode`、`baseline`、`final`、`precision`、`p7_5`、`patches`、`conclusion`、`generated_at`。
- `baseline`/`final` 使用与 `baseline.json` 相同的推理或训练口径；推荐附 `roofline`（`t_emp_ms`、`t_hw_achievable_ms`、`t_hw_ms`、`theoretical_max_speedup`、`final_roofline_attainment_pct`、`hardware_peak`）；`p7_5` 含 `manifest_match` 与四态计数；数字必须与 `final_report.md` 第 7/8 节及 `final_report.html` 一致。
- 模板：`skills/npu-model-tuning/assets/final-summary-template.json`。

### `optimization_verification.md`
- 每个已采纳优化点一行，状态仅允许 `verified` / `mechanism_verified` / `time_only` / `failed`；`failed` **阻断 P8**，必须回查或回滚；`mechanism_verified` 必须附前置 `enabler` 依赖或 P7/全栈 E2E 净收益证据；`time_only` 必须附 P7 同卡成对性能证据（`result.json` 或报告中注明）。
- `validate_artifacts.py --stage P7.5` 会解析状态列并阻断 `failed`/缺少 `time_only` 证据的矩阵。

### `agent/state.json`
- 由 `sop_state.py init` 初始化；必备字段：`schema_version`、`goal`、`protocol`、`repo`、`out_dir`、`phase`、`status`、`created_at`、`updated_at`、`history`。
- 新版本同时写入 `input` 块（完整 L1–L4，见 [task-input-contract.md](./task-input-contract.md)）；`goal` 保留兼容。
- 可选字段：`frozen_files`（只读锚点文件 SHA-256 字典，同步落盘 `artifacts/frozen_files.json`，P5/P7/P7.5/P8 硬校验防篡改）、`orchestration_mode`（`thin_orchestrator` / `single_agent`）与 `iteration`（多轮瓶颈迁移状态：`round` 1..3、`max_rounds` 硬上限 `3`、`stagnation_rounds`、`max_stagnation_rounds`、`rounds_history`、`converged`、`stop_reason`、`required_profile_dir` 如 `prof/round_2`）。
- 薄总控派单与接力产物：`agent/running_notes.md`（硬限 ≤50 行去重暗坑接力，由 `sop_state.py note` 维护）、`agent/context_packs/<stage>_r<round>.md`（由 `sop_state.py dispatch-pack` 生成）、`agent/handoffs/<stage>_r<round>_handoff.md`（一次性 Worker 交卷摘要，含 `pitfalls[]`）。
- 阶段只允许 `P0`–`P8`；schema 见 `skills/npu-model-tuning/assets/state.schema.json`。

### `agent/route.json`
- 由 `route_task.py` 生成，记录 R0 任务路由与 R2 经验召回结果；必备字段：`schema_version`、`status`（`ready` / `blocked`）、`task`、`mode`、`out_dir`、`target_skill`、`planned_skills`、`input_check`、`experience_recall`、`next_action`、`generated_at`。
- `experience_recall` 至少含 `status`（`matched` / `no_match` / `reused` / `refreshed_p0` / `refreshed_p3` / `refreshed_p4` / `refreshed_p5` / `blocked`）、`recall_stage`、`lossless_only`、`by_domain_counts`、`by_expert_counts`、`symptoms_extracted`、`count`、`categories`、`path`。
- P0 产物校验（`validate_artifacts.py --stage P0`）要求该文件存在且 `status=ready`。

### `agent/experience_recall.json` & `agent/experience_recall_history.json`
- `experience_recall.json` 为当前阶段隔离视图（顶层数组，无命中 `[]`）；`experience_recall_history.json` 为跨 R2/P0/P3/P4/P5 累计去重召回账本（含 `recalled_stages[]`），R5 `harvest_experience.py` 基于累计账本闭环回写，避免阶段覆写丢弃 P0/P3 经验。
- 作用域隔离与负样本：经验条目 `applies_to` 支持可选 `soc_versions`、`cann_versions`、`torch_npu_versions`、`modes`（提供筛选参数时执行硬隔离）；`polarity` 支持 `positive` / `anti_pattern`（负样本可附 `failure_boundary`），`route.json` 的 `experience_recall` 汇总 `anti_pattern_count`。

### `artifacts/cost_ledger.json`（可选，全口径成本账本）
- 必备：`schema_version`、`entries[]`；每项含 `at`、`phase`、`opt_id`、`outcome`（`accepted`/`rejected`/`failed`/`inconclusive`/`overhead`）、`npu_seconds`、`num_cards`、`card_hours`、`llm_input_tokens`、`llm_output_tokens`、`llm_tokens`、`note`；由 `cost_ledger.py record/summary` 维护，杜绝幸存者偏差。
- 配套 L4 外环评估：`skill_eval.py --on <on.json> --off <off.json>` 输出配对 `verdict`（`beneficial`/`neutral`/`harmful`/`insufficient_data`）与 `pareto_improved`。

### `agent/invasive_decision.json`（可选，侵入性二阶段批准时必出）
- 必备：`schema_version`、`approved_ids`（数组）、`quality_gates`（字典，每个已批准 ID 必须绑定 `gate_tier`: `lossless`/`op_approx`/`algorithmic` 与非空 `metrics`）；P5/P7 由 `validate_artifacts.py` 校验。

### `agent/result_summary.md`
- R4 统一结果摘要，所有 task（含独立调用子 Skill）结束时必须生成；模板见 `skills/npu-model-tuning/assets/result-summary-template.md`。
- 至少包含：任务与执行范围、R0–R2 门禁结果、经验采用/不采用记录、关键指标、输出件清单、R5 经验回收记录、限制与后续建议。

### `agent/experience_candidates.json`
- R5 输入：顶层必须是数组；本次执行复盘出的经验候选条目，无经验时写 `[]`（不得缺失或跳过）。
- add 候选必填 `category`（`roofline_profiling`/`optimization`/`env_setup`，兼容历史 `device`/`code` 别名；`optimization` 建议携带 `expert_scope`）、`title`、`symptom`、`action`；`verified` 条目必须含 `source_run` 与非空 `evidence`；局部无收益（`inconclusive`/`drop_no_e2e_gain`）严禁写死为全局 `anti_pattern`。
- 更新已有经验时写 `update_id`（可附 `result` / `note` / `evidence`），不得用新条目重复沉淀。
- 完整字段示例见 `skills/npu-model-tuning/assets/experience/README.md`。

### `agent/experience_harvest.json`
- R5 输出：由 `harvest_experience.py` 生成，记录 `status`（`updated` / `partial` / `no_update`）、`candidates_reviewed`、`added`、`updated`、`skipped`、`store` 与 `generated_at`。
- 含 `recall_feedback`（`recalled_count`、`accounted_ids`、`unaccounted_ids`、`not_applicable_ids`）闭环核对 R2/P4 召回项；`harvest_experience.py --draft` 可自动生成 `experience_candidates.draft.json` 草稿；`rejected`（全部候选被拒）不是合法终态。
- 持久化约定：新经验写入本地 Skill 经验库（禁滞留远端临时目录），并通过 `experience.py promote --from <local_store> --to <repo_store>` 校验脱敏后回合 Git 仓库。
- `validate_artifacts.py --stage R5` 会强制校验本文件与 `experience_candidates.json`、`result_summary.md`。

## 4. 每阶段可读 Markdown 交付清单

每个阶段（含独立调用子 Skill）结束后均须输出一份面向人工审阅的 Markdown 文档（JSON 产物供脚本/下游解析，MD 产物供人工分析与阶段决策）：

| 阶段 | 负责 Skill | 人类可读 MD 报告 | 核心阅读内容 |
| --- | --- | --- | --- |
| P0 接入建档 | `npu-model-tuning` | `<out_dir>/env_intake_report.md` | 硬件/CANN/torch_npu 环境、卡状态、模型信息、smoke/full 口径、召回经验摘要 |
| P1 调用链拆解 | `npu-pipeline-analysis` | `<out_dir>/pipeline_breakdown.md` | 启动参数解析、Markdown 模型结构图、模型结构与算子 `file:line` 映射表、Markdown 调用流程图、打点位 |
| P2 基线拆解 | `npu-baseline-benchmark` | `<out_dir>/baseline_report.md` | 无打点基线（推理 3 次逐次值 / 训练后 10 步逐 step 值）、平均值与抖动校验、Pipeline 各阶段耗时/占比表 |
| P3 SLO 可行性 | `npu-optimization-analysis` | `<out_dir>/slo_feasibility.md` | SLO 口径、Roofline v2.0 三层下界（`T_emp` / `T_hw_achievable` / `T_hw`）、`feasible` / `marginal` / `infeasible` / `undetermined` 判定与依据 |
| P4 Profiling 诊断 | `npu-profiling` | `<out_dir>/profiling_analysis.md` | Computing/Communication/Free 分型、Task Type 占比、Top-N 热点与候选方向（诊断参考，未排序、未定量；默认复用 P2 `prof/baseline/`） |
| P4 优化点分析 | `npu-optimization-analysis` | `<out_dir>/optimization_analysis.md` | 代码逻辑 + profiling 双轨合并的优化点总表（来源、代码/Profiling 证据、收益区间或待测量、置信度、侵入程度、风险与回退）、`do_not_pursue` 与执行建议 |
| P5 优化执行（P5a 并行单点 + P5b 串行叠加） | `npu-op-optimize` | `<out_dir>/optimization_ledger.md` + `<out_dir>/experiment_reports/<id>.md` + `artifacts/optimization_candidates.json` | P5a 逐项多 Agent 实验小报告（独占卡证据/性能/精度/抖动/`p6_gate`/预期符合性/建议）；P5b `manage_stack_p5b.py` 串行叠加与两级专家分诊/置换记录（`stacked_gain`/`cumulative_gain`/每步 P6）；逐点实验台账；按预期收益降序的侵入性优化决策清单 |
| P4 实验复核 | `npu-optimization-analysis` | `<out_dir>/experiment_review.md` + `<out_dir>/artifacts/experiment_review.json` | 对照 `optimization_analysis.json` 的预期收益/置信度/测量方案与实验 `p6_gate`，对 P5 每项实验报告给出 `accept`（含 `partial_accept`）/ `promote_to_full` / `retry` / `rollback` / `replan`（含 `compound_replan`）/ `inconclusive`；只有 `accept` 进入 P5b 串行叠加 |
| P7 精度对齐 | `npu-precision-compare` | `<out_dir>/precision_report.md` | PASS/FAIL 结论、cosine/误差/PSNR/SSIM 对比表、异常层逐层排查轨迹 |
| P7 全栈集成 | `npu-model-tuning` | `<out_dir>/stack_verification.md` | 逐个 patch 应用结果、全栈复测对比表、最终精度与开关关闭回归结论 |
| P7.5 最终复核 | `npu-model-tuning` + `npu-profiling` | `<out_dir>/final_profiling_analysis.md` + `<out_dir>/optimization_verification.md` | baseline→final 瓶颈迁移、逐优化点生效证据与 `failed`/`time_only` 处置结论 |
| P8 最终交付 | `npu-model-tuning` | `<out_dir>/final_report.html` + `<out_dir>/final_report.md` + `<out_dir>/final_summary.json` | 离线自包含 HTML 总报告（聚合阶段 MD 索引、Roofline v2 下界、4-Expert 摘要与 `prof/final/`）；R5 回收后运行 `finalize_deliverables.py --prune`（默认拦截未完成 R5 或未结案 P5b `pending_triage`，`--force-prune` 可覆盖）仅保留阶段 MD、`final_report.html`、`prof/final/` 与 `patches/`（可加 `--no-keep-patches`），清理其余临时产物 |
| R4 结果总结 | 总控或独立调用的子 Skill | `<out_dir>/agent/result_summary.md` | 任务与执行范围、R0–R2 门禁状态、经验采用/不采用、关键指标、输出件清单与限制 |
| R5 经验回收 | 总控或独立调用的子 Skill | `<out_dir>/agent/result_summary.md`（第 6 节）+ `<out_dir>/agent/experience_harvest.json` | 本次执行经验复盘、新增/更新/跳过记录、经验库落盘位置 |
