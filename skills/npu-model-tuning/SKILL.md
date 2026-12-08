---
name: npu-model-tuning
description: >-
  Use when routing or running the Ascend NPU performance tuning SOP for
  DiT/world models: identify end-to-end vs a single subtask, recall task-relevant
  experience, dispatch sub-skills, deliver reports, and harvest reusable
  experience after the run. 触发词：昇腾、性能调优、推理加速、训练吞吐、算子融合、
  profiling、AICPU、HCCL、DiT、cosmos。
metadata:
  author: Hu1Lcode
  tags:
    - ascend-npu
    - performance-tuning
    - sop-orchestrator
    - dit
    - world-model
---

# NPU Model Tuning（Ascend NPU 端到端性能调优 SOP 总控）

## Purpose

本技能是 Ascend NPU 上 DiT 类生成模型与 cosmos 类 World Model（推理与训练）性能调优的**顶层 SOP 编排器**。它负责 P0 接入建档、P6 安全实施约束、P7 集成复测与精度验收、P7.5 最终全栈 Profiling 复核、P8 报告/Patch，以及统一入口的 R0–R5（任务识别、输入门禁、经验召回、Skill 执行、结果总结、经验回收），并按需串联 6 个独立子 Skill：

- `npu-pipeline-analysis`（P1 调用链、Pipeline 与模型结构拆解，输出单一 MD）
- `npu-baseline-benchmark`（P2 无打点基线与 Pipeline 分段拆解）
- `npu-profiling`（P4 Profiling 瓶颈诊断；默认复用 P2 的 `prof/baseline/`）
- `npu-optimization-analysis`（P3 SLO 可行性与两层性能下界、P4 优化点分析、P4 实验复核；只分析/复核不执行）
- `npu-op-optimize`（P5 两阶段优化：P5a 并行单点筛选（每项一个 Agent、一张独占空闲卡、同一冻结基线）、P6 安全红线、P4 实验复核、P5b 串行叠加；含 Warm-start 环境变量组、融合算子、逐项实验小报告与侵入性候选清单）
- `npu-precision-compare`（P7 输出级精度对比与逐层对齐排查）

既支持**端到端全流程调优（P0 → P8）**，也支持用户指定**局部子流程**（例如仅运行 P1 + P2 做调用链分析与性能拆解，不进入 profiling 与调优）。

无论用户要走端到端还是单个子任务，都从本总控的统一入口进入：**先识别 `task`，再完成输入门禁与经验召回，然后分派对应 Skill、汇总结果，最后复盘并把可复用经验回收进经验库**（R0 → R5，见下节）。子 Skill 自身也保留同一套 Step 0 经验召回与 R5 经验回收，保证独立调用时不丢失这两个环节。

## Input / Output Contract

统一输入定义见 [docs/task-input-contract.md](../../docs/task-input-contract.md)。所有任务先通过 `scripts/check_task_inputs.py` 检查 L1–L4；**缺失必填输入时不猜测**，生成 `<out_dir>/agent/input_request.md` 向用户询问准确值。

### Required Inputs（L1–L3）
- **L1**：`task`（端到端为 `end_to_end`）、`mode`（inference/training，用户提供或确认扫描建议）、`out_dir`（需用户确认；默认建议 `<repo>/perf_reports/<YYYYMMDD>/`）；
- **L2**：`repo`、`entry`（启动脚本或完整命令）、`devices`（执行/测性能时必填）；
- **L3**：`metric`、`target`（SLO 必须是绝对时间目标）；`analysis_scope` 默认 `both`、`precision_threshold` 默认 `0.999`、`baseline_runs` 默认 `3`、`jitter_threshold_pct` 默认 `10`。

### Optional Inputs（L4）
- **执行范围**：默认全流程（P0–P8）；可指定子组合（如 `P1+P2`、`P3`、`P4`、`P5+P7`）；
- **调优约束**：`change_scope`、`forbidden_techniques`、`time_budget`、`allow_invasive`（默认 false）、上游产物路径、`experience_store`。

### Standardized Outputs
所有产物写入目标代码目录下的 `perf_reports/<YYYYMMDD>/`（以下简称 `<out_dir>`，绝不写进技能目录）：
- 核心交付：`<out_dir>/final_report.md`（固定 8 节，模板见 `references/report-template.md`）、`<out_dir>/final_summary.json`（机器可读汇总，模板见 `assets/final-summary-template.json`）、`<out_dir>/patches/001-*.patch`、`<out_dir>/patches/all.patch`、`<out_dir>/patches/index.json`、`<out_dir>/patches/stack_verify.json`；
- **统一结果摘要**：`<out_dir>/agent/result_summary.md`（R4 必出，任何 task 都有；端到端任务可同时引用 `final_report.md` / `final_summary.json`；R5 完成后补齐经验回收第 6 节）；
- **经验回收**：`<out_dir>/agent/experience_candidates.json`（本次执行的经验候选，无则 `[]`）与 `<out_dir>/agent/experience_harvest.json`（R5 回收结果：added / updated / skipped）；
- **每阶段可读 MD 文档**：`<out_dir>/env_intake_report.md`（P0）、`<out_dir>/pipeline_breakdown.md`（P1）、`<out_dir>/baseline_report.md`（P2）、`<out_dir>/slo_feasibility.md`（P3）、`<out_dir>/profiling_analysis.md` 与 `<out_dir>/optimization_analysis.md`（P4）、`<out_dir>/experiment_reports/<id>.md` 与 `<out_dir>/optimization_ledger.md`、`<out_dir>/invasive_candidates.md`（P5）、`<out_dir>/experiment_review.md`（P4 复核）、`<out_dir>/precision_report.md` 与 `<out_dir>/stack_verification.md`（P7）、`<out_dir>/final_profiling_analysis.md` 与 `<out_dir>/optimization_verification.md`（P7.5）、`<out_dir>/final_report.md`（P8）；
- 中间契约：`<out_dir>/artifacts/env_info.json`、`<out_dir>/artifacts/model_info.json`、`<out_dir>/artifacts/hardware_spec.json`（可选）、`<out_dir>/artifacts/slo_feasibility.json`、`<out_dir>/artifacts/optimization_analysis.json`、`<out_dir>/artifacts/experiment_reports.json`、`<out_dir>/artifacts/experiment_review.json`、`<out_dir>/artifacts/optimization_candidates.json`、`<out_dir>/pipeline_breakdown.md`、`<out_dir>/baseline.json`、`<out_dir>/prof/baseline/` 与 `<out_dir>/prof/final/`（各自含 `<out_dir>/prof/baseline/manifest.json` 与 `<out_dir>/prof/final/manifest.json`）、`<out_dir>/artifacts/profile_compare.json`、`<out_dir>/profiling_analysis.md`、`<out_dir>/optimization_ledger.md`、`<out_dir>/invasive_candidates.md`、`<out_dir>/artifacts/precision/`、`<out_dir>/agent/`（含 `route.json`、`experience_recall.json`、`input_check.json`、`input_request.md`、`plan.md`、`state.json`、`result_summary.md`、`experience_candidates.json`、`experience_harvest.json`；SLO 为 `marginal` 时含 `slo_decision.json`）。

## 统一调用流程（R0 → R5，所有任务的唯一入口）

用户只需要调用本总控。总控必须按以下顺序完成，**经验召回先于任何 Skill 执行，经验回收在任务收尾时强制进行**：

| 阶段 | 名称 | 必做动作 | 产物 |
|---|---|---|---|
| **R0** | 任务识别 | 读取用户输入，判定 `task`（七个合法值之一）、`mode`、`out_dir` 与目标 Skill；任务不明确时先问用户，禁止替用户选择 | `<out_dir>/agent/route.json`（与 R2 一并落盘） |
| **R1** | 输入门禁 | 按 `task` 运行 `scripts/check_task_inputs.py` 检查 L1–L4；`status=blocked` 时按 `<out_dir>/agent/input_request.md` 向用户询问准确值，禁止猜测 | `agent/input_check.json`、`agent/input_request.md` |
| **R2** | 经验召回（强前置） | **在调用任何 Skill 之前**运行 `scripts/route_task.py --task <task> --out-dir <out_dir>`；按 task 映射检索 `code` / `device` / `optimization` 类经验，写入 `experience_recall.json`；无命中写空数组 `[]`，不得跳过 | `agent/experience_recall.json`、`agent/route.json` |
| **R3** | Skill 执行 | `end_to_end` → 本 SOP P0–P8；其他 task → 对应子 Skill。执行方必须读取 `experience_recall.json`，把命中项作为候选假设并记录采用/不采用原因 | 各任务标准产物 |
| **R4** | 结果总结 | 汇总关键指标、经验使用情况、输出件路径与限制；向用户给出最终输出件 | `<out_dir>/agent/result_summary.md` + 任务主交付物 |
| **R5** | 经验回收（收尾必做） | 先读 `agent/experience_recall.json` 逐条回写本次采用结果，再复盘是否有新经验：有效优化、设备/驱动坑、调用链与框架读码结论。有则写入 `agent/experience_candidates.json`（旧经验用 `update_id` + success / failed / inconclusive）并运行 `scripts/harvest_experience.py --out-dir <out_dir>` 去重沉淀；无则写 `[]` 并同样运行，记录 `no_update`，**不得跳过**。最后补齐 `result_summary.md` 第 6 节 | `agent/experience_candidates.json`、`agent/experience_harvest.json` |

### R0 任务路由表

| `task` | 判定线索 | 执行者 | 典型输出 |
|---|---|---|---|
| `end_to_end` | “完整调优”“端到端优化”“出最终报告和 patch” | `npu-model-tuning` | `final_report.md`、`final_summary.json`、`patches/` |
| `pipeline_analysis` | “拆解调用链”“画模型结构图/调用流程图”“找模型结构/file:line” | `npu-pipeline-analysis` | `pipeline_breakdown.md` |
| `baseline_benchmark` | “采基线”“无打点基线”“性能拆解/打点” | `npu-baseline-benchmark` | `baseline.json`、`baseline_report.md` |
| `profiling` | “采 profiling”“分析 trace”“定位瓶颈” | `npu-profiling` | `profiling_analysis.md`、`prof/` |
| `optimization_analysis` | “SLO 可行吗”“理论上限多少”“分析优化点/预期收益”“复核实验报告” | `npu-optimization-analysis` | `slo_feasibility.md`、`artifacts/slo_feasibility.json`、`optimization_analysis.md`、`artifacts/optimization_analysis.json`、`experiment_review.md`、`artifacts/experiment_review.json`（按 scope） |
| `op_optimize` | “融合算子优化”“环境变量优化”“列优化候选”“逐项实验” | `npu-op-optimize` | `experiment_reports/<id>.md`、`artifacts/experiment_reports.json`、`optimization_ledger.md`、`artifacts/optimization_candidates.json` |
| `precision_compare` | “对比精度”“cosine 是否达标”“逐层排查” | `npu-precision-compare` | `precision_report.md`、`artifacts/precision/` |

路由补充规则：

- 用户明确只要一个子任务时，选对应子任务；用户要多个子任务但**不是完整 P0–P8** 时，选主要交付物对应的 task，并在 `route.json` 的 `planned_skills` 中按实际顺序记录（如 P1+P2 记录 `npu-pipeline-analysis` → `npu-baseline-benchmark`）；`route_task.py` 会按 `planned_skills` 合并各 Skill 对应的经验类别一起召回。
- `mode` / `out_dir` 不确定时按 [docs/task-input-contract.md](../../docs/task-input-contract.md) 的规则给出建议并请用户确认。
- R0–R2 必须全部通过后才能进入 R3；`route.json` 的 `status` 必须为 `ready`。
- R4 完成后必须执行 R5 经验回收；`agent/experience_harvest.json` 的 `status` 只允许 `updated` / `partial` / `no_update`，`rejected` 必须修正候选后重跑；R5 结束前运行 `scripts/validate_artifacts.py --out-dir <out_dir> --stage R5` 校验。
- 独立调用子 Skill（不经过本总控）时，该 Skill 必须自行执行同样的「输入门禁 → Step 0 经验召回 → 业务步骤 → R4 结果摘要 → R5 经验回收」，不得省略召回与回收。

## Instructions

默认启用**多 Agent 协作模式**（架构师主控 + 子代理 A/B/C，详见 `references/multi-agent-workflow.md`）；若宿主环境不支持子代理、用户指定单 Agent、或仅执行轻量局部子阶段，则优雅降级为单 Agent 顺序执行并在 `<out_dir>/plan.md` 记录原因。

### 子任务分派（`task != end_to_end`）

完成 R0–R2 后，总控只调用对应子 Skill，并在其结束后执行 R4 汇总与 R5 经验回收；不进入 P0–P8 全流程。

| `task` | 调用路径 | R4/R5 检查的交付物 |
|---|---|---|
| `pipeline_analysis` | `npu-pipeline-analysis` | `pipeline_breakdown.md` |
| `baseline_benchmark` | `npu-baseline-benchmark`（如需调用链报告，先由 `npu-pipeline-analysis` 产出 `pipeline_breakdown.md`） | `baseline.json`、`baseline_report.md`、`artifacts/probes.patch` |
| `profiling` | `npu-profiling` | `profiling_analysis.md`（采集模式另含 `prof/`） |
| `optimization_analysis` | `npu-optimization-analysis`（scope=slo 需 `baseline.json` + `prof/baseline/`；scope 含 optimization_points 需 `repo` + `profiling_analysis.md`，代码逻辑与 profiling 双轨分析；scope=experiment_review 需 `artifacts/optimization_analysis.json` + `artifacts/experiment_reports.json`） | `slo_feasibility.md`、`artifacts/slo_feasibility.json`、`optimization_analysis.md`、`artifacts/optimization_analysis.json`、`experiment_review.md`、`artifacts/experiment_review.json`（按 `analysis_scope`） |
| `op_optimize` | `npu-op-optimize` | `experiment_reports/<id>.md`、`artifacts/experiment_reports.json`、`optimization_ledger.md`、`artifacts/optimization_candidates.json` |
| `precision_compare` | `npu-precision-compare` | `precision_report.md`、`artifacts/precision/precision_report.json` |

子 Skill 启动时必须先读取 R2 生成的 `<out_dir>/agent/experience_recall.json`；若发现新的模型类型/框架需要补充检索，可追加召回并合并写回，但不得跳过原召回结果。

### 快捷局部组合（按需裁剪 SOP）

以下组合仍从本总控的统一入口进入：先完成 R0–R2，再按顺序调用子 Skill，最后由总控做 R4 汇总与 R5 经验回收。

- **仅调用链 + 性能拆解**：按 `pipeline_analysis` → `baseline_benchmark` 的顺序调用两个子 Skill，产出 `<out_dir>/pipeline_breakdown.md` 与 `<out_dir>/baseline.json`（无打点基线 + `stage_breakdown`）；
- **仅瓶颈诊断**：调用 `npu-profiling`，产出 `<out_dir>/profiling_analysis.md`；
- **仅精度对齐**：调用 `npu-precision-compare`，产出 `<out_dir>/precision_report.md` 与逐层定位。

### 端到端 SOP 流程（P0 → P8）

仅在 `task=end_to_end` 且 R0–R2 通过后执行；P0 阶段读取 R2 已生成的 `agent/experience_recall.json`，不重复召回。

1. **P0 接入 · 环境 · 口径（本 SOP 直接执行；经验已在 R2 召回）**
   - 先运行 `scripts/check_task_inputs.py --task end_to_end --mode <mode> --repo <repo> --entry <entry> --devices <devices> --out-dir <out_dir> --metric <指标> --target <目标>`；`status=blocked` 时按 `<out_dir>/agent/input_request.md` 向用户询问准确值，禁止猜测；`mode` 未提供时先让 `npu-pipeline-analysis/scripts/scan_pipeline.py --suggest-only` 给出建议并等待用户确认；
   - 运行 `scripts/sop_state.py init --out-dir <out_dir> --repo <repo> --task end_to_end --mode <inference/training> --entry <entry> --devices <devices> --metric <指标> --target <目标> --precision <精度红线>` 初始化 `<out_dir>/agent/plan.md` 与 `<out_dir>/agent/state.json`（`state.json` 同时写入 L1–L4 `input` 块）；断点恢复用 `scripts/sop_state.py resume --out-dir <out_dir>`；
   - 运行 `scripts/env_check.py --repo <repo> --json` 写入 `<out_dir>/artifacts/env_info.json`；CANN/驱动路径异常时用 `--ascend-home` / `--driver-info` 覆盖；运行 `scripts/check_cards.py` 确认目标卡空闲；
   - 按 `assets/model-info-template.json` 记录 `<out_dir>/artifacts/model_info.json`（未知字段填 `"unknown"`，禁止编造）；
   - 读取 R2 已生成的 `<out_dir>/agent/experience_recall.json`，把命中经验写入 `env_intake_report.md` 并转成可验证假设（仅作假设，须实测验证）；P0 若通过 `model_info.json` 发现新的模型类型/框架关键词，可补充召回并合并写回，但不得丢弃已有命中；
   - 建立安全工作区：git 仓库新建 `npu-tuning/<YYYYMMDD>` 分支；非 git 仓库将源码完整备份至 `<out_dir>/backup_src/`（排除 `perf_reports/`）；
   - 确认并跑通 `smoke` 与 `full` 命令，固化步数、warmup 与精度口径；
   - 运行 `scripts/validate_artifacts.py --out-dir <out_dir> --stage P0` 校验 P0 产物；汇总输出可读文档 `<out_dir>/env_intake_report.md` 供用户审阅。
2. **P1 调用链拆解** → 委派 `npu-pipeline-analysis`，产出 `<out_dir>/pipeline_breakdown.md`（含 Markdown 模型结构图 + 模型结构与算子 `file:line` 映射 + Markdown 调用流程图）；运行 `scripts/validate_artifacts.py --out-dir <out_dir> --stage P1` 时会把结构校验委托给 `npu-pipeline-analysis/scripts/check_pipeline_breakdown.py`，未通过不得进入 P2。
3. **P2 无打点基线 + 分段拆解** → 委派 `npu-baseline-benchmark`：先在不打点条件下测权威基线（推理 warmup 1 次 + 3 次取平均并校验抖动 `<= 10%`；训练 1 个 20-step 任务、前 10 步 warmup、后 10 步取平均），写入 `<out_dir>/baseline.json`；再按 `<out_dir>/pipeline_breakdown.md` 的 `Tn` 打点位注入可开关打点，运行打点拆解并写入 `stage_breakdown`（**阶段最小粒度为模型组件维度**：推理拆 `preprocess` / `prompt_encode` / `image_encode`（如有）/ `dit_denoise` / `vae_decode` / `postprocess`；训练一级阶段为 `dataloader` / `forward` / `backward` / `optimizer` / `scheduler` / `zero_grad`（以及被 `s_per_step` 覆盖的可选 `preprocess` / `postprocess` / `save_io`），`forward` 内只拆 `forward.text_encode` / `forward.vae_encode` 或 `forward.vae_decode` / `forward.dit` / `forward.loss` 等模型组件，组件内部不再拆），导出 `<out_dir>/artifacts/probes.patch`（测完还原源码）；并在 P5 Warm-start / 环境变量组之前，按 P7.5 同口径采集 `<out_dir>/prof/baseline/` 与 `<out_dir>/prof/baseline/manifest.json`（`NPU_TUNE_PROBE=0`，同时用于 P3 `T_emp`、P4 分析与 P7.5 最终对照，不作性能数字）。
4. **P3 SLO 可行性与 P4 Profiling / 优化点分析**
   - **P3**：委派 `npu-optimization-analysis` 计算 `T_emp`（`step_trace_time.csv` 的 Computing + Communication）与 `T_hw`（Roofline 或 profiler 利用率回退），产出 `<out_dir>/slo_feasibility.md` 与 `<out_dir>/artifacts/slo_feasibility.json`；`infeasible` / `undetermined` 阻断 P5，`marginal` 必须写 `<out_dir>/agent/slo_decision.json` 并经用户批准；
   - **P4 profiling**：委派 `npu-profiling` 直接分析 P2 的 `<out_dir>/prof/baseline/`（默认不得重采），产出 `<out_dir>/profiling_analysis.md`；
   - **P4 优化点**：委派 `npu-optimization-analysis` 结合 `repo` 源码、`profiling_analysis.md`、`pipeline_breakdown.md`、`baseline.json` 与 `experience_recall.json`，按代码逻辑 + profiling 双轨合并输出 `<out_dir>/optimization_analysis.md` 与 `<out_dir>/artifacts/optimization_analysis.json`（逐项代码证据/Profiling 证据、收益依据、置信度与回退方式；代码-only 项标 `pending_measurement`）。
5. **P5 两阶段优化执行（P4 确定点，P5 做实验，P4 复核）** → 委派 `npu-op-optimize`：
   - **P5a 并行单点筛选**：先完成 Warm-start 接入与环境变量组；再把 `artifacts/optimization_analysis.json` 的 `items[]` 拆成逐项实验队列，每个优化点一个独立 Agent、一个变量、**一张独立空闲 NPU 卡**；开工前用 `scripts/check_cards.py` 确认该卡无其他任务，同一实验的 control/candidate 必须同卡同输入，全部从 Warm-start 后的同一冻结基线出发；
   - 每项输出 `<out_dir>/experiment_reports/<id>.md` 与 `<out_dir>/artifacts/experiment_reports.json`（性能、精度、抖动、`standalone_gain`、P6 安全门、预期符合性、建议）；每个优化点由 `npu-baseline-benchmark` 同口径测性能、由 `npu-precision-compare` 做精度门禁（`cosine >= 0.999`）；
   - 单点完成后立即执行 **P6 安全红线**（精度、显存/OOM、AICPU fallback、编译、运行时错误、依赖与回退），结果写入 `p6_gate`；P6 不通过的项不得进入 P4 `accept`；
   - P5a 报告交 `npu-optimization-analysis`（`analysis_scope=experiment_review`）逐项复核，输出 `<out_dir>/experiment_review.md` 与 `<out_dir>/artifacts/experiment_review.json`（`accept` / `retry` / `rollback` / `replan`）；
   - **P5b 串行叠加**：只有 `accept` 项才允许进入干净集成分支/worktree，按顺序逐个叠加；每叠加一个点复测 P2 性能并重跑 P6，记录 `stacked_gain` 与累计收益；失败则回退最后一个 patch，必要时二分定位；最终性能以全栈复测为准；
   - 穷尽无侵入后输出 `<out_dir>/invasive_candidates.md` 交用户决策。
6. **P6 安全实施红线（贯穿 P5a/P5b 全程）**
   - 每个单点 P5a 实验完成后、进入 P4 复核前必须通过 P6：精度 `cosine >= 0.999`、显存峰值/OOM、AICPU fallback、编译/重编译、运行时错误/日志、依赖与回退可用性；结果写入实验报告 `p6_gate`；
   - P5b 每叠加一个 `accept` patch，都必须重新跑 P6；任何一步失败立即回退最后一个 patch，并记录到 `optimization_ledger.md`；
   - git 仓库每个最终固化点单次 commit（前缀 `opt(N):`），失败使用 `git revert` 或在隔离分支恢复，不污染主分支；
   - 非 git 仓库每点动手前备份至 `<out_dir>/artifacts/backups/<opt_id>/` 并追加 `<out_dir>/artifacts/changes.log`；
   - 最终交付代码与 patch 严禁残留打点代码（`StageTimer` / `NPU_TUNE_PROBE`）。
7. **P7 全栈集成复测、精度验收与 P7.5 最终 Profiling 复核**
   - 运行 `scripts/verify_stack.py --repo <repo> --base <commit> --patches <out_dir>/patches --smoke-command "<smoke>" --full-command "<full>"` 在临时 worktree 按顺序叠加所有 patch 并验证可应用性与 smoke/full；
   - 叠加全部固化优化后，关闭打点按 P2 同口径复测最终权威性能，并调用 `npu-precision-compare` 完成最终输出精度验收与开关关闭回归检查；
   - **P7.5 最终全栈 Profiling 复核（P8 前硬门禁）**：在 P7 的干净集成分支/工作区加载最终环境变量（`<out_dir>/artifacts/env.applied.sh`，若有），确认 `NPU_TUNE_PROBE=0`、无探针/调试代码、无未提交改动；按 `<out_dir>/prof/baseline/manifest.json` 的 profiler 配置、主 rank、warmup、active/denoise steps 与输入规格采集 `<out_dir>/prof/final/` 并写 `<out_dir>/prof/final/manifest.json`；调用 `npu-profiling` 技能的 `<skills_root>/npu-profiling/scripts/profile_compare.py` 生成 `<out_dir>/final_profiling_analysis.md` 与 `<out_dir>/artifacts/profile_compare.json`；按 `assets/optimization-verification-template.md` 填写 `<out_dir>/optimization_verification.md`，`failed` 项必须回查/回滚，`time_only` 必须附 P7 同卡成对性能证据；
   - 运行 `scripts/validate_artifacts.py --out-dir <out_dir> --stage P7.5` 硬校验 manifest 同口径、对比产物与生效矩阵，`failed` 项阻断 P8；
   - 汇总输出可读文档 `<out_dir>/stack_verification.md`（逐 patch 状态、全栈复测对比表与回归结论）与 P7.5 复核结论（同步到 `<out_dir>/optimization_ledger.md` 与报告第 7 节）。
8. **P8 报告 · Patch 导出（本 SOP 直接执行；经验沉淀统一在 R5 执行）**
   - 运行 `scripts/make_patches.py` 导出 `<out_dir>/patches/001-*.patch`、`<out_dir>/all.patch` 与 `<out_dir>/index.json`（拒绝脏工作区和含打点标记的 patch）；
   - 严格按 `references/report-template.md` 固定 8 节结构编写 `<out_dir>/final_report.md`，并按 `assets/final-summary-template.json` 生成 `<out_dir>/final_summary.json`；
   - 运行 `scripts/validate_artifacts.py --out-dir <out_dir> --stage P8` 校验报告 8 节、汇总 JSON 与 patch 索引；
   - 报告与 patch 完成后进入 R4 → R5；R5 统一运行 `scripts/harvest_experience.py --out-dir <out_dir>`，从 `agent/experience_candidates.json` 去重沉淀实测有效与踩坑经验（`verified` 必须有 `source_run`/证据，禁止记录密钥或私有数据）；`--store` 可指定外部经验库，禁止绕过 R5 直接散写。

## Available Scripts

| Script | Purpose | Arguments |
|---|---|---|
| `scripts/check_task_inputs.py` | 按统一 L1–L4 契约检查任务输入，缺失时生成问题清单 | `--task`, `--mode`, `--repo`, `--entry`, `--out-dir`, `--input-json`, `--mode-suggestion-json` |
| `scripts/env_check.py` | 采集硬件、CANN/驱动、torch/torch_npu、可见卡映射、环境变量与 git 信息 | `--repo <dir>`, `--json`, `--ascend-home <dir>`, `--driver-info <file>` |
| `scripts/check_cards.py` | 校验目标 NPU 卡空闲（进程表 + 利用率） | `--devices <ids>`, `--wait <sec>`, `--json <out>` |
| `scripts/experience.py` | 召回、新增与更新调优经验库（`assets/experience/`） | `search` / `add` / `update` / `stats`, `--task <task>`, `--store <dir>`, `add --force` |
| `scripts/route_task.py` | R0/R2：记录任务路由，读取 `input_check.json` 后按 task 强制召回经验 | `--task <task>`, `--out-dir <dir>`, `--query`, `--model-type`, `--framework`, `--limit`, `--planned-skill`, `--scope`, `--force-recall` |
| `scripts/harvest_experience.py` | R5：读取经验候选，校验/去重后新增或更新经验，生成 `experience_harvest.json` | `--out-dir <dir>`, `--candidates <json>`, `--store <dir>` |
| `scripts/verify_stack.py` | 在临时 worktree 按序应用 patch 并跑 smoke/full 验证 | `--repo <dir>`, `--base <sha>`, `--patches <dir>`, `--smoke-command <cmd>`, `--full-command <cmd>`, `--command <cmd>`（兼容） |
| `scripts/make_patches.py` | 按 `opt(N):` commit 生成独立 patch 与 `<out_dir>/all.patch`；拒绝脏工作区与打点标记 | `--repo <dir>`, `--base <sha>`, `--output <dir>` |
| `scripts/sop_state.py` | 初始化/推进/恢复 `agent/state.json` | `init` / `advance` / `status` / `resume` |
| `scripts/validate_artifacts.py` | 按阶段校验产物齐全性、manifest 同口径、生效矩阵与 R5 经验回收 | `--out-dir <dir>`, `--stage <P0..P8/R5/all>`, `--json <out>`, `--strict` |
| `<skills_root>/npu-profiling/scripts/profile_compare.py` | P7.5 baseline vs final profile 对比（step_trace 占比、Task Type、Top-N 新增/消失 kernel 与算子） | `--baseline <dir>`, `--final <dir>`, `--json <out>`, `--top 20`, `--rank 0` |

调用示例（`run_script` 或终端执行）：
```bash
# run_script("scripts/env_check.py", "--repo <repo> --json")
python scripts/env_check.py --repo <repo> --json > <out_dir>/artifacts/env_info.json

# R0/R2 统一入口：记录任务路由并强制经验召回（必须先通过 check_task_inputs.py）
python scripts/route_task.py --task end_to_end --out-dir <out_dir> --query "DiT AICPU"

# 补充召回（可选）：P0 发现新的模型/框架关键词时追加
python scripts/experience.py search --query "DiT AICPU" --model-type DiT --json /tmp/experience_extra.json

# R5 经验回收：无经验时先把 agent/experience_candidates.json 写成 []
python scripts/harvest_experience.py --out-dir <out_dir>

# run_script("scripts/verify_stack.py", "--repo <repo> --base <sha> --patches <out_dir>/patches --smoke-command 'bash run.sh --smoke' --full-command 'bash run.sh'")
python scripts/verify_stack.py --repo <repo> --base <sha> --patches <out_dir>/patches --smoke-command "bash run.sh --smoke" --full-command "bash run.sh"

# run_script("scripts/make_patches.py", "--repo <repo> --base <sha> --output <out_dir>/patches")
python scripts/make_patches.py --repo <repo> --base <sha> --output <out_dir>/patches

# 输入检查 → 初始化/恢复 SOP 状态；按阶段校验产物
python scripts/check_task_inputs.py --task end_to_end --mode inference --repo <repo> --entry <entry> --devices <devices> --out-dir <out_dir> --metric e2e_ms --target "<= 800"
python scripts/sop_state.py init --out-dir <out_dir> --repo <repo> --task end_to_end --mode inference --entry <entry> --devices <devices> --metric e2e_ms --target "<= 800"
python scripts/sop_state.py resume --out-dir <out_dir>
python scripts/validate_artifacts.py --out-dir <out_dir> --stage P7.5
```

## Examples

### Example 0：单个子任务也走统一入口
```text
用户：只帮我分析 /path/to/prof_dir 这份 torch_npu.profiler 数据，定位瓶颈并给出优化方向。
执行：R0 识别 task=profiling → R1 check_task_inputs → R2 route_task --task profiling（召回 device/optimization 经验）→ R3 npu-profiling → R4 汇总 profiling_analysis.md 与输出路径 → R5 将可复用瓶颈诊断经验沉淀到经验库。
```

### Example 1：端到端全流程调优
```text
用户：帮我端到端优化 /home/user/cosmos-predict2.5 的推理性能，启动脚本是 /path/to/repo/scripts/run_infer.sh。
执行：R0 识别 task=end_to_end → R1 check_task_inputs → R2 route_task 经验召回 → P0(本SOP) → P1(npu-pipeline-analysis) → P2(npu-baseline-benchmark) → P3(npu-optimization-analysis SLO) → P4(npu-profiling + npu-optimization-analysis 优化点) → P5(npu-op-optimize) → P7(verify_stack + npu-precision-compare) → P7.5(profile_compare + 生效矩阵) → P8(报告与patch) → R4 result_summary → R5 harvest_experience
```

### Example 2：仅运行部分子阶段
```text
用户：先只做调用链分析和分段基线拆解，不要采 profiling 也不要改代码优化。
执行：R0 识别 task=baseline_benchmark（planned_skills=pipeline_analysis → baseline_benchmark）→ R1 → R2 经验召回 → P1(npu-pipeline-analysis) → P2(npu-baseline-benchmark) → R4 汇总 → R5 经验回收，交付 pipeline_breakdown.md 与 baseline.json。
```

### Example 3：断点恢复
```text
用户：上次调到 P5 中断了，继续。
执行：sop_state.py resume --out-dir <out_dir> 读取当前阶段 → validate_artifacts.py --stage P5 校验已有产物 → 从 P5 继续。
```

## Prerequisites

- Ascend NPU 环境（`npu-smi`、`torch`、`torch_npu`）、目标模型已在 NPU 上最小跑通；
- 建议同时安装配套 6 个子 Skill（`npu-pipeline-analysis`、`npu-baseline-benchmark`、`npu-profiling`、`npu-optimization-analysis`、`npu-op-optimize`、`npu-precision-compare`）。

## Limitations

- 当前不覆盖 VLA / 机器人策略模型、单个 AscendC 算子底层开发、或尚未在 NPU 上跑通模型的深度迁移适配；
- 未经用户确认不自动执行侵入性架构改动。

## Troubleshooting

| Error / 现象 | Cause | Solution |
|---|---|---|
| 只有代码目录没有启动脚本 | 缺少执行入口，无法准确拆解调用链 | 在 P0 暂停并请用户补充启动脚本或完整命令 |
| `scripts/verify_stack.py` 报 patch 冲突 | 并行候选基于不同基线修改同一文件 | 退回基于当前集成栈重新生成该优化点 patch 后复验 |
| `make_patches.py` 拒绝脏工作区 | 有未提交源码改动 | 先提交/还原源码，或把 `--output` 放到 `perf_reports/` 之外；不要绕过检查 |
| `validate_artifacts.py` 报 manifest 不同口径 | baseline/final 的 profiler 配置、rank、warmup、active/denoise steps 或输入规格不一致 | 按 `prof/baseline/manifest.json` 重采 `prof/final/` 后重跑 |
| `validate_artifacts.py` 报 `failed` 项 | 优化点机制证据缺失且无性能证据 | 回查 patch 命中/环境变量/fallback，必要时回滚并重采 final profile |
| `sop_state.py` 报 state 校验失败 | state.json 被手工改坏或阶段非法 | 用 `sop_state.py init --force` 重建，或修正到合法阶段后 `resume` |
| `harvest_experience.py` 报 `rejected` | 所有候选与已有经验重复或证据不足 | 按提示改用 `update_id` 更新，或补齐 `source_run`/`evidence` 后重跑 |
| `harvest_experience.py` 报缺少候选文件 | 未复盘或跳过了 R5 | 无经验时把 `agent/experience_candidates.json` 写为 `[]`，再运行脚本记录 `no_update`，不得跳过 |
| 宿主环境不支持多 Agent 工具 | 非 Claude Code 或禁用子代理 | 自动降级为单 Agent 顺序执行并在 `<out_dir>/agent/plan.md` 注明原因 |
