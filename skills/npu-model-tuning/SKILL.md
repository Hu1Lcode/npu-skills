---
name: npu-model-tuning
description: >-
  Use when routing or running the Ascend NPU tuning SOP for DiT/world models:
  recall experience, dispatch sub-skills, verify gates, and harvest results.
  触发词：昇腾、性能调优、DiT、cosmos。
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

本技能是 Ascend NPU 上 DiT 生成模型与 cosmos 类 World Model（推理/训练）性能调优的**顶层 SOP 编排器**，负责 P0 接入建档、P6 安全红线、P7/P7.5 全栈集成复测与 Profiling 复核、P8 终局交付及统一入口 R0–R5，并按需串联 6 个独立子 Skill：

- `npu-pipeline-analysis`（P1 调用链、Pipeline 与模型结构拆解）
- `npu-baseline-benchmark`（P2 无打点基线、分段拆解与 `prof/baseline/`）
- `npu-profiling`（P4/P7.5 Profiling 瓶颈诊断与对比）
- `npu-optimization-analysis`（P3 硬件校准与 Roofline v2.0 三层下界、P4 4-Expert 侦察与独立裁判复核；只分析不执行）
- `npu-op-optimize`（P5a 4-Expert 无损并行单点筛选 + P6 红线 + P5b 串行叠加）
- `npu-precision-compare`（P7 分级精度门禁、训练不变量、多 Shape 泛化与逐层排查）

支持**端到端全流程（P0 → P8）**或**局部子流程**（如仅 P1+P2），均从统一入口 R0 → R5 进入（独立调用子 Skill 时亦须执行 Step 0 经验召回与 R5 回收）。

## Input / Output Contract

统一输入定义见 [docs/task-input-contract.md](../../docs/task-input-contract.md)。所有任务先通过 `scripts/check_task_inputs.py` 检查 L1–L4；**缺失必填输入时不猜测**，生成 `<out_dir>/agent/input_request.md` 向用户询问准确值。

### Required Inputs（L1–L3）
- **L1**：`task`（端到端为 `end_to_end`）、`mode`（inference/training，用户提供或确认扫描建议）、`out_dir`（需用户确认；默认建议 `<repo>/perf_reports/<YYYYMMDD>/`）；
- **L2**：`repo`、`entry`（启动脚本或完整命令）、`devices`（执行/测性能时必填）；
- **L3**：`metric`、`target`（绝对时间或 `best_effort`/`--no-slo`，均必算 P3 Roofline）；`analysis_scope` 默认 `both`、`precision_threshold` 默认 `0.999`、`baseline_runs` 默认 `3`、`jitter_threshold_pct` 默认 `5`。

### Optional Inputs（L4）
- **执行范围**：默认全流程（P0–P8）；可指定子组合（如 `P1+P2`、`P3`、`P4`、`P5+P7`）；
- **调优约束**：`change_scope`、`forbidden_techniques`、`time_budget`、`allow_invasive`（默认 false）、上游产物路径、`experience_store`。

### Standardized Outputs
所有产物写入 `<repo>/perf_reports/<YYYYMMDD>/`（`<out_dir>`，绝不写进技能目录）；完整目录与 JSON Schema 见 [docs/artifact-contracts.md](../../docs/artifact-contracts.md)。核心交付：
- 终局交付与补丁：`final_report.html`（离线自包含 HTML 总报告）、`final_report.md`、`final_summary.json`、`prof/final/`（最优性能 Profiling）、`patches/`（`finalize_deliverables.py --prune` 可清理中间临时产物）；
- 统一入口与经验闭环：`agent/route.json`、`agent/input_check.json`、`agent/experience_recall.json`、`agent/result_summary.md`、`agent/experience_candidates.json`、`agent/experience_harvest.json`、`agent/state.json`、`artifacts/frozen_files.json`；
- **端到端产物与门禁**：`agent/state.json`、`agent/running_notes.md`、`agent/context_packs/`、`agent/handoffs/`、`artifacts/frozen_files.json`、`artifacts/opt_queue.json`、`env_intake_report.md`（P0）、`pipeline_breakdown.md`（P1）、`baseline.json` / `baseline_report.md`（P2）、`slo_feasibility.md`（P3）、`profiling_analysis.md` / `artifacts/profile_summary.json` / `optimization_analysis.md`（P4）、`experiment_reports/<id>.md` / `optimization_ledger.md` / `invasive_candidates.md`（P5）、`precision_report.md` / `stack_verification.md`（P7）、`final_profiling_analysis.md` / `optimization_verification.md`（P7.5）。

## 统一调用流程（R0 → R5，所有任务的唯一入口）

用户只需要调用本总控。总控必须按以下顺序完成，**经验召回先于任何 Skill 执行，经验回收在任务收尾时强制进行**：

| 阶段 | 名称 | 必做动作 | 产物 |
|---|---|---|---|
| **R0** | 任务识别 | 读取用户输入，判定 `task`（七个合法值之一）、`mode`、`out_dir` 与目标 Skill；任务不明确时先问用户，禁止替用户选择 | `<out_dir>/agent/route.json`（与 R2 一并落盘） |
| **R1** | 输入门禁 | 按 `task` 运行 `scripts/check_task_inputs.py` 检查 L1–L4；`status=blocked` 时按 `<out_dir>/agent/input_request.md` 向用户询问准确值，禁止猜测 | `agent/input_check.json`、`agent/input_request.md` |
| **R2** | 经验召回（强前置） | 调任何 Skill 前跑 `route_task.py`；按 `--stage P0/P3/P4` 隔离 `env_setup`/`roofline_profiling`/`optimization{common,4专家}` | `agent/experience_recall.json`、`agent/route.json` |
| **R3** | Skill 执行 | `end_to_end` → 本 SOP P0–P8；其他 task → 对应子 Skill。执行方必须读取 `experience_recall.json`，把命中项作为候选假设并记录采用/不采用原因 | 各任务标准产物 |
| **R4** | 结果总结 | 汇总关键指标、经验使用情况、输出件路径与限制；向用户给出最终输出件 | `<out_dir>/agent/result_summary.md` + 任务主交付物 |
| **R5** | 经验回收（收尾必做） | 跑 `harvest_experience.py --draft` 生成召回回写桩与草稿，逐条回写 `update_id`（`success/failed/inconclusive/not_applicable`），新经验**写入本地 Skill 经验库**（禁留远端临时目录）并经 `experience.py promote` 回合 Git 仓；无候选写 `[]` 仍必跑 | `agent/experience_candidates.json`、`agent/experience_harvest.json` |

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

默认启用 **Thin Orchestrator（L0 薄总控）+ 一次性纯净阶段 Worker + L1 独立队列管家（四权分离异步 FIFO 流水线）**，见 `references/multi-agent-workflow.md`。主 Agent 仅负责用户拍板、跑轻量脚本、`dispatch-pack` 发作业、`validate_artifacts`/`verify-frozen` 收作业与维护 `agent/running_notes.md`（≤50 行）；单子任务或不支持子代理时降级为 `single_agent` 并在 `plan.md` 记录原因。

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

### 端到端 SOP 流程（P0 → P8，薄总控 Dispatch → Verify → Advance 闭环）

仅在 `task=end_to_end` 且 R0–R2 通过后执行；主 Agent 每阶段先跑 `sop_state.py dispatch-pack --out-dir <out_dir> --stage <Px>` 派发一次性纯净 Worker，收卷后亲手跑硬验收命令并用 `sop_state.py note` 摘录暗坑（失败仅退回精简 `errors[]`，上限 2 次）。

1. **P0 接入 · 环境 · 口径** → `sop_state.py init` + `route_task --stage P0` + 派发 `Worker-P0` 完成 `env_check.py`、`check_cards.py`、`model_info.json`、分支/备份与 `smoke`/`full` 跑通；主控收卷后**亲手执行 `sop_state.py freeze`** 锁死只读锚点 SHA-256 并跑 `validate_artifacts.py --stage P0`（产出 `env_intake_report.md`）。
2. **P1 调用链拆解** → 派发 `Worker-P1`（`npu-pipeline-analysis`）产出 `pipeline_breakdown.md`（组件级 `file:line` + 纯文本结构/流程图）与可选 `probe_model_info.py`；主控跑 `validate_artifacts.py --stage P1`。
3. **P2 无打点基线 + 分段拆解 + `prof/baseline/`** → 派发 `Worker-P2`（`npu-baseline-benchmark`）测权威基线（推理 1+3 抖动 `<= 5%`；训练 20 step 后 10 步）、打点拆解还原并同口径采集 `prof/baseline/`；主控跑 `validate_artifacts.py --stage P2`。
4. **P3 Roofline v2.0 与 P4 Profiling**
   - **P3**：`route_task --stage P3` + 派发 `Worker-P3`（`npu-optimization-analysis`）跑 `calibrate_hardware.py` 与 `compute_slo_bounds.py`（兼容 `best_effort` 无 SLO）；主控跑 `validate_artifacts.py --stage P3`，硬件异常/`marginal`/`infeasible` 由主控问用户拍板；
   - **P4 profiling**：派发 `Worker-P4-Prof`（`npu-profiling`）分析 `prof/baseline/`（Round 2/3 采 `prof/round_<k>/` 并对比迁移热点），落盘 `profiling_analysis.md` 与 `artifacts/profile_summary.json`。
5. **阶段五/六/七（独立队列管家托管：异步 FIFO + 四权分离）**
   - 主控跑 `route_task --stage P4`、`plan_p4_scouts.py plan`、`plan_experts.py`（剥离 `layer0_warmstart[]` 并自动生成 `artifacts/optimization_candidates.json`）、冻结 Layer 0、`opt_queue.py init`，随后**仅派发 1 次** `Queue Coordinator Sub-Orchestrator`（`dispatch-pack --stage P4_P5a_queue`，主控期间零轮询）；
   - 管家内部闭环：阶段五 4× Scout 并发只读边分析边 `enqueue`（入队即拦截有损）→ 阶段六**严格单并发**逐项新建一次性 Executor（隔离 worktree + 独占卡 + `cost_ledger.py` + P6 红线）→ 每项新建一次性**独立 Hard-Gate Verifier Worker**（`verify-frozen` + `check_experiment_reports.py` + `opt_queue.py gate-check`）→ 阶段七原提出专家多并发 `review-commit`（`accept`/`discard`/`revise`，带 `max_revisions=2` 与去重熔断）→ 排空合闸；
   - 主控仅收 1 次排空答卷，亲手跑 `opt_queue.py audit`、`sop_state.py verify-frozen` 与 `opt_queue.py export-p5b`（不支持嵌套派发时降级为仅调 `opt_queue.py next-action`）。
6. **阶段八 P5b 串行叠加 + P6 安全红线 + 最多 3 轮闭环**
   - 派发 `Worker-P5b`（`npu-op-optimize`）跑 `manage_stack_p5b.py init`（Round 2/3 用 `extend`/`init --append-round`），按 Layer 0→4、同层实测降序逐 patch 串行叠加（禁 `tier=screen`）并每步重跑 P2+P6；冲突走 Tier 1/2 专家分诊与实测胜者置换；git 仓每固化点单次 `opt(N):` commit，非 git 仓走 `backups/<opt_id>/`，严禁残留打点；
   - 主控跑 `validate_artifacts.py --stage P5` 与 `sop_state.py next-round`（硬上限 `max_rounds=3`），需下一轮则回 P4 重采 `prof/round_<k>/`，否则收敛进 P7。
7. **P7 全栈集成复测与 P7.5 最终 Profiling 复核**
   - 派发 `Worker-P7`（`npu-precision-compare`）：先 `verify-frozen`，再 `make_patches.py`（拒绝脏工作区/打点，自动剔除 revert commit）→ `verify_stack.py` → 同口径复测 + 分级精度/训练不变量/多 Shape 泛化；
   - 派发独立 `Worker-P7.5` 按 `prof/baseline/manifest.json` 同口径采 `prof/final/`，跑 `profile_compare.py` 填 `optimization_verification.md`（`failed` 必回查回滚，`time_only` 须成对证据）；主控跑 `validate_artifacts.py --stage P7` & `P7.5` + `verify-frozen`。
8. **P8 报告 → R4/R5 经验沉淀 → 终局清理收口（严禁提前 `--prune`）**
   - 若 P7.5 回滚了项，重跑 `make_patches.py` 与 `verify_stack.py`；派发 `Worker-P8` 汇总 `cost_ledger.py summary`，编写 8 节 `final_report.md` 与 `final_summary.json`（含 Roofline 理论极限与达成率）；
   - **先完成 R4 → R5**：写 `agent/result_summary.md`，跑 `harvest_experience.py --draft` 与 `harvest_experience.py` 写入本地 Skill 经验库并可经 `experience.py promote` 回合 Git 仓；
   - **最后收口**：主控亲手跑 `validate_artifacts.py --stage P8`、`validate_artifacts.py --stage R5` 与 `verify-frozen`，全部通过后再跑 `scripts/finalize_deliverables.py --out-dir <out_dir> --prune` 生成离线 `final_report.html` 并按白名单清理临时产物（`--archive-dir` 可归档清理项）。

## Available Scripts

| Script | Purpose | Arguments |
|---|---|---|
| `scripts/check_task_inputs.py` | 按统一 L1–L4 契约检查任务输入，缺失时生成问题清单 | `--task`, `--mode`, `--repo`, `--entry`, `--out-dir`, `--input-json`, `--mode-suggestion-json` |
| `scripts/env_check.py` | 采集硬件、CANN/驱动、torch/torch_npu、可见卡映射、环境变量与 git 信息 | `--repo <dir>`, `--json`, `--ascend-home <dir>`, `--driver-info <file>` |
| `scripts/check_cards.py` | 校验目标 NPU 卡空闲（进程表 + 利用率） | `--devices <ids>`, `--wait <sec>`, `--json <out>` |
| `scripts/experience.py` | 召回、新增、更新与分片回合经验库（`assets/experience/`） | `search`/`add`/`update`/`promote`/`stats`, `--domain`, `--expert-scope`, `--store` |
| `scripts/route_task.py` | R0/R2：记录任务路由，读取 `input_check.json` 后按 task 强制召回经验 | `--task <task>`, `--out-dir <dir>`, `--query`, `--model-type`, `--framework`, `--limit`, `--planned-skill`, `--scope`, `--force-recall` |
| `scripts/harvest_experience.py` | R5：读取经验候选，校验/去重后新增或更新经验，生成 `experience_harvest.json` | `--out-dir <dir>`, `--candidates <json>`, `--store <dir>` |
| `scripts/verify_stack.py` | 在临时 worktree 按序应用 patch 并跑 smoke/full 验证 | `--repo <dir>`, `--base <sha>`, `--patches <dir>`, `--smoke-command <cmd>`, `--full-command <cmd>`, `--command <cmd>`（兼容） |
| `scripts/make_patches.py` | 按 `opt(N):` commit 生成独立 patch 与 `<out_dir>/all.patch`；拒绝脏工作区与打点标记 | `--repo <dir>`, `--base <sha>`, `--output <dir>` |
| `scripts/sop_state.py` | 状态机、SHA-256 锚点冻结、多轮控制、`dispatch-pack` 自动派单与 `note` 暗坑接力 | `init` / `advance` / `status` / `resume` / `freeze` / `verify-frozen` / `note` / `dispatch-pack` / `next-round` |
| `<skills_root>/npu-op-optimize/scripts/opt_queue.py` | L1 独立队列管家托管的异步 FIFO 优化点队列（四权分离与三重熔断） | `init`/`enqueue`/`mark-scout-done`/`claim`/`complete-exec`/`gate-check`/`review-commit`/`next-action`/`audit`/`export-p5b`/`status` |
| `scripts/validate_artifacts.py` | 按阶段校验产物齐全性、manifest 同口径、生效矩阵与 R5 经验回收 | `--out-dir <dir>`, `--stage <P0..P8/R5/all>`, `--json <out>`, `--strict` |
| `<skills_root>/npu-profiling/scripts/profile_compare.py` | P7.5 baseline vs final profile 对比（step_trace 占比、Task Type、Top-N 新增/消失 kernel 与算子） | `--baseline <dir>`, `--final <dir>`, `--json <out>`, `--top 20`, `--rank 0` |
| `scripts/cost_ledger.py` | 全口径 NPU 卡时与 LLM Token 成本账本（含失败/回滚） | `record` / `summary` |
| `scripts/skill_eval.py` | 经验库 Knowledge On vs. Off 配对净收益评估 | `--on`, `--off`, `--json`, `--markdown` |
| `scripts/finalize_deliverables.py` | 生成离线 HTML 总报告并按白名单清理临时产物（保留各阶段 MD + HTML + `prof/final/`） | `--out-dir <dir>`, `--prune`, `--dry-run`, `--no-keep-patches` |

调用示例：`run_script("scripts/env_check.py", "--repo <repo> --json")`；完整 CLI 示例见 [references/cli-and-troubleshooting.md](references/cli-and-troubleshooting.md)。

## Examples

### Example 0：单个子任务也走统一入口
```text
用户：只帮我分析 /path/to/prof_dir 这份 torch_npu.profiler 数据，定位瓶颈并给出优化方向。
执行：R0 识别 task=profiling → R1 check_task_inputs → R2 route_task --task profiling（召回 roofline_profiling/optimization 经验）→ R3 npu-profiling → R4 汇总 profiling_analysis.md 与输出路径 → R5 将可复用瓶颈诊断经验沉淀到经验库。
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

完整排障表见 [references/cli-and-troubleshooting.md](references/cli-and-troubleshooting.md)。高频阻断项：
- **缺启动脚本/必填输入**：在 P0 暂停并按 `agent/input_request.md` 询问，禁止猜测；
- **只读锚点被篡改 / patch 冲突 / manifest 不同口径**：硬阻断，恢复锚点或同口径重采/重做 patch，不得绕过；
- **`harvest_experience.py` 报 `rejected`**：按提示改用 `update_id` 或补齐 `source_run`/`evidence` 后重跑。
