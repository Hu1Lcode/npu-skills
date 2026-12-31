---
name: npu-op-optimize
description: >-
  Use when running per-item multi-agent optimization experiments on Ascend NPU:
  env vars, torch_npu fusion op replacement, code-logic fixes, and per-experiment
  reports for P4 review.
metadata:
  author: Hu1Lcode
  tags:
    - ascend-npu
    - fusion-ops
    - optimization
    - torch-npu
    - performance-tuning
---

# NPU Op Optimize（4-Expert 无损并行优化与 P5b 串行叠加）

## Purpose

针对 Ascend NPU 上的 DiT / World Model（推理与训练），把 P4 `optimization_analysis.json` 的 `items[]` 转成**逐项多 Agent 实验**：每个优化点一个独立实验 Agent，按单变量协议实施改动、同口径复测性能、跑 P6 安全红线，并返回该实验的小报告；P5 不做“是否采纳”的主观裁决，统一交给 P4 复核。

P5 采用**两阶段验证**：

1. **P5a · 并行单点筛选（L1 快筛 + AB/BA 配对）**：多个优化点分别由独立 Agent 在各自独占的空闲 NPU 卡上并行验证，全部从同一个冻结基线出发；优先使用与 Full 口径标定过的 L1 快筛（`tier=screen`）快速淘汰负收益/无效项，产出 `standalone_gain` 与 `paired_stats`（通过 `baseline_stats.py --control --candidate --order AB,BA,...` 计算）；单点完成后立即做 P6 安全红线，再交独立裁判复核，快筛 `tier=screen` 最高判 `promote_to_full`，须补跑完整 `tier=full` E2E 后获判 `accept` 才进入下一阶段。
2. **P5b · 串行叠加**：把 P4 `accept` 的补丁按既定顺序逐个叠加到干净集成分支/工作区；每叠加一个都复测 P2 性能与 P6 安全红线，记录 `stacked_gain`；最后再做 P7 全栈复测。

并行筛选解决效率，串行叠加解决归因和交互影响；两者不能互相替代。

本技能可**独立运行**（如针对已知热点直接扫描并替换融合算子，或快速生成优化候选清单），也可作为 `npu-model-tuning` SOP 的 **P5 优化执行阶段**；P3 的 SLO 可行性分析与 P4 的优化点分析/实验复核由 `npu-optimization-analysis` 完成，本技能消费其结论并执行。P7.5 最终复核所需的逐点证据与生效矩阵填写规则见 `references/optimization-loop.md` 的「P7.5 最终全栈 Profile 复核」章节。

## Input / Output Contract

统一输入定义见 [docs/task-input-contract.md](../../docs/task-input-contract.md)。独立调用时先运行 `python <skills_root>/npu-model-tuning/scripts/check_task_inputs.py --task op_optimize --mode <mode> --repo <repo> --entry <entry> --devices <devices> --metric <metric> --target <target> --out-dir <out_dir>`；缺失必填项时按 `<out_dir>/agent/input_request.md` 询问用户，禁止猜测。

### Required Inputs
- **L1**：`task=op_optimize`、`mode`、`out_dir`（需用户确认）；
- **L2**：代码目录、启动脚本/命令（明确推理或训练）、目标 NPU 卡号；
- **L3**：`metric` 与 `target`（用于优化前后同口径比较）。

### Optional Inputs
- `<out_dir>/artifacts/slo_feasibility.json`（P3 SLO 判定；`infeasible` / `undetermined` 禁止执行，`marginal` 必须配合 `agent/slo_decision.json` 的 `approved` 决策）；
- `<out_dir>/artifacts/optimization_analysis.json`（P4 优化点分析，作为执行优先级、收益预期与回退方式的来源）；
- `<out_dir>/profiling_analysis.md`（按 profiling 热点选择与验证优化点）；
- `<out_dir>/pipeline_breakdown.md`（用于精准定位替换点 `file:line`）；
- `<out_dir>/baseline.json`（作为同口径性能对比基线）。

- `<out_dir>/agent/experience_recall.json`：Step 0 / P4-P5 强制召回的 `optimization` 域经验（含 `common` + 4 专家分片，无命中为 `[]`）。

### Standardized Outputs
- `<out_dir>/artifacts/experiment_reports.json`：逐项实验报告汇总（每个 `optimization_analysis.items[]` 对应一条，含性能、精度、抖动、P6 安全门、是否达到预期；schema 见 `docs/artifact-contracts.md`）；
- `<out_dir>/experiment_reports/<item_id>.md`：每个实验的独立小报告（模板见 `assets/experiment-report-template.md`）；
- `<out_dir>/artifacts/fusion_ops.json`：当前环境实际导出的 `npu_*` 融合算子清单（含签名与说明）；
- `<out_dir>/artifacts/expert_plan.json`、`<out_dir>/expert_plan.md`：4-Expert 无损路由、波次卡租约与 P5b Layer 0→4 叠加计划；
- `<out_dir>/artifacts/env.applied.sh`：已固化的环境变量脚本（可 `source`）；
- `<out_dir>/artifacts/optimization_candidates.json`：机器可读优化候选清单（`non_invasive` 项含 `experiment_spec`，`invasive_pending_decision` 项只列不改；schema 见 `docs/artifact-contracts.md`）；
- `<out_dir>/optimization_ledger.md`：逐点实验台账（含 `standalone_gain`、`stacked_gain`、P6 安全门结果、P4 复核结论、有效固化/回滚/待决策记录）；
- `<out_dir>/invasive_candidates.md`：按预期收益降序排列的侵入性优化候选清单（基于 `assets/invasive-candidates-template.md`）；
- `<out_dir>/agent/result_summary.md`：R4 统一结果摘要（模板见 `<skills_root>/npu-model-tuning/assets/result-summary-template.md`）；
- `<out_dir>/agent/experience_candidates.json`、`<out_dir>/agent/experience_harvest.json`：R5 经验回收候选与沉淀结果（无经验时候选为 `[]`）。

## Instructions

按阶段阅读对应参考文档：
- 接入与环境变量：`references/warmstart-defaults.md`、`assets/env.default.sh`
- 融合算子选型：`references/fusion-op-catalog.md`
- 4-Expert 无损专家角色与 Prompt 模板：`references/expert-agents.md`
- 迭代与台账：`references/optimization-loop.md`
- 场景候选池：`references/inference-optimization-playbook.md`（推理）或 `references/training-optimization-playbook.md`（训练）

0. **Recall prior experience（Step 0 · 经验召回，强制）**：在任何优化动作之前运行
   `python <skills_root>/npu-model-tuning/scripts/route_task.py --task op_optimize --out-dir <out_dir> --query "<算子/模型/框架>"`。
   该脚本读取 `agent/input_check.json`，按 `optimization` 域召回 `common` + 4 专家历史优化/避坑经验（不含 `env_setup`/`roofline_profiling` 噪音），写入 `<out_dir>/agent/experience_recall.json` 与 `agent/route.json`；`plan_experts.py` 会将每位专家的 `effective_experience_cards` 直接内联到 `expert_plan.json`（上游已有召回结果时复用，`--force-recall` 可刷新）。无命中时写入空数组 `[]` 并标记 `no_match`，**不得跳过**。采用经验时在台账标注 `experience_id`，并须以实测证据为准。
1. **执行前门禁（P3/P4 → P5 接口）**：读取 `<out_dir>/artifacts/slo_feasibility.json` 与 `<out_dir>/artifacts/optimization_analysis.json`；`verdict.state=infeasible` / `undetermined` 时停止并回告用户；`marginal` 时读取 `<out_dir>/agent/slo_decision.json`，仅 `status=approved` 才继续；`optimization_analysis.json` 的 `items[]` 作为实验队列与收益预期来源。`do_not_pursue[]` 一律不执行；`analysis_track=code_logic` 且 `gain_basis=pending_measurement` 的项同样进入 P5 实验队列（很多冗余操作仅靠代码审查即可发现），按 `measurement_plan` 验证，未验证前不得计入固化收益；有损方案、改变分布式启动拓扑/`world_size` 与自定义 C++/AscendC 编译算子只写入 `invasive_candidates.md` 决策清单，不自动实施。
2. **生成 4-Expert 计划 & 初始化 FIFO 队列**：先运行 `scripts/plan_experts.py --out-dir <out_dir> --devices <卡列表> --world-size <N>`（顶层剥离 `layer0_warmstart[]`，并自动生成 `artifacts/optimization_candidates.json`）；在默认异步 FIFO 模式下配合 `scripts/opt_queue.py init` 由 L1 独立队列管家托管：阶段五 4 专家边侦察边 `enqueue`（入队即拦截有损），阶段六严格单并发每项新建一次性 Executor（`claim` → 实测+P6 → `complete-exec`），每项交卷新建独立 **Hard-Gate Verifier Worker** 执行 `opt_queue.py gate-check` 落盘客观 `hard_gate`（禁 `tier=screen` 直进 P5b），再由原提出专家多并发 `review-commit`（`accept`/`discard`/`revise`，带 `max_revisions=2`、`delta_from_prev` 去重与全局 `max_experiments` 熔断）；同时跑 `scripts/scan_fusion_ops.py --detail --json <out_dir>/artifacts/fusion_ops.json` 校验本机接口。
3. **建立 P5a 并行单点实验队列（一项实验 = 一个 Agent = 一个变量 = 一张独占空闲卡）**：
   - 按 `optimization_analysis.json` 的 `priority_rank` 为每个 `items[]` 建立独立实验；`warmstart=true` 的环境变量组作为 P5 前置基础项先成组实验，不参与后续 `priority_rank` 排队，融合算子逐个替换；
   - 每个实验 Agent 通过 `scripts/manage_worktree_lease.py acquire --out-dir <out_dir> --item-id <id> --devices <卡号> --repo <repo>` 申请独占卡锁、隔离 worktree、独立日志目录与独立 `ASCEND_OPP_CACHE`，并用 `manage_worktree_lease.py run --timeout <sec> -- <cmd>` 执行（结束后 `release` 释放）；禁止多个优化点混在同一轮，P5a 所有实验均从 **Warm-start 后的同一冻结基线** 出发；
   - 每个实验开工前运行 `npu-model-tuning/scripts/check_cards.py --devices <卡号> --json <out_dir>/artifacts/tests/<item_id>/cards_before.json`，退出码必须为 0，确认该卡 `process_count == 0` 且无其他任务；测试结束后再采 `cards_after.json`，确认无残留；
   - 为每个实验写入 `experiment_spec`：改动点 `file:line`、patch、命令、独占卡号、性能协议（推理 1 warmup + 3 次测量；训练 20 step 前 10 warmup 后 10 步）、重复次数、抖动阈值（默认 5%）、精度阈值（默认 `cosine >= 0.999`）、P6 检查项、回退方式。
4. **执行 P5a 并行单点实验并立即做 P6 安全红线**：
   - 每个实验按 `experiment_spec` 实施可开关、可回退的改动，先 `python -m py_compile` 校验；
   - 同一实验的 control 与 candidate 必须使用同一张卡、同一输入/seed、同一环境，按 P2 同口径成对测量；不同实验才允许并行，且各自独占不同卡；
   - 用 `npu-baseline-benchmark` 同口径复测性能，用 `npu-precision-compare` 做精度门禁；记录 3 次/10 步原始值、平均值、抖动、精度指标；
   - **每个优化点验证完成后立即做 P6**：检查精度、显存峰值/OOM、AICPU fallback、编译/重编译、运行时错误、依赖与回退可用性；结果写入 `p6_gate`，`p6_gate.passed=false` 的项不得进入 P4 `accept` 候选；
   - 每项输出 `<out_dir>/experiment_reports/<item_id>.md`（模板见 `assets/experiment-report-template.md`），并把结构化结果追加到 `<out_dir>/artifacts/experiment_reports.json`；报告必须写清：独占卡与卡空闲证据、改了什么、`standalone_gain`、是否达到 `expected_gain_pct`/`measurement_plan` 的预期、P6 安全门结果、是否可复现、建议（继续复核/回退/换方案）；
   - 实验失败或冲突也要写报告（`status=failed` / `blocked`），不得静默跳过；全部 P5a 报告写完后运行 `python scripts/check_experiment_reports.py --out-dir <out_dir>` 校验结构完整性、`expert_plan.json` 角色一致性与 `p6_gate` 逻辑一致性（`phase=screening` 允许精度/抖动未通过的报告流转至 P4 裁判判 `rollback`/`retry`；`phase=stacking` 严格拦截 `tier=screen`、精度/P6 失败与抖动超限）。
5. **P4 实验复核（P5a → P5b 接口，提案与裁判解耦）**：把每项 `experiment_reports/<item_id>.md` 与 `artifacts/experiment_reports.json` 交给独立于实施方的架构师/裁判运行 `npu-optimization-analysis`（`analysis_scope=experiment_review`），对照 `expected_gain_pct` / `confidence` / `measurement_plan` 与 `p6_gate` 判定 `accept`（含 `partial_accept`）/ `promote_to_full` / `retry` / `rollback` / `replan`（含 `compound_replan`）/ `inconclusive`（`drop_no_e2e_gain` 不写死为全局 `anti_pattern`）；只有 `accept` 项进入 P5b 串行叠加。
6. **P5b 串行叠加（只叠加 `accept` 项，`manage_stack_p5b.py` 双源兼容托管）**：
   - 运行 `scripts/manage_stack_p5b.py init --out-dir <out_dir>` 初始化 `artifacts/p5b_stack.json`（自动兼容 `artifacts/opt_queue.json` 中的 `accepted` 项与传统 `experiment_review.json`；跨层 Layer 0→4，**同层按实测 `standalone_gain_pct` 降序**）；
   - 每叠加一个点先 `git apply --check`，按 P2 完整端到端（`tier=full`，禁 `tier=screen`）复测并重跑 P6，随后 `manage_stack_p5b.py record`；
   - 无显著收益/劣化/P6 失败时触发两级专家冲突分诊：先 **Tier 1 同专家** 排查本层前序项，无关则 `escalate` 至 **Tier 2 跨专家**（HBM/断图/Layout/CPU核/同文件）；`swap`/`adapt` 须实测 `S\{X}+B > S` 通过 `resolve` 硬门禁，高价值冲突对（均 `>=5%`）自动进入下轮 `compound_replan`；
   - 台账同时记录 `standalone_gain`、`stacked_gain`、`swap`/淘汰决策与累计值；
   - 最终性能与最终交付以串行叠加后的全栈复测为准，P5a 的并行结果只用于筛选。
7. **输出优化候选清单（机器可读 + 人类可读）**：
   - 将已实施/待实施的无侵入项与所有侵入性候选同步写入 `<out_dir>/artifacts/optimization_candidates.json`：`non_invasive` 项必须附 `experiment_spec`（patch、command、protocol、repeats、jitter_threshold_pct、precision_threshold），`invasive_pending_decision` 项只列不改；`priority_rank` 唯一且按预期收益降序排列（`1` = 最高优先级）；
   - 4-Expert 无损可开关项（含 Host 同步消除、静态缓存、DataLoader 调优、全组件融合与 FP16 `FRACTAL_NZ` 预转、组件常驻、`npu_prefetch`、Layer 4 静态图捕获）均在 P5a 自动实测；仅**有损方案**（量化/DiT Cache/有损稀疏/剪枝）、**改变分布式启动拓扑或 `world_size`** 与**自定义 C++/AscendC 编译算子**按 `assets/invasive-candidates-template.md` 写入 `<out_dir>/invasive_candidates.md`，交用户决策后再实施。
   - **批准后二阶段执行**：用户批准某项侵入性优化后，须先落盘 `<out_dir>/agent/invasive_decision.json`（为每个 `approved_ids` 绑定 `gate_tier` 与 `metrics`）；训练侧若单项提速引发 OOM，作为右删失显存约束记录，优先尝试与省显存策略（选择性重计算 / Ulysses SP / offload）**配对组合**后再复测；若引入自定义 Triton-Ascend / AscendC 算子，P6 须挂接 `mssanitizer`（memcheck/racecheck/synccheck），超时即判未通过。
8. **Summarize（R4 结果摘要）**：写 `<out_dir>/agent/result_summary.md`（模板见 `<skills_root>/npu-model-tuning/assets/result-summary-template.md`），汇总 P5a 实验数量与状态分布、P6 通过/失败数量、P4 `accept`/`promote_to_full`/`retry`/`rollback`/`replan`/`compound_replan`/`inconclusive` 数量、P5b 已叠加/置换/回退数量、经验使用情况与输出件路径；明确说明 P5 只产出实验报告与叠加台账，裁决由 P4 `npu-optimization-analysis` 独立裁判复核。
9. **Harvest experience（R5 经验回收）**：复盘本次执行，把实测有效/负收益/精度失败的优化手法与适用条件写入 `<out_dir>/agent/experience_candidates.json`（成功项附性能与精度证据）；无经验时写 `[]`。运行 `python <skills_root>/npu-model-tuning/scripts/harvest_experience.py --out-dir <out_dir>`，生成 `<out_dir>/agent/experience_harvest.json`（`updated` / `partial` / `no_update`；`rejected` 必须修正后重跑），并把结果补进 `agent/result_summary.md` 第 6 节，不得跳过。

## Available Scripts

| Script | Purpose | Arguments |
|---|---|---|
| `scripts/opt_queue.py` | 异步 FIFO 优化队列（入队有损拦截、阶段六单并发、独立 `gate-check`、阶段七原专家复核与三重熔断） | `init`/`enqueue`/`mark-scout-done`/`claim`/`complete-exec`/`gate-check`/`review-commit`/`next-action`/`audit`/`export-p5b`/`status` |
| `scripts/plan_experts.py` | 生成 4-Expert 无损路由、Layer 0 剥离、自动派生 `optimization_candidates.json` 与冲突组预检 | `--out-dir <dir>`, `--devices <0,1,...>`, `--world-size <N>`, `--slo-json`, `--analysis-json`, `--hbm-peak-pct`, `--oom-detected`, `--allow-lossy` |
| `scripts/manage_worktree_lease.py` | P5a 卡锁、隔离 worktree/`ASCEND_OPP_CACHE` 与超时进程组强杀托管 | `acquire/run/release/status --out-dir <dir> --item-id <id>` |
| `scripts/manage_stack_p5b.py` | P5b 串行叠加状态机：同层实测降序、Tier1/Tier2 专家冲突分诊与实测胜者置换 | `init/record/escalate/resolve/status --out-dir <dir>` |
| `scripts/scan_fusion_ops.py` | 扫描当前 `torch_npu` 实际导出的 `npu_*` 融合算子并按族分组 | `--grep <kw>`, `--detail`, `--json <out>` |
| `scripts/check_experiment_reports.py` | 校验 `artifacts/experiment_reports.json` 与 `experiment_reports/<id>.md` 的完整性、字段与精度门禁 | `--out-dir <dir>`, `--json <out>` |
| `<skills_root>/npu-model-tuning/scripts/route_task.py` | Step 0：读取 `input_check.json` 并强制召回任务相关经验 | `--task op_optimize`, `--out-dir <dir>`, `--query`, `--force-recall` |
| `<skills_root>/npu-model-tuning/scripts/harvest_experience.py` | R5：读取经验候选，去重后沉淀并生成 `experience_harvest.json` | `--out-dir <dir>`, `--candidates <json>`, `--store <dir>` |

调用示例（`run_script` 或终端执行）：
```bash
# run_script("scripts/scan_fusion_ops.py", "--detail --json <out_dir>/artifacts/fusion_ops.json")
python scripts/scan_fusion_ops.py --detail --json <out_dir>/artifacts/fusion_ops.json

# 按算子族过滤查看签名
python scripts/scan_fusion_ops.py --grep norm --detail
```

## Examples

### Example 1：仅扫描当前环境可用融合算子
```bash
python scripts/scan_fusion_ops.py --detail --json /tmp/fusion_ops.json
```

### Example 2：结合上游诊断做单点无侵入优化
```text
输入：profiling_analysis.md（显示 RMSNorm 占 14% AICPU）+ pipeline_breakdown.md（指向 /path/to/repo/model/norm.py:42）
步骤：scan_fusion_ops.py 确认 npu_rms_norm 签名 → 可开关替换 → 性能+精度复测 → 写 experiment_reports/OA-01.md + artifacts/experiment_reports.json → P4 复核
```

### Example 3：按 P4 清单做“并行单点筛选 + 串行叠加”
```text
输入：artifacts/optimization_analysis.json 的 items[OA-01..OA-05]
P5a：每个 item 一个实验 Agent（独立 worktree、一个变量、一张独占空闲卡、同一冻结基线）
  → 每项开工前后 check_cards.py，保存 cards_before/after
  → 性能：推理 1 warmup + 3 次 / 训练 20 step 后 10 步
  → 精度：cosine >= 0.999；同时记录 P6 显存/OOM/fallback/编译/运行时报错
  → 每项写 experiment_reports/<id>.md 与 artifacts/experiment_reports.json（含 p6_gate）
  → 交 npu-optimization-analysis（scope=experiment_review）复核 accept/promote_to_full/retry/rollback/replan/compound_replan/inconclusive
P5b：manage_stack_p5b.py init 托管（跨层 Layer 0→4、同层按 P5a 实测 standalone_gain 降序）
  → 每叠加一个：P2 完整 E2E（tier=full）复测 + P6 重检，运行 manage_stack_p5b.py record
  → 无收益/劣化/P6 失败：先 Tier 1 同专家再 Tier 2 跨专家共享资源分诊，swap/adapt 须实测通过 resolve 硬门禁
```

## Prerequisites

- 已安装 `torch` 与 `torch_npu` 的 Ascend NPU 环境；建议在隔离 git 分支或已完成代码备份的目录中操作。

## Limitations

- 默认开启无损门禁（`lossless_only=true`），不自动执行量化（W8A8/FP8/INT8）、DiT Cache（TeaCache/TaylorSeer/PAB）或有损稀疏/剪枝；
- 不自动实施有损方案、改变分布式启动拓扑/`world_size` 或自定义 C++/AscendC 编译算子（需输出 `<out_dir>/invasive_candidates.md` 经用户确认）；
- 融合算子并非默认全开：收益取决于热点占比，且可能因 dtype/累加顺序引入舍入误差，必须逐点测性能与精度；
- P5 只负责实验与报告，不自行判定 `accept`；实验是否符合预期由 P4 `npu-optimization-analysis` 独立裁判复核（`accept` / `promote_to_full` / `retry` / `rollback` / `replan` / `compound_replan` / `inconclusive`）；
- 每个实验必须单变量、独立环境、独占空闲卡；多优化点混合实验无法归因，报告无效；
- 并行只用于 P5a 单点筛选，不能替代 P5b 串行叠加；最终性能与最终精度以串行叠加后的全栈复测为准。

## Troubleshooting

| Error / 现象 | Cause | Solution |
|---|---|---|
| `AttributeError: module 'torch_npu' has no attribute ...` | 不同版本 `torch_npu` 接口有增删或签名变更 | 先跑 `scripts/scan_fusion_ops.py --detail` 以本机真实签名为准 |
| `experiment_reports.json` 校验失败 | 有 item 未产出报告、字段缺失、`execution`/`p6_gate` 不完整或精度未过门禁 | 按 `check_experiment_reports.py` 输出补报告；失败/阻塞实验也必须落 `status=failed`/`blocked` 报告 |
| 替换融合算子后精度不达标（`cosine < 0.999`） | fp16/bf16 中间精度降级或近似激活误差 | 先尝试精度保持变体（如 fp32 累加/敏感层跳过），仍不达标即回滚 |
| `cards_before.json` 显示 `process_count > 0` | 目标卡被其他任务占用 | 不要 `kill` 别人的进程；报告架构师，等待释放或改分配空闲卡 |
| `p6_gate.passed=false`（非精度项） | 显存/OOM、AICPU fallback、编译、运行时错误或依赖回退问题 | 修复影响后重测；无法修复则回滚该 patch，不得进入 P4 `accept` 或 P5b 叠加 |
| 开了多个环境变量后无法归因回退 | 混改环境变量与代码替换 | 严格单变量：环境变量成组单独测，融合算子逐个测 |
