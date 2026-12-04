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

# NPU Op Optimize（无侵入调优与侵入性优化清单）

## Purpose

针对 Ascend NPU 上的 DiT / World Model（推理与训练），把 P4 `optimization_analysis.json` 的 `items[]` 转成**逐项多 Agent 实验**：每个优化点一个独立实验 Agent，按单变量协议实施改动、同口径复测性能、跑精度门禁，并返回该实验的小报告；P5 不做“是否采纳”的主观裁决，统一交给 P4 复核。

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

- `<out_dir>/agent/experience_recall.json`：Step 0 / R2 强制召回的 `optimization` / `device` 类调优经验（无命中为空数组 `[]`）。

### Standardized Outputs
- `<out_dir>/artifacts/experiment_reports.json`：逐项实验报告汇总（每个 `optimization_analysis.items[]` 对应一条，含性能、精度、抖动、是否达到预期；schema 见 `docs/artifact-contracts.md`）；
- `<out_dir>/experiment_reports/<item_id>.md`：每个实验的独立小报告（模板见 `assets/experiment-report-template.md`）；
- `<out_dir>/artifacts/fusion_ops.json`：当前环境实际导出的 `npu_*` 融合算子清单（含签名与说明）；
- `<out_dir>/artifacts/env.applied.sh`：已固化的环境变量脚本（可 `source`）；
- `<out_dir>/artifacts/optimization_candidates.json`：机器可读优化候选清单（`non_invasive` 项含 `experiment_spec`，`invasive_pending_decision` 项只列不改；schema 见 `docs/artifact-contracts.md`）；
- `<out_dir>/optimization_ledger.md`：逐点实验台账（含有效固化、负收益/精度失败回滚、待决策三态记录）；
- `<out_dir>/invasive_candidates.md`：按预期收益降序排列的侵入性优化候选清单（基于 `assets/invasive-candidates-template.md`）；
- `<out_dir>/agent/result_summary.md`：R4 统一结果摘要（模板见 `<skills_root>/npu-model-tuning/assets/result-summary-template.md`）；
- `<out_dir>/agent/experience_candidates.json`、`<out_dir>/agent/experience_harvest.json`：R5 经验回收候选与沉淀结果（无经验时候选为 `[]`）。

## Instructions

按阶段阅读对应参考文档：
- 接入与环境变量：`references/warmstart-defaults.md`、`assets/env.default.sh`
- 融合算子选型：`references/fusion-op-catalog.md`
- 迭代与台账：`references/optimization-loop.md`
- 场景候选池：`references/inference-optimization-playbook.md`（推理）或 `references/training-optimization-playbook.md`（训练）

0. **Recall prior experience（Step 0 · 经验召回，强制）**：在任何优化动作之前运行
   `python <skills_root>/npu-model-tuning/scripts/route_task.py --task op_optimize --out-dir <out_dir> --query "<算子/模型/框架>"`。
   该脚本读取 `agent/input_check.json`，按 task 映射召回 `optimization` 与 `device` 类历史融合算子收益、精度 caveat 与环境变量经验，写入 `<out_dir>/agent/experience_recall.json` 与 `agent/route.json`；上游已有召回结果时复用（`--force-recall` 可刷新）。无命中时写入空数组 `[]` 并标记 `no_match`，**不得跳过**。采用经验时在台账标注 `experience_id`，并须以实测证据为准。
1. **执行前门禁（P3/P4 → P5 接口）**：读取 `<out_dir>/artifacts/slo_feasibility.json` 与 `<out_dir>/artifacts/optimization_analysis.json`；`verdict.state=infeasible` / `undetermined` 时停止并回告用户；`marginal` 时读取 `<out_dir>/agent/slo_decision.json`，仅 `status=approved` 才继续；`optimization_analysis.json` 的 `items[]` 作为实验队列与收益预期来源。`do_not_pursue[]` 一律不执行；`analysis_track=code_logic` 且 `gain_basis=pending_measurement` 的项同样进入 P5 实验队列（很多冗余操作仅靠代码审查即可发现），按 `measurement_plan` 验证，未验证前不得计入固化收益；代码逻辑类侵入性改动（改结构/并行范式/精度相关）只进入 P5b `invasive_candidates.md` 决策清单，不自动实施。
2. **扫描本机融合算子能力**：运行 `scripts/scan_fusion_ops.py --detail --json <out_dir>/artifacts/fusion_ops.json`，严禁照抄文档而不校验当前 `torch_npu` 版本导出接口。
3. **建立多 Agent 实验队列（一项实验 = 一个 Agent = 一个变量）**：
   - 按 `optimization_analysis.json` 的 `priority_rank` 为每个 `items[]` 建立独立实验；`warmstart=true` 的环境变量组作为 P5 前置基础项先成组实验，不参与后续 `priority_rank` 排队，融合算子逐个替换；
   - 每个实验 Agent 使用独立 worktree/代码副本与独立日志目录，禁止多个优化点混在同一轮；实验必须从**当前固化基线**出发；
   - 为每个实验写入 `experiment_spec`：改动点 `file:line`、patch、命令、性能协议（推理 1 warmup + 3 次测量；训练 20 step 前 10 warmup 后 10 步）、重复次数、抖动阈值（默认 10%）、精度阈值（默认 `cosine >= 0.999`）、回退方式。
4. **逐项执行实验并返回小报告**：
   - 每个实验按 `experiment_spec` 实施可开关、可回退的改动，先 `python -m py_compile` 校验；
   - 用 `npu-baseline-benchmark` 同口径复测性能，用 `npu-precision-compare` 做精度门禁；记录 3 次/10 步原始值、平均值、抖动、精度指标；
   - 每项输出 `<out_dir>/experiment_reports/<item_id>.md`（模板见 `assets/experiment-report-template.md`），并把结构化结果追加到 `<out_dir>/artifacts/experiment_reports.json`；报告必须写清：改了什么、实际收益、是否达到 `expected_gain_pct`/`measurement_plan` 的预期、精度是否通过、是否可复现、建议（继续复核/回退/换方案）；
   - 实验失败或冲突也要写报告（`status=failed` / `blocked`），不得静默跳过。
5. **输出优化候选清单（机器可读 + 人类可读）**：
   - 将已实施/待实施的无侵入项与所有侵入性候选同步写入 `<out_dir>/artifacts/optimization_candidates.json`：`non_invasive` 项必须附 `experiment_spec`（patch、command、protocol、repeats、jitter_threshold_pct、precision_threshold），`invasive_pending_decision` 项只列不改；`priority_rank` 唯一且按预期收益升序；
   - 无侵入项穷尽后，将结构改写、并行范式、图模式、量化、Attention Cache / 稀疏注意力、多流预取、VAE patch parallel 等改动按 `assets/invasive-candidates-template.md` 写入 `<out_dir>/invasive_candidates.md`，按预期收益降序交用户决策后再实施；两份清单内容必须一致。
6. **Summarize（R4 结果摘要）**：写 `<out_dir>/agent/result_summary.md`（模板见 `<skills_root>/npu-model-tuning/assets/result-summary-template.md`），汇总实验数量与状态分布、已固化/已回滚/待 P4 复核数量、经验使用情况与输出件路径；明确说明 P5 只产出实验报告，`accept` / `retry` / `rollback` / `replan` 由 P4 `npu-optimization-analysis` 复核。
7. **Harvest experience（R5 经验回收）**：复盘本次执行，把实测有效/负收益/精度失败的优化手法与适用条件写入 `<out_dir>/agent/experience_candidates.json`（成功项附性能与精度证据）；无经验时写 `[]`。运行 `python <skills_root>/npu-model-tuning/scripts/harvest_experience.py --out-dir <out_dir>`，生成 `<out_dir>/agent/experience_harvest.json`（`updated` / `partial` / `no_update`；`rejected` 必须修正后重跑），并把结果补进 `agent/result_summary.md` 第 6 节，不得跳过。

## Available Scripts

| Script | Purpose | Arguments |
|---|---|---|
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

### Example 3：按 P4 清单做逐项多 Agent 实验
```text
输入：artifacts/optimization_analysis.json 的 items[OA-01..OA-05]
步骤：每个 item 一个实验 Agent（独立 worktree、一个变量、同一固化基线）
  → 性能：推理 1 warmup + 3 次 / 训练 20 step 后 10 步
  → 精度：cosine >= 0.999
  → 每项写 experiment_reports/<id>.md 与 artifacts/experiment_reports.json
  → 交 npu-optimization-analysis（scope=experiment_review）复核 accept/retry/rollback/replan
```

## Prerequisites

- 已安装 `torch` 与 `torch_npu` 的 Ascend NPU 环境；建议在隔离 git 分支或已完成代码备份的目录中操作。

## Limitations

- 不自动实施侵入性架构改动（需先输出 `<out_dir>/invasive_candidates.md` 经用户确认）；
- 融合算子并非默认全开：收益取决于热点占比，且可能因 dtype/累加顺序引入舍入误差，必须逐点测性能与精度；
- P5 只负责实验与报告，不自行判定 `accept`；实验是否符合预期由 P4 `npu-optimization-analysis` 复核（`accept` / `retry` / `rollback` / `replan`）；
- 每个实验必须单变量、独立环境；多优化点混合实验无法归因，报告无效。

## Troubleshooting

| Error / 现象 | Cause | Solution |
|---|---|---|
| `AttributeError: module 'torch_npu' has no attribute ...` | 不同版本 `torch_npu` 接口有增删或签名变更 | 先跑 `scripts/scan_fusion_ops.py --detail` 以本机真实签名为准 |
| `experiment_reports.json` 校验失败 | 有 item 未产出报告、字段缺失或精度未过门禁 | 按 `check_experiment_reports.py` 输出补报告；失败/阻塞实验也必须落 `status=failed`/`blocked` 报告 |
| 替换融合算子后精度不达标（`cosine < 0.999`） | fp16/bf16 中间精度降级或近似激活误差 | 先尝试精度保持变体（如 fp32 累加/敏感层跳过），仍不达标即回滚 |
| 开了多个环境变量后无法归因回退 | 混改环境变量与代码替换 | 严格单变量：环境变量成组单独测，融合算子逐个测 |
