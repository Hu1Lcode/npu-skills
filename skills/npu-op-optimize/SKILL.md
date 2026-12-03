---
name: npu-op-optimize
description: >-
  Use when optimizing Ascend NPU models via env vars, torch_npu fusion op
  scanning/replacement, and ranking invasive optimization candidates.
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

针对 Ascend NPU 上的 DiT / World Model（推理与训练），先穷尽**无侵入优化**（环境变量组 + `torch_npu` 融合算子/后端替换），遵循单变量逐点测量与精度门禁；再将所有**侵入性改动**按预期性能收益降序整理为决策清单交用户拍板。

本技能可**独立运行**（如针对已知热点直接扫描并替换融合算子，或快速生成优化候选清单），也可作为 `npu-model-tuning` SOP 的 **P5 优化执行阶段**；P3 的 SLO 可行性分析与 P4 的优化点分析由 `npu-optimization-analysis` 完成，本技能消费其结论并执行。P7.5 最终复核所需的逐点证据与生效矩阵填写规则见 `references/optimization-loop.md` 的「P7.5 最终全栈 Profile 复核」章节。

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
1. **执行前门禁（P3/P4 → P5 接口）**：读取 `<out_dir>/artifacts/slo_feasibility.json` 与 `<out_dir>/artifacts/optimization_analysis.json`；`verdict.state=infeasible` / `undetermined` 时停止并回告用户；`marginal` 时读取 `<out_dir>/agent/slo_decision.json`，仅 `status=approved` 才继续；`optimization_analysis.json` 的 `items[]` 作为执行优先级与收益预期来源。
2. **扫描本机融合算子能力**：运行 `scripts/scan_fusion_ops.py --detail --json <out_dir>/artifacts/fusion_ops.json`，严禁照抄文档而不校验当前 `torch_npu` 版本导出接口。
3. **Warm-start 接入与环境变量组（P5 执行起点）**：
   - 检查入口是否已导入 `torch_npu` / `transfer_to_npu`；
   - 从 `assets/env.default.sh` 挑选适配当前场景与 CANN 版本的环境变量，**成组应用、成组测量**。
4. **按优化点分析执行无侵入融合算子逐点替换（单变量）**：
   - 按 `optimization_analysis.json` 的 `priority_rank` 顺序，基于热点证据与模型定义 `file:line`，每次**仅替换一个算子/后端**（如 Attention / RMSNorm / RoPE / SwiGLU / Add+Norm）；
   - 每个替换必须**可开关、可回退**（默认关闭或保持原行为），改动后先跑 `python -m py_compile` 校验；
   - 性能由 `npu-baseline-benchmark` 同口径复测，精度由 `npu-precision-compare` 校验（`cosine >= 0.999`）；
   - 三态处理：有效且精度达标 → 固化提交（git 分支 `opt(N): ...`，非 git 备份 + `<out_dir>/artifacts/changes.log`）；无效/负收益/精度不达标 → 安全回滚（如 `git revert` 或隔离分支恢复）并记录台账；冲突 → 标 `[!] 待决策`。
5. **输出优化候选清单（机器可读 + 人类可读）**：
   - 将已实施/待实施的无侵入项与所有侵入性候选同步写入 `<out_dir>/artifacts/optimization_candidates.json`：`non_invasive` 项必须附 `experiment_spec`（patch、command、protocol、repeats、jitter_threshold_pct、precision_threshold），`invasive_pending_decision` 项只列不改；`priority_rank` 唯一且按预期收益升序；
   - 无侵入项穷尽后，将结构改写、并行范式、图模式、量化、Attention Cache / 稀疏注意力、多流预取、VAE patch parallel 等改动按 `assets/invasive-candidates-template.md` 写入 `<out_dir>/invasive_candidates.md`，按预期收益降序交用户决策后再实施；两份清单内容必须一致。
5. **Summarize（R4 结果摘要）**：写 `<out_dir>/agent/result_summary.md`（模板见 `<skills_root>/npu-model-tuning/assets/result-summary-template.md`），汇总固化/回滚/待决策数量、经验使用情况与输出件路径。
6. **Harvest experience（R5 经验回收）**：复盘本次执行，把实测有效/负收益/精度失败的优化手法与适用条件写入 `<out_dir>/agent/experience_candidates.json`（成功项附性能与精度证据）；无经验时写 `[]`。运行 `python <skills_root>/npu-model-tuning/scripts/harvest_experience.py --out-dir <out_dir>`，生成 `<out_dir>/agent/experience_harvest.json`（`updated` / `partial` / `no_update`；`rejected` 必须修正后重跑），并把结果补进 `agent/result_summary.md` 第 6 节，不得跳过。

## Available Scripts

| Script | Purpose | Arguments |
|---|---|---|
| `scripts/scan_fusion_ops.py` | 扫描当前 `torch_npu` 实际导出的 `npu_*` 融合算子并按族分组 | `--grep <kw>`, `--detail`, `--json <out>` |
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
步骤：scan_fusion_ops.py 确认 npu_rms_norm 签名 → 可开关替换 → 性能+精度复测 → 固化并记台账
```

## Prerequisites

- 已安装 `torch` 与 `torch_npu` 的 Ascend NPU 环境；建议在隔离 git 分支或已完成代码备份的目录中操作。

## Limitations

- 不自动实施侵入性架构改动（需先输出 `<out_dir>/invasive_candidates.md` 经用户确认）；
- 融合算子并非默认全开：收益取决于热点占比，且可能因 dtype/累加顺序引入舍入误差，必须逐点测性能与精度。

## Troubleshooting

| Error / 现象 | Cause | Solution |
|---|---|---|
| `AttributeError: module 'torch_npu' has no attribute ...` | 不同版本 `torch_npu` 接口有增删或签名变更 | 先跑 `scripts/scan_fusion_ops.py --detail` 以本机真实签名为准 |
| 替换融合算子后精度不达标（`cosine < 0.999`） | fp16/bf16 中间精度降级或近似激活误差 | 先尝试精度保持变体（如 fp32 累加/敏感层跳过），仍不达标即回滚 |
| 开了多个环境变量后无法归因回退 | 混改环境变量与代码替换 | 严格单变量：环境变量成组单独测，融合算子逐个测 |
