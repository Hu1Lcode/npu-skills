---
name: npu-model-tuning
description: >-
  Use when running the Ascend NPU performance tuning SOP for DiT/world models,
  orchestrating sub-skills to a final report. 触发词：昇腾、性能调优、推理加速、
  训练吞吐、算子融合、profiling、AICPU、HCCL、DiT、cosmos。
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

本技能是 Ascend NPU 上 DiT 类生成模型与 cosmos 类 World Model（推理与训练）性能调优的**顶层 SOP 编排器**。它负责 P0 接入建档、P6 安全实施约束、P7 集成复测与精度验收、P7.5 最终全栈 Profiling 复核、P8 报告/Patch/经验沉淀，并按需串联 5 个独立子 Skill：

- `npu-pipeline-analysis`（P1 调用链、Pipeline 与模型结构拆解，输出单一 MD）
- `npu-baseline-benchmark`（P2 无打点基线与 Pipeline 分段拆解）
- `npu-profiling`（P4 Profiling 采集与瓶颈深度诊断）
- `npu-op-optimize`（P3+P5 无侵入环境变量/融合算子优化与侵入性候选清单）
- `npu-precision-compare`（P7 输出级精度对比与逐层对齐排查）

既支持**端到端全流程调优（P0 → P8）**，也支持用户指定**局部子流程**（例如仅运行 P1 + P2 做调用链分析与性能拆解，不进入 profiling 与调优）。

## Input / Output Contract

统一输入定义见 [docs/task-input-contract.md](../../docs/task-input-contract.md)。所有任务先通过 `scripts/check_task_inputs.py` 检查 L1–L4；**缺失必填输入时不猜测**，生成 `<out_dir>/agent/input_request.md` 向用户询问准确值。

### Required Inputs（L1–L3）
- **L1**：`task`（端到端为 `end_to_end`）、`mode`（inference/training，用户提供或确认扫描建议）、`out_dir`（需用户确认；默认建议 `<repo>/perf_reports/<YYYYMMDD>/`）；
- **L2**：`repo`、`entry`（启动脚本或完整命令）、`devices`（执行/测性能时必填）；
- **L3**：`metric`、`target`；`precision_threshold` 默认 `0.999`、`baseline_runs` 默认 `3`、`jitter_threshold_pct` 默认 `10`。

### Optional Inputs（L4）
- **执行范围**：默认全流程（P0–P8）；可指定子组合（如 `P1+P2`、`P4`、`P3+P5+P7`）；
- **调优约束**：`change_scope`、`forbidden_techniques`、`time_budget`、`allow_invasive`（默认 false）、上游产物路径、`experience_store`。

### Standardized Outputs
所有产物写入目标代码目录下的 `perf_reports/<YYYYMMDD>/`（以下简称 `<out_dir>`，绝不写进技能目录）：
- 核心交付：`<out_dir>/final_report.md`（固定 8 节，模板见 `references/report-template.md`）、`<out_dir>/final_summary.json`（机器可读汇总，模板见 `assets/final-summary-template.json`）、`<out_dir>/patches/001-*.patch`、`<out_dir>/patches/all.patch`、`<out_dir>/patches/index.json`、`<out_dir>/patches/stack_verify.json`；
- **每阶段可读 MD 文档**：`<out_dir>/env_intake_report.md`（P0）、`<out_dir>/pipeline_breakdown.md`（P1）、`<out_dir>/baseline_report.md`（P2）、`<out_dir>/profiling_analysis.md`（P4）、`<out_dir>/optimization_ledger.md` 与 `<out_dir>/invasive_candidates.md`（P3/P5）、`<out_dir>/precision_report.md` 与 `<out_dir>/stack_verification.md`（P7）、`<out_dir>/final_profiling_analysis.md` 与 `<out_dir>/optimization_verification.md`（P7.5）、`<out_dir>/final_report.md`（P8）；
- 中间契约：`<out_dir>/artifacts/env_info.json`、`<out_dir>/artifacts/model_info.json`、`<out_dir>/artifacts/optimization_candidates.json`、`<out_dir>/pipeline_breakdown.md`、`<out_dir>/baseline.json`、`<out_dir>/prof/baseline/` 与 `<out_dir>/prof/final/`（各自含 `<out_dir>/prof/baseline/manifest.json` 与 `<out_dir>/prof/final/manifest.json`）、`<out_dir>/artifacts/profile_compare.json`、`<out_dir>/profiling_analysis.md`、`<out_dir>/optimization_ledger.md`、`<out_dir>/invasive_candidates.md`、`<out_dir>/artifacts/precision/`、`<out_dir>/agent/`。

## Instructions

默认启用**多 Agent 协作模式**（架构师主控 + 子代理 A/B/C，详见 `references/multi-agent-workflow.md`）；若宿主环境不支持子代理、用户指定单 Agent、或仅执行轻量局部子阶段，则优雅降级为单 Agent 顺序执行并在 `<out_dir>/plan.md` 记录原因。

### 快捷局部组合（按需裁剪 SOP）
- **仅调用链 + 性能拆解**：直接调用 `npu-pipeline-analysis` → `npu-baseline-benchmark`，产出 `<out_dir>/pipeline_breakdown.md` 与 `<out_dir>/baseline.json` 即结束；
- **仅瓶颈诊断**：调用 `npu-profiling`，产出 `<out_dir>/profiling_analysis.md`；
- **仅精度对齐**：调用 `npu-precision-compare`，产出 `<out_dir>/precision_report.json` 与逐层定位。

### 端到端 SOP 流程（P0 → P8）

1. **P0 接入 · 环境 · 口径 · 经验召回（本 SOP 直接执行）**
   - 先运行 `scripts/check_task_inputs.py --task end_to_end --mode <mode> --repo <repo> --entry <entry> --devices <devices> --out-dir <out_dir> --metric <指标> --target <目标>`；`status=blocked` 时按 `<out_dir>/agent/input_request.md` 向用户询问准确值，禁止猜测；`mode` 未提供时先让 `npu-pipeline-analysis/scripts/scan_pipeline.py --suggest-only` 给出建议并等待用户确认；
   - 运行 `scripts/sop_state.py init --out-dir <out_dir> --repo <repo> --task end_to_end --mode <inference/training> --entry <entry> --devices <devices> --metric <指标> --target <目标> --precision <精度红线>` 初始化 `<out_dir>/agent/plan.md` 与 `<out_dir>/agent/state.json`（`state.json` 同时写入 L1–L4 `input` 块）；断点恢复用 `scripts/sop_state.py resume --out-dir <out_dir>`；
   - 运行 `scripts/env_check.py --repo <repo> --json` 写入 `<out_dir>/artifacts/env_info.json`；CANN/驱动路径异常时用 `--ascend-home` / `--driver-info` 覆盖；运行 `scripts/check_cards.py` 确认目标卡空闲；
   - 按 `assets/model-info-template.json` 记录 `<out_dir>/artifacts/model_info.json`（未知字段填 `"unknown"`，禁止编造）；
   - 运行 `scripts/experience.py search` 召回历史经验写入 `<out_dir>/agent/experience_recall.json`（经验库位于 `assets/experience/`，可用 `--store` 指定外部库；仅作假设，须实测验证）；
   - 建立安全工作区：git 仓库新建 `npu-tuning/<YYYYMMDD>` 分支；非 git 仓库将源码完整备份至 `<out_dir>/backup_src/`（排除 `perf_reports/`）；
   - 确认并跑通 `smoke` 与 `full` 命令，固化步数、warmup 与精度口径；
   - 运行 `scripts/validate_artifacts.py --out-dir <out_dir> --stage P0` 校验 P0 产物；汇总输出可读文档 `<out_dir>/env_intake_report.md` 供用户审阅。
2. **P1 调用链拆解** → 委派 `npu-pipeline-analysis`，产出 `<out_dir>/pipeline_breakdown.md`（含模型结构与算子 `file:line` 映射 + Mermaid 图）；运行 `scripts/validate_artifacts.py --out-dir <out_dir> --stage P1` 时会把结构校验委托给 `npu-pipeline-analysis/scripts/check_pipeline_breakdown.py`，未通过不得进入 P2。
3. **P2 无打点基线 + 分段拆解** → 委派 `npu-baseline-benchmark`：先在不打点条件下测权威基线（推理 warmup 1 次 + 3 次取平均并校验抖动 `<= 10%`；训练 1 个 20-step 任务、前 10 步 warmup、后 10 步取平均），写入 `<out_dir>/baseline.json`；再按 `<out_dir>/pipeline_breakdown.md` 的 `Tn` 打点位注入可开关打点，运行打点拆解并写入 `stage_breakdown`（训练必须在一级阶段之外继续拆 `forward.text_encode` / `forward.vae_encode` 或 `forward.vae_decode` / `forward.dit` / `forward.loss` 等组件子阶段），导出 `<out_dir>/artifacts/probes.patch`（测完还原源码）；并在 P3 O2 环境变量组之前，按 P7.5 同口径采集 `<out_dir>/prof/baseline/` 与 `<out_dir>/prof/baseline/manifest.json`（`NPU_TUNE_PROBE=0`，仅作最终对照，不作性能数字）。
4. **P3 Warm-start & P4 Profiling 诊断**
   - 委派 `npu-op-optimize` 完成 `torch_npu` 基础接入、环境变量组与 `<out_dir>/fusion_ops.json` 扫描并复测；
   - 委派 `npu-profiling` 采集（或分析）trace 与 `npu-smi` 遥测，产出 `<out_dir>/profiling_analysis.md`。
5. **P5 迭代优化（先无侵入，后侵入清单）** → 委派 `npu-op-optimize` 单变量实施融合算子/后端替换，并输出 `<out_dir>/artifacts/optimization_candidates.json`；每个优化点均由 `npu-baseline-benchmark` 同口径测性能、由 `npu-precision-compare` 做精度门禁（`cosine >= 0.999`）；穷尽无侵入后输出 `<out_dir>/invasive_candidates.md` 交用户决策。
6. **P6 安全实施红线（贯穿全程）**
   - git 仓库每个固化点单次 commit（前缀 `opt(N):`），失败使用 `git revert` 或在隔离分支恢复，不污染主分支；
   - 非 git 仓库每点动手前备份至 `<out_dir>/artifacts/backups/<opt_id>/` 并追加 `<out_dir>/artifacts/changes.log`；
   - 最终交付代码与 patch 严禁残留打点代码（`StageTimer` / `NPU_TUNE_PROBE`）。
7. **P7 全栈集成复测、精度验收与 P7.5 最终 Profiling 复核**
   - 运行 `scripts/verify_stack.py --repo <repo> --base <commit> --patches <out_dir>/patches --smoke-command "<smoke>" --full-command "<full>"` 在临时 worktree 按顺序叠加所有 patch 并验证可应用性与 smoke/full；
   - 叠加全部固化优化后，关闭打点按 P2 同口径复测最终权威性能，并调用 `npu-precision-compare` 完成最终输出精度验收与开关关闭回归检查；
   - **P7.5 最终全栈 Profiling 复核（P8 前硬门禁）**：在 P7 的干净集成分支/工作区加载最终环境变量（`<out_dir>/artifacts/env.applied.sh`，若有），确认 `NPU_TUNE_PROBE=0`、无探针/调试代码、无未提交改动；按 `<out_dir>/prof/baseline/manifest.json` 的 profiler 配置、主 rank、warmup、active/denoise steps 与输入规格采集 `<out_dir>/prof/final/` 并写 `<out_dir>/prof/final/manifest.json`；调用 `npu-profiling` 技能的 `<skills_root>/npu-profiling/scripts/profile_compare.py` 生成 `<out_dir>/final_profiling_analysis.md` 与 `<out_dir>/artifacts/profile_compare.json`；按 `assets/optimization-verification-template.md` 填写 `<out_dir>/optimization_verification.md`，`failed` 项必须回查/回滚，`time_only` 必须附 P7 同卡成对性能证据；
   - 运行 `scripts/validate_artifacts.py --out-dir <out_dir> --stage P7.5` 硬校验 manifest 同口径、对比产物与生效矩阵，`failed` 项阻断 P8；
   - 汇总输出可读文档 `<out_dir>/stack_verification.md`（逐 patch 状态、全栈复测对比表与回归结论）与 P7.5 复核结论（同步到 `<out_dir>/optimization_ledger.md` 与报告第 7 节）。
8. **P8 报告 · Patch 导出 · 经验沉淀（本 SOP 直接执行）**
   - 运行 `scripts/make_patches.py` 导出 `<out_dir>/patches/001-*.patch`、`<out_dir>/all.patch` 与 `<out_dir>/index.json`（拒绝脏工作区和含打点标记的 patch）；
   - 严格按 `references/report-template.md` 固定 8 节结构编写 `<out_dir>/final_report.md`，并按 `assets/final-summary-template.json` 生成 `<out_dir>/final_summary.json`；
   - 运行 `scripts/validate_artifacts.py --out-dir <out_dir> --stage P8` 校验报告 8 节、汇总 JSON 与 patch 索引；
   - 运行 `scripts/experience.py add` / `update` 沉淀实测有效与踩坑经验（`verified` 必须有 `source_run`/证据，禁止记录密钥或私有数据）；用 `--store` 可指定外部经验库。

## Available Scripts

| Script | Purpose | Arguments |
|---|---|---|
| `scripts/check_task_inputs.py` | 按统一 L1–L4 契约检查任务输入，缺失时生成问题清单 | `--task`, `--mode`, `--repo`, `--entry`, `--out-dir`, `--input-json`, `--mode-suggestion-json` |
| `scripts/env_check.py` | 采集硬件、CANN/驱动、torch/torch_npu、可见卡映射、环境变量与 git 信息 | `--repo <dir>`, `--json`, `--ascend-home <dir>`, `--driver-info <file>` |
| `scripts/check_cards.py` | 校验目标 NPU 卡空闲（进程表 + 利用率） | `--devices <ids>`, `--wait <sec>`, `--json <out>` |
| `scripts/experience.py` | 召回、新增与更新调优经验库（`assets/experience/`） | `search` / `add` / `update` / `stats`, `--store <dir>`, `add --force` |
| `scripts/verify_stack.py` | 在临时 worktree 按序应用 patch 并跑 smoke/full 验证 | `--repo <dir>`, `--base <sha>`, `--patches <dir>`, `--smoke-command <cmd>`, `--full-command <cmd>`, `--command <cmd>`（兼容） |
| `scripts/make_patches.py` | 按 `opt(N):` commit 生成独立 patch 与 `<out_dir>/all.patch`；拒绝脏工作区与打点标记 | `--repo <dir>`, `--base <sha>`, `--output <dir>` |
| `scripts/sop_state.py` | 初始化/推进/恢复 `agent/state.json` | `init` / `advance` / `status` / `resume` |
| `scripts/validate_artifacts.py` | 按阶段校验产物齐全性、manifest 同口径与生效矩阵 | `--out-dir <dir>`, `--stage <P0..P8/all>`, `--json <out>`, `--strict` |
| `<skills_root>/npu-profiling/scripts/profile_compare.py` | P7.5 baseline vs final profile 对比（step_trace 占比、Task Type、Top-N 新增/消失 kernel 与算子） | `--baseline <dir>`, `--final <dir>`, `--json <out>`, `--top 20`, `--rank 0` |

调用示例（`run_script` 或终端执行）：
```bash
# run_script("scripts/env_check.py", "--repo <repo> --json")
python scripts/env_check.py --repo <repo> --json > <out_dir>/artifacts/env_info.json

# run_script("scripts/experience.py", "search --query 'DiT AICPU' --model-type DiT")
python scripts/experience.py search --query "DiT AICPU" --model-type DiT --json <out_dir>/agent/experience_recall.json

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

### Example 1：端到端全流程调优
```text
用户：帮我端到端优化 /home/user/cosmos-predict2.5 的推理性能，启动脚本是 /path/to/repo/scripts/run_infer.sh。
执行：P0(本SOP) → P1(npu-pipeline-analysis) → P2(npu-baseline-benchmark) → P3/P4(npu-profiling) → P5(npu-op-optimize) → P7(verify_stack + npu-precision-compare) → P7.5(profile_compare + 生效矩阵) → P8(报告与patch)
```

### Example 2：仅运行部分子阶段
```text
用户：先只做调用链分析和分段基线拆解，不要采 profiling 也不要改代码优化。
执行：P1(npu-pipeline-analysis) → P2(npu-baseline-benchmark)，交付 pipeline_breakdown.md 与 baseline.json。
```

### Example 3：断点恢复
```text
用户：上次调到 P5 中断了，继续。
执行：sop_state.py resume --out-dir <out_dir> 读取当前阶段 → validate_artifacts.py --stage P5 校验已有产物 → 从 P5 继续。
```

## Prerequisites

- Ascend NPU 环境（`npu-smi`、`torch`、`torch_npu`）、目标模型已在 NPU 上最小跑通；
- 建议同时安装配套 5 个子 Skill（`npu-pipeline-analysis`、`npu-baseline-benchmark`、`npu-profiling`、`npu-op-optimize`、`npu-precision-compare`）。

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
| 宿主环境不支持多 Agent 工具 | 非 Claude Code 或禁用子代理 | 自动降级为单 Agent 顺序执行并在 `<out_dir>/agent/plan.md` 注明原因 |
