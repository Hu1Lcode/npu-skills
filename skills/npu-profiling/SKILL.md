---
name: npu-profiling
description: >-
  Use when collecting or analyzing Ascend NPU torch_npu.profiler traces
  (step_trace, kernel_details, AICPU, HCCL). Not for writing custom operators.
metadata:
  author: Hu1Lcode
  tags:
    - ascend-npu
    - profiling
    - torch-npu
    - bottleneck-analysis
    - performance
---

# NPU Profiling（Profiling 采集与瓶颈深度诊断）

## Purpose

对 Ascend NPU 上的训练或推理任务进行 torch_npu.profiler 采集与 `npu-smi` 遥测采样，或直接分析已有的 profiling 产物目录，完成 Computing / Communication / Free 瓶颈分型、Task Type（AICore / AIV / AICPU / HCCL）占比统计、Top-N 热点算子定位，并输出诊断结论与待验证的候选方向。正式优化点排序、收益区间与执行边界由 `npu-optimization-analysis` 负责。同时支持 P7.5 最终全栈复核：对 `prof/baseline/` 与 `prof/final/` 做同口径对比，验证优化机制真实生效与瓶颈迁移。

本技能可**独立运行**（支持仅传入已有 `<out_dir>/prof/` 目录直接做分析，无需重新上卡采集），也可作为 `npu-model-tuning` SOP 的 P4 阶段与 P7.5 最终 Profiling 复核的执行方。**SOP P4 的默认行为是直接分析 P2 已采集的 `<out_dir>/prof/baseline/`，不重新采集**；只有数据缺口或单卡 profile 出现明显快慢卡/通信异常时才允许补充采集，且必须经用户确认并在报告中记录 `profile_scope` / `supplement_reason`。

## Input / Output Contract

统一输入定义见 [docs/task-input-contract.md](../../docs/task-input-contract.md)。独立调用时先运行 `python <skills_root>/npu-model-tuning/scripts/check_task_inputs.py --task profiling --mode <mode> --profile-dir <prof_dir> --out-dir <out_dir>`，或提供 `--repo/--entry/--devices` 走采集模式；缺失必填项时按 `<out_dir>/agent/input_request.md` 询问用户，禁止猜测。

### Required Inputs（二选一）
- **L1**：`task=profiling`、`mode`、`out_dir`（需用户确认）；
- **分析模式（L2）**：已采集的 `<out_dir>/prof/` 产物目录（含 step_trace_time / kernel_details / op_statistic(s) CSV 文件 等）；
- **采集+分析模式（L2）**：目标模型代码目录 + 启动脚本/命令 + 目标 NPU 卡号。

### Optional Inputs
- `<out_dir>/baseline.json`（用于将算子热点映射回各阶段耗时占比）；
- `<out_dir>/pipeline_breakdown.md`（用于将热点算子回指到模型代码 `file:line`）。

- `<out_dir>/agent/experience_recall.json`：Step 0 / R2 强制召回的 `roofline_profiling` / `optimization` 类瓶颈诊断经验（无命中为空数组 `[]`）。

### Standardized Outputs
- `<out_dir>/prof/` 与 `<out_dir>/prof/manifest.json`（采集模式下持久化原始产物及配置元数据）；
- `<out_dir>/artifacts/npu_smi.csv`（采集期间的 HBM / AICore% / 功耗 / 温度遥测）；
- `<out_dir>/artifacts/profile_summary.json`（`profile_summary.py --json` 默认结构化输出，供 `route_task.py` 提取长尾算子族症状与 P4 侦察复用）；
- `<out_dir>/profiling_analysis.md`：包含瓶颈分型、Task Type 占比、Top-N 热点、根因分析以及「候选方向（诊断参考，未排序、未定量）」；正式排序与收益区间不在本报告；
- P7.5 模式额外产出：`<out_dir>/final_profiling_analysis.md` 与 `<out_dir>/artifacts/profile_compare.json`（baseline vs final 的 step_trace、Task Type、Top-N kernel/算子对比）；
- `<out_dir>/agent/result_summary.md`：R4 统一结果摘要（模板见 `<skills_root>/npu-model-tuning/assets/result-summary-template.md`）；
- `<out_dir>/agent/experience_candidates.json`、`<out_dir>/agent/experience_harvest.json`：R5 经验回收候选与沉淀结果（无经验时候选为 `[]`）。

## Instructions

按需阅读：`references/profiling-recipes.md`（采集配置）、`references/profiling-analysis.md`（分型与下钻）、`references/diagnosis-playbook.md`（证据到优化方向映射）。

0. **Recall prior experience（Step 0 · 经验召回，强制）**：在任何采集/分析动作之前运行
   `python <skills_root>/npu-model-tuning/scripts/route_task.py --task profiling --out-dir <out_dir> --query "<模型类型/AICPU/HCCL/Hostbound>"`。
   该脚本读取 `agent/input_check.json`，按 task 映射召回 `roofline_profiling` 与 `optimization` 域典型瓶颈经验，写入 `<out_dir>/agent/experience_recall.json` 与 `agent/route.json`；上游已有召回结果时复用（`--force-recall` 可刷新）。无命中时写入空数组 `[]` 并标记 `no_match`，**不得跳过**。经验仅作候选假设，须以当前 trace 实证为准。
1. **Run profiler collection（SOP P4 默认复用 P2 快照；仅独立采集或补充采集时执行）**：
   - **SOP P4（Round 1）**：若 `<out_dir>/prof/baseline/` 存在，直接分析该快照，**不得覆盖 `prof/baseline/`**；
   - **SOP P4（Round 2/3 中间重采，最多 3 轮）**：当 `sop_state.py next-round` 返回 `continue` 且指定 `required_profile_dir=prof/round_<k>` 时，在当前 P5b 集成栈按同口径采集 `<out_dir>/prof/round_<k>/` 与 `manifest.json`（`purpose="round_<k>"`），运行 `profile_compare.py --baseline <out_dir>/prof/baseline --final <out_dir>/prof/round_<k> --json <out_dir>/artifacts/profile_compare_round_<k>.json` 暴露瓶颈迁移后的新热点，绝不覆盖 `prof/baseline/`；
   - **独立分析模式**：直接使用用户提供的已有 `<out_dir>/prof/`（或 `--profile-dir`），不要求上卡；
   - **独立采集模式或补充采集**：使用 `torch_npu.profiler` 包住目标流水线，推理默认仅采主 rank 且 denoise steps 降为 **5 步**；训练采 **3–5 个 step**（避免产生 GB 级 trace）；开启 `ProfilerActivity.CPU + NPU` 与 `_ExperimentalConfig(profiler_level=Level1, aic_metrics=PipeUtilization)`；同步运行 `scripts/npu_monitor.py` 记录 `npu-smi`，并在 `<out_dir>/prof/manifest.json` 记录命令、步数与版本；
   - **补充采集门禁**：仅当 `step_trace_time.csv` / `kernel_details.csv` 缺失、数据明显不完整，或单卡 profile 显示 `Communication(Not Overlapped) > 10%`、step 抖动 > 5% 且无法解释、多卡扩展明显非线性/疑似慢卡时启用；默认单 rank，全 rank 采集必须经用户确认，并在 `profiling_analysis.md` 记录 `profile_scope` 与 `supplement_reason`。
2. **Analyze key metrics（汇总核心指标）**：运行 `python scripts/profile_summary.py <prof_dir> --top 20 --rank 0 --json <out_dir>/artifacts/profile_summary.json` 解析 step_trace_time / kernel_details / op_statistic(s) CSV 文件（缺失回退 op_summary CSV；kernel_details 无 Task Type 时按 Accelerator Core 聚合），多 rank 场景用 `--rank N` 指定目标 rank；结构化 JSON 落盘供 `route_task.py` 自动提取 `AICPU`/`TransData`/`Cast`/`aclrtFreePhysical` 等症状。
3. **Classify bottlenecks（瓶颈分型与下钻）**：
   - 依据 Computing / Communication / Free 占比判定计算受限、通信受限或调度/Hostbound；
   - 检查 AICPU 回退、小算子下发瓶颈（即使 Free ≤ 20%，也要做 launch 次数/累计时间与 `Duration < 10 us` kernel 占比的快速检查）、内存搬运（memcpy/format_cast）、快慢卡不均与 Roofline/MFU。
4. **Generate diagnosis report（生成诊断与候选方向）**：对照 `references/diagnosis-playbook.md`，把每条瓶颈证据映射为可能机制与待验证项，写入 `<out_dir>/profiling_analysis.md` 的「候选方向（诊断参考，未排序）」；不在本报告做收益排序或执行承诺，正式排序/gain/执行边界由 `npu-optimization-analysis` 的 `optimization_analysis.md` 负责。
5. **P7.5 final profiling comparison（最终全栈复核，可选/被总控调用时执行）**：核对 `prof/baseline/manifest.json` 与 `prof/final/manifest.json` 的 profiler 配置、rank、warmup、active/denoise steps、输入规格一致；运行 `scripts/profile_compare.py --baseline <out_dir>/prof/baseline --final <out_dir>/prof/final --json <out_dir>/artifacts/profile_compare.json`，生成 `<out_dir>/final_profiling_analysis.md`（详见 `references/profiling-analysis.md` 的 P7.5 章节）。
6. **Summarize（R4 结果摘要）**：写 `<out_dir>/agent/result_summary.md`（模板见 `<skills_root>/npu-model-tuning/assets/result-summary-template.md`），汇总瓶颈分型、Top 热点、经验使用情况与输出件路径。
7. **Harvest experience（R5 经验回收）**：复盘本次执行，把可复用的瓶颈诊断、AICPU/HCCL/Free 判定与 trace 分析经验写入 `<out_dir>/agent/experience_candidates.json`；无经验时写 `[]`。运行 `python <skills_root>/npu-model-tuning/scripts/harvest_experience.py --out-dir <out_dir>`，生成 `<out_dir>/agent/experience_harvest.json`（`updated` / `partial` / `no_update`；`rejected` 必须修正后重跑），并把结果补进 `agent/result_summary.md` 第 6 节，不得跳过。

## Available Scripts

| Script | Purpose | Arguments |
|---|---|---|
| `scripts/profile_summary.py` | 解析 profiler CSV，输出 step_trace 分型、Task Type 与 Top-N 热点 | `<prof_dir>`, `--top 20`, `--rank 0`, `--json <out>` |
| `scripts/profile_compare.py` | P7.5 baseline vs final profile 对比：step_trace 占比、Task Type、Top-N 新增/消失 kernel 与算子 | `--baseline <dir>`, `--final <dir>`, `--json <out>`, `--top 20`, `--rank 0` |
| `scripts/npu_monitor.py` | 采样 `npu-smi` 遥测（HBM / AICore% / 功耗 / 温度）到 CSV | `--interval-ms 1000`, `--duration 600`, `--output <csv>`, `--list` |
| `<skills_root>/npu-model-tuning/scripts/route_task.py` | Step 0：读取 `input_check.json` 并强制召回任务相关经验 | `--task profiling`, `--out-dir <dir>`, `--query`, `--force-recall` |
| `<skills_root>/npu-model-tuning/scripts/harvest_experience.py` | R5：读取经验候选，去重后沉淀并生成 `experience_harvest.json` | `--out-dir <dir>`, `--candidates <json>`, `--store <dir>` |

调用示例（`run_script` 或终端执行）：
```bash
# run_script("scripts/profile_summary.py", "<out_dir>/prof --top 20 --rank 0 --json <out_dir>/artifacts/profile_summary.json")
python scripts/profile_summary.py <out_dir>/prof --top 20 --rank 0 --json <out_dir>/artifacts/profile_summary.json

# run_script("scripts/npu_monitor.py", "--interval-ms 1000 --duration 300 --output <out_dir>/artifacts/npu_smi.csv")
python scripts/npu_monitor.py --interval-ms 1000 --duration 300 --output <out_dir>/artifacts/npu_smi.csv
```

## Examples

### Example 1：仅分析已有 Profiling 目录
```bash
python scripts/profile_summary.py /path/to/prof_dir --top 20 --json <out_dir>/artifacts/profile_summary.json
# 结合 references/profiling-analysis.md 与 diagnosis-playbook.md 输出 profiling_analysis.md
```

### Example 2：采集 + 遥测互证
```bash
python scripts/npu_monitor.py --interval-ms 1000 --duration 180 --output /path/to/repo/perf_reports/20261130/artifacts/npu_smi.csv &
bash /path/to/repo/run_with_profiler.sh
python scripts/profile_summary.py /path/to/repo/perf_reports/20261130/prof --top 20 --json /path/to/repo/perf_reports/20261130/artifacts/profile_summary.json
```

## Prerequisites

- **仅分析模式**：仅需 Python 3 标准库及已有的 profiler CSV 目录；
- **采集模式**：需 Ascend NPU 环境与 `torch_npu`。

## Limitations

- 不直接修改模型代码进行算子替换（请将诊断结果交给 `npu-op-optimize`）；
- SOP P4 默认复用 P2 的 `prof/baseline/`，不重新采集；补充采集仅限数据缺口或疑似快慢卡/通信异常，且必须经用户确认；
- 多 rank 全量采集仅在怀疑快慢卡或通信异常时启用，默认只采 rank 0。

## Troubleshooting

| Error / 现象 | Cause | Solution |
|---|---|---|
| kernel_details CSV 缺少 AICore 指标列 | 未配置 `Level1` 或 `PipeUtilization` | 补齐 `_ExperimentalConfig(profiler_level=Level1, aic_metrics=PipeUtilization)` 后重采 |
| Trace 文件过大、解析极慢 | 推理步数或训练 step 过多 | 推理降至 5 denoise steps、训练降至 3–5 steps，且只采 rank 0 |
| `profile_summary.py` 找不到 CSV | 产物未导出或目录层级不匹配 | 确认 `on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(...)` 已正常结束 |
