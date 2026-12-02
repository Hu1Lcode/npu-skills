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

对 Ascend NPU 上的训练或推理任务进行 torch_npu.profiler 采集与 `npu-smi` 遥测采样，或直接分析已有的 profiling 产物目录，完成 Computing / Communication / Free 瓶颈分型、Task Type（AICore / AIV / AICPU / HCCL）占比统计、Top-N 热点算子定位，并输出可执行的候选优化方向。同时支持 P7.5 最终全栈复核：对 `prof/baseline/` 与 `prof/final/` 做同口径对比，验证优化机制真实生效与瓶颈迁移。

本技能可**独立运行**（支持仅传入已有 `<out_dir>/prof/` 目录直接做分析，无需重新上卡采集），也可作为 `npu-model-tuning` SOP 的 P4 阶段与 P7.5 最终 Profiling 复核的执行方。

## Input / Output Contract

统一输入定义见 [docs/task-input-contract.md](../../docs/task-input-contract.md)。独立调用时先运行 `python <skills_root>/npu-model-tuning/scripts/check_task_inputs.py --task profiling --mode <mode> --profile-dir <prof_dir> --out-dir <out_dir>`，或提供 `--repo/--entry/--devices` 走采集模式；缺失必填项时按 `<out_dir>/agent/input_request.md` 询问用户，禁止猜测。

### Required Inputs（二选一）
- **L1**：`task=profiling`、`mode`、`out_dir`（需用户确认）；
- **分析模式（L2）**：已采集的 `<out_dir>/prof/` 产物目录（含 step_trace_time / kernel_details / op_statistics CSV 文件 等）；
- **采集+分析模式（L2）**：目标模型代码目录 + 启动脚本/命令 + 目标 NPU 卡号。

### Optional Inputs
- `<out_dir>/baseline.json`（用于将算子热点映射回各阶段耗时占比）；
- `<out_dir>/pipeline_breakdown.md`（用于将热点算子回指到模型代码 `file:line`）。

- `<out_dir>/agent/experience_recall.json` 或 `$NPU_TUNE_EXPERIENCE_DIR`（可选，独立调用时由 Step 0 召回 `device`/`optimization` 类瓶颈诊断经验）。

### Standardized Outputs
- `<out_dir>/prof/` 与 `<out_dir>/prof/manifest.json`（采集模式下持久化原始产物及配置元数据）；
- `<out_dir>/artifacts/npu_smi.csv`（采集期间的 HBM / AICore% / 功耗 / 温度遥测）；
- `<out_dir>/profiling_analysis.md`：包含瓶颈分型、Task Type 占比、Top-N 热点、根因分析以及按「无侵入 / 有侵入（按预期收益降序）」分组的候选优化方向；
- P7.5 模式额外产出：`<out_dir>/final_profiling_analysis.md` 与 `<out_dir>/artifacts/profile_compare.json`（baseline vs final 的 step_trace、Task Type、Top-N kernel/算子对比）。

## Instructions

按需阅读：`references/profiling-recipes.md`（采集配置）、`references/profiling-analysis.md`（分型与下钻）、`references/diagnosis-playbook.md`（证据到优化方向映射）。

0. **Recall prior experience（Step 0 · 经验召回）**：若上游已生成 `<out_dir>/agent/experience_recall.json` 则直接复用；独立调用时，优先检索 `$NPU_TUNE_EXPERIENCE_DIR` 或同级 `<skills_root>/npu-model-tuning/assets/experience/`（执行 `python <skills_root>/npu-model-tuning/scripts/experience.py search --query "<模型类型/AICPU/HCCL/Hostbound>"`），参考 `device` 与 `optimization` 类典型瓶颈经验；未找到经验库则跳过不阻塞。经验仅作候选假设，须以当前 trace 实证为准。
1. **Run profiler collection（若尚无 `<out_dir>/prof/` 则采集 Profiling）**：
   - 使用 torch_npu.profiler 包住目标流水线：推理默认仅采主 rank 且 denoise steps 降为 **5 步**；训练采 **3–5 个 step**（避免产生 GB 级 trace）；
   - 开启 `ProfilerActivity.CPU + NPU` 与 `_ExperimentalConfig(profiler_level=Level1, aic_metrics=PipeUtilization)`；
   - 同步运行 `scripts/npu_monitor.py` 记录运行期间的 `npu-smi` 指标，并在 `<out_dir>/prof/manifest.json` 记录命令、步数与版本。
2. **Analyze key metrics（汇总核心指标）**：运行 `scripts/profile_summary.py` 解析 step_trace_time / kernel_details / op_statistics CSV 文件（缺失回退 op_summary CSV），多 rank 场景用 `--rank N` 指定目标 rank。
3. **Classify bottlenecks（瓶颈分型与下钻）**：
   - 依据 Computing / Communication / Free 占比判定计算受限、通信受限或调度/Hostbound；
   - 检查 AICPU 回退、小算子下发瓶颈、内存搬运（memcpy/format_cast）、快慢卡不均与 Roofline/MFU。
4. **Generate diagnosis report（生成诊断与优化方向）**：对照 `references/diagnosis-playbook.md`，将每条瓶颈证据映射为「无侵入（环境变量 / 融合算子）」与「有侵入（按预期收益降序）」两组方向，写入 `<out_dir>/profiling_analysis.md`。
5. **P7.5 final profiling comparison（最终全栈复核，可选/被总控调用时执行）**：核对 `prof/baseline/manifest.json` 与 `prof/final/manifest.json` 的 profiler 配置、rank、warmup、active/denoise steps、输入规格一致；运行 `scripts/profile_compare.py --baseline <out_dir>/prof/baseline --final <out_dir>/prof/final --json <out_dir>/artifacts/profile_compare.json`，生成 `<out_dir>/final_profiling_analysis.md`（详见 `references/profiling-analysis.md` 的 P7.5 章节）。

## Available Scripts

| Script | Purpose | Arguments |
|---|---|---|
| `scripts/profile_summary.py` | 解析 profiler CSV，输出 step_trace 分型、Task Type 与 Top-N 热点 | `<prof_dir>`, `--top 20`, `--rank 0`, `--json <out>` |
| `scripts/profile_compare.py` | P7.5 baseline vs final profile 对比：step_trace 占比、Task Type、Top-N 新增/消失 kernel 与算子 | `--baseline <dir>`, `--final <dir>`, `--json <out>`, `--top 20`, `--rank 0` |
| `scripts/npu_monitor.py` | 采样 `npu-smi` 遥测（HBM / AICore% / 功耗 / 温度）到 CSV | `--interval-ms 1000`, `--duration 600`, `--output <csv>`, `--list` |

调用示例（`run_script` 或终端执行）：
```bash
# run_script("scripts/profile_summary.py", "<out_dir>/prof --top 20 --rank 0")
python scripts/profile_summary.py <out_dir>/prof --top 20 --rank 0

# run_script("scripts/npu_monitor.py", "--interval-ms 1000 --duration 300 --output <out_dir>/artifacts/npu_smi.csv")
python scripts/npu_monitor.py --interval-ms 1000 --duration 300 --output <out_dir>/artifacts/npu_smi.csv
```

## Examples

### Example 1：仅分析已有 Profiling 目录
```bash
python scripts/profile_summary.py /path/to/prof_dir --top 20 --json /tmp/summary.json
# 结合 references/profiling-analysis.md 与 diagnosis-playbook.md 输出 profiling_analysis.md
```

### Example 2：采集 + 遥测互证
```bash
python scripts/npu_monitor.py --interval-ms 1000 --duration 180 --output /path/to/repo/perf_reports/20261130/artifacts/npu_smi.csv &
bash /path/to/repo/run_with_profiler.sh
python scripts/profile_summary.py /path/to/repo/perf_reports/20261130/prof --top 20
```

## Prerequisites

- **仅分析模式**：仅需 Python 3 标准库及已有的 profiler CSV 目录；
- **采集模式**：需 Ascend NPU 环境与 `torch_npu`。

## Limitations

- 不直接修改模型代码进行算子替换（请将诊断结果交给 `npu-op-optimize`）；
- 多 rank 全量采集仅在怀疑快慢卡或通信异常时启用，默认只采 rank 0。

## Troubleshooting

| Error / 现象 | Cause | Solution |
|---|---|---|
| kernel_details CSV 缺少 AICore 指标列 | 未配置 `Level1` 或 `PipeUtilization` | 补齐 `_ExperimentalConfig(profiler_level=Level1, aic_metrics=PipeUtilization)` 后重采 |
| Trace 文件过大、解析极慢 | 推理步数或训练 step 过多 | 推理降至 5 denoise steps、训练降至 3–5 steps，且只采 rank 0 |
| `profile_summary.py` 找不到 CSV | 产物未导出或目录层级不匹配 | 确认 `on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(...)` 已正常结束 |
