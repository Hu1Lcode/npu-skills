---
name: npu-baseline-benchmark
description: >-
  Use when instrumenting PyTorch/Ascend NPU models for stage-level timing
  breakdown and measuring a valid 3-run baseline with jitter validation.
metadata:
  author: Hu1Lcode
  tags:
    - ascend-npu
    - benchmark
    - baseline
    - instrumentation
    - stage-timing
---

# NPU Baseline Benchmark（分段打点与基线性能拆解）

## Purpose

在 Ascend NPU 模型代码中以可开关方式注入同步分段打点，独立执行 3 次基线任务并校验抖动（`<= 10%`），输出结构化的端到端/单步性能拆解数据（`<out_dir>/baseline.json`）与可还原的打点补丁（`<out_dir>/artifacts/probes.patch`）。

本技能可**独立运行**（如配合 `npu-pipeline-analysis` 只做调用链 + 性能拆解，不进入 profiling 与调优），也可作为 `npu-model-tuning` SOP 的 P2 阶段。

## Input / Output Contract

### Required Inputs
- **代码目录**与**启动脚本/命令**（明确推理或训练）。
- 目标 NPU 卡号（用于测试前空闲校验）。

### Optional Inputs
- `<out_dir>/pipeline_breakdown.md`（若存在，直接按其中标注的 `T1`/`T2`… 打点位插入计时器；若不存在，先快速定位主循环与核心阶段边界）。

- `<out_dir>/agent/experience_recall.json` 或 `$NPU_TUNE_EXPERIENCE_DIR`（可选，独立调用时由 Step 0 召回 `device` 类环境/计时经验）。

### Standardized Outputs
- `<out_dir>/baseline_report.md`：**阶段可读分析报告**（含 3 次独立任务明细、抖动门禁结论、各阶段耗时与占比表、DiT 单步/训练步时及主要耗时瓶颈观察）；
- `<out_dir>/baseline.json`：3 次独立任务耗时、各阶段耗时与占比、抖动统计（机器可读）；
- `<out_dir>/artifacts/baseline_stats.json`：抖动门禁校验结果；
- `<out_dir>/artifacts/probes.patch`：默认关闭（`NPU_TUNE_PROBE=1` 开启）的分段打点补丁，测完后源码还原；
- `<out_dir>/prof/baseline/` 与 `<out_dir>/prof/baseline/manifest.json`：P7.5 最终对照用的基线 Profiling（SOP 模式下必须采集；仅作机制证据，不作性能数字）。

## Instructions

详细计时口径与打点规范请先阅读 `references/instrumentation.md`。

0. **Recall prior experience（Step 0 · 经验召回）**：若上游已生成 `<out_dir>/agent/experience_recall.json` 则直接复用；独立调用时，优先检索 `$NPU_TUNE_EXPERIENCE_DIR` 或同级 `<skills_root>/npu-model-tuning/assets/experience/`（执行 `python <skills_root>/npu-model-tuning/scripts/experience.py search --category device --query "<模型/打点/抖动>"`），参考设备抢卡、冷启动与同步计时避坑经验；未找到经验库则跳过不阻塞。
1. **Verify idle NPU cards（卡空闲门禁）**：运行 `scripts/check_cards.py` 确认目标 NPU 卡无其他进程占用（不能只看 HBM 显存）。
2. **Inject toggleable probes（注入可开关分段打点）**：
   - 使用 `scripts/stage_timer.py` 中的 `StageTimer`；默认关闭，仅在 `NPU_TUNE_PROBE=1` 时记录；
   - 每次 `stage()` 前后均自动执行设备同步（`torch.cuda.synchronize()` 或 `torch_npu.npu.synchronize()`），防止将下发时间误测为执行时间；
   - 将打点改动导出为 `<out_dir>/artifacts/probes.patch`，不混入业务优化代码。
3. **Run 3 independent baseline trials（执行 3 次独立基线）**：
   - **推理口径**：固定 denoise steps 在 **10 步左右**；至少拆分 `prompt_encode`、`image_encode`（如有）、`dit_denoise`、`vae_decode`；额外记录 **DiT 单步时间（5 步预热后）**；推理仅报时间指标，不报 P50/P99/吞吐。
   - **训练口径**：不报 E2E；`s/step`、P50/P99、吞吐直接读取完整训练日志；打点仅用于单步内阶段拆解（`dataloader` / `forward` / `backward` / `optimizer` / `zero_grad`）。
4. **Validate jitter threshold（抖动有效性校验）**：运行 `scripts/baseline_stats.py` 校验 `抖动 = (max - min) / median * 100% <= 10%`。超限说明存在抢卡、降频或环境噪声，必须排查后重测。
5. **Export results and restore code（输出并还原打点）**：写入 `<out_dir>/baseline.json` 并生成人类可读的 `<out_dir>/baseline_report.md`（含 3 轮表格、抖动校验、各阶段耗时占比与关键瓶颈结论），测完后还原工作区中的 probe 改动。
6. **Capture baseline profiling for P7.5（基线 Profiling，SOP 模式必须）**：在 P3 O2 环境变量组之前，使用与 P7.5 完全相同的 profiler 配置（Level1 + PipeUtilization）、主 rank、warmup、active/denoise steps 与输入规格采集 `<out_dir>/prof/baseline/`，写入 `manifest.json`（命令、步数、版本、模型配置），采集时 `NPU_TUNE_PROBE=0`。该产物只用于 P7.5 同口径对照，不作为性能数字。

## Available Scripts

| Script | Purpose | Arguments |
|---|---|---|
| `scripts/check_cards.py` | 测试前检查目标 NPU 卡是否空闲（进程表 + 利用率） | `--devices <ids>`, `--wait <sec>`, `--json <out>` |
| `scripts/stage_timer.py` | 可开关同步分段计时器（`NPU_TUNE_PROBE=1` 启用） | Python 模块导入 `StageTimer`，或直接执行自检 |
| `scripts/baseline_stats.py` | 计算 3 次基线中位数与抖动，返回门禁退出码 | `--baseline <json>` 或 `--values <v1 v2 v3>`, `--threshold 10`, `--json-out <out>` |

调用示例（`run_script` 或终端执行）：
```bash
# run_script("scripts/check_cards.py", "--devices 0,1")
python scripts/check_cards.py --devices 0,1

# run_script("scripts/baseline_stats.py", "--baseline <out_dir>/baseline.json --json-out <out_dir>/artifacts/baseline_stats.json")
python scripts/baseline_stats.py --baseline <out_dir>/baseline.json --json-out <out_dir>/artifacts/baseline_stats.json
```

## Examples

### Example：独立完成性能拆解与基线测量
```bash
# 1. 确认 0 号卡空闲
python scripts/check_cards.py --devices 0
# 2. 开启打点跑 3 次独立推理并保存 baseline.json
NPU_TUNE_PROBE=1 bash /path/to/repo/run_infer.sh
# 3. 校验 3 轮抖动 <= 10%
python scripts/baseline_stats.py --baseline /path/to/repo/perf_reports/20261130/baseline.json
```

## Prerequisites

- 可用的 Ascend NPU 环境（`npu-smi`、`torch`、`torch_npu`）且目标模型已在 NPU 上跑通。

## Limitations

- 开启打点同步会引入轻微测量开销，最终无打点权威耗时需在关闭 `NPU_TUNE_PROBE` 后复核；
- 不负责深入算子级 profiling（请使用 `npu-profiling`）或代码优化（请使用 `npu-op-optimize`）。

## Troubleshooting

| Error / 现象 | Cause | Solution |
|---|---|---|
| 3 轮抖动 > 10%，`baseline_stats.py` 退出码为 1 | 其他进程抢卡、首次编译冷启动或电源降频 | 用 `check_cards.py` 排查进程，排除冷启动轮次后重测 |
| 某阶段耗时接近 0 ms，最后一段异常大 | 计时边界缺少 `synchronize()`，测到异步下发时间 | 统一使用 `scripts/stage_timer.py` 的同步上下文管理器 |
| `check_cards.py` 报卡被占用但 HBM 很低 | 卡上有常驻进程或上下文占用 | 等待释放或切换至完全空闲的逻辑卡号 |
