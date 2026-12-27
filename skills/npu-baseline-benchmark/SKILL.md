---
name: npu-baseline-benchmark
description: >-
  Use when measuring an uninstrumented Ascend NPU baseline (inference 1 warmup
  + 3 runs; training 20 steps, last 10) and probing pipeline stages.
metadata:
  author: Hu1Lcode
  tags:
    - ascend-npu
    - benchmark
    - baseline
    - instrumentation
    - stage-timing
---

# NPU Baseline Benchmark（无打点基线与 Pipeline 分段拆解）

## Purpose

分两步建立可信的性能零点：

1. **无打点基线（权威数字）**：先不插入任何分段打点，按原始启动方式测量当前性能。
   - **推理**：warmup 1 次，随后连续推理 3 次；把 3 次完整推理耗时全部列出，取**平均值**作为基线。3 次抖动（`(max - min) / mean × 100%`，默认阈值 `5%`）超限时明确判定“该性能不能作为基线”，排查后重测。
   - **训练**：运行 1 个 **20-step** 训练任务，前 **10 step** 作为 warmup，后 **10 step** 逐 step 列出耗时，取**平均值**作为单步（`s/step`）性能基线。
2. **打点拆解（解释性数据）**：在 `pipeline_breakdown.md` 拆出的调用链与 `T1`/`T2`… 打点位上注入可开关同步计时器，对基线性能做阶段拆解，**重点覆盖 pipeline 各阶段**。阶段最小粒度为**模型组件维度**：推理为 `preprocess` / `prompt_encode`（text encoder）/ `image_encode`（如有）/ `dit_denoise`（DiT）/ `vae_decode`（VAE）/ `postprocess`；训练为 `dataloader` / `forward` / `backward` / `optimizer` / `scheduler` / `zero_grad`，若 `preprocess` / `postprocess` / `save_io` 在 step 内且被 `s_per_step` 覆盖则作为可选一级阶段单列，`forward` 内拆到 text_encode / VAE / DiT / loss 等组件级。**不再向组件内部（DiT 的 attention / FFN / block、VAE 内部层）继续拆**。打点会引入同步开销，阶段拆解只用于解释基线构成，不能替代无打点基线数字。

本技能可**独立运行**（只做无打点基线或“调用链 → 基线 → 分段拆解”组合），也可作为 `npu-model-tuning` SOP 的 P2 阶段。

## 适用场景与路由

符合以下任一任务意图时直接调用本技能：

- “采当前基线”“跑 3 次看平均耗时和抖动”；
- “跑 20 step 训练看后 10 步单步时间”；
- “按 pipeline_breakdown.md 打点拆解基线性能”。

如果用户要的是端到端性能调优（环境建档 → 优化 → 精度验收 → 最终报告），应调用 `npu-model-tuning`；本技能由总控在 P2 阶段委派。

## Input / Output Contract

统一输入定义见 [docs/task-input-contract.md](../../docs/task-input-contract.md)。独立调用时先运行 `python <skills_root>/npu-model-tuning/scripts/check_task_inputs.py --task baseline_benchmark --mode <mode> --repo <repo> --entry <entry> --devices <devices> --metric <metric> --out-dir <out_dir>`；缺失必填项时按 `<out_dir>/agent/input_request.md` 询问用户，禁止猜测。

### Required Inputs

- **L1**：`task=baseline_benchmark`、`mode`、`out_dir`（需用户确认）；
- **L2**：代码目录、启动脚本/命令（明确推理或训练）、目标 NPU 卡号（用于测试前空闲校验）；
- **L3**：`metric`（推理为 `e2e_ms`，训练为 `s_per_step`；须与用户确认）。

### Optional Inputs

- `<out_dir>/pipeline_breakdown.md`：**打点拆解阶段强烈建议提供**；直接复用其中第 2 节阶段表与第 4 节 `T1`/`T2`… 打点位。若不存在，先快速定位主循环与核心阶段边界，并在 `baseline_report.md` 标注“未基于正式调用链报告”；
- `<out_dir>/agent/experience_recall.json`：Step 0 / R2 强制召回的 `roofline_profiling` 类选卡、冷启动与基线计时经验（无命中为空数组 `[]`）。

### Standardized Outputs

- `<out_dir>/baseline.json`：**机器可读基线**，包含无打点基线的逐次原始值 / 逐 step 原始值、平均值、抖动判定，以及打点阶段的 `stage_breakdown`（阶段粒度到模型组件维度：推理含前处理 / text encoder / DiT / VAE / 后处理；训练含 dataloader / forward / backward / optimizer / scheduler / zero_grad，以及被 `s_per_step` 覆盖的可选 preprocess / postprocess / save_io，且 `forward` 包含 text_encode / VAE / DiT / loss 等组件子阶段）；
- `<out_dir>/baseline_report.md`：**阶段可读分析报告**，必须逐项列出推理 3 次耗时（含 warmup 单独标注）或训练后 10 步逐 step 耗时，给出平均值与抖动结论，并附各 pipeline 阶段耗时/占比与解释性说明；
- `<out_dir>/artifacts/baseline_stats.json`：`baseline_stats.py` 的平均值与抖动校验结果；
- `<out_dir>/artifacts/probes.patch`：默认关闭（`NPU_TUNE_PROBE=1` 开启）的分段打点补丁；
- `<out_dir>/artifacts/stages.instrumented.json`：打点阶段 `StageTimer` 原始 records 与 summary；
- `<out_dir>/prof/baseline/` 与 `<out_dir>/prof/baseline/manifest.json`：P7.5 最终对照用的基线 Profiling（SOP 模式下必须采集；仅作机制证据，不作性能数字）；
- `<out_dir>/agent/result_summary.md`：R4 统一结果摘要（模板见 `<skills_root>/npu-model-tuning/assets/result-summary-template.md`）；
- `<out_dir>/agent/experience_candidates.json`、`<out_dir>/agent/experience_harvest.json`：R5 经验回收候选与沉淀结果（无经验时候选为 `[]`）。

## Instructions

详细计时口径、无打点/打点两阶段流程与 `baseline.json` 结构请先阅读 `references/instrumentation.md`。

0. **Recall prior experience（Step 0 · 经验召回，强制）**：在任何业务动作之前运行
   `python <skills_root>/npu-model-tuning/scripts/route_task.py --task baseline_benchmark --out-dir <out_dir> --query "<模型/打点/抖动>"`。
   该脚本读取 `agent/input_check.json`，按 task 映射召回 `roofline_profiling` 域设备抢卡、冷启动与同步计时经验，写入 `<out_dir>/agent/experience_recall.json` 与 `agent/route.json`；上游已有召回结果时复用（`--force-recall` 可刷新）。无命中时写入空数组 `[]` 并标记 `no_match`，**不得跳过**。命中条目仅作候选假设，须以实测证据为准。
1. **Verify idle NPU cards（卡空闲门禁）**：运行 `<skills_root>/npu-model-tuning/scripts/check_cards.py` 确认目标 NPU 卡无其他进程占用（不能只看 HBM 显存）。
2. **Measure the uninstrumented baseline（无打点基线）**：
   - 确认本阶段**不启用任何 StageTimer/profiler**：不应用 `probes.patch`，`NPU_TUNE_PROBE=0`；避免在模型内部逐阶段 `synchronize()`。
   - **推理**：先跑 **1 次完整 warmup**（不计入基线），随后用完全相同的启动脚本 / 输入 / seed / dtype / 环境连续跑 **3 次**完整推理；从启动脚本日志或外层总计时器记录每次 E2E 毫秒值，3 次全部写入 `baseline.json` 的 `runs[]`。
   - **训练**：启动 1 个限制为 **20 step** 的训练任务（不改 batch、优化器、并行策略），前 **10 step** 为 warmup 不统计；从训练框架日志 / metrics 中取后 **10 step** 的逐 step 耗时（ms），全部写入 `baseline.json` 的 `step_times[]`。若框架不打印逐 step 时间，使用不插入模型内部阶段同步的外层 step 计时。
   - 推理平均值 = 3 次 E2E 的算术平均；训练平均值 = 后 10 step 耗时的算术平均（换算为 `s/step`）。
3. **Validate jitter（抖动有效性校验）**：运行
   `python scripts/baseline_stats.py --baseline <out_dir>/baseline.json --json-out <out_dir>/artifacts/baseline_stats.json`。
   推理抖动 `(max - min) / mean × 100% <= 5%` 才有效（同时输出 `cv_pct` 与 `noise_floor_pct` 供 P4/P5 显著性对照）；超限时必须在报告与结论中明确写出“**该性能不能作为基线**”，排查抢卡、降频、冷启动、数据缓存与随机性后重测，不得进入优化对比。训练同时记录后 10 步的抖动作为稳定性参考。
4. **Instrument and decompose（按调用链打点拆解）**：
   - 读取 `<out_dir>/pipeline_breakdown.md` 的阶段表与 `T1`/`T2`… 打点位；按 `references/instrumentation.md` 用 `scripts/stage_timer.py` 的 `StageTimer` 注入可开关打点，打点改动单独导出为 `<out_dir>/artifacts/probes.patch`，默认关闭；
   - 在**与无打点基线完全相同的配置**下以 `NPU_TUNE_PROBE=1` 运行一轮（推理可为 1 次完整流程；训练为 20 step、后 10 step 统计），产出 `<out_dir>/artifacts/stages.instrumented.json`；
   - **推理重点拆 pipeline 阶段（模型组件维度）**：`preprocess`（前处理，如计入 E2E）、`prompt_encode`（text encoder）、`image_encode`（VAE encoder，如有）、`dit_denoise`（DiT 去噪循环总时间）、`vae_decode`（VAE decoder）、`postprocess`（后处理，如计入 E2E）；扩散模型可额外记录 `dit_step` 单步作为 `dit_denoise` 子项（前 5 个 denoise step 预热后统计）。不再拆组件内部；
   - **训练重点拆单步内的 pipeline**：一级阶段为 `dataloader`（含数据加载/前处理/H2D，若前处理独立可单列 `preprocess`）、`forward`、`backward`、`optimizer`、`scheduler`（学习率调度等，如框架在 step 内执行）、`zero_grad`；若后处理或视频/图像落盘在 step 内且被 `s_per_step` 覆盖，再单列 `postprocess` / `save_io`，否则不计入；**`forward` 不能只报总数**，必须拆出模型组件子阶段：`forward.text_encode`（text encoder）、`forward.vae_encode` / `forward.vae_decode`（VAE，按实际调用链取用）、`forward.dit`（DiT/transformer）、`forward.loss`（如单独计算）；这些组件耗时是训练侧的主要优化依据，报告中必须给出各自平均耗时与占 `forward` 的比例。**模型组件即最小粒度，不再向组件内部（DiT 的 attention / FFN / block、VAE 内部层）继续拆**；若有独立的音频/视觉等条件编码器，按模型组件继续列出；
   - 将阶段均值与占比写入 `baseline.json` 的 `stage_breakdown`；阶段耗时之和与无打点 E2E 不一致是正常的（同步开销、异步流水被打断），报告中必须说明。
5. **Export results and restore code（输出并还原打点）**：完成 `baseline.json` 与 `<out_dir>/baseline_report.md`（无打点表格在前、阶段拆解在后），测完还原工作区中的 probe 改动，保留 `probes.patch`。
6. **Capture baseline profiling for P7.5 and P3/P4（基线 Profiling，SOP 模式必须）**：在 P5 Warm-start / 环境变量组之前，使用与 P7.5 完全相同的 profiler 配置（Level1 + PipeUtilization）、主 rank、warmup、active/denoise steps 与输入规格采集 `<out_dir>/prof/baseline/`，写入 `manifest.json`（命令、步数、版本、模型配置），采集时 `NPU_TUNE_PROBE=0`。该产物同时用于 P3 `T_emp` 下界、P4 profiling 分析与 P7.5 同口径对照；它是唯一标准 profiling 采集点，P4 不得默认重采，不作为性能数字。
7. **Summarize（R4 结果摘要）**：写 `<out_dir>/agent/result_summary.md`（模板见 `<skills_root>/npu-model-tuning/assets/result-summary-template.md`），汇总基线均值/抖动判定、阶段拆解要点、经验使用情况与输出件路径。
8. **Harvest experience（R5 经验回收）**：复盘本次执行，把可复用的设备/计时/抖动处理经验写入 `<out_dir>/agent/experience_candidates.json`；无经验时写 `[]`。运行 `python <skills_root>/npu-model-tuning/scripts/harvest_experience.py --out-dir <out_dir>`，生成 `<out_dir>/agent/experience_harvest.json`（`updated` / `partial` / `no_update`；`rejected` 必须修正后重跑），并把结果补进 `agent/result_summary.md` 第 6 节，不得跳过。

## Available Scripts

| Script | Purpose | Arguments |
|---|---|---|
| `<skills_root>/npu-model-tuning/scripts/check_cards.py` | 测试前检查目标 NPU 卡是否空闲（进程表 + 利用率） | `--devices <ids>`, `--wait <sec>`, `--json <out>` |
| `scripts/stage_timer.py` | 可开关同步分段计时器（`NPU_TUNE_PROBE=1` 启用），仅用于打点拆解阶段 | Python 模块导入 `StageTimer`，或直接执行自检 |
| `scripts/baseline_stats.py` | 读取无打点基线，计算平均值与抖动并返回门禁退出码 | `--baseline <json>` 或 `--values <v...>`, `--threshold 5`, `--json-out <out>` |
| `<skills_root>/npu-model-tuning/scripts/route_task.py` | Step 0：读取 `input_check.json` 并强制召回任务相关经验 | `--task baseline_benchmark`, `--out-dir <dir>`, `--query`, `--force-recall` |
| `<skills_root>/npu-model-tuning/scripts/harvest_experience.py` | R5：读取经验候选，去重后沉淀并生成 `experience_harvest.json` | `--out-dir <dir>`, `--candidates <json>`, `--store <dir>` |

调用示例（`run_script` 或终端执行）：
```bash
# run_script("<skills_root>/npu-model-tuning/scripts/check_cards.py", "--devices 0,1")
python <skills_root>/npu-model-tuning/scripts/check_cards.py --devices 0,1

# run_script("scripts/baseline_stats.py", "--baseline <out_dir>/baseline.json --json-out <out_dir>/artifacts/baseline_stats.json")
python scripts/baseline_stats.py --baseline <out_dir>/baseline.json --json-out <out_dir>/artifacts/baseline_stats.json
```

## Examples

### Example 1：推理无打点基线 + pipeline 阶段拆解

```text
1. check_cards.py --devices 0
2. 不应用 probes：先跑 1 次 warmup，再连续跑 3 次完整推理，记录 3 个 e2e_ms
3. 填写 <out_dir>/baseline.json（protocol.probe_enabled=false，runs 3 项）
4. baseline_stats.py --baseline <out_dir>/baseline.json：平均值与抖动 ≤ 5% 才算有效
5. 应用 artifacts/probes.patch，NPU_TUNE_PROBE=1 再跑 1 次，按 pipeline_breakdown.md 的 Tn 采集各阶段
6. 将 stage_breakdown 写入 baseline.json，生成 baseline_report.md，还原源码
```

### Example 2：训练 20-step 单步基线

```text
1. 用原始启动脚本限制 max_steps=20，前 10 step warmup
2. 从训练日志提取 step 11–20 的逐 step 耗时，写入 step_times[]
3. baseline_stats.py 取后 10 步平均值作为 s/step 基线，并记录抖动
4. 应用 probes.patch，NPU_TUNE_PROBE=1 重跑 20 step，拆 dataloader / forward / backward / optimizer / scheduler / zero_grad（以及被 `s_per_step` 覆盖的可选 preprocess / postprocess / save_io），并把 forward 拆成 text_encode / vae_encode / dit / loss 等模型组件子阶段（到此为止，不拆组件内部）
```

## Prerequisites

- 可用的 Ascend NPU 环境（`npu-smi`、`torch`、`torch_npu`）且目标模型已在 NPU 上跑通；
- 打点拆解阶段需要可读的 `pipeline_breakdown.md`（或已知的主循环与阶段边界）。

## Limitations

- 无打点基线阶段禁止应用分段打点；`StageTimer` 的同步会改变异步流水行为，只能用于第 4 步的解释性拆解；
- 训练后 10 步若含梯度累积 / DDP 通信，逐 step 时间会自然波动，报告中必须注明；
- 阶段拆解止于模型组件维度，不负责组件内部子层/算子级 profiling（请使用 `npu-profiling`）或代码优化（请使用 `npu-op-optimize`）。

## Troubleshooting

| Error / 现象 | Cause | Solution |
|---|---|---|
| 3 次推理抖动 > 5%，`baseline_stats.py` 退出码为 1 | 其他进程抢卡、首次编译冷启动、电源降频或输入不一致 | 用 `check_cards.py` 排查；确认 warmup 已单独执行且 3 次配置一致后重测；仍超限则明确该结果不能作为基线 |
| 训练拿不到后 10 步逐 step 时间 | 启动脚本只打印总耗时或未开 step 日志 | 使用训练框架自带 `s/step` / `iter_time` 日志；没有日志时用外层 step 计时，不要在基线阶段逐阶段同步打点 |
| 各阶段耗时之和明显大于无打点 E2E | 打点同步打断异步流水，属于测量开销 | 以无打点 E2E 平均值为权威基线；阶段拆解只用于占比与瓶颈解释，并在报告注明 |
| `check_cards.py` 报卡被占用但 HBM 很低 | 卡上有常驻进程或上下文占用 | 等待释放或切换至完全空闲的逻辑卡号 |
