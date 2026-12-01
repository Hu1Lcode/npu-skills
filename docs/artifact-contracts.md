# Artifact Contracts（阶段产物契约）

所有子 Skill 与总控 SOP（`npu-model-tuning`）统一通过目标模型代码目录下的 `perf_reports/<YYYYMMDD>/`（以下简称 `<out_dir>`，支持用户通过参数覆盖）交换标准化产物。每个子 Skill 均支持**单点独立运行**与**SOP 串联运行**。

## 1. 统一目录布局

```text
<out_dir>/                           # 默认: <repo>/perf_reports/<YYYYMMDD>/
├── artifacts/
│   ├── env_info.json                # [SOP P0] 硬件/CANN/驱动/torch_npu/git 自检
│   ├── model_info.json              # [SOP P0] 模型类型、结构、参数量、输入规格
│   ├── probes.patch                 # [npu-baseline-benchmark] 可开关分段打点补丁
│   ├── baseline_stats.json          # [npu-baseline-benchmark] 3 次基线抖动校验
│   ├── npu_smi.csv                  # [npu-profiling] npu-smi 遥测采样
│   ├── fusion_ops.json              # [npu-op-optimize] 本机可用 npu_* 算子清单
│   ├── env.applied.sh               # [npu-op-optimize] 已固化环境变量脚本
│   ├── optimization_candidates.json # [npu-op-optimize] 优化候选清单（non_invasive / invasive_pending_decision）
│   ├── precision/                   # [npu-precision-compare] 精度对比报告与逐层 dump
│   ├── profile_compare.json         # [npu-profiling P7.5] baseline vs final profile 结构化对比
│   ├── tests/<opt_id>/result.json   # [SOP/测试] 单点成对测试结果
│   └── backups/                     # [SOP P6] 非 git 仓库文件级备份
├── env_intake_report.md             # [SOP P0] 环境/卡状态/模型信息/口径/召回经验可读摘要
├── pipeline_breakdown.md            # [npu-pipeline-analysis] 调用链、模型映射、打点位
├── baseline.json                    # [npu-baseline-benchmark] 分段基线数据（机器可读）
├── baseline_report.md               # [npu-baseline-benchmark] 3次基线、抖动与阶段拆解分析报告
├── prof/
│   ├── baseline/                    # [npu-baseline-benchmark P2] P7.5 对照基线 Profiling（含 manifest.json）
│   ├── warmstart/                   # [npu-profiling P3/P4] 可选，含 P3 优化，不能当原始基线
│   └── final/                       # [npu-profiling P7.5] 最终全栈 Profiling（含 manifest.json）
├── profiling_analysis.md            # [npu-profiling] 瓶颈分型、热点算子与优化方向
├── final_profiling_analysis.md      # [npu-profiling P7.5] baseline vs final 瓶颈迁移分析
├── optimization_ledger.md           # [npu-op-optimize / SOP] 优化实验台账
├── optimization_verification.md     # [SOP P7.5] 优化点生效矩阵（verified/mechanism_verified/time_only/failed）
├── invasive_candidates.md           # [npu-op-optimize] 侵入性候选清单（按预期收益降序）
├── precision_report.md              # [npu-precision-compare] 精度对比结论与逐层定位可读报告
├── stack_verification.md            # [SOP P7] Patch 栈集成验证与全栈复测可读报告
├── patches/                         # [SOP P7/P8] 001-*.patch、all.patch、index.json、stack_verify.json
├── agent/                           # [SOP] plan.md、state.json、experience_recall.json
├── final_summary.json               # [SOP P8] 机器可读汇总（与 final_report.md 数字一致）
└── final_report.md                  # [SOP P8] 固定 8 节交付报告
```

## 2. 子 Skill 衔接矩阵

| 子 Skill | 最小必需输入（单点可用） | 可选上游输入（存在则自动复用） | 标准产出 |
|---|---|---|---|
| `npu-pipeline-analysis` | 代码目录 + 启动脚本 | `<out_dir>/artifacts/model_info.json` | `<out_dir>/pipeline_breakdown.md` |
| `npu-baseline-benchmark` | 代码目录 + 启动脚本 | `<out_dir>/pipeline_breakdown.md` | `<out_dir>/baseline_report.md`、`<out_dir>/baseline.json`、`<out_dir>/artifacts/probes.patch`、`<out_dir>/artifacts/baseline_stats.json`；SOP 模式下另产出 `<out_dir>/prof/baseline/` + `manifest.json` |
| `npu-profiling` | 已有 `prof/` 目录 **或**（代码目录 + 启动脚本） | `<out_dir>/baseline.json`、`<out_dir>/pipeline_breakdown.md`、`<out_dir>/prof/baseline/` | `<out_dir>/prof/`、`<out_dir>/artifacts/npu_smi.csv`、`<out_dir>/profiling_analysis.md`；P7.5 模式另产出 `<out_dir>/final_profiling_analysis.md`、`<out_dir>/artifacts/profile_compare.json` |
| `npu-op-optimize` | 代码目录 + 启动脚本 | `<out_dir>/profiling_analysis.md`、`<out_dir>/pipeline_breakdown.md`、`<out_dir>/baseline.json` | `<out_dir>/artifacts/fusion_ops.json`、`<out_dir>/artifacts/env.applied.sh`、`<out_dir>/artifacts/optimization_candidates.json`、`<out_dir>/optimization_ledger.md`、`<out_dir>/invasive_candidates.md` |
| `npu-precision-compare` | 参考输出 vs 候选输出（文件/目录）**或** 两组运行命令 | `<out_dir>/pipeline_breakdown.md` | `<out_dir>/precision_report.md`、`<out_dir>/artifacts/precision/precision_report.json`（及可选逐层 dump） |

> **Step 0 经验召回约定**：所有 5 个子 Skill 均支持在执行前通过 Step 0 检索经验库——在 SOP 模式下直接复用 `<out_dir>/agent/experience_recall.json`；独立调用时自动查询 `$NPU_TUNE_EXPERIENCE_DIR` 或同级 `npu-model-tuning/assets/experience/`，未找到则优雅跳过不阻塞。

## 3. 关键 JSON Schema 约定

### `baseline.json`
- **推理模式 (`mode: "inference"`)**：`runs` 数组至少 3 项，每项含 `run`、`e2e_ms`、`dit_step_ms_median`（5 步预热后的 DiT 单步中位数）；顶层含 `denoise_steps`（固定 10 步左右）与各阶段耗时/占比；不报 P50/P99/吞吐。历史字段 `dit_step_ms` 作为 `dit_step_ms_median` 的别名读取（新产物必须写 `dit_step_ms_median`）。
- **训练模式 (`mode: "training"`)**：`runs` 数组至少 3 项，每项含 `run`、`s_per_step`、`p50_s_per_step`、`p99_s_per_step`、`samples_per_s`（均取自完整训练日志）；`stages` 为单步内阶段拆解；不报 E2E。
- **有效性门禁**：3 轮抖动 `(max - min) / median * 100% <= 10%`（`baseline_stats.py` 退出码 0 表示全部有效）。

### `precision_report.json`
- 主判据：`cosine >= 0.999`（`pass: true/false`；`cosine` 在参考/候选全零时为 `null`，须人工确认口径）。
- 辅助指标：`max_abs_diff`、`mean_abs_diff`、`rmse`、`rel_l2`；图像/视频另含 `psnr`、`ssim`。
- 必备字段：`type`（tensor/image/video）、`shape`、`element_count`、`cosine_defined`。

### `profile_compare.json`
- `baseline` / `final`：各自包含 `dir` 与可用的 `step_trace_time`、`kernel_details`、`op_statistics`（或回退的 `op_summary`）汇总；
- `delta`：`computing_pct` / `communication_pct` / `free_pct` 的 final−baseline 差值（两份均有时才出现）；
- `task_type_share_pct`：`{baseline: {task: pct}, final: {task: pct}}`；
- `new_top_kernels` / `missing_top_kernels` / `new_top_ops` / `missing_top_ops`：元素含 `name`、`total_us`、`share_pct`（算子另含 `count`）。

### `manifest.json`（每份 `prof/{baseline,final}/`）
- 必备字段：`purpose`（baseline/final）、`command`、`env`、`warmup`、`active`/`denoise_steps`、`profiler_config`（Level1 + PipeUtilization）、`versions`、`model`、`rank`、`input_spec`、`timestamp`。
- `prof/baseline/manifest.json` 与 `prof/final/manifest.json` 的 profiler 配置、rank、warmup、active/denoise steps、输入规格必须一致，否则 `profile_compare.json` 只能作趋势参考。

### `stack_verify.json`
- 必备字段：`repo`、`base`、`patches`（数组，元素含 `patch`、`applied`、`error`）、`command`、`command_returncode`、`ok`。
- 可选字段：`commands`（数组，元素含 `name`、`command`、`returncode`、`ok`、`skipped`），用于 smoke/full 两条命令的逐条结果；`command`/`command_returncode` 保留兼容。

### `patches/index.json`
- 数组；每个元素含 `number`（整数或 `"all"`）、`commit`、`subject`、`patch`（相对 `patches/` 的文件名）；`probe_free` 为可选的打点检查标记。

### `optimization_candidates.json`
- 顶层：`mode`（inference/training）、`items`（数组）。
- 每项必备：`id`、`category`（`non_invasive` / `invasive_pending_decision`）、`priority_rank`（唯一，按预期收益升序）、`name`、`why`、`change`、`expected_gain`、`expected_gain_basis`、`change_scope`、`rollback`；`intrusion`（none/low/medium/high）。
- `non_invasive` 项必须附 `experiment_spec`（patch、command、protocol、repeats、jitter_threshold_pct、precision_threshold）；来自经验的项填 `experience_id`。

### `final_summary.json`
- 必备字段：`schema_version`、`model`、`mode`、`baseline`、`final`、`precision`、`p7_5`、`patches`、`conclusion`、`generated_at`。
- `baseline`/`final` 使用与 `baseline.json` 相同的推理或训练口径；`p7_5` 含 `manifest_match` 与四态计数；数字必须与 `final_report.md` 第 7/8 节一致。
- 模板：`skills/npu-model-tuning/assets/final-summary-template.json`。

### `optimization_verification.md`
- 每个已采纳优化点一行，状态仅允许 `verified` / `mechanism_verified` / `time_only` / `failed`；`failed` **阻断 P8**，必须回查或回滚；`time_only` 必须附 P7 同卡成对性能证据（`result.json` 或报告中注明）。
- `validate_artifacts.py --stage P7.5` 会解析状态列并阻断 `failed`/缺少 `time_only` 证据的矩阵。

### `agent/state.json`
- 由 `sop_state.py init` 初始化；必备字段：`schema_version`、`goal`、`protocol`、`repo`、`out_dir`、`phase`、`status`、`created_at`、`updated_at`、`history`。
- 阶段只允许 `P0`–`P8`；schema 见 `skills/npu-model-tuning/assets/state.schema.json`。

## 4. 每阶段可读 Markdown 交付清单

每个阶段（含独立调用子 Skill）结束后均须输出一份面向人工审阅的 Markdown 文档（JSON 产物供脚本/下游解析，MD 产物供人工分析与阶段决策）：

| 阶段 | 负责 Skill | 人类可读 MD 报告 | 核心阅读内容 |
| --- | --- | --- | --- |
| P0 接入建档 | `npu-model-tuning` | `<out_dir>/env_intake_report.md` | 硬件/CANN/torch_npu 环境、卡状态、模型信息、smoke/full 口径、召回经验摘要 |
| P1 调用链拆解 | `npu-pipeline-analysis` | `<out_dir>/pipeline_breakdown.md` | 启动参数解析、模型定义与算子 `file:line` 映射表、Mermaid 流程图、打点位 |
| P2 基线拆解 | `npu-baseline-benchmark` | `<out_dir>/baseline_report.md` | 3 次任务耗时与抖动校验、各阶段耗时/占比表、DiT 单步或训练步时拆解结论 |
| P4 Profiling 诊断 | `npu-profiling` | `<out_dir>/profiling_analysis.md` | Computing/Communication/Free 分型、Task Type 占比、Top-N 热点与候选优化方向 |
| P3+P5 优化迭代 | `npu-op-optimize` | `<out_dir>/optimization_ledger.md` + `invasive_candidates.md` + `artifacts/optimization_candidates.json` | 逐点实验台账（收益/精度/状态）、按预期收益降序的侵入性优化决策清单，以及供 P7.5 复核的机器可读候选清单 |
| P7 精度对齐 | `npu-precision-compare` | `<out_dir>/precision_report.md` | PASS/FAIL 结论、cosine/误差/PSNR/SSIM 对比表、异常层逐层排查轨迹 |
| P7 全栈集成 | `npu-model-tuning` | `<out_dir>/stack_verification.md` | 逐个 patch 应用结果、全栈复测对比表、最终精度与开关关闭回归结论 |
| P7.5 最终复核 | `npu-model-tuning` + `npu-profiling` | `<out_dir>/final_profiling_analysis.md` + `<out_dir>/optimization_verification.md` | baseline→final 瓶颈迁移、逐优化点生效证据与 `failed`/`time_only` 处置结论 |
| P8 最终交付 | `npu-model-tuning` | `<out_dir>/final_report.md` + `<out_dir>/final_summary.json` | 固定 8 节正式交付报告、机器可读汇总（数字与报告第 7/8 节一致）与复现/回退指南 |
