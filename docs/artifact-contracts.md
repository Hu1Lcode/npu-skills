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
│   ├── precision/                   # [npu-precision-compare] 精度对比报告与逐层 dump
│   ├── tests/<opt_id>/result.json   # [SOP/测试] 单点成对测试结果
│   └── backups/                     # [SOP P6] 非 git 仓库文件级备份
├── env_intake_report.md             # [SOP P0] 环境/卡状态/模型信息/口径/召回经验可读摘要
├── pipeline_breakdown.md            # [npu-pipeline-analysis] 调用链、模型映射、打点位
├── baseline.json                    # [npu-baseline-benchmark] 分段基线数据（机器可读）
├── baseline_report.md               # [npu-baseline-benchmark] 3次基线、抖动与阶段拆解分析报告
├── prof/                            # [npu-profiling] torch_npu.profiler 原始产物 + manifest.json
├── profiling_analysis.md            # [npu-profiling] 瓶颈分型、热点算子与优化方向
├── optimization_ledger.md           # [npu-op-optimize / SOP] 优化实验台账
├── invasive_candidates.md           # [npu-op-optimize] 侵入性候选清单（按预期收益降序）
├── precision_report.md              # [npu-precision-compare] 精度对比结论与逐层定位可读报告
├── stack_verification.md            # [SOP P7] Patch 栈集成验证与全栈复测可读报告
├── patches/                         # [SOP P7/P8] 001-*.patch、all.patch、index.json、stack_verify.json
├── agent/                           # [SOP] plan.md、state.json、experience_recall.json
└── final_report.md                  # [SOP P8] 固定 8 节交付报告
```

## 2. 子 Skill 衔接矩阵

| 子 Skill | 最小必需输入（单点可用） | 可选上游输入（存在则自动复用） | 标准产出 |
|---|---|---|---|
| `npu-pipeline-analysis` | 代码目录 + 启动脚本 | `<out_dir>/artifacts/model_info.json` | `<out_dir>/pipeline_breakdown.md` |
| `npu-baseline-benchmark` | 代码目录 + 启动脚本 | `<out_dir>/pipeline_breakdown.md` | `<out_dir>/baseline_report.md`、`<out_dir>/baseline.json`、`<out_dir>/artifacts/probes.patch`、`<out_dir>/artifacts/baseline_stats.json` |
| `npu-profiling` | 已有 `prof/` 目录 **或**（代码目录 + 启动脚本） | `<out_dir>/baseline.json`、`<out_dir>/pipeline_breakdown.md` | `<out_dir>/prof/`、`<out_dir>/artifacts/npu_smi.csv`、`<out_dir>/profiling_analysis.md` |
| `npu-op-optimize` | 代码目录 + 启动脚本 | `<out_dir>/profiling_analysis.md`、`<out_dir>/pipeline_breakdown.md`、`<out_dir>/baseline.json` | `<out_dir>/artifacts/fusion_ops.json`、`<out_dir>/artifacts/env.applied.sh`、`<out_dir>/optimization_ledger.md`、`<out_dir>/invasive_candidates.md` |
| `npu-precision-compare` | 参考输出 vs 候选输出（文件/目录）**或** 两组运行命令 | `<out_dir>/pipeline_breakdown.md` | `<out_dir>/precision_report.md`、`<out_dir>/artifacts/precision/precision_report.json`（及可选逐层 dump） |

> **Step 0 经验召回约定**：所有 5 个子 Skill 均支持在执行前通过 Step 0 检索经验库——在 SOP 模式下直接复用 `<out_dir>/agent/experience_recall.json`；独立调用时自动查询 `$NPU_TUNE_EXPERIENCE_DIR` 或同级 `npu-model-tuning/assets/experience/`，未找到则优雅跳过不阻塞。

## 3. 关键 JSON Schema 约定

### `baseline.json`
- **推理模式 (`mode: "inference"`)**：包含 3 轮 `e2e_ms`、各阶段耗时与占比、`dit_step_ms`（5 步预热后）、`denoise_steps`（固定 10 步左右）；不报 P50/P99/吞吐。
- **训练模式 (`mode: "training"`)**：包含 3 轮日志 `s_per_step`、完整日志 `p50_ms` / `p99_ms` / `throughput`、单步内阶段拆解；不报 E2E。
- **有效性门禁**：3 轮抖动 `(max - min) / median * 100% <= 10%`。

### `precision_report.json`
- 主判据：`cosine >= 0.999`（`pass: true/false`）。
- 辅助指标：`max_abs_diff`、`mean_abs_diff`、`rel_l2`；图像/视频另含 `psnr`、`ssim`。

## 4. 每阶段可读 Markdown 交付清单

每个阶段（含独立调用子 Skill）结束后均须输出一份面向人工审阅的 Markdown 文档（JSON 产物供脚本/下游解析，MD 产物供人工分析与阶段决策）：

| 阶段 | 负责 Skill | 人类可读 MD 报告 | 核心阅读内容 |
| --- | --- | --- | --- |
| P0 接入建档 | `npu-model-tuning` | `<out_dir>/env_intake_report.md` | 硬件/CANN/torch_npu 环境、卡状态、模型信息、smoke/full 口径、召回经验摘要 |
| P1 调用链拆解 | `npu-pipeline-analysis` | `<out_dir>/pipeline_breakdown.md` | 启动参数解析、模型定义与算子 `file:line` 映射表、Mermaid 流程图、打点位 |
| P2 基线拆解 | `npu-baseline-benchmark` | `<out_dir>/baseline_report.md` | 3 次任务耗时与抖动校验、各阶段耗时/占比表、DiT 单步或训练步时拆解结论 |
| P4 Profiling 诊断 | `npu-profiling` | `<out_dir>/profiling_analysis.md` | Computing/Communication/Free 分型、Task Type 占比、Top-N 热点与候选优化方向 |
| P3+P5 优化迭代 | `npu-op-optimize` | `<out_dir>/optimization_ledger.md` + `invasive_candidates.md` | 逐点实验台账（收益/精度/状态）与按预期收益降序的侵入性优化决策清单 |
| P7 精度对齐 | `npu-precision-compare` | `<out_dir>/precision_report.md` | PASS/FAIL 结论、cosine/误差/PSNR/SSIM 对比表、异常层逐层排查轨迹 |
| P7 全栈集成 | `npu-model-tuning` | `<out_dir>/stack_verification.md` | 逐个 patch 应用结果、全栈复测对比表、最终精度与开关关闭回归结论 |
| P8 最终交付 | `npu-model-tuning` | `<out_dir>/final_report.md` | 固定 8 节正式交付报告与复现/回退指南 |
