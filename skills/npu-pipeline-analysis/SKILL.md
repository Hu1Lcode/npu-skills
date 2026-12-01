---
name: npu-pipeline-analysis
description: >-
  Use when analyzing Ascend NPU model call chains, locating DiT/VAE/WM pipeline
  and operator definitions, or planning stage timing probes from a launch script.
metadata:
  author: Hu1Lcode
  tags:
    - ascend-npu
    - pipeline-analysis
    - dit
    - world-model
    - static-analysis
---

# NPU Pipeline Analysis（调用链拆解与模型定义映射）

## Purpose

从启动脚本出发，对 Ascend NPU 上的 DiT 类生成模型或 cosmos 类 World Model（推理或训练）进行纯静态代码拆解：理清入口 → Pipeline → 各模型组件 → 关键算子实现位置（`file:line`），绘制 Mermaid 执行流程图，并标注后续性能打点位（`T1`、`T2`…）。

本技能可**独立运行**（无需 NPU 硬件即可完成静态代码分析），也可作为 `npu-model-tuning` SOP 的 P1 阶段，为 `npu-baseline-benchmark` 和 `npu-op-optimize` 提供结构化输入。

## Input / Output Contract

### Required Inputs
- **代码目录**：目标模型项目根目录。
- **启动脚本或启动命令**：`.sh` 脚本或完整 `python` / `torchrun` 命令（禁止脱离启动方式凭目录猜测主流程）。

### Optional Inputs
- `<out_dir>/artifacts/model_info.json`（若上游已采集模型信息，直接复用其中的模型名与输入规格）。

- `<out_dir>/agent/experience_recall.json` 或 `$NPU_TUNE_EXPERIENCE_DIR`（可选，独立调用时由 Step 0 召回 `code` 类读码经验）。

### Standardized Outputs
- `<out_dir>/pipeline_breakdown.md`（默认 `<out_dir>` 为 `<repo>/perf_reports/<YYYYMMDD>`），必须包含：
  1. 启动入口解析（环境变量、启动命令、实际入口 Python 文件与关键参数）；
  2. 推理/训练判定与阶段切分表（阶段名、`file:line`、输入输出、涉及模块）；
  3. **模型定义与调用映射表**（组件 → 模型类 → 定义 `file:line` → 构造点 → pipeline 调用点 → `forward` 入口 → 关键算子位置：Attention / Norm / RoPE / FFN / VAE 等）；
  4. **Mermaid 流程图**及建议打点位（`T1`、`T2`…）。

## Instructions

深入规则与拆解模板请先阅读 `references/pipeline-analysis.md`。

0. **Recall prior experience（Step 0 · 经验召回）**：若上游已生成 `<out_dir>/agent/experience_recall.json` 则直接复用；独立调用时，优先检索 `$NPU_TUNE_EXPERIENCE_DIR` 或同级 `<skills_root>/npu-model-tuning/assets/experience/`（执行 `python <skills_root>/npu-model-tuning/scripts/experience.py search --category code --query "<框架/模型名>"`），重点参考框架入口与调用链读取经验；未找到经验库则跳过不阻塞。命中条目仅作线索，须以源码实证为准。
1. **解析启动脚本**：提取环境变量、`python -m` / `torchrun` 入口脚本、核心参数（分辨率、步数、batch、并行配置等）。
2. **定位主 Pipeline**：
   - 推理：定位 `DiffusionPipeline` / `WanPipeline` / 自研 Pipeline 的 `__call__`、`forward` 或 `generate`；
   - 训练：定位训练循环与 `train_step` / 单步函数。
3. **追踪组件调用顺序**：按实际执行顺序列出 `text_encoder`、`image_encoder`、`DiT`、`VAE`、条件编码器等，记录每个组件的加载/构造点与调用点 `file:line`。
4. **下钻模型定义与关键算子**：
   - 进入各组件类定义与 `forward`，定位 Attention、RMSNorm/LayerNorm、RoPE、FFN/激活、Add+Norm、VAE 卷积/逐元素等热点算子实现；
   - 若组件来自外部三方包且当前环境无源码，如实标注 `external:<package>` 及版本号，禁止编造 `file:line`。
5. **切分可观测阶段并标注打点位**：
   - 扩散推理默认阶段：`prompt_encode`、`image_encode`（如有）、`dit_denoise`（含 DiT 单步循环边界）、`vae_decode`（可选 `preprocess`、`postprocess`）；
   - 训练默认阶段：`dataloader`（含 H2D）、`forward`、`backward`、`optimizer`、`zero_grad`（多卡标注 HCCL 通信段）。
6. **输出文档与自检**：写入 `<out_dir>/pipeline_breakdown.md`，确认每个阶段与关键算子均有真实 `file:line` 或 `external:<package>`。

## Examples

### Example 1：仅做调用链与结构拆解（静态分析）
```text
用户：帮我拆解 /home/user/Wan2.2 的推理调用链，启动脚本是 /path/to/repo/scripts/infer.sh，画出 Mermaid 图并标出打点位置。
产出：<repo>/perf_reports/<YYYYMMDD>/<out_dir>/pipeline_breakdown.md
```

### Example 2：与性能拆解串联（不做 profiling 与调优）
```text
步骤 1：运行 npu-pipeline-analysis 生成 <out_dir>/pipeline_breakdown.md
步骤 2：将 <out_dir>/pipeline_breakdown.md 传给 npu-baseline-benchmark 完成分段打点与 3 次基线测量
```

## Prerequisites

- 仅需可读的目标模型代码目录与启动脚本；**无需 NPU 设备、无需执行模型推理/训练**。

## Limitations

- 不覆盖 VLA / 机器人策略模型；
- 动态反射、注册表或编译期生成代码若无法静态确定，需在映射表中注明动态入口，必要时结合运行时日志确认。

## Troubleshooting

| Error / 现象 | Cause | Solution |
|---|---|---|
| 找不到主入口文件 | 用户只提供代码目录，未给启动脚本 | 先向用户索要启动脚本或完整命令，不猜测入口 |
| 模型类定义在 `site-packages` 中 | 依赖 `diffusers` / `transformers` 等外部包 | 记录包名与版本并标 `external:<package>`，不编造行号 |
| 训练 step 内含多个子模型 | World Model / 扩散训练在 step 内执行 encoder/VAE | 按实际调用链在 `forward` 内继续拆分子阶段 |
