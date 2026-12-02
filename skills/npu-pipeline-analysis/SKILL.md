---
name: npu-pipeline-analysis
description: >-
  Use when decomposing Ascend NPU model call chains, mapping DiT/VAE/world-model
  pipeline components to file:line, or planning stage probes from a launch script.
metadata:
  author: Hu1Lcode
  tags:
    - ascend-npu
    - pipeline-analysis
    - dit
    - world-model
    - static-analysis
---

# NPU Pipeline Analysis（调用链、Pipeline 与模型结构拆解）

## Purpose

从启动脚本出发，对 Ascend NPU 上的 DiT 类生成模型或 cosmos 类 World Model（推理或训练）进行纯静态代码拆解，最终只交付**一个 Markdown 文档** `<out_dir>/pipeline_breakdown.md`，其中包含三部分内容：

1. **完整调用链**：启动命令 → 入口 → Pipeline → 各模型组件 → 关键算子实现的逐层调用关系（落到 `file:line`）；
2. **Pipeline 拆解**：按执行顺序拆出各阶段、输入/输出、阶段边界与先验热点，并标注后续打点位（`T1`、`T2`…）；
3. **模型结构**：各组件（text_encoder / DiT / VAE / 条件编码器等）的类定义、构造/加载点、pipeline 调用点、forward 入口与关键算子位置。

该文档用于理解框架调用链、快速定位性能优化点，并为 `npu-baseline-benchmark` 的无打点基线与后续分段打点提供依据。本技能可**独立运行**（无需 NPU 硬件即可完成静态代码分析），也可作为 `npu-model-tuning` SOP 的 P1 阶段。

## 适用场景与路由

符合以下任一任务意图时直接调用本技能：

- “拆解调用链”“从启动脚本追到模型实现”“画 Mermaid 调用图”；
- “找出 text_encoder / DiT / VAE 的定义和调用位置”“标注 P1 打点位”；
- 只做静态结构分析，不采 profiling、不改代码、不跑性能。

如果用户要的是**端到端性能调优**（从环境建档到最终报告和 patch），应调用 `npu-model-tuning`；本技能由总控在 P1 阶段自动委派。整仓安装时可直接使用共享的 `npu-model-tuning/scripts/experience.py` 与 `check_task_inputs.py`。

## Input / Output Contract

统一输入定义见 [docs/task-input-contract.md](../../docs/task-input-contract.md)。

### Required Inputs

- **`task`**：固定为 `pipeline_analysis`；
- **`mode`**：`inference` 或 `training`，必须由用户显式提供或确认扫描建议；
- **`out_dir`**：本次输出目录，默认建议 `<repo>/perf_reports/<YYYYMMDD>/`，需用户确认；
- **`repo`**：目标模型代码目录；
- **`entry`**：启动脚本路径或完整 `python` / `torchrun` 命令（禁止只给目录猜入口）。

### Optional Inputs

- `<out_dir>/artifacts/model_info.json`：复用上游模型名、输入规格与结构信息；
- `<out_dir>/agent/experience_recall.json` 或 `$NPU_TUNE_EXPERIENCE_DIR`：读码经验召回；
- `state.json`：SOP P1 模式下优先读取 `input.entry` / `input.mode` / `input.repo`，不重复猜测。

### Standardized Output

- `<out_dir>/pipeline_breakdown.md`：**唯一交付物**，固定五节（启动入口与运行模式、阶段切分表、模型结构与调用映射、Mermaid 与打点位、未解决项）。三部分内容必须在同一文档内完整呈现：完整调用链、Pipeline 阶段拆解、模型结构；不得用扫描 JSON 或 Mermaid 单独替代。

内部工作文件（可选，仅供生成/校验报告使用，不作为交付物）：

- `<out_dir>/artifacts/pipeline_scan.json`：`scan_pipeline.py` 生成的原始候选扫描，仅作线索；
- `<out_dir>/artifacts/pipeline_breakdown.skeleton.md`：扫描器生成的报告骨架，必须人工核实后填写正式报告；
- `<out_dir>/artifacts/pipeline_map.json`：**可选**结构化映射（agent 核实后填写）；不提供时 `pipeline_breakdown.md` 仍然有效；
- `<out_dir>/agent/input_check.json`、`<out_dir>/agent/input_request.md`：输入检查结果（独立调用时）；
- `<out_dir>/agent/experience_recall.json`：经验召回结果（复用或新建）。

## Instructions

详细拆解方法见 `references/pipeline-analysis.md`；框架模式见 `references/framework-patterns.md`；动态入口回退见 `references/runtime-fallback.md`。

0. **Check task inputs（输入门禁）**：独立调用时先运行
   `python <skills_root>/npu-model-tuning/scripts/check_task_inputs.py --task pipeline_analysis --mode <mode> --repo <repo> --entry <entry> --out-dir <out_dir>`。
   若返回 `blocked`，按 `<out_dir>/agent/input_request.md` 向用户询问准确值，**禁止猜测**。若仅缺 `mode`，先运行 `python scripts/scan_pipeline.py --repo <repo> --entry <entry> --suggest-only`，把 `mode_suggestion` / `mode_evidence` / `mode_confidence` 发给用户确认，再重新检查输入。SOP P1 模式直接复用 `state.json` 的 `input`，不重复询问。
1. **Recall prior experience（Step 0 · 经验召回）**：若上游已生成 `<out_dir>/agent/experience_recall.json` 则直接复用；独立调用时，优先检索 `$NPU_TUNE_EXPERIENCE_DIR` 或同级 `<skills_root>/npu-model-tuning/assets/experience/`（执行 `python <skills_root>/npu-model-tuning/scripts/experience.py search --category code --query "<框架/模型名>" --json <out_dir>/agent/experience_recall.json`）；未找到经验库则跳过不阻塞。命中条目仅作线索，须以源码实证为准。
2. **Run static scan（静态候选扫描）**：运行
   `python scripts/scan_pipeline.py --repo <repo> --entry <entry> --out-dir <out_dir> --mode <已确认的 mode>`；
   读取 `<out_dir>/artifacts/pipeline_scan.json` 的 `entry`、`framework_hints`、`candidates` 与 `unresolved`，以 `<out_dir>/artifacts/pipeline_breakdown.skeleton.md` 为起点。
3. **Verify four-layer call chain（核实四层调用链）**：按 `references/pipeline-analysis.md` 从启动脚本 → Pipeline → 模型组件调用 → 模型实现/算子逐层阅读源码；扫描候选必须逐条回指到真实类/函数与 `file:line`。遇到 diffusers / transformers / 自研框架 / torchrun / 动态注册模式时查阅 `references/framework-patterns.md`。
4. **Fill the five-section report（填写正式报告）**：按 `assets/pipeline-breakdown-template.md` 写 `<out_dir>/pipeline_breakdown.md`：
   - 第 1 节写启动入口、运行模式与用户确认证据；
   - 第 2 节写阶段切分表，每阶段一对 `Tn` 打点位；扩散循环额外拆 `dit_step`；训练模式必须把 `forward` 继续拆成 `forward.text_encode` / `forward.vae_encode`（或 `forward.vae_decode`）/ `forward.dit` / `forward.loss` 等组件子阶段并分别标注 `Tn`；
   - 第 3 节写模型结构与调用映射表，组件/类/定义/构造/调用/forward/关键算子全部落到 `file:line` 或 `external:<package>==<version>`；
   - 第 4 节画 Mermaid 并标 `probe`；
   - 第 5 节保留所有动态/未解决项及建议回退方式。
5. **Write optional structured map（可选结构化映射）**：如需给下游脚本使用，写 `<out_dir>/artifacts/pipeline_map.json`，至少包含 `schema_version`、`repo`、`mode`、`entry`、`pipeline`、`components`、`stages`、`probes`、`unresolved`、`evidence`；字段内容必须与 Markdown 一致。
6. **Validate（自检门禁）**：运行
   `python scripts/check_pipeline_breakdown.py --out-dir <out_dir> --repo <repo> --json <out_dir>/artifacts/pipeline_breakdown_check.json`；
   修复所有 `errors`；`--strict` 时同时修复 `warnings`。SOP P1 的 `validate_artifacts.py --stage P1` 会自动委托本校验器。
7. **Report handoff（交付摘要）**：向用户或总控说明入口、模式、阶段列表、最重先验热点、未解决项与报告路径；不要只输出文件路径。

## Available Scripts

| Script | Purpose | Arguments |
|---|---|---|
| `scripts/scan_pipeline.py` | 静态扫描启动脚本、Pipeline/组件候选、mode 建议，输出 `pipeline_scan.json` 与报告骨架 | `--repo <dir>`, `--entry <script/cmd>`, `--out-dir <dir>`, `--mode inference/training`, `--suggest-only`, `--max-files N` |
| `scripts/check_pipeline_breakdown.py` | 校验 `pipeline_breakdown.md` 五节结构、表格列、Mermaid、`Tn` 打点位、`file:line` 与可选 `pipeline_map.json` | `--out-dir <dir>`, `--repo <dir>`, `--json <out>`, `--strict` |
| `<skills_root>/npu-model-tuning/scripts/check_task_inputs.py` | 统一 L1–L4 输入检查，缺失时生成问题清单 | `--task pipeline_analysis`, `--mode`, `--repo`, `--entry`, `--out-dir`, `--input-json`, `--mode-suggestion-json` |
| `<skills_root>/npu-model-tuning/scripts/experience.py` | 召回/沉淀 `code` 类读码经验 | `search --category code --query ... --json <out>` |

调用示例（`run_script` 或终端执行）：

```bash
# 输入检查（mode 未确认时可先省略 --mode，查看问题清单）
python <skills_root>/npu-model-tuning/scripts/check_task_inputs.py \
  --task pipeline_analysis --mode inference \
  --repo /path/to/model --entry <repo>/scripts/run_infer.sh \
  --out-dir /path/to/model/perf_reports/20261201

# 先看 mode 建议（不写文件，不自动采用）
python scripts/scan_pipeline.py --repo /path/to/model \
  --entry <repo>/scripts/run_infer.sh --suggest-only

# 正式扫描 + 生成骨架
python scripts/scan_pipeline.py --repo /path/to/model \
  --entry <repo>/scripts/run_infer.sh --mode inference \
  --out-dir /path/to/model/perf_reports/20261201

# 校验正式报告
python scripts/check_pipeline_breakdown.py \
  --out-dir /path/to/model/perf_reports/20261201 \
  --repo /path/to/model --strict
```

## Examples

### Example 1：独立做调用链与结构拆解（静态分析）

```text
用户：帮我拆解 /home/user/Wan2.2 的推理调用链，启动脚本是 /home/user/Wan2.2/scripts/infer.sh，画出 Mermaid 图并标出打点位置。
执行：
1. check_task_inputs.py --task pipeline_analysis --mode inference --repo /home/user/Wan2.2 --entry <repo>/scripts/infer.sh --out-dir /home/user/Wan2.2/perf_reports/20261201
2. scan_pipeline.py --repo /home/user/Wan2.2 --entry <repo>/scripts/infer.sh --mode inference --out-dir <out_dir>
3. 阅读源码核实后写 <out_dir>/pipeline_breakdown.md
4. check_pipeline_breakdown.py --out-dir <out_dir> --repo /home/user/Wan2.2
产出：<out_dir>/pipeline_breakdown.md（五节 + Mermaid + Tn 打点位）
```

### Example 2：与性能拆解串联（不做 profiling 与调优）

```text
步骤 1：运行 npu-pipeline-analysis 生成 <out_dir>/pipeline_breakdown.md
步骤 2：将 <out_dir>/pipeline_breakdown.md 传给 npu-baseline-benchmark，先测无打点基线，再按文档中的 Tn 打点位做分段拆解
```

### Example 3：用户未给 mode

```text
用户：帮我拆解 /path/to/repo，启动脚本 <repo>/scripts/run.sh。
执行：check_task_inputs 返回 blocked（缺 mode）→ scan_pipeline.py --suggest-only 给出 inference（confidence high，证据 run.sh:3 num_inference_steps）→ 发给用户确认 → 用户确认 inference → 重新 check_task_inputs 并继续。
```

## Prerequisites

- 仅需可读的目标模型代码目录与启动脚本；**无需 NPU 设备、无需执行模型推理/训练**；
- Python 3.10+（扫描器仅使用标准库，不依赖第三方包）。

## Limitations

- 不覆盖 VLA / 机器人策略模型；
- 动态反射、注册表或编译期生成代码若无法静态确定，需在报告第 5 节注明动态入口，必要时按 `references/runtime-fallback.md` 结合运行时日志确认；
- `scan_pipeline.py` 只给候选，不能替代 Agent 的源码阅读与用户对 `mode` 的确认；
- 当前不负责 profiling 数据采集、性能测量或代码优化（分别交给 `npu-profiling`、`npu-baseline-benchmark`、`npu-op-optimize`）。

## Troubleshooting

| Error / 现象 | Cause | Solution |
|---|---|---|
| 找不到主入口文件 | 用户只提供代码目录，未给启动脚本 | 先向用户索要启动脚本或完整命令，不猜测入口 |
| `check_task_inputs.py` 返回 `blocked` | 缺少 L1/L2 必填输入 | 按 `agent/input_request.md` 逐项询问用户；补齐后重新运行，不要绕过 |
| mode 建议与用户描述冲突 | 启动脚本含多路径或命名不清晰 | 展示 `mode_evidence` 并让用户确认；无法确认时检查启动参数和训练/推理日志 |
| 模型类定义在 `site-packages` 中 | 依赖 `diffusers` / `transformers` 等外部包 | 记录包名与版本并标 `external:<package>==<version>`，不编造行号 |
| 训练 step 内含多个子模型 | World Model / 扩散训练在 step 内执行 encoder/VAE | 按实际调用链在 `forward` 内继续拆出 `forward.text_encode` / `forward.vae_encode`（或 `forward.vae_decode`）/ `forward.dit` / `forward.loss` 等组件子阶段，并标注对应 `Tn` 打点位 |
| 扫描器报 `no_pipeline_candidate` | 自研/动态注册框架 | 从 `main()` 和配置构建处追；必要时用 `with_stack=True` 运行一次 smoke |
| 校验器报占位符残留 | 直接复制了模板未替换 | 把所有 `<...>` 替换为源码证据或写入第 5 节未解决项 |
| 校验器报 `file:line 行号越界` | 引用了错误文件或行号 | 重新用 `rg -n` 定位真实行号；不要调整行号“凑数” |
