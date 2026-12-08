# npu-skills

面向 **Huawei Ascend NPU**（PyTorch / `torch_npu`）的模块化 Agent Skills 套件，覆盖 **DiT 类生成模型**与 **cosmos 类 World Model（推理与训练）**的端到端性能调优、分段性能拆解、Profiling 瓶颈诊断、融合算子优化与精度对齐。

项目采用 **「1 个 SOP 总控 + 6 个独立子 Skill」** 架构：

- **统一入口 R0 → R5**：无论端到端还是单个子任务，都从总控 `npu-model-tuning` 进入——先识别 `task`，再完成输入门禁，**强制经验召回后**才分派对应 Skill，随后汇总结果与输出件，最后**复盘并把可复用经验回收进经验库**。
- **端到端 SOP**：选择 `task=end_to_end` 后自动编排 P0 → P8 全流程（支持多 Agent 协作与单 Agent 降级），交付固定 8 节报告与可回放 patch。
- **按需局部组合**：每个子 Skill 均具备规范化的输入/输出契约（见 [docs/task-input-contract.md](./docs/task-input-contract.md) 与 [docs/artifact-contracts.md](./docs/artifact-contracts.md)），可单独或自由串联调用——例如**只做调用链分析 + 分段性能拆解**而不进入 profiling 与调优，或**单独做日常精度对齐**；独立调用同样保留输入门禁、Step 0 经验召回与 R5 经验回收。
- **质量与安全门禁**：全部 7 个 Skill 均通过 [NVIDIA/SkillEvaluator](https://github.com/NVIDIA/SkillEvaluator) Tier 1 静态检查（Quality 100/100 Grade A、7 大 Agent Harness 全兼容；新增 `npu-optimization-analysis` 的安全项由同版本 SkillSpector 独立扫描为 SAFE，基线见 [docs/quality-baseline.md](./docs/quality-baseline.md)）。

---

## 架构与数据流

所有任务都从总控 `npu-model-tuning` 的统一入口进入，按 **R0 → R5** 执行；经验召回发生在任何 Skill 执行之前，经验回收发生在任何任务收尾时，不因任务大小而省略：

```mermaid
flowchart LR
    U["用户调用 npu-model-tuning"] --> R0["R0 任务识别<br/>route.json"]
    R0 --> R1["R1 输入门禁<br/>input_check.json"]
    R1 --> R2["R2 经验召回（强制）<br/>experience_recall.json"]
    R2 --> R3{"R3 Skill 执行"}
    R3 -->|task=end_to_end| P0["SOP P0<br/>环境自检 · 模型建档"]
    P0 --> P1["npu-pipeline-analysis<br/>P1 调用链拆解"]
    P1 -->|pipeline_breakdown.md| P2["npu-baseline-benchmark<br/>P2 无打点基线 · 分段拆解 · prof/baseline"]
    P2 -->|baseline.json + prof/baseline| P3["npu-optimization-analysis<br/>P3 SLO 可行性与两层下界"]
    P3 -->|slo_feasibility.md| P4["npu-profiling<br/>P4 Profiling 分析（复用 P2 快照）"]
    P4 -->|profiling_analysis.md| P4A["npu-optimization-analysis<br/>P4 优化点分析"]
    P4A -->|optimization_analysis.md| P5["npu-op-optimize<br/>P5a 并行单点筛选（独占卡）· 每项 P6 · 逐项小报告"]
    P5 -->|experiment_reports.json + p6_gate| P4R["npu-optimization-analysis<br/>P4 实验复核 accept/retry/rollback/replan"]
    P4R -->|只有 accept 项| P5B["npu-op-optimize<br/>P5b 串行叠加 · 每步 P2 + P6 · stacked_gain"]
    P5B -->|已验收全栈| P7["npu-precision-compare<br/>精度对齐 · 逐层排查"]
    P7 -->|precision_report.json| P75["SOP P7.5<br/>最终全栈 Profiling 复核"]
    P75 -->|optimization_verification.md| P8["SOP P7/P8<br/>栈集成验证 · 8节报告 · Patch"]
    R3 -->|单个子任务| SUB["对应子 Skill<br/>pipeline/baseline/profiling/op/precision"]
    P8 --> R4["R4 结果摘要<br/>result_summary.md"]
    SUB --> R4
    R4 --> R5["R5 经验回收<br/>experience_harvest.json"]
```

所有阶段通过目标代码目录下的 `<repo>/perf_reports/<YYYYMMDD>/`（简称 `<out_dir>`）交换标准化产物，实现 SOP 串联与子 Skill 独立运行的无缝解耦。

### 统一调用流程（R0 → R5）

| 阶段 | 动作 | 产物 |
|---|---|---|
| **R0** 任务识别 | 根据用户输入判定 `task`（七个合法值之一）、`mode`、`out_dir` 与目标 Skill；不明确先问用户，禁止替选 | `agent/route.json` |
| **R1** 输入门禁 | 按 task 运行 `check_task_inputs.py` 检查 L1–L4；缺失必填项时按 `input_request.md` 询问，禁止猜测 | `agent/input_check.json`、`agent/input_request.md` |
| **R2** 经验召回 | 调用任何 Skill 前运行 `route_task.py --task <task> --out-dir <out_dir>`，按 task 映射召回经验；无命中写 `[]`，不得跳过 | `agent/experience_recall.json`、`agent/route.json` |
| **R3** Skill 执行 | `end_to_end` → P0–P8；其他 task → 对应子 Skill；执行方读取召回结果并记录采用/不采用原因 | 各任务标准产物 |
| **R4** 结果总结 | 汇总门禁状态、关键指标、经验使用情况、输出件与限制 | `agent/result_summary.md` + 任务主交付物 |
| **R5** 经验回收 | 复盘本次执行：有可复用经验则写候选并运行 `harvest_experience.py` 去重沉淀；无则写 `[]` 并记录 `no_update` | `agent/experience_candidates.json`、`agent/experience_harvest.json` |

---

## Skills 总览

> 所有 Skill 单点调用均需 L1 `task`、`mode`、`out_dir`；下表只列各任务的业务输入（L2–L3），完整矩阵见 [docs/task-input-contract.md](./docs/task-input-contract.md)。

| 类型 | Skill | 对应阶段 | 最小输入（单点可用） | 规范化输出 | 典型独立场景 |
| --- | --- | --- | --- | --- | --- |
| **SOP 总控** | [`npu-model-tuning`](./skills/npu-model-tuning/SKILL.md) | P0–P8 编排 | 代码目录 + 启动脚本 | `env_intake_report.md`、`stack_verification.md`、`final_profiling_analysis.md`、`optimization_verification.md`、`final_report.md`、`final_summary.json`、`patches/` | 端到端全流程调优（含 P0 建档与状态管理、P6 安全红线、P7 栈验、P7.5 最终 Profiling 复核、P8 报告与经验库） |
| **子 Skill** | [`npu-pipeline-analysis`](./skills/npu-pipeline-analysis/SKILL.md) | P1 | 代码目录 + 启动脚本 | `pipeline_breakdown.md`（唯一交付物：调用链 + Pipeline 拆解 + 模型结构） | 纯静态分析调用链、定位模型与算子 `file:line`、画模型结构图与 Markdown 调用流程图并标打点位（无需 NPU） |
| **子 Skill** | [`npu-baseline-benchmark`](./skills/npu-baseline-benchmark/SKILL.md) | P2 | 代码目录 + 启动脚本 | `baseline_report.md`、`baseline.json`（无打点基线 + 打点阶段拆解）、`artifacts/probes.patch`、`artifacts/baseline_stats.json` | 先测无打点基线（推理 1 warmup + 3 次取平均并校验抖动；训练 20 step 后 10 步取平均），再按 `pipeline_breakdown.md` 打点拆解 pipeline 阶段；阶段最小粒度为模型组件维度（推理含前处理/后处理，训练含 optimizer/scheduler 及被 `s_per_step` 覆盖的可选 preprocess/postprocess/save_io，`forward` 内拆 text_encode / VAE / DiT / loss 等组件），不拆组件内部 |
| **子 Skill** | [`npu-profiling`](./skills/npu-profiling/SKILL.md) | P4 / P7.5 | 已有 `prof/` **或** 代码+启动脚本 | `prof/`、`artifacts/npu_smi.csv`、`profiling_analysis.md`；P7.5：`final_profiling_analysis.md`、`artifacts/profile_compare.json` | 采集 `torch_npu.profiler` + `npu-smi`，直接分析已有 trace 定位 AICPU/HCCL/Hostbound，或做 baseline→final 最终复核；SOP P4 默认复用 P2 `prof/baseline/` |
| **子 Skill** | [`npu-optimization-analysis`](./skills/npu-optimization-analysis/SKILL.md) | P3 + P4 | `baseline.json` + `prof/baseline/`（SLO）/ `repo` + `profiling_analysis.md`（优化点）/ `experiment_reports.json`（实验复核） | `slo_feasibility.md`、`artifacts/slo_feasibility.json`、`optimization_analysis.md`、`artifacts/optimization_analysis.json`、`experiment_review.md`、`artifacts/experiment_review.json` | 判定绝对时间 SLO 可行性（`T_emp` / `T_hw` 两层下界）；按**代码逻辑审查 + profiling 热点**双轨合并成一份排序优化点清单（代码-only 项标 `pending_measurement`）；P4 复核 P5 逐项实验报告；只分析/复核不执行 |
| **子 Skill** | [`npu-op-optimize`](./skills/npu-op-optimize/SKILL.md) | P5 | 代码目录 + 启动脚本 | `experiment_reports/<id>.md`、`artifacts/experiment_reports.json`、`artifacts/fusion_ops.json`、`artifacts/optimization_candidates.json`、`optimization_ledger.md`、`invasive_candidates.md` | **P5a 并行单点筛选**（一项实验 = 一个 Agent = 一个变量 = 一张独占空闲卡，同一冻结基线）→ **P6 安全红线** → **P4 实验复核** → **P5b 串行叠加**（只叠加 `accept` 项，每步复测 P2 + P6，记录 `stacked_gain`）；执行 Warm-start、环境变量组、融合算子与代码逻辑改动，返回逐项实验小报告与侵入性清单 |
| **子 Skill** | [`npu-precision-compare`](./skills/npu-precision-compare/SKILL.md) | P7 / 独立 | 参考 vs 候选输出（文件/目录） | `precision_report.md`、`artifacts/precision/precision_report.json` | 日常张量/图像/视频输出级精度对齐（`cosine >= 0.999` + PSNR/SSIM）与 forward hook 逐层定位 |

> **适用范围**：DiT 视频/图像生成模型（`text_encoder` → `DiT` → `VAE`）与 cosmos 类 World Model 的推理和训练。当前不覆盖 VLA / 机器人策略模型、单个 AscendC 算子底层开发、或尚未在 NPU 上跑通模型的深度迁移适配。

---

## 统一任务输入契约

所有 Skill 共用一套 L1–L4 输入模型，避免不同 Skill 各自猜测用户意图：

- **L1（所有任务必填）**：`task`、`mode`、`out_dir`。`mode` 必须由用户提供或确认扫描建议；`out_dir` 默认建议 `<repo>/perf_reports/<YYYYMMDD>/`，需用户确认。
- **L2（运行/分析类任务按需）**：`repo`、`entry`、`devices`、`env`；`profiling` 分析已有 trace 时用 `profile_dir`，`precision_compare` 用 `reference` + `candidate` 或两组 `run_commands`。
- **L3（调优/测量类任务按需）**：`metric`、`target`；`precision_threshold` 默认 `0.999`、`baseline_runs` 默认 `3`、`jitter_threshold_pct` 默认 `10`。
- **L4（按需）**：`change_scope`、`forbidden_techniques`、`time_budget`、`allow_invasive`、上游产物路径、`experience_store`。

**缺失输入不猜测**：统一返回 `status=blocked`，生成 `<out_dir>/agent/input_request.md` 向用户询问准确值；模式未提供时可先运行 `npu-pipeline-analysis/scripts/scan_pipeline.py --suggest-only` 分析启动脚本，但建议必须经用户确认。完整定义见 [docs/task-input-contract.md](./docs/task-input-contract.md)。

---

## 快速安装

克隆仓库后，将 `skills/` 下的目录软链到对应 Agent 的技能目录即可（支持 Claude Code、Codex、OpenCode、Copilot CLI、Hermes、OpenClaw 等）：

```bash
git clone https://github.com/Hu1Lcode/npu-skills.git
cd npu-skills

# 一键安装全部 7 个 Skill 到 Claude Code（Codex 改为 ~/.codex/skills）
mkdir -p ~/.claude/skills
for s in skills/*; do
  ln -sfn "$(pwd)/$s" ~/.claude/skills/"$(basename "$s")"
done
```

如果只需要单独使用某几个子 Skill（例如只装精度对比与 Profiling 诊断）：

```bash
ln -sfn "$(pwd)/skills/npu-precision-compare" ~/.claude/skills/npu-precision-compare
ln -sfn "$(pwd)/skills/npu-profiling" ~/.claude/skills/npu-profiling
```

> 子 Skill 的输入门禁、`route_task.py` 经验召回与 `harvest_experience.py` 经验回收等共享脚本位于 `npu-model-tuning/scripts/`，单装子 Skill 时请同时安装 `npu-model-tuning`（推荐整仓安装）。

---

## 典型使用方式

### 1. 端到端全流程调优（SOP 模式）
> 「帮我用 `npu-model-tuning` 对 `/path/to/model` 做端到端性能调优，启动脚本是 `scripts/run_infer.sh`，输出完整报告和 patch。」
- 统一入口识别 `task=end_to_end` → R1 输入门禁 → R2 经验召回 → P0–P8 全流程 → R4 汇总 → R5 经验回收，交付 `final_report.md`、`final_summary.json`、`patches/`、`agent/result_summary.md` 与 `agent/experience_harvest.json`。

### 2. 只做调用链分析 + 分段性能拆解（局部组合）
> 「只对 `/path/to/model`（启动脚本 `scripts/run_infer.sh`）做调用链拆解，先测无打点基线，再按调用链打点拆解 pipeline 性能，不需要采集 profiling 和改代码优化。」
- 统一入口识别 `task=baseline_benchmark`、`planned_skills=[npu-pipeline-analysis, npu-baseline-benchmark]` → R1 输入门禁 → R2 经验召回 → 按顺序执行 `npu-pipeline-analysis` → `npu-baseline-benchmark` → R4 汇总 → R5 经验回收；交付 `pipeline_breakdown.md` 与 `baseline.json`（无打点基线 + `stage_breakdown`）。

### 3. 直接分析已有 Profiling 数据
> 「帮我分析 `/path/to/prof_dir` 这份 `torch_npu.profiler` 数据，定位主要瓶颈并给出优化方向。」
- 统一入口识别 `task=profiling` → R1 → R2 召回 `device`/`optimization` 经验 → `npu-profiling` 产出 `profiling_analysis.md` → R4 汇总 → R5 经验回收。

### 4. 日常精度对齐与逐层排查
> 「帮我对比 `ref_out.pt` 和 `npu_out.pt` 的精度，如果 `cosine < 0.999`，用 forward hook 定位首个出现偏差的层。」
- 统一入口识别 `task=precision_compare` → R1 → R2 → `npu-precision-compare` 输出量化对比报告与异常层定位 → R4 汇总 → R5 经验回收。

### 5. 断点恢复与阶段产物校验
> 「上次调到 P5 中断了，从 `perf_reports/20260101` 继续。」
- `sop_state.py resume --out-dir perf_reports/20260101` 返回当前/下一阶段；
- `validate_artifacts.py --out-dir perf_reports/20260101 --stage P5` 校验已有产物后再继续；
- 每个阶段结束时均可运行 `validate_artifacts.py --stage <P0..P8 / R5>`，P7.5 会硬校验 baseline/final manifest 同口径与 `optimization_verification.md` 的 `failed` 阻断；
- 全部任务收尾时运行 `validate_artifacts.py --stage R5`，校验 `experience_candidates.json`、`experience_harvest.json` 与 `result_summary.md` 齐全且回收状态合法。

---

## 仓库结构

```text
npu-skills/
├── README.md
├── docs/
│   ├── artifact-contracts.md              # 阶段间统一目录与 JSON/MD 产物契约
│   └── task-input-contract.md              # L1–L4 统一任务输入契约与缺失处理
└── skills/
    ├── npu-model-tuning/                  # [SOP 总控] 编排、多 Agent 协作、8 节报告、经验库
    │   ├── SKILL.md
    │   ├── assets/                        # model-info/final-summary/state/task-input/result-summary 模板、多 Agent 交接模板、experience/*.json 经验库
    │   ├── references/                    # multi-agent-workflow.md, report-template.md
    │   └── scripts/                       # route_task.py, harvest_experience.py, check_task_inputs.py, env_check.py, check_cards.py, experience.py, verify_stack.py, make_patches.py, sop_state.py, validate_artifacts.py
    ├── npu-pipeline-analysis/             # [P1] 调用链、Pipeline 与模型结构拆解
    │   ├── SKILL.md
    │   ├── assets/                        # pipeline-breakdown-template.md / pipeline-breakdown-example.md
    │   ├── references/                    # pipeline-analysis.md, framework-patterns.md, runtime-fallback.md
    │   └── scripts/                       # scan_pipeline.py, check_pipeline_breakdown.py
    ├── npu-baseline-benchmark/            # [P2] 无打点基线与 Pipeline 分段拆解
    │   ├── SKILL.md
    │   ├── references/                    # instrumentation.md
    │   └── scripts/                       # stage_timer.py, baseline_stats.py, check_cards.py
    ├── npu-profiling/                     # [P4] Profiling 采集与瓶颈诊断
    │   ├── SKILL.md
    │   ├── references/                    # profiling-recipes.md, profiling-analysis.md, diagnosis-playbook.md
    │   └── scripts/                       # profile_summary.py, profile_compare.py, npu_monitor.py
    ├── npu-optimization-analysis/         # [P3+P4] SLO 可行性、优化点分析与实验复核
    │   ├── SKILL.md
    │   ├── assets/                        # slo-feasibility/optimization-analysis/experiment-review 模板、hardware-spec 模板
    │   ├── references/                    # analysis-method.md, optimization-points.md, code-optimization-playbook.md
    │   └── scripts/                       # compute_slo_bounds.py, check_slo_feasibility.py, check_optimization_analysis.py, review_experiment_reports.py
    ├── npu-op-optimize/                   # [P5] P5a 并行单点筛选 + P6 + P5b 串行叠加与侵入清单
    │   ├── SKILL.md
    │   ├── assets/                        # env.default.sh, invasive-candidates-template.md, experiment-report-template.md
    │   ├── references/                    # warmstart-defaults.md, fusion-op-catalog.md, optimization-loop.md, inference/training playbooks
    │   └── scripts/                       # scan_fusion_ops.py, check_experiment_reports.py
    └── npu-precision-compare/             # [P7/独立] 输出级精度对比与逐层排查
        ├── SKILL.md
        ├── references/                    # precision-validation.md
        └── scripts/                       # compare_outputs.py
```

---

## 质量校验（SkillEvaluator）

修改任意 Skill 后，建议使用 [NVIDIA/SkillEvaluator](https://github.com/NVIDIA/SkillEvaluator) 跑一遍零门槛 Tier 1 静态校验（无需 API Key）：

```bash
for s in skills/*; do
  echo "=== $s ==="
  uvx skillevaluator tier1 "$s" --no-llm
done
```

---

## 贡献与维护

- 新增或调整阶段产物时，请同步更新 [docs/artifact-contracts.md](./docs/artifact-contracts.md)。
- 经验库位于 `skills/npu-model-tuning/assets/experience/`（可通过环境变量 `NPU_TUNE_EXPERIENCE_DIR` 覆盖），沉淀经验时请确保附带实测证据与适用版本，且不包含私有路径或密钥。
