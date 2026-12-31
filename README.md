# npu-skills

面向 **Huawei Ascend NPU**（PyTorch / `torch_npu`）的模块化 Agent Skills 套件，覆盖 **DiT 生成模型**与 **cosmos 类 World Model（推理与训练）** 的端到端性能调优、静态调用链拆解、Roofline v2.0 建模、Profiling 瓶颈诊断、4-Expert 无损多 Agent 优化与分级精度对齐。

项目采用 **「L0 薄总控（1 个 SOP 总控）+ 6 个独立子 Skill + L1 独立队列管家」**（共 **36 个可执行脚本**、**78 条分片经验**）架构：

- **统一入口 R0 → R5 与 L0 薄总控**：无论端到端还是单子任务均从 `npu-model-tuning` 进入——L0 主 Agent 仅负责用户拍板、轻量脚本、`sop_state.py dispatch-pack` 派发一次性纯净阶段 Worker、`validate_artifacts.py`/`verify-frozen` 亲手硬验收与维护 `agent/running_notes.md`（≤50 行暗坑接力）；把大仓库读码与长日志全部隔离在一次性子 Agent 中。
- **Roofline v2.0 与无 SLO 模式**：P3 强制执行硬件上板微基准校准（`calibrate_hardware.py`，硬件异常返回码 `3` 阻断 P5）与分段可加三层下界建模（`T_hw` / `T_hw_achievable` / `T_emp`）；同时支持**绝对时间 SLO** 与 **`--target best_effort` / `--no-slo` 无 SLO 压榨模式**。
- **L1 独立队列管家托管的异步 FIFO 流水线（四权分离）**：阶段五/六/七由主 Agent 仅派发 **1 次** 给独立队列管家（`Queue Coordinator Sub-Orchestrator`，主控零轮询污染）——阶段五 **4× Scout 并发只读**边分析边 `opt_queue.py enqueue`（入队即拦截量化/DiT Cache/RainFusion/稀疏剪枝）→ 阶段六 **严格单并发、每项新建即毁 Executor Worker** 按 FIFO 实测+P6 → 每项交卷新建一次性 **独立 Hard-Gate Verifier Worker** 执行 `opt_queue.py gate-check`（锁死禁绕过、`tier=screen` 自动重入队补跑 `full`）→ 阶段七 **原提出专家多并发** `review-commit`（`accept`/`discard`/`revise`，带 `max_revisions=2`、`delta_from_prev` 去重与全局 `max_experiments` 三重熔断）。
- **阶段八 P5b 串行叠加 + 最多 3 轮重采**：`manage_stack_p5b.py` 双源兼容 `opt_queue.json` 与传统 `experiment_review.json`，按 Layer 0→4 与同层实测降序叠加（冲突走 Tier 1/2 分诊与实测胜者置换 `S\{X}+B > S`），支持最多 3 轮瓶颈迁移重采（`prof/round_<k>/`）。
- **终局自包含交付与回归保障**：P7/P7.5 完成补丁纯净回放、分级精度/训练不变量/多 Shape 泛化校验与 `prof/baseline` vs `prof/final` 同口径复核；P8 **先完成 R4/R5 经验沉淀校验**，再跑 `finalize_deliverables.py --prune` 一键生成离线自包含 `final_report.html`（含 Roofline v2.0 理论上限与达成率），保留 14 份阶段 MD 报告、`prof/final/` 与 `patches/`。全部 **273 项 pytest**（含 23 个测试模块、零 Mock 端到端集成测试）通过，全部 7 个 Skill 通过 [NVIDIA/SkillEvaluator](https://github.com/NVIDIA/SkillEvaluator) Tier 1 历史检查（**Quality 96.5–100/100 Grade A**，基线见 [docs/quality-baseline.md](./docs/quality-baseline.md)）。

---

## 架构与数据流

> 可直接用浏览器离线打开 [交互式离线架构总览](./docs/npu_skills_overview.html)（零外链、自包含 CSS、支持深浅主题切换），直观查看 L0 薄总控、L1 独立队列管家、FIFO 异步四权分离与经验库分片。

```mermaid
flowchart LR
    U["用户调用 npu-model-tuning"] --> R0["L0 主 Agent: R0-R2<br/>路由 / L1-L4 门禁 / 经验召回"]
    R0 --> R3{"R3 Skill 分派"}
    R3 -->|task=end_to_end| P0["L2 Worker-P0<br/>环境摸排 -> 主控 freeze"]
    P0 --> P1["L2 Worker-P1<br/>npu-pipeline-analysis"]
    P1 --> P2["L2 Worker-P2<br/>无打点基线(<=5%) + prof/baseline"]
    P2 --> P3["L2 Worker-P3<br/>硬件校准 + Roofline v2.0<br/>(绝对 SLO 或 best_effort)"]
    P3 --> P4P["L2 Worker-P4-Prof<br/>profiling_analysis + profile_summary.json"]
    P4P --> QC["L1 独立队列管家 (主控零轮询)<br/>阶段五 4x Scout 并发 enqueue<br/>-> FIFO 队列 (入队拦有损)<br/>-> 阶段六单并发一次性 Executor<br/>-> 独立 Hard-Gate Verifier<br/>-> 阶段七原专家多并发复核/回流"]
    QC -->|"audit + verify-frozen<br/>+ export-p5b"| P5B["L2 Worker-P5b 阶段八<br/>Layer 0->4 串行叠加 + Tier1/2 分诊"]
    P5B -->|"next-round (<=3轮)<br/>prof/round_<k>"| P4P
    P5B -->|收敛/达标| P7["L2 Worker-P7 / P7.5<br/>make_patches -> verify_stack -> 精度 -> prof/final"]
    P7 --> P8["L2 Worker-P8 -> L0 收口<br/>final_report -> R4/R5 沉淀 -> finalize --prune"]
    R3 -->|单个子任务| SUB["对应子 Skill"]
    P8 --> END["终局交付"]
    SUB --> END
```

所有阶段统一通过 `<repo>/perf_reports/<YYYYMMDD>/`（简称 `<out_dir>`）交换标准化产物；完整输入与产物契约见 [docs/task-input-contract.md](./docs/task-input-contract.md) 与 [docs/artifact-contracts.md](./docs/artifact-contracts.md)。

### 统一调用流程（R0 → R5）

| 阶段 | 名称 | 核心动作 | 关键产物 |
| --- | --- | --- | --- |
| **R0** | 任务识别 | 判定 `task`（7 个合法值）、`mode`、`out_dir` 与目标 Skill；不明确先问用户，禁止猜测 | `agent/route.json` |
| **R1** | 输入门禁 | 运行 `check_task_inputs.py` 检查 L1–L4；缺失必填项时阻断并生成问题清单 | `agent/input_check.json`、`agent/input_request.md` |
| **R2** | 经验召回 | 强前置分阶段隔离召回（R2 冷启动 → P0 `env_setup` → P3 `roofline_profiling` → P4/P5 `optimization{common,4专家}` 内联卡片），同步追加至累计历史 | `agent/experience_recall.json`、`agent/experience_recall_history.json` |
| **R3** | Skill 执行 | `end_to_end` → P0–P8（支持 `--profile lite` 精简档）；其他 `task` → 对应子 Skill | 各阶段标准产物 |
| **R4** | 结果总结 | 汇总门禁状态、性能/精度指标、Cost Ledger 与经验命中反馈 | `agent/result_summary.md` + 任务主交付物 |
| **R5** | 经验回收 | `harvest_experience.py --draft` 基于累计召回历史生成回写桩，写本地 Skill 经验库并可经 `experience.py promote` 脱敏分片回合 Git 仓 | `agent/experience_candidates.json`、`agent/experience_harvest.json` |

---

## 核心设计机制

### 1. 4-Expert 无损专家分工（P4 侦察 & P5a/P5b 优化）

P4（`plan_p4_scouts.py`）与 P5（`plan_experts.py`）共享同一套 4-Expert 无损分工与 [`assets/expert_rules.json`](./skills/npu-model-tuning/assets/expert_rules.json) 有损拦截规则，按 Roofline v2.0 与 Profiling 信号动态 `+Add/-Prune`：

| Layer | 专家角色 | 核心优化边界（默认无损） | 调度波次 |
| :---: | --- | --- | --- |
| **Layer 0** | Warm-start 基础环境 | 可开关环境变量组（`env.default.sh`），P5 前置冻结基线 | P5 前置 |
| **Layer 1** | `cpu_host` | 消除 Host 同步、冗余计算、串行改并行、静态张量/索引缓存、DataLoader 与框架调度减负 | Wave 1 单卡并行 |
| **Layer 2** | `npu_compute` | 算子融合（`torch_npu.npu_*`）、消除 AICPU/Vector 热点、形状/Layout 亲和（如 FP16 `FRACTAL_NZ` 预转）、拉满 Cube/搬运利用率 | Wave 1 单卡并行 |
| **Layer 3** | `comm_parallel` | 计算与通信掩盖、HCCL 异步流与通信桶融合、多卡并行负载与通信调度优化 | Wave 2 多卡独占 |
| **Layer 4** | `memory_graph` | 静态图捕获（ACLGraph / `npugraph_ex`）、组件常驻、权重预取（`npu_prefetch`）与显存碎片治理 | Wave 1 / 2 |

> **默认无损红线**：量化（W8A8/W8A16/FP8/INT8 等）、DiT Cache（TeaCache/TaylorSeer/PAB/RainFusion）、有损稀疏/剪枝/蒸馏，以及改分布式启动拓扑或自定义 C++/AscendC 编译算子均不自动实施，写入 `deferred_lossy_items[]` / `invasive_candidates.md` 交用户确认。

### 2. 质量门禁、独立裁判与多轮收敛

- **硬件异常门禁（P3）**：`calibrate_hardware.py` 先实测核对芯片峰值，异常退出码 `3`（`hardware_anomaly=true`）将阻断进入 P5，除非用户显式确认 `agent/hardware_decision.json`（`status="approved"`）。
- **单测 / E2E 防误收（P5a → P4 裁判）**：`tier=screen` 快筛最高仅判 `promote_to_full`，必须补跑完整 `tier=full` E2E 后获 `accept` 才允许进 P5b；端到端无显著收益项（`inconclusive` / `drop_no_e2e_gain`）默认回滚且**不写死为全局反模式**（避免误伤其他场景）；零收益但为下游大收益项铺路的项支持 `retention_role="enabler"` 合规保留。
- **P5b 两级专家冲突分诊与实测置换**：`manage_stack_p5b.py` 跨层按 Layer 0→4、同层按 P5a 实测 `standalone_gain_pct` 降序叠加；叠加遇劣化/无收益/P6 失败时，先触发 **Tier 1 同专家** 排查，无关再 `escalate` 至 **Tier 2 跨专家共享资源**，置换或适配必须实测满足 `S\{X}+B > S` 通过 `resolve` 硬门禁（且防误驱逐活跃 `enabler`）；高价值冲突对（均 `≥ 5%`）自动送入下轮 `compound_replan`。
- **最多 3 轮自动闭环**：每轮由 `sop_state.py next-round` 判定（上限 `max_rounds=3`）；有 SLO 模式未达标且距 `T_hw_achievable ≥ 10%`、或 `best_effort` 无 SLO 模式仍具显著余量且未停滞时，自动重采 `prof/round_<k>/` 追踪迁移热点，否则收敛进入 P7。

### 3. Scheme A 分片经验库（3 领域 × 7 分片，共 78 条）

经验库位于 [`skills/npu-model-tuning/assets/experience/`](./skills/npu-model-tuning/assets/experience/README.md)，通过 `route_task.py --stage P0/P3/P4` 实现阶段隔离召回，避免跨阶段上下文污染：

| 领域 / 分片文件 | 条目数 | 召回阶段 | 覆盖内容 |
| --- | ---: | --- | --- |
| `roofline-profiling.json` | 13 | P1 / P2 / P3 / P4(prof) | Roofline 建模、硬件校准、基线抖动与 Profiler 瓶颈诊断 |
| `env-setup.json` | 18 | P0 | CANN/驱动、容器、卡状态、DrivingSDK Patcher 与环境迁移 |
| `optimization/common.json` | 4 | P4 / P5（全专家） | 通用优化方法论与跨专家避坑经验 |
| `optimization/cpu_host.json` | 11 | P4 / P5（`cpu_host`） | Host 同步消除、框架调度与数据流优化 |
| `optimization/npu_compute.json` | 16 | P4 / P5（`npu_compute`） | 融合算子、AICPU 消除、Cube/Layout 亲和优化 |
| `optimization/comm_parallel.json` | 9 | P4 / P5（`comm_parallel`） | HCCL 通信掩盖、多卡并行与集合通信调优 |
| `optimization/memory_graph.json` | 7 | P4 / P5（`memory_graph`） | 静态图捕获、显存碎片治理与权重预取 |
| **合计** | **78** | — | R5 沉淀至本地库，经 `experience.py promote` 脱敏自动分片回合 Git 仓 |

---

## Skills 总览

| 类型 | Skill | 对应阶段 | 核心能力与规范化输出 |
| --- | --- | --- | --- |
| **SOP 总控** | [`npu-model-tuning`](./skills/npu-model-tuning/SKILL.md) | R0–R5 / P0–P8 | 状态机与 SHA-256 锚点冻结、Lite/Full 档位、Cost Ledger、Knowledge On/Off 评测、`make_patches.py`（revert 感知）→ `verify_stack.py`、P8 `finalize_deliverables.py`（离线 HTML 总报告 + 白名单安全清理）与 Scheme A 经验库 |
| **子 Skill** | [`npu-pipeline-analysis`](./skills/npu-pipeline-analysis/SKILL.md) | P1 | 静态调用链与模型结构拆解（`pipeline_breakdown.md`，最小粒度至模型组件）+ 1-step Forward Hook 采样器（`probe_model_info.py`） |
| **子 Skill** | [`npu-baseline-benchmark`](./skills/npu-baseline-benchmark/SKILL.md) | P2 | 无打点权威基线（推理 1 warmup + 3 次，抖动 `≤ 5%`；训练 20-step 后 10 步）、AB/BA 配对统计（Student-t 95% CI、`cv_pct` / `noise_floor_pct`）、可开关打点拆解与 `prof/baseline/` |
| **子 Skill** | [`npu-profiling`](./skills/npu-profiling/SKILL.md) | P4 / P7.5 | `torch_npu.profiler` + `npu-smi` 瓶颈分型（Computing / Communication / Free）、长尾算子族聚合与 `baseline` vs `final` / `round_<k>` 对比矩阵 |
| **子 Skill** | [`npu-optimization-analysis`](./skills/npu-optimization-analysis/SKILL.md) | P3 + P4 | 硬件微基准校准（`calibrate_hardware.py`）、**Roofline v2.0 三层下界**（支持绝对 SLO 与 `best_effort` 无 SLO 模式）、`plan_p4_scouts.py`（4-Expert 并发只读深扫 + 组件覆盖矩阵 + 双轨阈值）及**独立裁判**（8 类裁决与 `compound_replan`） |
| **子 Skill** | [`npu-op-optimize`](./skills/npu-op-optimize/SKILL.md) | P5 | `plan_experts.py`（4-Expert 无损动态路由、有损拦截、冲突组预检、Wave 1/2 租约）+ `manage_worktree_lease.py`（独占卡锁/隔离 worktree/超时强杀）+ `manage_stack_p5b.py`（Layer 0→4 串行叠加、Tier 1/2 专家冲突分诊与实测胜者置换） |
| **子 Skill** | [`npu-precision-compare`](./skills/npu-precision-compare/SKILL.md) | P7 / 独立 | 分级精度门禁（`lossless` / `op_approx` / `algorithmic`，默认 `cosine ≥ 0.999`）、训练语义不变量校验（`check_training_invariants.py`）、多 Shape 泛化冒烟门禁（`check_shape_generalization.py`）与逐层 Hook 定位 |

---

## 统一任务输入契约与终局交付

### 输入层级（L1–L4）

- **L1（必填）**：`task`、`mode`（`inference` / `training`）、`out_dir`（默认建议 `<repo>/perf_reports/<YYYYMMDD>/`，需用户确认）。
- **L2（按需）**：`repo`、`entry`、`devices`、`env`；或 `profile_dir`、`reference` / `candidate`。
- **L3（按需）**：`metric`（推理 `e2e_ms` / 训练 `s_per_step`）、`target`（绝对时间目标，或 `--target best_effort` / `--no-slo` 无 SLO 模式，**两者均强制执行 P3 硬件校准与 Roofline v2.0 计算**）；`precision_threshold` 默认 `0.999`、`baseline_runs` 默认 `3`、`jitter_threshold_pct` 默认 `5`。
- **L4（按需）**：`change_scope`、`forbidden_techniques`、`time_budget`、`allow_invasive`（默认 `false`）、`experience_store`。

缺失必填输入时由 `check_task_inputs.py` 统一阻断并生成 `<out_dir>/agent/input_request.md` 向用户询问，禁止猜测。

### 终局交付物（P8 `finalize_deliverables.py --prune` 白名单）

- **`final_report.html`**：零外链离线自包含 HTML 总报告（顶部 KPI、Roofline v2.0 三层下界与理论极限达成率、14 份阶段报告索引、4-Expert 摘要与 `prof/final` 对比）；
- **各阶段详细 Markdown 报告**（14 份阶段 MD + `final_report.md`）与 **`final_summary.json`**；
- **`prof/final/`**：最优全栈性能 Profiling 快照（与 `prof/baseline/manifest.json` 同口径）；
- **`patches/`**：纯净可回放补丁集（`001-*.patch`、`all.patch`、`index.json`，自动剔除已 revert commit 并拒绝残留打点标记）。

> `--prune` 执行前会运行前置安全门禁：若 `p5b_stack.json` 仍有未闭环的冲突分诊或 R5 经验尚未落盘 `experience_harvest.json`，将拒绝清理并报错提示（`--archive-dir` 可先归档清理项）。

---

## 快速安装与使用

### 安装

```bash
git clone https://github.com/Hu1Lcode/npu-skills.git
cd npu-skills

# Linux / macOS：一键软链安装全部 7 个 Skill（按工具替换为 ~/.claude/skills、~/.agents/skills 或 ~/.codex/skills）
mkdir -p ~/.claude/skills
for s in skills/*; do
  ln -sfn "$(pwd)/$s" ~/.claude/skills/"$(basename "$s")"
done
```

> **Windows**：可将 `skills/npu-*` 全部复制到 `%USERPROFILE%\.agents\skills\`（或通过目录联接同步到 `%USERPROFILE%\.claude\skills\`）。

### 典型调用示例

- **端到端性能调优（有明确 SLO 目标）**
  > 使用 `npu-model-tuning` 对 `/path/to/dit-repo` 做推理端到端优化，启动命令 `bash run_infer.sh`，使用 NPU 卡 `0,1,2,3`，指标 `e2e_ms`，SLO 目标 `<= 1200`，输出目录 `/path/to/dit-repo/perf_reports/20261229`。

- **端到端性能调优（无预设 SLO，极限压榨模式）**
  > 使用 `npu-model-tuning` 对 `/path/to/world-model` 做训练端到端无损优化，启动命令 `bash train.sh`，使用卡 `0-7`，暂无预设 SLO（按 `best_effort` 模式执行，但先完成硬件校准与 Roofline v2.0 建模）。

- **按需运行单个子任务（仍自动经过 R0–R2 经验召回与 R5 回收）**
  > - 仅拆解调用链：`用 npu-model-tuning 对 /path/to/repo 的 run_infer.sh 做 pipeline_analysis`
  > - 仅诊断 Profiling：`帮我分析 /path/to/prof_dir 的 torch_npu.profiler 数据并定位瓶颈`
  > - 仅精度对齐：`用 npu-precision-compare 对比 /path/to/ref.pt 和 /path/to/cand.pt（cosine >= 0.999）`

---

## 仓库结构

```text
npu-skills/
├── README.md
├── pytest.ini
├── requirements-dev.txt
├── docs/
│   ├── artifact-contracts.md              # 阶段产物契约、JSON Schema 与 P8 保留白名单
│   ├── npu_skills_overview.html           # 离线自包含交互式架构总览页（零外链，支持深浅主题切换）
│   ├── quality-baseline.md                # SkillEvaluator 历史快照与 pytest 回归基线
│   └── task-input-contract.md             # L1–L4 统一任务输入契约（含 best_effort 模式）
├── tests/                                 # 23 个测试模块 / 273 项自动化测试（含零 Mock 端到端集成测试）
└── skills/
    ├── npu-model-tuning/                  # [SOP 总控] 13 个脚本
    │   ├── SKILL.md
    │   ├── assets/                        # 模板、expert_rules.json、state.schema.json、experience/ (7 分片 78 条)
    │   ├── references/                    # multi-agent-workflow.md, report-template.md, cli-and-troubleshooting.md
    │   └── scripts/                       # route_task.py, check_task_inputs.py, sop_state.py, env_check.py, check_cards.py, experience.py, harvest_experience.py, validate_artifacts.py, make_patches.py, verify_stack.py, cost_ledger.py, skill_eval.py, finalize_deliverables.py
    ├── npu-pipeline-analysis/             # [P1 静态拆解] 3 个脚本
    │   ├── SKILL.md
    │   ├── assets/
    │   ├── references/
    │   └── scripts/                       # scan_pipeline.py, check_pipeline_breakdown.py, probe_model_info.py
    ├── npu-baseline-benchmark/            # [P2 无打点基线] 2 个脚本
    │   ├── SKILL.md
    │   ├── references/
    │   └── scripts/                       # stage_timer.py, baseline_stats.py
    ├── npu-profiling/                     # [P4 / P7.5 Profiling] 3 个脚本
    │   ├── SKILL.md
    │   ├── references/
    │   └── scripts/                       # profile_summary.py, profile_compare.py, npu_monitor.py
    ├── npu-optimization-analysis/         # [P3 Roofline v2.0 + P4 侦察/裁判] 6 个脚本
    │   ├── SKILL.md
    │   ├── assets/                        # hardware_specs.json 及报告模板
    │   ├── references/
    │   └── scripts/                       # calibrate_hardware.py, compute_slo_bounds.py, check_slo_feasibility.py, plan_p4_scouts.py, check_optimization_analysis.py, review_experiment_reports.py
    ├── npu-op-optimize/                   # [P5/阶段五-八 异步 FIFO 队列与 P5b 叠加] 6 个脚本
    │   ├── SKILL.md
    │   ├── assets/
    │   ├── references/                    # expert-agents.md, optimization-loop.md, playbooks, fusion-op-catalog.md, warmstart-defaults.md
    │   └── scripts/                       # opt_queue.py, plan_experts.py, manage_worktree_lease.py, manage_stack_p5b.py, scan_fusion_ops.py, check_experiment_reports.py
    └── npu-precision-compare/             # [P7 精度门禁 / 独立比对] 3 个脚本
        ├── SKILL.md
        ├── references/
        └── scripts/                       # compare_outputs.py, check_training_invariants.py, check_shape_generalization.py
```

---

## 质量校验与测试

安装开发测试依赖（见 [`requirements-dev.txt`](./requirements-dev.txt)）后运行全量回归测试与 SkillEvaluator 质量检查：

```bash
# 全量单元测试、跨 Skill 契约校验、架构守卫与零 Mock 端到端集成测试（当前 273 passed）
python3 -m pytest -q

# SkillEvaluator Tier 1 静态质量检查（全部 7 个 Skill < 19,950 字符预算，Grade A）
for s in skills/*; do
  skillevaluator tier1 quality-check "$s"
done
```
