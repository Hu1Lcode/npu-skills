# npu-skills

面向 **Huawei Ascend NPU**（PyTorch / `torch_npu`）的模块化 Agent Skills 套件，覆盖 **DiT 类生成模型**与 **cosmos 类 World Model（推理与训练）**的端到端性能调优、分段性能拆解、Roofline v2.0 建模、Profiling 瓶颈诊断、4-Expert 无损多 Agent 优化与精度对齐。

项目采用 **「1 个 SOP 总控 + 6 个独立子 Skill」** 架构：

- **统一入口 R0 → R5**：无论端到端还是单个子任务，都从总控 `npu-model-tuning` 进入——先识别 `task`，再完成输入门禁，**强制经验召回后**才分派对应 Skill，随后汇总结果与输出件，最后**复盘并把可复用经验回收进经验库**。
- **端到端 SOP**：选择 `task=end_to_end` 后自动编排 P0 → P8 全流程（**主 Agent 串行编排 + P4 4-Expert 并发只读侦察 + P5a 4-Expert 无损并行筛选 + P4 独立裁判含高潜耦合派生 + P5b Layer 0→4 串行叠加 + 最多 3 轮自动重采闭环**），交付离线自包含 HTML 总报告（`final_report.html`）、各阶段详细 MD 报告、最优性能 Profiling（`prof/final/`）与可回放 `patches/`。
- **默认无损优先**：P5 默认开启 `lossless_only=true`，自动拦截量化（W8A8/FP8/INT8）、DiT Cache（TeaCache/TaylorSeer/PAB）与有损稀疏/剪枝至 `deferred_lossy_items[]`，仅在用户显式批准 `--allow-lossy` 时放行。
- **质量与安全门禁**：全部 7 个 Skill 均通过 [NVIDIA/SkillEvaluator](https://github.com/NVIDIA/SkillEvaluator) Tier 1 质量检查（**Quality 96.5–100/100 Grade A**，历史快照与回归基线见 [docs/quality-baseline.md](./docs/quality-baseline.md)）。

---

## 架构与数据流

```mermaid
flowchart LR
    U["用户调用 npu-model-tuning"] --> R0["R0-R2 入口<br/>route / input / 经验召回"]
    R0 --> R3{"R3 Skill 执行"}
    R3 -->|task=end_to_end| P0["P0 接入建档<br/>SHA-256 锚点冻结"]
    P0 --> P1["npu-pipeline-analysis<br/>P1 调用链 / probe_model_info"]
    P1 --> P2["npu-baseline-benchmark<br/>P2 无打点基线(抖动<=5%) + prof/baseline"]
    P2 --> P3["npu-optimization-analysis<br/>P3 硬件校准 + Roofline v2.0 三层下界"]
    P3 --> P4["npu-profiling + plan_p4_scouts.py<br/>P4 4-Expert 并发只读深扫 + 双轨阈值"]
    P4 --> PLAN["npu-op-optimize<br/>plan_experts.py + Layer 0"]
    PLAN --> P5A["P5a 4-Expert 无损多 Agent<br/>Wave 1 单卡并行 / Wave 2 多卡独占"]
    P5A --> P4R["P4 独立裁判 Agent<br/>accept / promote_to_full / retry / rollback / replan / compound_replan / inconclusive"]
    P4R -->|仅 accept 项| P5B["P5b manage_stack_p5b.py 串行叠加<br/>Layer 0->4, 同层降序 + 2级专家分诊/置换"]
    P5B -->|"next-round (<=3轮)<br/>prof/round_<k>"| P4
    P5B -->|收敛/达标| P7["npu-precision-compare + P7.5<br/>分级精度 / Shape 泛化 / prof/final"]
    P7 --> P8["P8 收口 + R5 经验回收<br/>final_report.html + 阶段 MD + prune"]
    R3 -->|单个子任务| SUB["对应子 Skill"]
    P8 --> END["终局交付"]
    SUB --> END
```

所有阶段通过 `<repo>/perf_reports/<YYYYMMDD>/`（简称 `<out_dir>`）交换标准化产物；完整契约见 [docs/task-input-contract.md](./docs/task-input-contract.md) 与 [docs/artifact-contracts.md](./docs/artifact-contracts.md)。

### 统一调用流程（R0 → R5）

| 阶段 | 动作 | 产物 |
|---|---|---|
| **R0** 任务识别 | 判定 `task`、`mode`、`out_dir` 与目标 Skill；不明确先问用户 | `agent/route.json` |
| **R1** 输入门禁 | 按 task 运行 `check_task_inputs.py` 检查 L1–L4；缺失则阻断询问 | `agent/input_check.json`、`agent/input_request.md` |
| **R2** 经验召回 | 分阶段隔离召回（R2 均衡冷启动 → P0 `env_setup`+硬作用域 → P3 仅 `roofline_profiling` → P4/P5 仅 `optimization{common,4专家}` 内联卡片） | `agent/experience_recall.json`、`agent/route.json` |
| **R3** Skill 执行 | `end_to_end` → P0–P8（支持 `--profile lite`）；其他 task → 对应子 Skill | 各阶段标准产物 |
| **R4** 结果总结 | 汇总门禁状态、关键指标、成本账本与经验使用情况 | `agent/result_summary.md` + `final_report.html` |
| **R5** 经验回收 | `harvest_experience.py --draft` + 召回闭环回写；写本地 Skill 库并 `experience.py promote` 自动分片回合 Git 仓（78 条：Roofline 13 / Env 18 / Opt 47） | `agent/experience_candidates.json`、`agent/experience_harvest.json` |

---

## Skills 总览

| 类型 | Skill | 对应阶段 | 核心能力与规范化输出 |
| --- | --- | --- | --- |
| **SOP 总控** | [`npu-model-tuning`](./skills/npu-model-tuning/SKILL.md) | P0–P8 编排 | 状态机与 SHA-256 锚点冻结、Lite/Full 档位、Cost Ledger、Knowledge On/Off 评测、P8 `finalize_deliverables.py`（离线 `final_report.html` + 保留阶段 MD / `prof/final/` / `patches/` + 清理临时产物）与经验库 |
| **子 Skill** | [`npu-pipeline-analysis`](./skills/npu-pipeline-analysis/SKILL.md) | P1 | 静态调用链拆解（`pipeline_breakdown.md`）+ 1-step Forward Hook 采样器（`probe_model_info.py`） |
| **子 Skill** | [`npu-baseline-benchmark`](./skills/npu-baseline-benchmark/SKILL.md) | P2 | 无打点基线（抖动 `≤ 5%` + `cv_pct` / `noise_floor_pct`）、AB/BA 配对统计（Student-t 95% CI）、分段打点与 `prof/baseline/` |
| **子 Skill** | [`npu-profiling`](./skills/npu-profiling/SKILL.md) | P4 / P7.5 | `torch_npu.profiler` + `npu-smi` 瓶颈分型与 `baseline` vs `final` 对比矩阵 |
| **子 Skill** | [`npu-optimization-analysis`](./skills/npu-optimization-analysis/SKILL.md) | P3 + P4 | 硬件微基准校准（`calibrate_hardware.py`）、**Roofline v2.0 三层下界**、**`plan_p4_scouts.py`**（4-Expert 并发侦察 + 组件覆盖矩阵 + 双轨阈值）及**独立裁判**（含高潜 `compound_replan`） |
| **子 Skill** | [`npu-op-optimize`](./skills/npu-op-optimize/SKILL.md) | P5 | **`plan_experts.py`**（4-Expert 无损动态路由、有损拦截、冲突组预检、Wave 1/2 租约）+ **`manage_worktree_lease.py`**（卡锁/隔离 worktree/超时强杀）+ **`manage_stack_p5b.py`**（P5b Layer 0→4 同层实测降序、Tier 1/2 专家冲突分诊与实测胜者置换） |
| **子 Skill** | [`npu-precision-compare`](./skills/npu-precision-compare/SKILL.md) | P7 / 独立 | 分级精度门禁（`lossless` / `op_approx` / `algorithmic`）、训练不变量检查（`check_training_invariants.py`）与多 Shape 泛化冒烟门禁（`check_shape_generalization.py`） |

---

## 统一任务输入契约

- **L1（必填）**：`task`、`mode`（`inference` / `training`）、`out_dir`。
- **L2（按需）**：`repo`、`entry`、`devices`、`env`；或 `profile_dir`、`reference` / `candidate`。
- **L3（按需）**：`metric`、`target`（支持绝对时间目标或 `--target best_effort`/`--no-slo` 无 SLO 模式，**均强制计算 P3 Roofline v2.0**）；`precision_threshold` 默认 `0.999`、`baseline_runs` 默认 `3`、**`jitter_threshold_pct` 默认 `5`**。
- **L4（按需）**：`change_scope`、`forbidden_techniques`、`time_budget`、`allow_invasive`、`experience_store`。

缺失必填输入时统一阻断并生成 `<out_dir>/agent/input_request.md` 向用户询问，禁止猜测。

---

## 快速安装

```bash
git clone https://github.com/Hu1Lcode/npu-skills.git
cd npu-skills

# 一键安装全部 7 个 Skill（Codex/Agents 分别改为 ~/.codex/skills 或 ~/.agents/skills）
mkdir -p ~/.claude/skills
for s in skills/*; do
  ln -sfn "$(pwd)/$s" ~/.claude/skills/"$(basename "$s")"
done
```

---

## 仓库结构

```text
npu-skills/
├── README.md
├── docs/
│   ├── artifact-contracts.md              # 阶段产物契约与终局 HTML/MD 保留白名单
│   ├── quality-baseline.md                # SkillEvaluator 质量基线
│   └── task-input-contract.md             # L1–L4 统一任务输入契约
├── tests/                                 # 246+ 自动化回归与架构一致性测试
└── skills/
    ├── npu-model-tuning/                  # [SOP 总控]
    │   ├── SKILL.md
    │   ├── assets/                        # 模板、expert_rules.json、handoff/context-pack、experience/{roofline-profiling,env-setup,optimization/*}.json
    │   ├── references/                    # multi-agent-workflow.md, report-template.md, cli-and-troubleshooting.md
    │   └── scripts/                       # route_task.py, harvest_experience.py, check_task_inputs.py, env_check.py, check_cards.py, experience.py, verify_stack.py, make_patches.py, sop_state.py, validate_artifacts.py, cost_ledger.py, skill_eval.py, finalize_deliverables.py
    ├── npu-pipeline-analysis/             # [P1]
    │   ├── SKILL.md
    │   ├── assets/
    │   ├── references/
    │   └── scripts/                       # scan_pipeline.py, check_pipeline_breakdown.py, probe_model_info.py
    ├── npu-baseline-benchmark/            # [P2]
    │   ├── SKILL.md
    │   ├── references/
    │   └── scripts/                       # stage_timer.py, baseline_stats.py
    ├── npu-profiling/                     # [P4 / P7.5]
    │   ├── SKILL.md
    │   ├── references/
    │   └── scripts/                       # profile_summary.py, profile_compare.py, npu_monitor.py
    ├── npu-optimization-analysis/         # [P3 + P4 裁判]
    │   ├── SKILL.md
    │   ├── assets/                        # hardware_specs.json 及报告模板
    │   ├── references/
    │   └── scripts/                       # calibrate_hardware.py, compute_slo_bounds.py, check_slo_feasibility.py, plan_p4_scouts.py, check_optimization_analysis.py, review_experiment_reports.py
    ├── npu-op-optimize/                   # [P5 4-Expert 无损执行]
    │   ├── SKILL.md
    │   ├── assets/
    │   ├── references/                    # expert-agents.md, optimization-loop.md, playbooks, fusion-op-catalog.md, warmstart-defaults.md
    │   └── scripts/                       # plan_experts.py, manage_worktree_lease.py, manage_stack_p5b.py, scan_fusion_ops.py, check_experiment_reports.py
    └── npu-precision-compare/             # [P7 / 独立]
        ├── SKILL.md
        ├── references/
        └── scripts/                       # compare_outputs.py, check_training_invariants.py, check_shape_generalization.py
```

---

## 质量校验与测试

```bash
python3 -m pytest -q
for s in skills/*; do
  skillevaluator tier1 quality-check "$s"
done
```
