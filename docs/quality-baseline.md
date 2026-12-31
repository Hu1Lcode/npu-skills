# 质量基线

最近更新：2026-12-31。本文件记录 `npu-skills` 当前架构的回归基线：任何改动后，七个 Skill 的 `SKILL.md` 字符数必须严格 `< 19,950`（`npu-model-tuning/SKILL.md` 目标 `< 18,800`），pytest 必须全部通过。

## 当前架构摘要（2026-12-31）

- **L0 薄总控（Thin Orchestrator）+ 一次性纯净阶段 Worker**：`sop_state.py` 新增 `dispatch-pack`（覆盖 P0–P8 与 `P4_P5a_queue` 四类子模板）与 `note`（`agent/running_notes.md` 去重且硬限 ≤50 行），`state.schema.json` 增加可选 `orchestration_mode`；
- **L1 独立队列管家托管的异步 FIFO 流水线（四权分离）**：`opt_queue.py`（36 脚本之一）实现入队有损拦截（共享 `expert_rules.json`）、阶段五 4× Scout 并发入队、阶段六严格单并发一次性 Executor、每项新建一次性独立 Hard-Gate Verifier Worker（`gate-check` 锁死禁绕过与 `screen → full` 自动重入队）、阶段七原专家多并发 `review-commit`（`max_revisions=2`、`delta_from_prev` 去重、全局 `max_experiments` 封顶）；`manage_stack_p5b.py` 双源兼容 `opt_queue.json` 与 `experiment_review.json`；
- **A1–A4 契约闭环**：P8 先完成 R4/R5 经验沉淀校验再 `--prune`；`plan_experts.py` 顶层剥离 `layer0_warmstart[]` 并自动派生符合 `check_candidates()` 的 `artifacts/optimization_candidates.json`；`npu-profiling` 默认落盘 `artifacts/profile_summary.json` 供 `route_task.py` 提取长尾症状；
- **Roofline v2.0（P3）**：`calibrate_hardware.py` 上板微基准标定与规格异常检测（`exit 3`）+ 四维硬件规格 + 分段可加三层下界（`T_emp` / `T_hw_achievable` / `T_hw`）+ 6 桶 kernel 诊断 + `best_effort` 无 SLO 压榨模式；
- **P4 4-Expert 并发只读侦察**：`plan_p4_scouts.py` 分配组件覆盖矩阵（全部 `>=5%` 组件），双轨立项阈值（全局 `>= max(2.0%, noise_floor_pct)` 或阶段 `>=10%`），支持最多 3 轮瓶颈迁移重采（`prof/round_<k>/`）；
- **P5a 4-Expert 无损并行筛选**：`plan_experts.py` + `manage_worktree_lease.py` 动态 `+Add/-Prune` 四个无损专家（Layer 1–4），默认拦截量化/DiT Cache/稀疏剪枝至 `deferred_lossy_items[]`；
- **P4 独立裁判与单测/E2E 防误收**：`review_experiment_reports.py` 输出 `accept`（含 `partial_accept`）/ `promote_to_full`（`tier=screen` 强制补跑 `tier=full`）/ `retry` / `rollback` / `replan`（含 `compound_replan`）/ `inconclusive`（`drop_no_e2e_gain` 默认回滚且不写死为全局 `anti_pattern`）；
- **P5b 串行叠加状态机与两级专家冲突分诊**：`manage_stack_p5b.py` 维护 `artifacts/p5b_stack.json`（跨层 Layer 0→4、同层按 P5a 实测 `standalone_gain_pct` 降序、禁 `tier=screen`、零收益仅限合规 `enabler`），冲突先 Tier 1 同专家再 Tier 2 跨专家共享资源，`swap`/`adapt` 须实测通过 `resolve` 硬门禁，高价值冲突对（均 `>=5%`）喂给下轮 `compound_replan`；
- **Scheme A 经验库（3 领域 × 7 分片，78 条）**：`roofline-profiling.json`(13)、`env-setup.json`(18)、`optimization/{common,cpu_host,npu_compute,comm_parallel,memory_graph}.json`(47)；`route_task.py --stage P0/P3/P4` 分阶段隔离召回，R5 写本地 Skill 经验库并经 `experience.py promote` 回合 Git 仓；
- **P7/P7.5/P8 收口**：分级精度门禁（`lossless`/`op_approx`/`algorithmic`）、训练不变量与多 Shape 泛化检查、`mechanism_verified` 须附 `enabler`/E2E 净收益证据、`finalize_deliverables.py --prune` 导出离线 `final_report.html` 并按白名单保留交付物。

## 工具版本与 SkillEvaluator 历史快照（2026-12-03）

| 工具 | 版本 |
|---|---|
| [NVIDIA/SkillEvaluator](https://github.com/NVIDIA/SkillEvaluator) | 1.3.1 |
| SkillSpector | 2.13.7 |
| Python | 3.13 |

> 注：下表为 `2026-12-03` 在离线环境执行 `skillevaluator tier1 --no-llm` 的历史静态快照；当前远端环境未安装 `skillevaluator`，本仓通过 `tests/test_rsi_hardening.py::test_skill_md_char_budget` 与 `tests/test_scripts_smoke.py` 持续回归结构、引用、孤立文件与 `< 19,950` 字符预算。

| Skill | Tier 1 状态（2026-12-03） | 阻止级错误 | Quality（2026-12-03） |
|---|---|---:|---|
| `npu-model-tuning` | passed | 0 | 96.5/100 · Grade A |
| `npu-pipeline-analysis` | passed | 0 | 100/100 · Grade A |
| `npu-baseline-benchmark` | passed | 0 | 100/100 · Grade A |
| `npu-profiling` | passed | 0 | 100/100 · Grade A |
| `npu-optimization-analysis` | passed | 0 | 100/100 · Grade A |
| `npu-op-optimize` | passed | 0 | 100/100 · Grade A |
| `npu-precision-compare` | passed | 0 | 100/100 · Grade A |

## pytest 基线（2026-12-31）

```bash
python3 -m pytest -q
```

结果：`273 passed`（共 23 个测试模块，新增 `test_thin_orchestrator.py`、`test_opt_queue.py`、`test_e2e_pipeline_integration.py`、`test_logic_fixes.py`、`test_best_effort_mode.py`）：

- `tests/test_thin_orchestrator.py`：`sop_state.py init/note/dispatch-pack`、50 行 FIFO 淘汰、`plan_experts.py` 自动派生 `optimization_candidates.json` 与 Layer 0 剥离、`profile_summary.json` P4 告警；
- `tests/test_opt_queue.py`：`opt_queue.py` FIFO、有损拦截、阶段六单并发、独立 `gate-check` 锁死、`screen → promote_to_full`、三重熔断、排空审计与 P5b 双源对接；
- `tests/test_e2e_pipeline_integration.py`：零 Mock 端到端全链路集成测试（P0–P8 & R5）；
- `tests/test_logic_fixes.py` / `tests/test_best_effort_mode.py`：10 项逻辑漏洞修复与无 SLO `best_effort` 模式回归；

- `tests/test_scripts_smoke.py`：全脚本语法、`--help`、跨 Skill 依赖、SKILL.md 引用与 frontmatter 一致性；
- `tests/test_artifact_schemas.py`：`docs/artifact-contracts.md` 核心契约与历史 JSONL 回退兼容；
- `tests/test_sop_workflow.py`：R0–R5、`sop_state.py`、`validate_artifacts.py`、`route_task.py`、`harvest_experience.py`、`make_patches.py`、`verify_stack.py`、`env_check.py`；
- `tests/test_pipeline_analysis.py`：静态扫描、五节报告校验与 P1 委托门禁；
- `tests/test_profiling.py`：`profile_summary.py` 列名兼容与聚合；
- `tests/test_optimization_analysis.py`：P3/P4 输入契约、SLO 判定、代码逻辑双轨分析；
- `tests/test_roofline_v2.py`：硬件微基准校准、异常检测、分段可加三层下界与 6 桶诊断；
- `tests/test_experiment_reports.py`：逐项实验报告完整性、`p6_gate`、`screen -> promote_to_full` 与 `inconclusive`/`drop_no_e2e_gain` 复核；
- `tests/test_multi_expert_opt.py`：4-Expert 动态 `+Add/-Prune`、有损拦截与 Wave 1/2 租约；
- `tests/test_multi_round_p4_scouts.py`：P4 并发只读侦察、组件覆盖矩阵、双轨阈值与 Round 2/3 自动收敛；
- `tests/test_p0_rsi_upgrades.py` / `test_p1_dit_upgrades.py` / `test_p2_l4_upgrades.py`：SHA-256 锚点冻结、分级精度、训练不变量、多 Shape 泛化、Cost Ledger 与 Knowledge On/Off 评估；
- `tests/test_experience_pipeline.py` / `test_experience_taxonomy.py`：Scheme A 3 领域 × 7 分片、阶段隔离召回、本地库回合与反模式边界；
- `tests/test_p5b_stack_manager.py`：`manage_stack_p5b.py` 同层实测降序、快速剪枝、Tier 1/Tier 2 专家冲突分诊、实测胜者置换硬门禁与冲突对喂给 `compound_replan`；
- `tests/test_finalize_deliverables.py`：离线 HTML 总报告（含 Roofline v2 理论极限与达成率）与白名单清理；
- `tests/test_rsi_hardening.py`：冲突组预检、隔离卡锁/超时强杀、无孤立文件、历史遗留词回归守卫与 `SKILL.md` `< 19,950` 字符预算。

依赖清单见仓库根目录 `requirements-dev.txt`。
