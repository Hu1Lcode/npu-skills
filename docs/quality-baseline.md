# 质量基线

记录时间：2026-12-03。本文件是后续逐 Skill 优化的回归基线：任何改动后，七个 Skill 的 Tier 1 状态不得低于本基线，pytest 必须全部通过。

本轮新增 `npu-optimization-analysis`（P3 SLO 可行性、P4 优化点分析与 P4 实验复核，只分析/复核不执行）：SLO 只接受绝对时间目标（推理 `e2e_ms`、训练 `s_per_step`），P3 计算 `T_emp`（step_trace_time.csv 的 Computing + Communication，训练按有效 step 取平均）与 `T_hw`（Roofline，缺失时 profiler 利用率回退），输出 `feasible` / `marginal` / `infeasible` / `undetermined` 并作为 P5 门禁；P4 复用 P2 的 `prof/baseline/`，不重采，按**代码逻辑审查 + profiling 热点审查双轨**合并输出一份排序优化点清单：`analysis_track=both` 给收益区间，代码-only 项 `gain_basis=pending_measurement` + `measurement_plan`，并区分 `do_not_pursue`。P2 的 `prof/baseline/` 被明确为唯一标准采集点，同时供 P3、P4 与 P7.5 使用。P5 采用 **P5a 并行单点筛选 + P5b 串行叠加**：P5a 每项实验一个 Agent、一个变量、一张独占空闲卡，从同一冻结基线出发，输出 `experiment_reports/<id>.md` 与 `artifacts/experiment_reports.json`（含 `standalone_gain`、`execution`、`p6_gate`）；每项单点完成后立即跑 P6 安全红线，再由 P4 用 `analysis_scope=experiment_review` 复核并给出 `accept` / `retry` / `rollback` / `replan`；只有 `accept` 项进入 P5b，按顺序串行叠加，每步复测 P2 + P6 并记录 `stacked_gain`，最终以全栈复测为准。

此前已完成：统一 L1–L4 任务输入契约、静态扫描器、五节报告校验器与 P1 门禁委托；基线协议为“先无打点测量（推理 1 warmup + 3 次取平均；训练 20 step 后 10 步取平均）→ 再按调用链打点拆解”，且训练 `stage_breakdown` 必须在 `forward` 内拆出 text_encode / VAE / DiT / loss 等组件子阶段。阶段拆解的最小粒度明确为模型组件维度：推理 preprocess / text_encoder / DiT / VAE / postprocess，训练 dataloader / forward / backward / optimizer / scheduler / zero_grad，forward 内仅拆到 text_encode / VAE / DiT / loss 等组件，不再向组件内部继续拆。

## 工具版本

| 工具 | 版本 |
|---|---|
| [NVIDIA/SkillEvaluator](https://github.com/NVIDIA/SkillEvaluator) | 1.3.1 |
| SkillSpector | 2.13.7 |
| Python | 3.13 |

运行命令（无 API Key 的静态 Tier 1）：

```bash
for s in skills/*; do
  uvx --python 3.13 --from "skillevaluator[all]" skillevaluator tier1 "$s" --no-llm
done
```

## SkillEvaluator Tier 1 基线

| Skill | Tier 1 状态 | 阻止级错误 | 未完成扫描 | Quality |
|---|---|---:|---|---|
| `npu-model-tuning` | passed | 0 | 无 | 96.5/100 · Grade A |
| `npu-pipeline-analysis` | passed | 0 | 无 | 100/100 · Grade A |
| `npu-baseline-benchmark` | passed | 0 | 无 | 100/100 · Grade A |
| `npu-profiling` | passed | 0 | 无 | 100/100 · Grade A |
| `npu-optimization-analysis` | passed | 0 | 无 | 100/100 · Grade A |
| `npu-op-optimize` | passed | 0 | 无 | 100/100 · Grade A |
| `npu-precision-compare` | passed | 0 | 无 | 100/100 · Grade A |

说明：

- 六个既有 Skill 均通过 Tier 1 的 11 项阻断检查（schema、version、security、PII、license、code-integrity、dependency、unicode、quality、lint、harness）。
- `npu-optimization-analysis` 本轮在离线缓存环境完成 10/10 项静态检查（`version` 为 N/A）；安全项改用同版本 SkillSpector v2.13.7 独立扫描，结果 `SAFE`（risk 15 / LOW，仅 2 条非阻断 MEDIUM：LP3 工具范围声明、AE4 Unicode 提示）。
- Tier 1 的 `--no-llm` 模式不运行 Tier 2/3，因此报告中的 `publication_status` 为 `incomplete` 属于预期，不作为本基线门禁；发布级评估需另行提供 Tier 2/3 证据。
- Security Scan 可能存在非阻断的 medium/low 提示（如脚本中的 `subprocess` 调用与 magic number）；以 `overall_status=passed` 且无 high/critical 为准。
- 历史经验库文件从 JSONL 迁移为 JSON 数组，是为了让 SkillSpector 能完整静态解析经验数据；`experience.py` 仍兼容读取旧的 JSONL 库。
- `npu-model-tuning` 与 `npu-optimization-analysis` 的 OpenClaw harness 提示 SKILL.md 读取预算偏高（HARNESS-LOW，不计入阻断或 Quality 分数）；后续可继续把细节下沉到 `references/`。
- `npu-model-tuning` 的 Quality 为 96.5/100（Grade A）：非阻断项为 description 接近 200 字符上限、SKILL.md 约 5.5k tokens（Efficiency 85）；Tier 1 与 Correctness/Reliability 均为满分。
- `npu-pipeline-analysis` 本轮已消除脚本 `deep_nesting` 提示；剩余非阻断提示为工具范围声明（LP3）、脚本 magic numbers 与作者邮箱缺失，均不影响 Tier 1 `passed` 与 Quality 100/100。

## pytest 基线

```bash
uv run --no-project --with pytest --with numpy pytest -q
```

结果：`156 passed`。

覆盖范围：

- `tests/test_scripts_smoke.py`：25 个脚本的语法、`--help`、跨 Skill 依赖、SKILL.md 引用与 frontmatter 一致性；
- `tests/test_artifact_schemas.py`：`docs/artifact-contracts.md` 中核心产物契约（基线、精度、Profile 对比、manifest、栈验证、patch 索引、经验库、SLO 可行性、优化点分析）与关键脚本的兼容性；
- `tests/test_sop_workflow.py`：`sop_state.py` 初始化/推进/恢复、`validate_artifacts.py` P0/P3/P4/P7.5/P8/R5 门禁（P3 SLO 产物、P5 SLO 阻断与决策、manifest 同口径、`failed` 阻断、报告 8 节、经验回收状态）、`experience.py` verified 证据/去重/`--store`、`route_task.py` 任务路由/经验召回、`harvest_experience.py` 新增/去重/更新、`make_patches.py` 脏工作区/probe 过滤、`verify_stack.py` smoke/full 顺序与跳过逻辑、`env_check.py` 可见卡映射；
- `tests/test_pipeline_analysis.py`：`scan_pipeline.py` 推理/训练模式建议与 `--suggest-only`、`pipeline_breakdown.md` 五节结构/`file:line`/`pipeline_map.json` 校验、统一输入契约的缺失阻断与任务矩阵、`sop_state.py` 输入块、P1 校验委托；
- `tests/test_optimization_analysis.py`：30 项 —— `optimization_analysis` 输入契约（`analysis_scope` / SLO 绝对时间校验 / 优化点范围要求 `repo`）、`compute_slo_bounds.py` 的 T_emp/T_hw 计算（含 profiler 利用率回退、profiler 采集开销归一与目标单位换算）与 feasible/marginal/infeasible/undetermined 判定、P3/P4 报告与 JSON 校验（含代码逻辑 `pending_measurement` 与 `measurement_plan`）、P5 SLO 门禁。
- `tests/test_profiling.py`：3 项 —— `profile_summary.py` 在 `kernel_details.csv` 无 `Task Type` 时按 `Accelerator Core` 聚合、同时存在时优先 `Task Type`，并兼容单数 `op_statistic.csv` 文件名。
- `tests/test_experiment_reports.py`：13 项 —— `analysis_scope=experiment_review` 输入契约、`check_experiment_reports.py` 对逐项实验报告完整性/`execution` 独占卡证据/精度门禁/`p6_gate` 一致性校验、`review_experiment_reports.py` 的 `accept` / `retry` / `rollback` / `replan` 复核判定（含 P6 缺失与其他影响失败）。

依赖清单见仓库根目录 `requirements-dev.txt`。
