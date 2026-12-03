# 质量基线

记录时间：2026-12-02。本文件是后续逐 Skill 优化的回归基线：任何改动后，六个 Skill 的 Tier 1 状态不得低于本基线，pytest 必须全部通过。本轮在 Milestone 1（`npu-model-tuning` 第一轮增强）基础上完成 `npu-pipeline-analysis` 重构与 `npu-baseline-benchmark` 协议调整：统一 L1–L4 任务输入契约、静态扫描器、五节报告校验器与 P1 门禁委托；基线改为“先无打点测量（推理 1 warmup + 3 次取平均；训练 20 step 后 10 步取平均）→ 再按调用链打点拆解”，且训练 `stage_breakdown` 必须在 `forward` 内拆出 text_encode / VAE / DiT / loss 等组件子阶段。阶段拆解的最小粒度明确为模型组件维度：推理 preprocess / text_encoder / DiT / VAE / postprocess，训练 dataloader / forward / backward / optimizer / scheduler / zero_grad，forward 内仅拆到 text_encode / VAE / DiT / loss 等组件，不再向组件内部继续拆。重新跑完全量 pytest。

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
| `npu-model-tuning` | passed | 0 | 无 | 100/100 · Grade A |
| `npu-pipeline-analysis` | passed | 0 | 无 | 100/100 · Grade A |
| `npu-baseline-benchmark` | passed | 0 | 无 | 100/100 · Grade A |
| `npu-profiling` | passed | 0 | 无 | 100/100 · Grade A |
| `npu-op-optimize` | passed | 0 | 无 | 100/100 · Grade A |
| `npu-precision-compare` | passed | 0 | 无 | 100/100 · Grade A |

说明：

- 六个 Skill 均通过 Tier 1 的 11 项阻断检查（schema、version、security、PII、license、code-integrity、dependency、unicode、quality、lint、harness）。
- Tier 1 的 `--no-llm` 模式不运行 Tier 2/3，因此报告中的 `publication_status` 为 `incomplete` 属于预期，不作为本基线门禁；发布级评估需另行提供 Tier 2/3 证据。
- Security Scan 可能存在非阻断的 medium/low 提示（如脚本中的 `subprocess` 调用与 magic number）；以 `overall_status=passed` 且无 high/critical 为准。
- 历史经验库文件从 JSONL 迁移为 JSON 数组，是为了让 SkillSpector 能完整静态解析经验数据；`experience.py` 仍兼容读取旧的 JSONL 库。
- `npu-model-tuning` 的 OpenClaw harness 提示 SKILL.md 读取预算偏高（HARNESS-LOW，不计入阻断或 Quality 分数）；后续可继续把细节下沉到 `references/`。
- `npu-pipeline-analysis` 本轮已消除脚本 `deep_nesting` 提示；剩余非阻断提示为工具范围声明（LP3）、脚本 magic numbers 与作者邮箱缺失，均不影响 Tier 1 `passed` 与 Quality 100/100。

## pytest 基线

```bash
uv run --no-project --with pytest --with numpy pytest -q
```

结果：`98 passed`。

覆盖范围：

- `tests/test_scripts_smoke.py`：18 个脚本的语法、`--help`、跨 Skill 依赖、SKILL.md 引用与 frontmatter 一致性；
- `tests/test_artifact_schemas.py`：`docs/artifact-contracts.md` 中核心产物契约（基线、精度、Profile 对比、manifest、栈验证、patch 索引、经验库）与关键脚本的兼容性；
- `tests/test_sop_workflow.py`：`sop_state.py` 初始化/推进/恢复、`validate_artifacts.py` P0/P7.5/P8/R5 门禁（manifest 同口径、`failed` 阻断、报告 8 节、经验回收状态）、`experience.py` verified 证据/去重/`--store`、`route_task.py` 任务路由/经验召回、`harvest_experience.py` 新增/去重/更新、`make_patches.py` 脏工作区/probe 过滤、`verify_stack.py` smoke/full 顺序与跳过逻辑、`env_check.py` 可见卡映射；
- `tests/test_pipeline_analysis.py`：`scan_pipeline.py` 推理/训练模式建议与 `--suggest-only`、`pipeline_breakdown.md` 五节结构/`file:line`/`pipeline_map.json` 校验、统一输入契约的缺失阻断与任务矩阵、`sop_state.py` 输入块、P1 校验委托。

依赖清单见仓库根目录 `requirements-dev.txt`。
