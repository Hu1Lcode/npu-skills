# 质量基线（Milestone 0）

记录时间：2026-12-01。本文件是后续逐 Skill 优化的回归基线：任何改动后，六个 Skill 的 Tier 1 状态不得低于本基线，pytest 必须全部通过。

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

## pytest 基线

```bash
uv run --no-project --with pytest --with numpy pytest -q
```

结果：`41 passed`。

覆盖范围：

- `tests/test_scripts_smoke.py`：13 个脚本的语法、`--help`、跨 Skill 依赖、SKILL.md 引用与 frontmatter 一致性；
- `tests/test_artifact_schemas.py`：`docs/artifact-contracts.md` 中核心产物契约（基线、精度、Profile 对比、manifest、栈验证、patch 索引、经验库）与关键脚本的兼容性。

依赖清单见仓库根目录 `requirements-dev.txt`。
