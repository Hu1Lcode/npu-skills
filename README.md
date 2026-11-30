# npu-skills

Ascend NPU 模型性能调优与精度对齐的模块化 Agent Skills 集合（**1 个 SOP 总控 + 5 个独立子 Skill**）。

每个子 Skill 均具备规范化的输入/输出契约（详见 [docs/artifact-contracts.md](./docs/artifact-contracts.md)），既可以通过总控 SOP 端到端完成全流程调优，也可以按需单独或局部组合调用任意子阶段。

## Skills 总览

| 类型 | Skill | 对应阶段 | 说明 |
|---|---|---|---|
| **SOP 总控** | [`npu-model-tuning`](./skills/npu-model-tuning/SKILL.md) | P0–P8 编排 | Ascend NPU 上 DiT / World Model 端到端性能调优 SOP：P0 环境与模型建档、经验召回、多 Agent / 单 Agent 串联 5 个子 Skill、P7 全栈集成验证、P8 固定 8 节报告与 patch 导出。 |
| **子 Skill** | [`npu-pipeline-analysis`](./skills/npu-pipeline-analysis/SKILL.md) | P1 | 纯静态调用链拆解：定位入口 → Pipeline → 模型组件与算子 `file:line`，产出 `pipeline_breakdown.md`（含 Mermaid 与打点位）。 |
| **子 Skill** | [`npu-baseline-benchmark`](./skills/npu-baseline-benchmark/SKILL.md) | P2 | 可开关同步分段打点（`NPU_TUNE_PROBE=1`）与 3 次独立基线测量（抖动 ≤ 10% 门禁），产出 `baseline.json` 与 `probes.patch`。 |
| **子 Skill** | [`npu-profiling`](./skills/npu-profiling/SKILL.md) | P4 | `torch_npu.profiler` 采集与 `npu-smi` 遥测，或直接分析已有 `prof/` 目录，输出瓶颈分型、热点算子与 `profiling_analysis.md`。 |
| **子 Skill** | [`npu-op-optimize`](./skills/npu-op-optimize/SKILL.md) | P3 + P5 | 本机 `torch_npu` 融合算子扫描、无侵入环境变量/算子单变量优化迭代，以及按预期收益降序排列的 `invasive_candidates.md`。 |
| **子 Skill** | [`npu-precision-compare`](./skills/npu-precision-compare/SKILL.md) | P7 / 独立 | 张量/图像/视频输出级精度对比（主判据 `cosine >= 0.999` + PSNR/SSIM）与未达标时的 forward hook 逐层对齐排查。 |

## 常用组合模式

- **端到端调优**：直接触发 `npu-model-tuning`（自动串联 P0 → P8）。
- **仅做调用链分析 + 性能拆解**：顺序调用 `npu-pipeline-analysis` → `npu-baseline-benchmark`。
- **仅做 Profiling 诊断**：直接调用 `npu-profiling`（支持传入已有 `prof/` 目录）。
- **仅做日常精度对齐**：直接调用 `npu-precision-compare`（支持 `.pt/.pth/.npy`、图像、视频与逐层 dump）。
