# 阶段验收清单

架构师在接收任何子 Agent 交付物前逐项检查。任何一项失败，不得进入下一阶段。

## 通用

- [ ] 产物文件存在且非空。
- [ ] 数字成对出现（基线 vs 优化后），并写清 warmup、重复次数、denoise steps、是否多卡、卡号与计时边界。
- [ ] 文件中的路径可追溯，原始日志/result.json 未被覆盖。
- [ ] 子 Agent 没有修改验收阈值或替其他角色下结论。
- [ ] 经验引用有 `experience_id`，无伪造证据。

## R0–R2

- [ ] `agent/route.json` 存在且 `status=ready`，`task` 与本次任务一致。
- [ ] `agent/input_check.json` 为 `status=ok`，无猜测输入。
- [ ] `agent/experience_recall.json` 存在且顶层为数组；无命中时明确为 `[]` 并记录 `no_match`，未跳过召回。

## R4

- [ ] `agent/result_summary.md` 存在，包含任务范围、R0–R2 门禁、经验采用/不采用、关键指标、输出件与限制。

## R5

- [ ] `agent/experience_candidates.json` 存在且顶层为数组；本次无可回收经验时明确为 `[]`。
- [ ] `agent/experience_harvest.json` 存在，`status` 为 `updated` / `partial` / `no_update`（`rejected` 必须修正后重跑）。
- [ ] 新增/更新条目有证据与适用范围；重复经验通过 `update_id` 更新而非重复新增。
- [ ] `agent/experience_recall.json` 中本次采用的经验已通过 `update_id` 回写 success / failed / inconclusive。
- [ ] `agent/result_summary.md` 第 6 节已补齐经验回收结论。

## P0–P2

- [ ] `env_info.json` 与 `model_info.json` 字段齐全；缺失项写 `unknown`。
- [ ] `baseline.json` 为无打点基线：推理 1 次 warmup + 3 次测量取平均且抖动 ≤ 10%；训练 20 step（前 10 warmup）后 10 步取平均；`stage_breakdown` 为单独打点拆解，阶段粒度到模型组件维度（推理 `preprocess` / `prompt_encode` / `image_encode`（如有）/ `dit_denoise` / `vae_decode` / `postprocess`；训练 `dataloader` / `forward` / `backward` / `optimizer` / `scheduler` / `zero_grad`，且 `forward` 含 `forward.text_encode` / `forward.vae_encode`（或 `forward.vae_decode`）/ `forward.dit` / `forward.loss` 等模型组件子阶段），不得拆到组件内部。
- [ ] `prof/baseline/manifest.json` 的 profiler 配置、rank、warmup、active/denoise steps、输入规格已记录。
- [ ] `probes.patch` 可开关，测试后源码已还原。

## P3–P6

- [ ] `optimization_candidates.json` 的 non-invasive / invasive 分组清晰，优先级可解释。
- [ ] 每个无侵入候选有单变量 patch、开关与回退方式。
- [ ] 侵入性候选只列不改，等待用户决策。
- [ ] 工作区无未提交打点代码；最终 patch 无 `StageTimer` / `NPU_TUNE_PROBE`。

## P7

- [ ] `stack_verify.json` 全部 patch `applied=true`，smoke/full 结果明确。
- [ ] `precision_report.json` 的 cosine ≥ 0.999 且 `pass=true`。
- [ ] 最终权威性能数字来自 probe 关闭的成对复测，不来自 profiling run。

## P7.5

- [ ] baseline/final manifest 的 `profiler_config`、`rank`、`warmup`、`active/denoise_steps`、`input_spec` 一致。
- [ ] `optimization_verification.md` 每个已采纳点状态合法；`failed=0`。
- [ ] 每个 `time_only` 项都有 P7 同卡 control/candidate 成对证据。
- [ ] `final_profiling_analysis.md` 与 `profile_compare.json` 的结论一致。

## P8

- [ ] `final_report.md` 严格 8 节，第 7 节有 P7.5 摘要，第 8 节有基线 vs 优化后对比。
- [ ] `final_summary.json` 与报告数字一致；`patches/index.json` 与 `all.patch` 存在。
- [ ] `validate_artifacts.py --stage P8` 通过。
