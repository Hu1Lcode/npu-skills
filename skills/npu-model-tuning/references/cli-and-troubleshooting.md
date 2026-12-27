# CLI 调用示例与 Troubleshooting（`npu-model-tuning`）

> 本文件承接 `SKILL.md` 中的命令示例与排障表，保持主技能文件简洁（<5000 tokens）。

## 调用示例

```bash
# 环境采集
python scripts/env_check.py --repo <repo> --json > <out_dir>/artifacts/env_info.json

# R0/R2 统一入口：分阶段隔离经验召回（--stage P0/P3/P4；必须先通过 check_task_inputs.py）
python scripts/route_task.py --task end_to_end --out-dir <out_dir> --stage P4 --world-size 1 --query "DiT AICPU"

# 补充召回（可选）：按领域/专家分片检索
python scripts/experience.py search --expert-role npu_compute --include-common --query "RMSNorm" --json /tmp/experience_extra.json

# R5 经验回收：先生成草稿与召回回写桩，写本地 Skill 库后按分片 promote 回合 Git 仓
python scripts/harvest_experience.py --out-dir <out_dir> --draft
python scripts/harvest_experience.py --out-dir <out_dir>
python scripts/experience.py promote --from <local_skill_store> --to <repo_store> --dry-run

# P5b 串行叠加状态机（跨层 Layer 0->4、同层 P5a 实测降序、两级专家冲突分诊与实测胜者置换）
python ../npu-op-optimize/scripts/manage_stack_p5b.py init --out-dir <out_dir>
python ../npu-op-optimize/scripts/manage_stack_p5b.py status --out-dir <out_dir>

# 全栈 patch 导出、校验与终局打包（P7 先 make_patches 再 verify_stack，P8 finalize_deliverables）
python scripts/make_patches.py --repo <repo> --base <sha> --output <out_dir>/patches
python scripts/verify_stack.py --repo <repo> --base <sha> --patches <out_dir>/patches \
  --smoke-command "bash run.sh --smoke" --full-command "bash run.sh"
python scripts/finalize_deliverables.py --out-dir <out_dir> --prune

# 输入检查 → 初始化 / 冻结只读锚点 / 恢复 SOP 状态 / 多轮迭代 / 产物校验
python scripts/check_task_inputs.py --task end_to_end --mode inference --repo <repo> \
  --entry <entry> --devices <devices> --out-dir <out_dir> --metric e2e_ms --target "<= 800"
python scripts/sop_state.py init --out-dir <out_dir> --repo <repo> --task end_to_end \
  --mode inference --entry <entry> --devices <devices> --metric e2e_ms --target "<= 800" \
  --freeze-file eval.py
python scripts/sop_state.py verify-frozen --out-dir <out_dir>
python scripts/sop_state.py next-round --out-dir <out_dir> --gain-pct 5.2
python scripts/sop_state.py resume --out-dir <out_dir>
python scripts/validate_artifacts.py --out-dir <out_dir> --stage P7.5

# P2 全口径成本账本与 Knowledge On/Off 对照评估
python scripts/cost_ledger.py record --out-dir <out_dir> --phase P5 --outcome failed --npu-seconds 180 --num-cards 1 --llm-input-tokens 12000 --llm-output-tokens 1500 --opt-id OA-01
python scripts/cost_ledger.py summary --out-dir <out_dir> --json <out_dir>/artifacts/cost_summary.json
python scripts/skill_eval.py --on on_runs.json --off off_runs.json --json skill_eval.json --markdown skill_eval.md
```

## Troubleshooting

| Error / 现象 | Cause | Solution |
|---|---|---|
| 只有代码目录没有启动脚本 | 缺少执行入口，无法准确拆解调用链 | 在 P0 暂停并请用户补充启动脚本或完整命令 |
| `scripts/verify_stack.py` 报 patch 冲突 | 并行候选基于不同基线修改同一文件 | 退回基于当前集成栈重新生成该优化点 patch 后复验 |
| `make_patches.py` 拒绝脏工作区 | 有未提交源码改动 | 先提交/还原源码，或把 `--output` 放到 `perf_reports/` 之外；不要绕过检查 |
| `validate_artifacts.py` 报只读锚点被篡改 | 冻结的评测/参考/loss 文件 SHA-256 发生变化 | 恢复原文件或核查是否发生了非法改动，禁止绕过 |
| `validate_artifacts.py` 报 manifest 不同口径 | baseline/final 的 profiler 配置、rank、warmup、active/denoise steps 或输入规格不一致 | 按 `prof/baseline/manifest.json` 重采 `prof/final/` 后重跑 |
| `validate_artifacts.py` 报 `failed` 项 | 优化点机制证据缺失且无性能证据 | 回查 patch 命中/环境变量/fallback，必要时回滚并重采 final profile |
| `sop_state.py` 报 state 校验失败 | state.json 被手工改坏或阶段非法 | 用 `sop_state.py init --force` 重建，或修正到合法阶段后 `resume` |
| `harvest_experience.py` 报 `rejected` | 所有候选与已有经验重复或证据不足 | 按提示改用 `update_id` 更新，或补齐 `source_run`/`evidence` 后重跑 |
| `harvest_experience.py` 报缺少候选文件 | 未复盘或跳过了 R5 | 无经验时把 `agent/experience_candidates.json` 写为 `[]`，再运行脚本记录 `no_update`，不得跳过 |
| 宿主环境不支持多 Agent 工具 | 当前宿主未启用子代理工具 | 自动降级为单 Agent 顺序执行并在 `<out_dir>/agent/plan.md` 注明原因 |
