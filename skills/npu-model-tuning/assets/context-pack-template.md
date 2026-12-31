# 任务：<角色> · <阶段> · <任务名>

> **薄总控（Thin Orchestrator）最小充分上下文包**：由 `sop_state.py dispatch-pack` 自动生成。只放精确文件路径、暗坑接力与硬边界，严禁粘贴完整 transcript 或无关阶段日志。

## 目标与目标 Skill

- 目标子 Skill：`<skills_root>/<skill_name>/SKILL.md`
- 模式：`<inference / training>`
- 目标指标：`<e2e_ms / s_per_step>`，SLO / 模式：`<target 或 best_effort>`
- 精度红线：`<cosine >= 0.999 或用户指定>`
- 阶段 / 轮次：`<stage>` · `round_<k>`
- 可改动范围：`<默认 lossless_only=true（量化/DiT Cache/剪枝/改拓扑/自定义 C++ 算子一律拦截至 deferred_lossy_items / invasive_candidates.md）>`

## 当前状态与仓库

- 仓库：`<绝对路径>`（分支：`<npu-tuning/YYYYMMDD>`，基线 commit：`<hash>`）
- 输出目录：`<out_dir 绝对路径>`
- 当前隔离经验文件：`<out_dir>/agent/experience_recall.json`（仅本阶段作用域）

## 滚动暗坑接力（`agent/running_notes.md`，硬限 ≤ 50 行）

- <环境/驱动/启动脚本/卡绑定硬坑快照；无则填“暂无已知暗坑”>

## 上游必读文件（已存在 `[x]` / 缺失 `[ ]`）

- [ ] `<绝对路径>`

## 你的任务

1. <可核验的阶段动作>
2. <可核验的阶段动作>

## 产出与交接要求

- 必填业务产物：`<out_dir>/...`
- **必填交接文件**：`<out_dir>/agent/handoffs/<stage>_r<round>_handoff.md`（≤ 30 行，含 `pitfalls[]` 新发现暗坑）
- 经验引用必须带 `experience_id`；实验与校验结果保留原始日志路径。

## 硬边界（严禁越权）

- **严禁**修改 `agent/state.json`、`artifacts/frozen_files.json`、验收阈值或其他阶段 handoff；
- **严禁**自行宣告阶段通过（交卷后由主 Agent 亲手跑 `validate_artifacts.py --stage <Px>` 与 `verify-frozen` 验收；不合格仅退回精简 `errors[]` 返工，最多 **2 次**）；
- 遇需要用户拍板的阻断（硬件异常、`marginal`/`infeasible` SLO、有损授权）时，落盘结构化阻断文件并立即交回主 Agent。
