# Handoff · <角色> · <阶段/轮次>

> ≤ 30 行极简交接单，落盘至 `<out_dir>/agent/handoffs/<stage>_r<round>_handoff.md`。主 Agent 只读本文件与脚本校验 JSON，不读冗长过程日志。

## 结论摘要

- 状态：`done` / `blocked`（严禁自宣告“阶段门禁已通过”，最终由主 Agent 脚本验收）
- <3 行以内关键结论与量化数据>

## 产物

| 产物 | 路径 | 状态 |
|---|---|---|
| `<产出文件名>` | `<out_dir>/...` | done / blocked |

## 关键证据

- <精确数字、日志/CSV 路径、`verify-frozen`/精度/性能证据>

## 新增环境/代码暗坑（`pitfalls[]`）

> 主 Agent 验收后使用 `sop_state.py note --stage <stage> --text "..."` 摘录至 `agent/running_notes.md`（≤ 50 行），避免后续纯净 Worker 重复踩坑。

- <例如：run.sh 硬编码覆盖 ASCEND_RT_VISIBLE_DEVICES；无则填 `none`>

## 未决问题 / 需拍板事项

- <blocker、口径风险或需要主 Agent 转问用户的决策；无则填 `none`>

## 经验使用

- 使用了：`<experience_id 列表；无则 none>`
- 不适用：`<experience_id + 原因；无则 none>`
- 建议新增：`<title + 证据文件路径；无则 none>`

## 下一步

- <建议主 Agent 执行的验收脚本与下一阶段>
