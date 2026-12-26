# 任务：<角色> · <阶段> · <任务名>

> 架构师给子 Agent 的最小充分上下文。只放关键事实和文件路径，不要粘贴完整 transcript。

## 项目目标

- 模式：<inference / training>
- 目标指标：<推理：E2E ms / DiT 单步 ms；训练：s/step / P50 / P99 / 吞吐>
- 精度红线：<cosine >= 0.999 或用户指定>
- 可改动范围：<默认 lossless_only=true（4-Expert 无损可开关项自动实验；有损/改拓扑/自定义 C++ 算子列 invasive_candidates.md）>

## 当前状态

- 仓库：<绝对路径>
- 分支：<npu-tuning/YYYYMMDD>
- 当前 commit：<hash>
- 输出目录：<out_dir 绝对路径>
- 上一轮基线：<baseline.json 路径 + 关键数字>
- 已应用优化：<O1/O2/... 或 none>

## 前序结论

- <3–8 条，必须带证据文件路径>
- 例：P2 分段基线显示 dit_denoise 占 72.9%（见 `<out_dir>/baseline.json`）

## 输入文件

- <绝对路径列表>

## 你的任务

1. <可检查的动作>
2. <可检查的动作>

## 输出要求（必须写文件）

- <文件路径与 JSON/Markdown schema 引用>
- 经验引用必须写 `experience_id`；测试结果必须保留原始日志路径。

## 完成标准

- [ ] <可检查项>
- [ ] <可检查项>

## 边界

- 不要做：<禁止项>
- 不做：修改验收阈值、修改其他角色的 handoff、在开发工作区采集 P7.5 final profile。
