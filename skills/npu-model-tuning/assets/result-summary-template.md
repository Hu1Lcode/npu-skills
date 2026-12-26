# 结果摘要（R4–R5）

> 所有 task（`end_to_end` 与单个子任务）在结束时都必须生成 `<out_dir>/agent/result_summary.md`，并在 R5 经验回收完成后补齐第 6 节。本模板由总控或独立调用的子 Skill 填写；数据必须来自本次实际执行与产物，禁止编造。

## 1. 任务与执行范围

| 项目 | 值 |
|---|---|
| `task` | `<end_to_end / pipeline_analysis / baseline_benchmark / profiling / optimization_analysis / op_optimize / precision_compare>` |
| `mode` | `<inference / training>` |
| 执行范围 | `<end_to_end / subtask / P1+P2 / ...>` |
| 执行 Skill | `<npu-model-tuning / npu-pipeline-analysis / ...>` |
| `repo` | `<repo>` |
| `entry` | `<启动脚本或完整命令>` |
| `out_dir` | `<out_dir>` |
| 执行时间 | `<YYYY-MM-DD HH:MM:SS>` |

## 2. 门禁结果

| 门禁 | 状态 | 证据/路径 |
|---|---|---|
| R0 任务识别 | `<pass>` | `agent/route.json` |
| R1 输入门禁 | `<pass>` | `agent/input_check.json`（`status=ok`） |
| R2 经验召回 | `<pass>` | `agent/experience_recall.json`（`<N>` 条） |
| 任务专项门禁 | `<pass / fail / n/a>` | `<如 pipeline_breakdown_check.json、baseline_stats.json、precision_report.json>` |

## 3. 经验召回与使用

- 召回条数：`<N>`（领域：`<env_setup / roofline_profiling / optimization（common + 4 专家）>`；`no_match` 时写 0）
- 采用的经验：`<experience_id — 采用理由 / 验证结果>`（无则写“无”）
- 未采用的经验：`<experience_id — 不适用理由>`（无则写“无”）

## 4. 关键结果

| 指标 | 值 | 说明 |
|---|---|---|
| `<metric / 核心结论>` | `<value>` | `<口径、样本数、抖动等>` |
| `<...>` | `<...>` | `<...>` |

任务补充（按实际填写）：

- `pipeline_analysis`：阶段数 `<N>`、打点位 `<T1..Tn>`、首要热点 `<...>`；
- `baseline_benchmark`：基线 `<mean>`、抖动 `<x%>`、判定 `<有效/无效>`、最重阶段 `<...>`；
- `profiling`：瓶颈分型 `<Computing/Communication/Free>`、Top 热点 `<...>`；
- `optimization_analysis`：SLO 判定 `<state>`、Roofline 三层下界 `<T_emp/T_hw_achievable/T_hw>`、立项 `<N>` 项 / 复核结论 `<...>`；
- `op_optimize`：固化 `<N>` 项、回滚 `<N>` 项、待决策 `<N>` 项；
- `precision_compare`：`cosine=<...>`、结论 `<PASS/FAIL>`、首个异常层 `<...>`；
- `end_to_end`：基线 → 最终性能、提升幅度、精度结论、patch 数量。

## 5. 输出件清单

| 产物 | 路径 | 状态 |
|---|---|---|
| `<主交付物>` | `<out_dir>/<...>` | `<已生成>` |
| `<...>` | `<...>` | `<...>` |

## 6. 经验回收（R5）

- 复盘结论：`<有可回收经验 / 无可回收经验>`
- 新增经验：`<experience_id — title>`（无则写“无”）
- 更新经验：`<experience_id — result / note>`（无则写“无”）
- 召回经验回写：`<experience_id — success / failed / inconclusive / not_applicable>`（无则写“无”；局部无收益项不得写死为全局 `anti_pattern`）
- 落库与回合：`<本地 Skill 经验库路径 / Git promote 状态>`
- 跳过候选：`<title — 原因（重复/证据不足/一次性问题）>`（无则写“无”）
- 落盘产物：`agent/experience_candidates.json`、`agent/experience_harvest.json`

## 7. 限制与后续建议

- `<本次未覆盖/未解决项及原因>`
- `<建议的下一步任务或需要用户提供的信息>`
