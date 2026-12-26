# Task Input Contract（统一任务输入契约）

本文件定义 `npu-skills` 中**整体 SOP**（`npu-model-tuning`）与**全部子 Skill**共用的输入模型。目标不是让每个 Skill 各自猜测用户意图，而是用同一套字段、同一套缺失处理方式完成任务接入。

所有 Skill 都支持两种使用方式：

1. **SOP 编排模式**：`npu-model-tuning` 在统一入口 R1 收集并校验输入，P0 初始化时写入 `<out_dir>/agent/state.json` 的 `input` 块，后续阶段只读复用；
2. **单 Skill 独立模式**：直接调用某个子 Skill 时，由该 Skill 使用同一契约收集输入，并运行共享的 `npu-model-tuning/scripts/check_task_inputs.py` 与 `route_task.py`（整仓安装，脚本路径固定）。

## 0. 统一调用流程（R0 → R5）

无论端到端还是单个子任务，都从 `npu-model-tuning` 统一入口进入；独立调用子 Skill 时，该 Skill 也必须自行完成等价的 R1（输入门禁）、R2（经验召回）、R4（结果摘要）与 R5（经验回收）。

| 阶段 | 名称 | 必做动作 | 产物 |
|---|---|---|---|
| **R0** | 任务识别 | 根据用户输入判定七个合法 `task` 之一、`mode`、`out_dir` 与目标 Skill；不明确时先问用户，禁止替用户选择 | `<out_dir>/agent/route.json`（与 R2 一并落盘） |
| **R1** | 输入门禁 | 按 `task` 运行 `check_task_inputs.py` 检查 L1–L4；`status=blocked` 时按 `input_request.md` 询问用户准确值，禁止猜测 | `agent/input_check.json`、`agent/input_request.md` |
| **R2** | 经验召回（强前置） | **在调用任何 Skill 之前**运行 `route_task.py --task <task> --out-dir <out_dir>`；按 task 与 `--stage P0/P3/P4` 隔离检索 `roofline_profiling` / `optimization`（`common` + 4 专家）/ `env_setup` 经验；无命中写空数组 `[]`，不得跳过 | `agent/experience_recall.json`、`agent/route.json` |
| **R3** | Skill 执行 | `end_to_end` → P0–P8；其他 task → 对应子 Skill。执行方必须读取召回结果并记录采用/不采用原因 | 各任务标准产物 |
| **R4** | 结果总结 | 汇总关键指标、门禁状态、经验使用情况、输出件路径与限制 | `agent/result_summary.md` + 任务主交付物 |
| **R5** | 经验回收（收尾必做） | 先读 `experience_recall.json` 逐条回写本次采用结果，再复盘是否有新经验；有则写入 `agent/experience_candidates.json`（旧经验用 `update_id`）并运行 `harvest_experience.py` 去重沉淀；无则写 `[]` 后同样运行并记录 `no_update`，不得跳过 | `agent/experience_candidates.json`、`agent/experience_harvest.json` |

任务到经验领域的固定映射由 `route_task.py` 执行：`end_to_end` → `roofline_profiling`+`optimization`+`env_setup`；`pipeline_analysis` → `roofline_profiling`+`env_setup`；`baseline_benchmark` → `roofline_profiling`；`profiling` / `optimization_analysis` → `roofline_profiling`+`optimization`（`--stage P3` 仅 `roofline_profiling`，`--stage P4` 仅 `optimization`）；`op_optimize` → `optimization`；`precision_compare` → `optimization`+`roofline_profiling`。局部组合会按 `planned_skills` 合并各自领域。R0–R2 全部通过（`route.json` 的 `status=ready`）后才能进入 R3；R5 必须产生 `experience_harvest.json`（`updated` / `partial` / `no_update`）后才能宣告任务完成。

## 1. 任务类型

`task` 必须是以下七个值之一，禁止使用同义词或自行扩展：

| `task` | 说明 | 典型触发 |
|---|---|---|
| `end_to_end` | 端到端性能调优 SOP（P0–P8） | “完整调优”“端到端优化”“出一份最终报告和 patch” |
| `pipeline_analysis` | 调用链拆解、模型结构拆解（结构图 + 映射表）、打点位规划 | “拆解调用链”“画模型结构图/调用流程图”“找算子 file:line” |
| `baseline_benchmark` | 无打点基线与 Pipeline 分段拆解（训练 `forward` 内拆 text_encode / VAE / DiT 等组件） | “采基线”“无打点基线”“性能拆解” |
| `profiling` | Profiling 采集或已有 trace 分析 | “采 profiling”“分析这份 trace”“定位瓶颈” |
| `optimization_analysis` | SLO 可行性与 Roofline v2.0 三层下界、优化点分析、P5 实验报告复核（只分析/复核不执行） | “SLO 可行吗”“理论上限多少”“分析优化点/预期收益”“复核实验报告” |
| `op_optimize` | 4-Expert 无损并行单点实验（Layer 0–4）与 P5b 串行叠加 | “做融合算子优化”“跑多专家无损调优”“列优化候选” |
| `precision_compare` | 输出级精度对比与逐层排查 | “对比精度”“cosine 是否达标” |

当用户意图覆盖完整调优全流程时，选择端到端 `end_to_end`；当用户明确只要一个子任务时，选择对应子任务；当用户要多个子任务但**不是完整 P0–P8** 时，选择主要交付物对应的 task，并在 `agent/route.json` 的 `planned_skills` 中记录实际执行顺序（如 P1+P2 记录 `npu-pipeline-analysis` → `npu-baseline-benchmark`）。任务不明确时**先问用户**，不要替用户选。

## 2. 输入分层

### L1 · 基础信息（所有任务必填）

| 字段 | 类型 | 说明 |
|---|---|---|
| `task` | string | 上表七个任务类型之一 |
| `mode` | string | `inference` 或 `training`。必须来自用户显式输入或用户确认的扫描建议 |
| `out_dir` | string | 本次全部产物的输出目录。默认建议 `<repo>/perf_reports/<YYYYMMDD>/`，但必须先确认 |

### L2 · 执行对象（运行/分析类任务按需）

| 字段 | 类型 | 说明 |
|---|---|---|
| `repo` | string | 目标模型代码目录（绝对路径或可解析路径） |
| `entry` | string | 启动脚本路径或完整启动命令；不能只给目录猜入口 |
| `devices` | string/list | 目标 NPU 卡号，如 `0,1` 或 `[0, 1]`；需要执行/测性能时必填 |
| `env` | object | 额外环境变量；可选 |
| `profile_dir` | string | 已有 profiling 目录；`profiling` 分析已有 trace 时用它替代 `repo`+`entry` |
| `reference` | string | 精度对比参考输出（文件或目录） |
| `candidate` | string | 精度对比候选输出（文件或目录） |
| `run_commands` | array[string] | 精度对比的两组运行命令（无法提供输出文件时使用） |

各任务的 L2 要求：

| `task` | L2 必填 |
|---|---|
| `end_to_end` | `repo`、`entry`、`devices` |
| `pipeline_analysis` | `repo`、`entry` |
| `baseline_benchmark` | `repo`、`entry`、`devices` |
| `profiling` | 二选一：`profile_dir`，或 `repo` + `entry` + `devices` |
| `optimization_analysis` | `analysis_scope` 含 `optimization_points`（即 `optimization_points` / `both`）时需 `repo`（代码逻辑审查与 `file:line` 回指）；只做 `slo` 时无额外字段；`experiment_review` 无额外字段，但依赖 `<out_dir>/artifacts/optimization_analysis.json` + `<out_dir>/artifacts/experiment_reports.json`。分析模式均依赖 `<out_dir>` 内已有的 P2 `baseline.json` + `prof/baseline/`、P1 `pipeline_breakdown.md` 与 P4 `profiling_analysis.md` |
| `op_optimize` | `repo`、`entry`、`devices` |
| `precision_compare` | 二选一：`reference` + `candidate`，或 `run_commands`（恰好 2 条） |

> **为什么 `analysis_scope=both` 必须提供 `repo`**：`both` 的定义是“SLO 可行性分析 + 优化点分析”都要做。优化点分析包含强制的代码逻辑审查轨道，每条候选必须回指具体 `file:line`；没有 `repo` 就无法完成这条轨道，`both` 会退化为“SLO + 仅 profiling”，与声明不符，也违反“缺失输入不猜测”的契约。只做 `slo` 时不需要 `repo`；如果用户只想要“SLO + 仅基于 profiling 的优化点”，应使用新的、明确命名的 scope，而不是把 `both` 解释成该含义。

### L3 · 目标与验收（调优/测量类任务按需）

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `metric` | string | 无默认，必须询问 | 推理 `e2e_ms`，训练 `s_per_step` |
| `target` | string | 无默认，必须询问 | **绝对时间目标**（`<= 800` ms / `<= 2.5` s）或显式无 SLO 压榨模式 `best_effort`（CLI 可传 `--no-slo`；仍强制计算 P3 Roofline v2.0）；`>= 1.20x` 等相对加速比不接受 |
| `analysis_scope` | string | `both` | 仅 `optimization_analysis` 使用：`slo` / `optimization_points` / `both` / `experiment_review` |
| `precision_threshold` | number | `0.999` | 默认 cosine 红线；用户可覆盖 |
| `baseline_runs` | integer | `3` | 基线独立轮数；默认值来自统一协议 |
| `jitter_threshold_pct` | number | `5` | 基线抖动阈值（百分比）；默认值来自统一协议 |

各任务的 L3 要求：

| `task` | L3 必填 |
|---|---|
| `end_to_end` | `metric`、`target` |
| `baseline_benchmark` | `metric` |
| `optimization_analysis` | 仅当 `analysis_scope` 含 `slo`（即 `slo` / `both`）时要求 `metric`、`target`；`optimization_points` 与 `experiment_review` 时不要求。`analysis_scope=both` 同时要求 L2 `repo` 与 L3 `metric`、`target` |
| `op_optimize` | `metric`、`target` |
| `pipeline_analysis` / `profiling` / `precision_compare` | 无（精度对比使用默认 `precision_threshold`） |

### L4 · 约束与上下文（按需）

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `change_scope` | string | `""` | 允许改动的目录/模块/范围 |
| `forbidden_techniques` | array[string] | `[]` | 禁止使用的优化手法 |
| `time_budget` | string | `""` | 时间预算，如 `2h`、`1d` |
| `allow_invasive` | boolean | `false` | 是否允许有损/架构级改动；默认 `lossless_only=true`，自动执行 4-Expert 无损可开关项（Layer 0–4），有损/改拓扑/自定义 C++ 算子列 `invasive_candidates.md` |
| `upstream_artifacts` | object | `{}` | 上游产物路径，如 `pipeline_breakdown`、`baseline`、`profile_dir` |
| `experience_store` | string | `""` | 外部经验库目录；空值使用默认经验库 |

## 3. 缺失输入处理（强制）

- **禁止猜测**任何任务必填输入。缺失时统一返回 `status: "blocked"`，列出 `missing[]` 与面向用户的 `questions[]`，并停止执行。
- 用户补齐后，必须重新运行输入检查，不能只在对话里确认后继续。
- `mode` 未提供时，允许先分析启动脚本/入口代码，输出 `mode_suggestion`、`mode_evidence`、`mode_confidence`；但该建议**不是最终输入**，必须发给用户确认 `inference` 或 `training`。
- `out_dir` 未提供时，可以给出默认建议 `<repo>/perf_reports/<YYYYMMDD>/`；必须经用户确认后才能作为正式 `out_dir`。
- 标准默认值（`precision_threshold=0.999`、`baseline_runs=3`、`jitter_threshold_pct=5`、`allow_invasive=false`、`analysis_scope=both`）属于**已定义的契约值**，可直接采用并记录到 `defaults_applied`；`metric`、`target` 没有默认值。
- `target` 必须是绝对时间目标并使用 `<=`；用户给 `>= 1.20x` 这类相对加速比时必须请用户改填绝对时间值，加速比只能在报告中派生。

## 4. 共享输入检查器

脚本：`skills/npu-model-tuning/scripts/check_task_inputs.py`

```bash
# 方式一：命令行字段
python skills/npu-model-tuning/scripts/check_task_inputs.py \
  --task pipeline_analysis --mode inference \
  --repo /path/to/model --entry scripts/run_infer.sh \
  --out-dir /path/to/model/perf_reports/20261201

# 方式二：从 JSON 模板/草稿读取（CLI 参数可覆盖）
python skills/npu-model-tuning/scripts/check_task_inputs.py \
  --input-json /tmp/task-input.json --out-dir /path/to/model/perf_reports/20261201
```

输出：

- `<out_dir>/agent/input_check.json`：机器可读检查结果；
- `<out_dir>/agent/input_request.md`：缺失输入时给用户的问题清单；
- stdout：JSON 摘要；退出码 `0` 表示 `ok`，`1` 表示 `blocked`。

`input_check.json` 结构：

```json
{
  "schema_version": 1,
  "task": "pipeline_analysis",
  "status": "blocked",
  "requirements": {"L1": ["task", "mode", "out_dir"], "L2": ["repo", "entry"], "L3": [], "L4": []},
  "provided": {"task": "pipeline_analysis", "repo": "/path/to/model", "entry": "scripts/run_infer.sh"},
  "missing": [
    {"field": "mode", "layer": "L1", "reason": "必填输入缺失", "suggestion": "可运行 scan_pipeline.py 分析启动脚本后确认"}
  ],
  "questions": ["请确认运行模式：inference 还是 training？"],
  "defaults_applied": {"precision_threshold": 0.999, "baseline_runs": 3, "jitter_threshold_pct": 5, "allow_invasive": false, "analysis_scope": "both"},
  "errors": ["缺少 1 项必需输入"],
  "generated_at": "2026-12-01T00:00:00+00:00"
}
```

## 5. 与 SOP `state.json` 的衔接

`npu-model-tuning` 的 P0 必须先完成输入检查，再运行：

```bash
python skills/npu-model-tuning/scripts/sop_state.py init \
  --out-dir <out_dir> --repo <repo> --task <task> --mode <mode> \
  --metric <metric> --target <target> --entry <entry> --devices <devices>
```

`state.json` 同时保留兼容的 `goal` 块（`mode` / `metric` / `target` / `precision`）和新的 `input` 块（完整 L1–L4）。子 Skill 在 SOP 模式下只读 `state.json`，不得重新猜测输入；独立模式下运行同一检查器，不要求存在 `state.json`。

`input` 块示例：

```json
{
  "schema_version": 1,
  "task": "end_to_end",
  "mode": "inference",
  "out_dir": "/path/to/model/perf_reports/20261201",
  "repo": "/path/to/model",
  "entry": "scripts/run_infer.sh",
  "devices": "0,1",
  "env": {},
  "profile_dir": "",
  "reference": "",
  "candidate": "",
  "run_commands": [],
  "metric": "e2e_ms",
  "target": "<= 800",
  "analysis_scope": "both",
  "precision_threshold": 0.999,
  "baseline_runs": 3,
  "jitter_threshold_pct": 5,
  "change_scope": "models/, pipelines/",
  "forbidden_techniques": ["修改模型结构"],
  "time_budget": "2d",
  "allow_invasive": false,
  "upstream_artifacts": {},
  "experience_store": ""
}
```

## 6. 任务与 Skill 路由

所有 task 必须先通过 R0 任务识别 → R1 输入门禁 → R2 经验召回，再按下表路由到执行 Skill，结束后完成 R4 结果总结与 R5 经验回收；R0–R5 定义见第 0 节。

| `task` | 执行者 | 说明 |
|---|---|---|
| `end_to_end` | `npu-model-tuning` | 编排全部子 Skill，P0–P8 |
| `pipeline_analysis` | `npu-pipeline-analysis` | 纯静态分析，不要求 NPU |
| `baseline_benchmark` | `npu-baseline-benchmark` | 需要目标卡空闲 |
| `profiling` | `npu-profiling` | 可采集或直接分析已有 trace |
| `optimization_analysis` | `npu-optimization-analysis` | 复用 P2 `baseline.json` / `prof/baseline/` 与 P4 `profiling_analysis.md`；`experiment_review` 复用 P4 `optimization_analysis.json` + P5 `experiment_reports.json`；只分析/复核不执行 |
| `op_optimize` | `npu-op-optimize` | 至少完成 `pipeline_analysis` + 基线后使用 |
| `precision_compare` | `npu-precision-compare` | 不依赖 NPU 也可以做文件级对比 |

> 任务输入契约是版本化契约。修改字段、默认值或必填矩阵时，必须同步更新本文件、`check_task_inputs.py`、`task-input-template.json`、`state.schema.json` 与相关测试。
