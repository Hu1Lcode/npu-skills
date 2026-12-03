# Artifact Contracts（阶段产物契约）

所有子 Skill 与总控 SOP（`npu-model-tuning`）统一通过目标模型代码目录下的 `perf_reports/<YYYYMMDD>/`（以下简称 `<out_dir>`，支持用户通过参数覆盖）交换标准化产物。每个子 Skill 均支持**单点独立运行**与**SOP 串联运行**。

## 1. 统一目录布局

```text
<out_dir>/                           # 默认: <repo>/perf_reports/<YYYYMMDD>/
├── artifacts/
│   ├── env_info.json                # [SOP P0] 硬件/CANN/驱动/torch_npu/git 自检
│   ├── model_info.json              # [SOP P0] 模型类型、结构、参数量、输入规格、理论 FLOPs/bytes（可选）
│   ├── hardware_spec.json           # [npu-optimization-analysis] 芯片峰值算力/HBM 带宽（可选，用于 T_hw）
│   ├── slo_feasibility.json         # [npu-optimization-analysis P3] T_emp/T_hw 两层下界与 SLO 判定
│   ├── optimization_analysis.json   # [npu-optimization-analysis P4] 优化点清单（证据/收益区间/置信度）
│   ├── probes.patch                 # [npu-baseline-benchmark] 可开关分段打点补丁
│   ├── stages.instrumented.json     # [npu-baseline-benchmark] 打点拆解原始 records/summary
│   ├── baseline_stats.json          # [npu-baseline-benchmark] 无打点基线平均值与抖动校验
│   ├── npu_smi.csv                  # [npu-profiling] npu-smi 遥测采样
│   ├── fusion_ops.json              # [npu-op-optimize] 本机可用 npu_* 算子清单
│   ├── env.applied.sh               # [npu-op-optimize] 已固化环境变量脚本
│   ├── optimization_candidates.json # [npu-op-optimize] 优化候选清单（non_invasive / invasive_pending_decision）
│   ├── pipeline_scan.json           # [npu-pipeline-analysis] 静态扫描候选（仅作线索）
│   ├── pipeline_breakdown.skeleton.md # [npu-pipeline-analysis] 扫描器生成的报告骨架（内部工作文件）
│   ├── pipeline_map.json            # [npu-pipeline-analysis] 可选：人工核实后的结构化映射
│   ├── pipeline_breakdown_check.json # [npu-pipeline-analysis] 报告结构校验结果
│   ├── precision/                   # [npu-precision-compare] 精度对比报告与逐层 dump
│   ├── profile_compare.json         # [npu-profiling P7.5] baseline vs final profile 结构化对比
│   ├── tests/<opt_id>/result.json   # [SOP/测试] 单点成对测试结果
│   └── backups/                     # [SOP P6] 非 git 仓库文件级备份
├── env_intake_report.md             # [SOP P0] 环境/卡状态/模型信息/口径/召回经验可读摘要
├── pipeline_breakdown.md            # [npu-pipeline-analysis] 调用链、模型映射、打点位（主交付）
├── baseline.json                    # [npu-baseline-benchmark] 无打点基线 + 打点阶段拆解（机器可读）
├── baseline_report.md               # [npu-baseline-benchmark] 无打点基线、抖动与阶段拆解分析报告
├── prof/
│   ├── baseline/                    # [npu-baseline-benchmark P2] P7.5 对照基线 Profiling（含 manifest.json）
│   ├── warmstart/                   # 历史兼容（可选）；含早期 warm-start 优化，不能当原始基线
│   └── final/                       # [npu-profiling P7.5] 最终全栈 Profiling（含 manifest.json）
├── slo_feasibility.md               # [npu-optimization-analysis P3] SLO 可行性与两层下界报告
├── profiling_analysis.md            # [npu-profiling] 瓶颈分型、热点算子与优化方向
├── optimization_analysis.md         # [npu-optimization-analysis P4] 优化点分析（逐项证据/收益/回退）
├── final_profiling_analysis.md      # [npu-profiling P7.5] baseline vs final 瓶颈迁移分析
├── optimization_ledger.md           # [npu-op-optimize / SOP] 优化实验台账
├── optimization_verification.md     # [SOP P7.5] 优化点生效矩阵（verified/mechanism_verified/time_only/failed）
├── invasive_candidates.md           # [npu-op-optimize] 侵入性候选清单（按预期收益降序）
├── precision_report.md              # [npu-precision-compare] 精度对比结论与逐层定位可读报告
├── stack_verification.md            # [SOP P7] Patch 栈集成验证与全栈复测可读报告
├── patches/                         # [SOP P7/P8] 001-*.patch、all.patch、index.json、stack_verify.json
├── agent/                           # [SOP] plan.md、state.json；[所有任务] route.json、experience_recall.json、input_check.json、input_request.md、result_summary.md、experience_candidates.json、experience_harvest.json；[SLO marginal] slo_decision.json
├── final_summary.json               # [SOP P8] 机器可读汇总（与 final_report.md 数字一致）
└── final_report.md                  # [SOP P8] 固定 8 节交付报告
```

## 2. 子 Skill 衔接矩阵

> 下表是各子 Skill 单点最小输入摘要；完整 L1–L4 字段、任务矩阵、默认值与缺失输入处理以 [task-input-contract.md](./task-input-contract.md) 为准。所有 Skill 独立调用时先运行 `npu-model-tuning/scripts/check_task_inputs.py`，SOP 模式复用 `state.json` 的 `input`。

| 子 Skill | 最小必需输入（单点可用） | 可选上游输入（存在则自动复用） | 标准产出 |
|---|---|---|---|
| `npu-pipeline-analysis` | `task=pipeline_analysis` + `mode` + `out_dir` + 代码目录 + 启动脚本 | `<out_dir>/artifacts/model_info.json`、`agent/experience_recall.json` | `<out_dir>/pipeline_breakdown.md`（**唯一交付物**，含调用链 + Pipeline 拆解 + 模型结构）；`artifacts/pipeline_scan.json` 等仅为内部工作文件 |
| `npu-baseline-benchmark` | 代码目录 + 启动脚本 | `<out_dir>/pipeline_breakdown.md` | `<out_dir>/baseline_report.md`、`<out_dir>/baseline.json`（无打点基线 + `stage_breakdown`）、`<out_dir>/artifacts/probes.patch`、`<out_dir>/artifacts/baseline_stats.json`、`<out_dir>/artifacts/stages.instrumented.json`；SOP 模式下另产出 `<out_dir>/prof/baseline/` + `manifest.json` |
| `npu-profiling` | 已有 `prof/` 目录 **或**（代码目录 + 启动脚本） | `<out_dir>/baseline.json`、`<out_dir>/pipeline_breakdown.md`、`<out_dir>/prof/baseline/`（SOP P4 默认直接分析，不重采） | `<out_dir>/prof/`、`<out_dir>/artifacts/npu_smi.csv`、`<out_dir>/profiling_analysis.md`；P7.5 模式另产出 `<out_dir>/final_profiling_analysis.md`、`<out_dir>/artifacts/profile_compare.json` |
| `npu-optimization-analysis` | `baseline.json` + `prof/baseline/`（SLO）；`profiling_analysis.md`（优化点） | `<out_dir>/pipeline_breakdown.md`、`<out_dir>/artifacts/model_info.json`、`<out_dir>/artifacts/hardware_spec.json`、`<out_dir>/baseline.json`、`<out_dir>/agent/experience_recall.json` | `<out_dir>/slo_feasibility.md`、`<out_dir>/artifacts/slo_feasibility.json`（scope 含 slo）；`<out_dir>/optimization_analysis.md`、`<out_dir>/artifacts/optimization_analysis.json`（scope 含 optimization_points）；`marginal` 时 `<out_dir>/agent/slo_decision.json` |
| `npu-op-optimize` | 代码目录 + 启动脚本 | `<out_dir>/artifacts/slo_feasibility.json`、`<out_dir>/artifacts/optimization_analysis.json`、`<out_dir>/profiling_analysis.md`、`<out_dir>/pipeline_breakdown.md`、`<out_dir>/baseline.json` | `<out_dir>/artifacts/fusion_ops.json`、`<out_dir>/artifacts/env.applied.sh`、`<out_dir>/artifacts/optimization_candidates.json`、`<out_dir>/optimization_ledger.md`、`<out_dir>/invasive_candidates.md` |
| `npu-precision-compare` | 参考输出 vs 候选输出（文件/目录）**或** 两组运行命令 | `<out_dir>/pipeline_breakdown.md` | `<out_dir>/precision_report.md`、`<out_dir>/artifacts/precision/precision_report.json`（及可选逐层 dump） |

> **Step 0 经验召回约定（强制）**：所有 6 个子 Skill 在执行任何业务动作前都必须完成 Step 0 经验召回——运行 `<skills_root>/npu-model-tuning/scripts/route_task.py --task <task> --out-dir <out_dir>`；该脚本读取 `agent/input_check.json`，按 task 映射检索 `code` / `device` / `optimization` 类经验，并写入 `<out_dir>/agent/experience_recall.json` 与 `agent/route.json`。SOP 模式下上游已召回时直接复用；独立调用同样必须执行，**无命中时写入空数组 `[]` 并标记 `no_match`，不得跳过或静默省略该环节**。

## 3. 关键 JSON Schema 约定

### `baseline.json`
基线分为两段：**无打点基线（权威数字）** + **打点阶段拆解（解释性数据）**，不得混为同一份测量。

- **公共字段**：`schema_version`、`mode`、`device`、`command`、`protocol`、`baseline`、`stage_breakdown`。
- **无打点门槛**：`protocol.probe_enabled` 必须为 `false`，即测量期间未启用 `StageTimer`/profiler；打点拆解记录在 `stage_breakdown`，其 `probe_enabled` 必须为 `true`。
- **推理模式 (`mode: "inference"`)**：`protocol` 含 `warmup_runs: 1`、`measured_runs: 3`、实际 `denoise_steps`、`jitter_threshold_pct`；`runs` 必须恰好 3 项，每项含 `run`、`e2e_ms`；`baseline` 含 `metric: "e2e_ms"`、`mean_ms`（3 次算术平均）、`min_ms`、`max_ms`、`jitter_pct`、`valid`。
- **训练模式 (`mode: "training"`)**：`protocol` 含 `total_steps: 20`、`warmup_steps: 10`、`measure_steps: 10`；`step_times` 必须恰好 10 项（step 11–20），每项含 `step`、`time_ms`；`baseline` 含 `metric: "s_per_step"`、`mean_s_per_step`（10 步算术平均）、`min_s_per_step`、`max_s_per_step`、`jitter_pct`、`valid`。
- **打点拆解**：`stage_breakdown.stages` 至少一项，每项含 `name`、`mean_ms`（可附 `share_pct`、`parent`）；**阶段最小粒度为模型组件维度**。推理覆盖 `preprocess` / `prompt_encode` / `image_encode`（如有）/ `dit_denoise` / `vae_decode` / `postprocess` 等 pipeline 阶段；训练一级阶段覆盖 `dataloader` / `forward` / `backward` / `optimizer` / `scheduler` / `zero_grad`，且 `forward` 必须继续拆出 `forward.text_encode` / `forward.vae_encode`（或 `forward.vae_decode`）/ `forward.dit` / `forward.loss` 等模型组件子阶段（带 `parent: "forward"`，子阶段 `share_pct` 以 `forward` 均值为分母），不能只报 `forward` 总数；不得继续拆组件内部（如 `forward.dit.attention`），更细粒度热点交给 profiling。
- **有效性门禁**：抖动 `(max - min) / mean * 100% <= jitter_threshold_pct`（默认 10%）；`baseline.valid` 必须为 `true`，否则该性能不能作为基线。`baseline_stats.py` 退出码 0 表示有效。
- 完整结构与示例见 `skills/npu-baseline-benchmark/references/instrumentation.md`。

### `slo_feasibility.json`
- 顶层必备：`schema_version`、`mode`、`analysis_scope`（`slo` / `both`）、`profile_scope`（`single_rank` / `multi_rank`）、`slo`、`baseline`、`profile`、`components`、`bounds`、`verdict`、`assumptions`、`unresolved`。
- `slo`：`metric`（推理 `e2e_ms` / 训练 `s_per_step`）、`comparison` 固定 `<=`、`target_value`（正值）、`unit`（`ms` / `s`）。
- `baseline`：`value`、`unit`、`source="baseline.json"`、`protocol="p2_baseline"`。
- `bounds.T_emp`：`value_ms`、`method`（`computing_plus_communication` / 推理回退 `kernel_total`）、`confidence`、`detail`；训练不允许 `kernel_total` 回退。
- `bounds.T_hw`：`value_ms`、`method`（`roofline` / `utilization_normalized`）、`status`（`estimated` / `undetermined`；无实测峰值来源时不写 `measured`）、`confidence`、`detail`。
- `verdict`：`state`（`feasible` / `marginal` / `infeasible` / `undetermined`）、`required_speedup`、`speedup_ceiling`、`limiting_resource`、`limiting_stage`、`confidence`、`reasons`；判定映射为 `target >= T_emp` → `feasible`，`T_hw <= target < T_emp` → `marginal`，`target < T_hw` → `infeasible`，`T_hw` 缺失且 `target < T_emp` → `undetermined`。
- 校验器：`npu-optimization-analysis/scripts/check_slo_feasibility.py`。

### `optimization_analysis.json`
- 顶层必备：`schema_version`、`mode`、`baseline_ref`、`profile_ref`、`pipeline_ref`、`profiling_analysis_ref`、`summary`、`items`、`do_not_pursue`、`assumptions`、`unresolved`。
- `items[]` 必备：`id`、`priority_rank`（唯一正整数）、`name`、`category`（`env` / `fusion` / `attention_backend` / `parallel` / `graph` / `quantization` / `memory` / `dataloader` / `other`）、`stage`、`component`、`file_line`、`evidence`（`profiling` / `stage` / `experience`，含 `ref`、`detail`）、`expected_gain_pct`（`[下限, 上限]`，0–100）、`gain_basis`（`profiling_share_x_elimination` / `experience` / `theoretical`）、`confidence`、`intrusion`、`effort`、`risk`、`dependencies`、`rollback`。
- `summary` 必须与 `items` / `do_not_pursue` 数量一致，`top_priority` 等于 `priority_rank=1` 的 `id`。
- 校验器：`npu-optimization-analysis/scripts/check_optimization_analysis.py`。

### `agent/slo_decision.json`
- 仅在 `slo_feasibility.json` 的 `verdict.state=marginal` 时生成：`status` 取 `pending_user_decision` / `approved` / `rejected`，并记录 `required_speedup`、`speedup_ceiling`、`limiting_resource`、`limiting_stage`、用户决策时间与备注。
- `validate_artifacts.py --stage P5` 要求该文件存在且 `status=approved` 才能进入 P5 执行。

### `precision_report.json`
- 主判据：`cosine >= 0.999`（`pass: true/false`；`cosine` 在参考/候选全零时为 `null`，须人工确认口径）。
- 辅助指标：`max_abs_diff`、`mean_abs_diff`、`rmse`、`rel_l2`；图像/视频另含 `psnr`、`ssim`。
- 必备字段：`type`（tensor/image/video）、`shape`、`element_count`、`cosine_defined`。

### `pipeline_scan.json`
- 由 `npu-pipeline-analysis/scripts/scan_pipeline.py` 生成；顶层含 `schema_version`、`repo`、`entry`、`mode`、`mode_suggestion`、`mode_confidence`、`mode_evidence`、`framework_hints`、`candidates`、`unresolved`、`stats`；
- `candidates` 含 `pipelines`、`components`、`functions`、`call_sites`、`constructions`，每项至少含 `file` 与 `line`；
- `unresolved` 每项含 `kind`、`file`、`line`、`reason`、`suggested_fallback`；
- 该文件只是扫描候选，**不能替代** `pipeline_breakdown.md`；`mode_suggestion` 必须经用户确认后才能写入 `mode`。

### `pipeline_map.json`（可选）
- 人工核实后的结构化映射；不提供时 `pipeline_breakdown.md` 仍然有效；
- 必备字段：`schema_version`、`repo`、`mode`、`entry`、`pipeline`、`components`、`stages`、`probes`、`unresolved`、`evidence`；
- `components[]` 含 `name`、`model_class`、`definition`、`construction`、`call_site`、`forward`、`operators`、`evidence`、`confidence`；
- `stages[]` 含 `name`、`component`、`file_line`、`input`、`output`、`probes`、`hotspot_prior`；
- 与 `pipeline_breakdown.md` 的组件名、阶段名、打点 id 必须一致，`check_pipeline_breakdown.py` 会检查。

### `pipeline_breakdown.md`
- 固定五节：启动入口与运行模式、阶段切分表、模型结构拆解（结构图 + 映射表）、调用流程图与打点位置、未解决项与假设；第 3 节使用 Markdown 纯文本（`text`）模型结构图，第 4 节使用 Markdown 纯文本流程图，不使用 Mermaid；
- 阶段表列：`阶段`、`模型/模块`、`源码 file:line`、`输入 → 输出`、`打点位置`、`先验热点`；阶段切分止于**模型组件维度**（推理 `preprocess` / `prompt_encode` / `image_encode`（如有）/ `dit_denoise` / `vae_decode` / `postprocess`；训练 `dataloader` / `forward` / `backward` / `optimizer` / `scheduler` / `zero_grad`，`forward` 内为 `forward.text_encode` / `forward.vae_encode`（或 `forward.vae_decode`）/ `forward.dit` / `forward.loss` 等模型组件），不继续拆组件内部；
- 映射表列：`组件`、`模型类/函数`、`定义 file:line`、`构造/加载点`、`pipeline 调用点`、`forward 入口`、`关键算子/融合候选`、`证据/置信度`；关键算子仅作静态定位信息，不参与阶段拆解/计时粒度；
- 每个阶段必须有 `T<n>` 打点位；`file:line` 必须可回指真实文件与行号，外部包用 `external:<package>==<version>`；
- 模板：`skills/npu-pipeline-analysis/assets/pipeline-breakdown-template.md`。

### `profile_compare.json`
- `baseline` / `final`：各自包含 `dir` 与可用的 `step_trace_time`、`kernel_details`、`op_statistics`（或回退的 `op_summary`）汇总；
- `delta`：`computing_pct` / `communication_pct` / `free_pct` 的 final−baseline 差值（两份均有时才出现）；
- `task_type_share_pct`：`{baseline: {task: pct}, final: {task: pct}}`；
- `new_top_kernels` / `missing_top_kernels` / `new_top_ops` / `missing_top_ops`：元素含 `name`、`total_us`、`share_pct`（算子另含 `count`）。

### `manifest.json`（每份 `prof/{baseline,final}/`）
- 必备字段：`purpose`（baseline/final）、`command`、`env`、`warmup`、`active`/`denoise_steps`、`profiler_config`（Level1 + PipeUtilization）、`versions`、`model`、`rank`、`input_spec`、`timestamp`。
- `prof/baseline/manifest.json` 与 `prof/final/manifest.json` 的 profiler 配置、rank、warmup、active/denoise steps、输入规格必须一致，否则 `profile_compare.json` 只能作趋势参考。

### `stack_verify.json`
- 必备字段：`repo`、`base`、`patches`（数组，元素含 `patch`、`applied`、`error`）、`command`、`command_returncode`、`ok`。
- 可选字段：`commands`（数组，元素含 `name`、`command`、`returncode`、`ok`、`skipped`），用于 smoke/full 两条命令的逐条结果；`command`/`command_returncode` 保留兼容。

### `patches/index.json`
- 数组；每个元素含 `number`（整数或 `"all"`）、`commit`、`subject`、`patch`（相对 `patches/` 的文件名）；`probe_free` 为可选的打点检查标记。

### `optimization_candidates.json`
- 顶层：`mode`（inference/training）、`items`（数组）。
- 每项必备：`id`、`category`（`non_invasive` / `invasive_pending_decision`）、`priority_rank`（唯一，按预期收益升序）、`name`、`why`、`change`、`expected_gain`、`expected_gain_basis`、`change_scope`、`rollback`；`intrusion`（none/low/medium/high）。
- `non_invasive` 项必须附 `experiment_spec`（patch、command、protocol、repeats、jitter_threshold_pct、precision_threshold）；来自经验的项填 `experience_id`。

### `final_summary.json`
- 必备字段：`schema_version`、`model`、`mode`、`baseline`、`final`、`precision`、`p7_5`、`patches`、`conclusion`、`generated_at`。
- `baseline`/`final` 使用与 `baseline.json` 相同的推理或训练口径；`p7_5` 含 `manifest_match` 与四态计数；数字必须与 `final_report.md` 第 7/8 节一致。
- 模板：`skills/npu-model-tuning/assets/final-summary-template.json`。

### `optimization_verification.md`
- 每个已采纳优化点一行，状态仅允许 `verified` / `mechanism_verified` / `time_only` / `failed`；`failed` **阻断 P8**，必须回查或回滚；`time_only` 必须附 P7 同卡成对性能证据（`result.json` 或报告中注明）。
- `validate_artifacts.py --stage P7.5` 会解析状态列并阻断 `failed`/缺少 `time_only` 证据的矩阵。

### `agent/state.json`
- 由 `sop_state.py init` 初始化；必备字段：`schema_version`、`goal`、`protocol`、`repo`、`out_dir`、`phase`、`status`、`created_at`、`updated_at`、`history`。
- 新版本同时写入 `input` 块（完整 L1–L4，见 [task-input-contract.md](./task-input-contract.md)）；`goal` 保留兼容。
- 阶段只允许 `P0`–`P8`；schema 见 `skills/npu-model-tuning/assets/state.schema.json`。

### `agent/route.json`
- 由 `route_task.py` 生成，记录 R0 任务路由与 R2 经验召回结果；必备字段：`schema_version`、`status`（`ready` / `blocked`）、`task`、`mode`、`out_dir`、`target_skill`、`planned_skills`、`input_check`、`experience_recall`、`next_action`、`generated_at`。
- `experience_recall` 至少含 `status`（`matched` / `no_match` / `reused` / `blocked`）、`count`、`categories`、`path`。
- P0 产物校验（`validate_artifacts.py --stage P0`）要求该文件存在且 `status=ready`。

### `agent/experience_recall.json`
- 顶层必须是数组：命中时为经验条目列表；无命中时为 `[]`。不得缺失该文件。

### `agent/result_summary.md`
- R4 统一结果摘要，所有 task（含独立调用子 Skill）结束时必须生成；模板见 `skills/npu-model-tuning/assets/result-summary-template.md`。
- 至少包含：任务与执行范围、R0–R2 门禁结果、经验采用/不采用记录、关键指标、输出件清单、R5 经验回收记录、限制与后续建议。

### `agent/experience_candidates.json`
- R5 输入：顶层必须是数组；本次执行复盘出的经验候选条目，无经验时写 `[]`（不得缺失或跳过）。
- add 候选必填 `category`（`optimization`/`device`/`code`）、`title`、`symptom`、`action`；`verified` 条目必须含 `source_run` 与非空 `evidence`。
- 更新已有经验时写 `update_id`（可附 `result` / `note` / `evidence`），不得用新条目重复沉淀。
- 完整字段示例见 `skills/npu-model-tuning/assets/experience/README.md`。

### `agent/experience_harvest.json`
- R5 输出：由 `harvest_experience.py` 生成，记录 `status`（`updated` / `partial` / `no_update`）、`candidates_reviewed`、`added`、`updated`、`skipped`、`store` 与 `generated_at`。
- `rejected`（全部候选被拒）不是合法终态：必须按提示改用 `update_id` 或补齐证据后重跑。
- `validate_artifacts.py --stage R5` 会强制校验本文件与 `experience_candidates.json`、`result_summary.md`。

## 4. 每阶段可读 Markdown 交付清单

每个阶段（含独立调用子 Skill）结束后均须输出一份面向人工审阅的 Markdown 文档（JSON 产物供脚本/下游解析，MD 产物供人工分析与阶段决策）：

| 阶段 | 负责 Skill | 人类可读 MD 报告 | 核心阅读内容 |
| --- | --- | --- | --- |
| P0 接入建档 | `npu-model-tuning` | `<out_dir>/env_intake_report.md` | 硬件/CANN/torch_npu 环境、卡状态、模型信息、smoke/full 口径、召回经验摘要 |
| P1 调用链拆解 | `npu-pipeline-analysis` | `<out_dir>/pipeline_breakdown.md` | 启动参数解析、Markdown 模型结构图、模型结构与算子 `file:line` 映射表、Markdown 调用流程图、打点位 |
| P2 基线拆解 | `npu-baseline-benchmark` | `<out_dir>/baseline_report.md` | 无打点基线（推理 3 次逐次值 / 训练后 10 步逐 step 值）、平均值与抖动校验、Pipeline 各阶段耗时/占比表 |
| P3 SLO 可行性 | `npu-optimization-analysis` | `<out_dir>/slo_feasibility.md` | SLO 口径、`T_emp` / `T_hw` 两层下界、`feasible` / `marginal` / `infeasible` / `undetermined` 判定与依据 |
| P4 Profiling 诊断 | `npu-profiling` | `<out_dir>/profiling_analysis.md` | Computing/Communication/Free 分型、Task Type 占比、Top-N 热点与候选优化方向（默认复用 P2 `prof/baseline/`） |
| P4 优化点分析 | `npu-optimization-analysis` | `<out_dir>/optimization_analysis.md` | 优化点总表（证据、收益区间、置信度、侵入程度、风险与回退）、`do_not_pursue` 与执行建议 |
| P5 优化执行 | `npu-op-optimize` | `<out_dir>/optimization_ledger.md` + `invasive_candidates.md` + `artifacts/optimization_candidates.json` | 逐点实验台账（收益/精度/状态）、按预期收益降序的侵入性优化决策清单，以及供 P7.5 复核的机器可读候选清单 |
| P7 精度对齐 | `npu-precision-compare` | `<out_dir>/precision_report.md` | PASS/FAIL 结论、cosine/误差/PSNR/SSIM 对比表、异常层逐层排查轨迹 |
| P7 全栈集成 | `npu-model-tuning` | `<out_dir>/stack_verification.md` | 逐个 patch 应用结果、全栈复测对比表、最终精度与开关关闭回归结论 |
| P7.5 最终复核 | `npu-model-tuning` + `npu-profiling` | `<out_dir>/final_profiling_analysis.md` + `<out_dir>/optimization_verification.md` | baseline→final 瓶颈迁移、逐优化点生效证据与 `failed`/`time_only` 处置结论 |
| P8 最终交付 | `npu-model-tuning` | `<out_dir>/final_report.md` + `<out_dir>/final_summary.json` | 固定 8 节正式交付报告、机器可读汇总（数字与报告第 7/8 节一致）与复现/回退指南 |
| R4 结果总结 | 总控或独立调用的子 Skill | `<out_dir>/agent/result_summary.md` | 任务与执行范围、R0–R2 门禁状态、经验采用/不采用、关键指标、输出件清单与限制 |
| R5 经验回收 | 总控或独立调用的子 Skill | `<out_dir>/agent/result_summary.md`（第 6 节）+ `<out_dir>/agent/experience_harvest.json` | 本次执行经验复盘、新增/更新/跳过记录、经验库落盘位置 |
