# 优化点分析：从证据到候选清单

优化点分析有两条候选来源，必须合并成**一份**排序清单：

- **代码逻辑审查**：按 P1 调用链逐阶段读源码，找冗余操作、NPU 不亲和操作和缺失的并行机会；详细清单见 `references/code-optimization-playbook.md`；
- **Profiling 热点审查**：从 `profiling_analysis.md` 的 `E-xx` 证据出发，找真实热点算子、通信暴露和下发问题。

两条来源是互补关系，不是两份报告：代码审查提出假设，profiling 验证假设；profiling 发现异常，代码审查解释异常。

## 1. 双源证据模型

不要再用“profiling 永远第一、代码永远第二”的线性优先级。按下面的交叉矩阵判断：

| | Profiling 有热点证据 | Profiling 无热点证据 |
|---|---|---|
| **代码有明确改动** | `analysis_track=both`：双证据，优先级最高，给收益区间 | `analysis_track=code_logic`：进入 `items[]`，`gain_basis=pending_measurement`，交给 P5 做实验；不要求预估值，但必须有把握有收益 |
| **代码无明确改动** | `analysis_track=profiling`：只有热点，必须继续定位到具体 `file:line` 才能进入 `items[]`；无法定位时进 `do_not_pursue` | 不立项 |

证据类型：

| `evidence.type` | 用法 |
|---|---|
| `profiling` | `profiling_analysis.md` 的 `E-xx`、Top-N 算子、Task Type、AICPU/HCCL/Hostbound 分型 |
| `stage` | `baseline.json` 的 `stage_breakdown`，确认热点属于哪个模型组件 |
| `code` | `file:line`、代码事实、重复转换/循环/同步点；必须写具体观察，不能只写“代码不优” |
| `experience` | `agent/experience_recall.json` 的相似经验，只能作假设，必须与 1–3 交叉验证 |

## 2. 候选类别

| `category` | 典型内容 | 优先证据 |
|---|---|---|
| `env` | `TASK_QUEUE_ENABLE=2`（二级流水下发）、`CPU_AFFINITY_CONF=2`（细粒度绑核）、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`（显存碎片）、HCCL 配置、编译缓存 | 配置差异、小算子下发、显存碎片/OOM；环境变量组作为 P5 Warm-start 默认基础项，即使 Free 不高也成组测量 |
| `fusion` | `npu_rms_norm`、`npu_rope`、`npu_swiglu`、Add+Norm、Attention 后端 | 算子占比、代码中手写实现、`torch_npu` 导出接口 |
| `attention_backend` | FlashAttention / Prompt Flash Attention / 自定义融合 Attention | Attention kernel 占比、序列长度、代码后端选择 |
| `parallel` | DDP/FSDP/TP/SP/CFG/CP、多流、通算融合 | HCCL 占比、快慢卡、显存压力、代码并行配置 |
| `graph` | 图模式、torch.compile、静态图 | 小算子下发、Hostbound |
| `quantization` | W8A8 / FP8 / KV cache 量化 | 计算/显存受限且精度允许 |
| `memory` | 激活重计算、KV Cache 管理、内存复用 | 显存峰值、OOM、频繁 alloc |
| `dataloader` | 数据预取、worker、pin memory、H2D 重叠 | dataloader/Free 占比、DataLoader 配置 |
| `io` | 视频/图像落盘、异步 writer、压缩编码 | `save_io` 阶段耗时、I/O 等待、代码同步写 |
| `other` | 其他有证据的改动 | 必须写明 |

> **环境变量组不要求先有 Hostbound 证据**：`TASK_QUEUE_ENABLE=2`（二级流水下发）、`CPU_AFFINITY_CONF=2`（细粒度绑核）、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`（显存碎片）属于 P5 Warm-start 默认基础项，一般无劣化，按组成组测量；Free 低只说明不是全局 Hostbound，不能作为跳过环境变量的理由。

## 3. 收益计算

```text
lower = hotspot_share_pct × elimination_low
upper = hotspot_share_pct × elimination_high
```

示例：某 RMSNorm 类 kernel 占 step 时间 14%，预计融合后可消除 40%–70%，则
`expected_gain_pct = [5.6, 9.8]`，`gain_basis=profiling_share_x_elimination`，`confidence=medium`。

注意：

- 热点占比分母必须写清（`step_time` / device kernel 总时间 / 阶段总时间）；阶段占比只能用于解释，不能直接当作 E2E 收益；
- 同一个优化点影响多个阶段时，只计一次收益，不重复累计；
- 超出 100% 的区间说明计算口径错误；
- 代码逻辑候选没有 profiling 热点时，`expected_gain_pct=null`、`gain_basis=pending_measurement`，必须写 `measurement_plan`，不能编造数值；这类项只有在能说明“为什么有收益”时才立项，且交给 P5 做小实验验证；
- **双轨立项阈值**（替代旧版单一全局 5% 门槛）：量化项满足 **全局预期上限 `>= max(2.0%, baseline_noise_floor_pct)`** **或** **在占比 `>= 5%` 的组件内阶段收益 `>= 10.0%`**（自动按占比折算全局区间）即可立项；`transpose`/`transdata`/`cast`/`nonzero`/`aicpu` 按 `profile_summary.py` 的 `op_families` 算子族聚合后再判断；
- 每项都必须记录精度影响与验证方式；任何 P5 实验都必须通过 P7 精度门（默认 `cosine >= 0.999`），精度失败的项不得固化。

## 4. 排序与执行边界

排序键（降序）：

1. `expected_gain_pct` 上限；无量化收益的 `pending_measurement` 项排在已量化项之后；
2. 置信度（high > medium > low）；
3. 侵入程度（none < low < medium < high）；
4. 工作量（low < medium < high）。

职责边界：

- **P4 `npu-optimization-analysis`**：确定优化点、证据、优先级、预期收益（可为空）、实验方案与回退方式，输出 `optimization_analysis.json`；不执行实验、不改代码。
- **P5 `npu-op-optimize`**：完全按 `items[]` 逐项做多 Agent 实验；P5a 每个优化点一个独立 Agent、一个变量、一张独占空闲卡，从同一冻结基线出发，产出 `standalone_gain`；单点完成后立即做 P6 安全红线，再写独立实验小报告（`experiment_reports/<id>.md` + `artifacts/experiment_reports.json`，含性能、精度、抖动、`p6_gate`、结论、是否达到预期），不自行把“未验证”写成“固化收益”。只有 P4 `accept` 的项才进入 P5b `manage_stack_p5b.py` 串行叠加（跨层 Layer 0→4、同层按 P5a 实测降序，冲突走两级专家分诊与实测胜者置换）；每步复测 P2 完整 E2E + P6，记录 `stacked_gain`。
- **P4 复核**：P5 返回实验报告后，P4 对照 `expected_gain_pct` / `confidence` / `measurement_plan` 与 `p6_gate` 判断是否符合预期，给出 `accept`（含 `partial_accept`）/ `promote_to_full` / `retry` / `rollback` / `replan`（含 `compound_replan`）/ `inconclusive` 结论，写 `experiment_review.md` / `artifacts/experiment_review.json`；`accept` 只放行到 P5b 叠加，`promote_to_full` 须补跑完整 E2E，`drop_no_e2e_gain` 不写死为全局 `anti_pattern`。

P5 执行时只允许从 `items[]` 选择候选；`do_not_pursue[]` 不得执行。4-Expert 域内全部无损可开关项均在 P5a 自动实测；仅**有损方案**、**改变分布式启动拓扑/`world_size`** 与**自定义 C++/AscendC 编译算子**写入 `invasive_candidates.md` 交用户决策。

## 5. `do_not_pursue` 的典型场景

- 热点占比 < 2% 且收益上限低于测量抖动；
- 只有代码层面的“看起来可优化”，但不在稳态 hot path、无法定位具体 `file:line` 或无法说明潜在收益来源；
- 低于双轨立项门槛（全局上限 `< max(2.0%, noise_floor_pct)` 且阶段内收益 `< 10%`）且无法按算子族聚合的微优化；
- 需要改变模型结构/精度但用户未授权；
- 依赖当前 CANN/torch_npu 版本不存在的接口；
- 证据只来自其他模型且无当前任务验证；
- 与已固化优化冲突或回退成本高于收益。

每条都必须写 `reason` 与 `evidence`（可以是 profiling `E-xx`、代码 `file:line` 或经验条目）。
