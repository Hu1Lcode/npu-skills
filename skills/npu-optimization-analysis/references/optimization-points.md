# 优化点分析：从证据到候选清单

## 1. 证据优先级

1. **当前任务 profiling**：`profiling_analysis.md` 中的 Top-N kernel/算子、Task Type 占比、AICPU/HCCL/Hostbound 分型；
2. **阶段拆解**：`baseline.json` 的 `stage_breakdown`，确认热点属于哪个模型组件；
3. **静态映射**：`pipeline_breakdown.md` 的组件与 `file:line`，确保候选能落到代码；
4. **经验库**：`agent/experience_recall.json` 的相似模型/框架经验，只能作为假设，必须与 1–3 交叉验证；
5. **理论推导**：无实测证据时只能写入 `do_not_pursue` 或标注“待验证”，不得伪装成高置信候选。

## 2. 候选类别

| `category` | 典型内容 | 优先证据 |
|---|---|---|
| `env` | `TASK_QUEUE_ENABLE`、`PYTORCH_NPU_ALLOC_CONF`、HCCL 配置、编译缓存 | 配置差异、Hostbound/AICPU 证据 |
| `fusion` | `npu_rms_norm`、`npu_rope`、`npu_swiglu`、Add+Norm、Attention 后端 | 算子占比与 `torch_npu` 导出接口 |
| `attention_backend` | FlashAttention / Prompt Flash Attention / 自定义融合 Attention | Attention kernel 占比、序列长度 |
| `parallel` | DDP/FSDP/TP/SP/CFG/CP、多流 | HCCL 占比、快慢卡、显存压力 |
| `graph` | 图模式、torch.compile、静态图 | 小算子下发、Hostbound |
| `quantization` | W8A8 / FP8 / KV cache 量化 | 计算/显存受限且精度允许 |
| `memory` | 激活重计算、KV Cache 管理、内存复用 | 显存峰值、OOM、频繁 alloc |
| `dataloader` | 数据预取、pin memory、H2D 重叠 | dataloader/Free 占比 |
| `other` | 其他有证据的改动 | 必须写明 |

## 3. 收益计算

```text
lower = hotspot_share_pct × elimination_low
upper = hotspot_share_pct × elimination_high
```

示例：某 RMSNorm 类 kernel 占 device 时间 14%，预计融合后可消除 40%–70%，则
`expected_gain_pct = [5.6, 9.8]`，`gain_basis=profiling_share_x_elimination`，`confidence=medium`。

注意：

- 热点占比分母必须写清（device kernel 总时间 / step 总时间 / 阶段总时间）；
- 阶段占比只能用于解释，不能直接当作 E2E 收益；
- 同一个优化点影响多个阶段时，只计一次收益，不重复累计；
- 超出 100% 的区间说明计算口径错误。

## 4. 排序与执行边界

排序键（降序）：

1. `expected_gain_pct` 上限；
2. 置信度（high > medium > low）；
3. 侵入程度（none < low < medium < high）；
4. 工作量（low < medium < high）。

P5 执行时只允许从 `items[]` 选择候选；`do_not_pursue[]` 不得执行。环境变量组、融合算子替换仍按 `npu-op-optimize` 的单变量/成组测量规则执行。

## 5. `do_not_pursue` 的典型场景

- 热点占比 < 2% 且收益上限低于测量抖动；
- 需要改变模型结构/精度但用户未授权；
- 依赖当前 CANN/torch_npu 版本不存在的接口；
- 证据只来自其他模型且无当前任务验证；
- 与已固化优化冲突或回退成本高于收益。

每条都必须写 `reason` 与 `evidence`（可以是 profiling 路径或经验条目）。
