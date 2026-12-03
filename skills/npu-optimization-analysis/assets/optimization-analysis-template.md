# P4 · 优化点分析报告（`optimization_analysis.md`）

> 固定五节。每个优化点必须有证据与收益区间；没有证据的猜测只能进第 4 节“暂不推进项”。

## 1. 分析口径与输入

- 运行模式：`inference` / `training`
- 基线：`baseline.json`（`baseline.valid=true`）
- Profiling 证据：`prof/baseline/`、`profiling_analysis.md`
- 调用链与模型结构：`pipeline_breakdown.md`
- 经验召回：`agent/experience_recall.json`（命中 `<N>` 条，采用 `<M>` 条）

## 2. 优化点总表

| 优先级 | ID | 优化点 | 类别 | 阶段/组件 | 预期收益区间 | 收益依据 | 置信度 | 侵入程度 | 工作量 |
|---:|---|---|---|---|---:|---|---|---|---|
| 1 | OA-01 | `<...>` | env/fusion/... | `<stage>` / `<component>` | `<a>% ~ <b>%` | profiling_share_x_elimination | high/medium/low | none/low/medium/high | low/medium/high |
| 2 | OA-02 | ... | ... | ... | ... | ... | ... | ... | ... |

## 3. 逐项依据

### OA-01 · `<优化点名称>`

- **证据**：
  - `<profiling / stage / experience>`：`<ref>` — `<具体观察，如某 kernel 占 18.2%>`
- **收益计算**：`<hotspot share × elimination range = a%~b%>`；未实测部分标注“待验证”
- **改动位置**：`<file:line>`
- **风险**：`<...>`
- **依赖**：`<...>`
- **回退方式**：`<...>`

### OA-02 · ...

## 4. 暂不推进项（`do_not_pursue`）

| 优化点 | 不推进原因 | 证据/备注 |
|---|---|---|
| `<...>` | `<...>` | `<...>` |

## 5. 汇总与执行建议

- 候选优化点数量：`<N>`
- 最高优先级：`<OA-01>`
- 预期总收益区间：`<a>% ~ <b>%`（不可简单相加，执行后以单点实测为准）
- 建议执行顺序：`<OA-01 → OA-02 → ...>`
- 交接说明：P5 `npu-op-optimize` 只能从本清单中选择优化点，单变量执行并以实测收益更新台账。
