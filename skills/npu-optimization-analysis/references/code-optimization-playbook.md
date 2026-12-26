# 代码逻辑优化审查手册

本手册只解决一件事：**在不执行代码的前提下，按调用链逐个阶段审查源码，找出可解释、可落地、可验证的优化候选**。它不替代 profiling；代码审查提出假设，profiling 负责验证假设。

> 代码逻辑审查与 profiling 热点审查是优化点分析的两条候选来源，最终必须合并到同一份 `optimization_analysis.json`，不能各出一份优先级清单。

## 1. 证据模型：代码与 profiling 的交叉验证

| | Profiling 有热点证据 | Profiling 无热点证据 |
|---|---|---|
| **代码有明确改动** | 双证据：优先级最高，可估算收益区间 | 代码候选：进入 `items[]`，标 `pending_measurement`，交给 P5 做实验 |
| **代码无明确改动** | 只有热点：必须继续定位到具体 `file:line`，不能直接给动作 | 不立项 |

审查时必须给每条发现标注：

- `file:line`：真实源码位置，不能只写“某模块”；
- 代码事实：重复了几次、哪个 dtype、哪个 layout、哪一层循环；
- 与 profiling 的对应关系：对应哪个 `E-xx` 证据；没有对应证据时写“待 P5 实验验证”；
- 影响范围：per-step / per-N-step / 仅启动阶段；我们只优化 step 内（`s_per_step` 或 E2E）的项，step 之外的初始化、模型加载、落盘等暂不纳入。

## 2. 三条通用原则

### 2.1 减少冗余操作

重点不是“代码看起来不优雅”，而是每个 step 都在重复做的无效工作：

- 重复 dtype 转换：`.float()` / `.to(torch.float32)` / `.type_as()` / `.half()` / `.bfloat16()` 成对出现；
- 重复 layout 转换：`transpose` / `permute` 后紧跟 `.contiguous()`，下一层又转回去；
- 重复张量复制：不必要的 `.clone()` / `.detach().clone()` / `torch.cat` / `torch.stack`；
- 每步初始化：在 forward 里重新创建常量、mask、position embedding、cache；
- 重复计算：同一个 normalization、RoPE、mask、condition embedding 计算多次；
- 无意义 H2D/D2H：每步把常量或小张量搬上搬下，或用 `.cpu()` / `.numpy()` / `.item()` 触发同步。

### 2.2 修正 NPU 不亲和操作

| 类别 | 典型信号 | 说明 |
|---|---|---|
| dtype | `float64` / `complex128` / 高比例 `int64` | NPU 上常回退 AICPU/CPU，或显著变慢；`float64` 尤其常见于 RoPE、位置编码、时间步 |
| layout | 非连续张量、频繁 `transpose/permute/contiguous`、NCHW/NHWC 或 BNSD/BSND 来回转换 | 真正贵的是 `contiguous()`、`transdata`、format cast，不是 metadata 层的 `transpose` 本身 |
| 动态 shape | 每步 shape 变化、Python 条件分支、动态控制流 | 可能导致反复编译、图无法捕获、算子走 AICPU |
| 同步点 | `.item()` / `.cpu()` / `.numpy()` / `if tensor:` / `torch.nonzero` | 会打断 NPU 异步流水，常表现为 Hostbound/Free 高 |
| 小算子 | 大量逐元素 op、Python 循环、逐样本处理 | 下发开销可能超过计算本身，优先融合、向量化、批量化 |
| 未实现算子 | `Task Type=AICPU`、`op_statistics.csv` 中 CPU 侧算子 | 查 torch_npu 融合接口或等价表达，不能只靠环境变量 |

### 2.3 制造并行机会

并行只有在“重叠掉的等待时间 > 引入的调度/同步/通信开销”时才成立：

- CPU/NPU 重叠：dataloader 预取下一 step 数据、`pin_memory`、批量 H2D、预处理与 NPU 计算重叠；
- 计算/通信重叠：DDP bucket 调整、梯度累积、SP/TP/CP 与 HCCL 通信重叠、通算融合；
- 批处理并行：text encoder 将多条样本合成 batch；VAE 将空间块分给多卡或多流；
- 多线程/多进程：DataLoader 通常用多进程 worker；Python 线程受 GIL 限制，底层解码库才适合线程。

## 3. 按阶段审查

### 3.1 `dataloader`（数据处理）

**目标：让 CPU 数据准备与 NPU 计算重叠，消除 step 之间的空泡。**

审查信号：

- `DataLoader` 的 `num_workers`、`prefetch_factor`、`persistent_workers`、`pin_memory`；
- 每个 step 是否等待数据；是否存在 `for` 循环逐样本 decode / resize / normalize；
- 是否在训练主进程做 CPU 预处理，导致 NPU 等待；
- 是否重复读取/解码同一份数据，是否可以缓存到内存或 `/dev/shm`。

候选动作：

- 预取下一 step 数据；`num_workers` 调优；`pin_memory=True`；批量 H2D；
- 将解码/增强放到 worker 或 native 线程池；减少 Python 对象转换；
- 检查 worker 数是否与 CPU 核数、内存、NPU runtime 线程竞争。

风险/证据：worker 过多会争抢 CPU、增加内存；必须看 `dataloader` 占比和 step 抖动，不能只在代码里“看起来慢”就改。

### 3.2 `preprocess`（前处理）

**目标：把逐样本、逐帧的 Python/PIL/numpy 处理改成批量、向量化、可并行的路径。**

审查信号：

- PIL → numpy → torch 的多次转换；逐帧 resize/crop/normalize；
- 单线程循环、重复分配大数组；
- 前处理在 dataloader 内还是主进程内；若两者都计时会重复计算。

候选动作：

- 批量化/向量化；使用 `torchvision`/`torch_npu` 支持的算子；
- 预处理流水线与 NPU 计算重叠；必要时缓存预处理结果；
- 统一 dtype/layout，避免进入模型前再转换。

风险/证据：前处理语义、数值归一化顺序不能变；需要 `preprocess` 阶段耗时或 dataloader 空泡证据。

### 3.3 `forward`（模型执行）

**目标：减少冗余转换，选择 NPU 亲和算子，创造计算/通信重叠。**

通用审查信号：

- 每个 block 前后的 `transpose/permute/contiguous`、`cast/type_as`、`clone`；
- 显式 `float64` / `complex128`；混合 dtype 导致的隐式 upcast；
- 手写 RMSNorm / LayerNorm / RoPE / SwiGLU / attention；
- 小算子多、Python 循环多、每步重建 mask/position embedding；
- 多卡场景下的 SP/TP/CP 通信是否与计算重叠。

候选动作：

- 删除重复转换，统一 dtype/layout；把常量移到初始化阶段；
- 用 `torch_npu` 融合算子：`npu_rms_norm` / `npu_add_rms_norm`、`npu_rotary_mul` / `npu_apply_rotary_pos_emb`、`npu_swiglu` / `npu_fast_gelu`、`npu_fusion_attention` / `npu_fused_infer_attention_score`；
- attention 后端切换（`_native_npu`、FlashAttention 类接口），训练与推理分开验证；
- GEMM 优化：shape/tiling/layout 对齐、`npu_linear` / `npu_quant_matmul` / `npu_grouped_matmul`、epilogue 融合；GEMM 本身是计算原语，不是融合算子；
- 多卡时检查通信是否被计算掩盖，必要时调整 bucket、梯度累积、并行切分或通算融合。

分组件补充：

- **text encoder**：多条样本能否合并为大 batch；变长序列是否 padding 浪费；能否缓存文本 embedding；大 batch 对 NPU tiling 更友好，但受显存和延迟约束。
- **DiT**：attention、RMSNorm、RoPE、FFN 是优先热点；检查是否走融合 attention、是否有 SP/TP 通信暴露。
- **VAE**：区分单卡 tiling（省显存，可能更慢）与多卡 patch parallel（提速，但需要 halo/边界处理和精度验证）；高分辨率 decode 常见 OOM 与 layout 转换。

### 3.4 `backward`（反向与梯度计算）

**目标：降低梯度计算和梯度通信的暴露时间。**

审查信号：

- DDP `bucket_cap_mb`、`find_unused_parameters`、梯度累积；
- 反向中的 all-reduce 是否与计算重叠；
- 激活重计算（gradient checkpointing）带来额外 forward；
- 不必要的 fp32 梯度/中间变量转换。

候选动作：

- 调整 bucket、梯度累积、并行策略；开启通信/计算重叠；
- 对显存瓶颈使用激活重计算，但必须用 `s/step` 验证是否净收益；
- 检查 loss scaling、混合精度与梯度 dtype，避免额外 cast。

### 3.5 `optimizer`

**目标：降低优化器更新与状态转换的 CPU/设备开销。**

审查信号：

- 是否使用 fused optimizer（如 fused AdamW）；
- optimizer state 的 dtype 与每步 cast；
- optimizer.step() 是否产生大量小算子；
- 梯度累积时是否每 micro-batch 都更新。

候选动作：

- 使用框架支持的 fused optimizer；
- 保持 optimizer state 的合理 dtype，减少每步转换；
- 调整梯度累积与更新频率，但不得改变训练语义。

### 3.6 `scheduler` / `zero_grad`

**目标：消除每步 CPU 开销与不必要的 memset。**

审查信号：

- scheduler 是否每步做 Python 计算/张量同步；
- `zero_grad()` 是否使用 `set_to_none=True`；
- 是否在 graph capture 区域外做 CPU 逻辑。

候选动作：

- 使用 `set_to_none=True`；将不依赖 step 的计算移出循环；
- 图模式下确认 scheduler/zero_grad 的位置与捕获兼容。

### 3.7 `postprocess`

**目标：让后处理与下一步计算或 I/O 重叠。**

审查信号：

- 逐帧 decode/encode、PIL/numpy 转换、CPU 单线程处理；
- 是否在关键路径上同步等待；
- 是否每步都做完整后处理，而实际只需最终输出。

候选动作：

- 批量化/并行化；线程池或异步任务；
- 与下一 step 的计算重叠；只对需要交付的输出做完整后处理。

### 3.8 `save_io`（视频/图像落盘）

**目标：避免磁盘 I/O 和编码阻塞训练/推理主路径。**

审查信号：

- 每 step 或每 N step 写视频/图像；同步 `write` / `save`；
- 压缩编码在 Python 主线程；文件系统带宽不足；
- 是否计入 `s_per_step` 或 E2E 计时边界。

候选动作：

- 异步 writer、双缓冲、后台进程/线程；
- 批量写、降低不必要的压缩质量、写入高速本地盘；
- 若不在计时边界内，明确排除，不能作为优化收益上报。

## 4. 与 Profiling 的量化衔接

1. **先定分母**：`hotspot_share_pct` 必须写清是 `step_time`、device time 还是 stage time。优化收益优先按 E2E/step 占比折算。
2. **双轨立项阈值与算子族聚合**：满足 **全局预期上限 `>= max(2.0%, baseline_noise_floor_pct)`** **或** **在占比 `>= 5%` 的组件内阶段收益 `>= 10.0%`** 即可立项；`transpose`、`transdata`、`cast`、`nonzero`、`aicpu` 须按 `op_families` 算子族聚合后再判断，释放次级组件（如 VAE / TextEncoder）与长尾可叠加无损项。
3. **收益区间**：`expected_gain_pct = hotspot_share_pct × elimination_ratio`；代码审查只能给出 `elimination_ratio` 的假设，不能把“代码看起来能删”直接当成 E2E 收益。代码-only 项可以不填收益值，但必须能说明收益来源并把 `confidence` 至少标为 `medium`。
4. **双证据优先**：profiling 热点 + 代码定位同时成立的 item 置信度最高；只有代码证据的 item 用 `gain_basis=pending_measurement`，交给 P5 做小实验。
5. **排除非稳态**：首步编译、初始化、模型加载、每 N 步才执行一次的保存逻辑，不能按每步收益计算；step 之外的内容暂不纳入 P4。
6. **精度门禁**：每条候选都必须写明精度影响与验证方式；P5 实验必须通过 P7 精度门（默认 `cosine >= 0.999`），未通过则回滚，不能计入收益。

## 5. 代码审查输出格式

每条候选至少写：

| 字段 | 说明 |
|---|---|
| `id` | `CODE-01` / `OA-01`，最终合并时统一为 `OA-*` |
| `stage` / `component` | 对应 P1/P2 的 stage 和模型组件 |
| `file_line` | 必须是具体 `file:line`（如 `model/norm.py:42`）；无法定位时放入 `do_not_pursue`，不能进入 `items[]` |
| `observation` | 代码事实：重复转换、dtype、布局、循环、同步点 |
| `principle` | `reduce_redundancy` / `npu_affinity` / `parallelism` |
| `candidate_action` | 具体改法，不是“优化一下” |
| `profiling_ref` | 对应 `E-xx`；无对应证据时写“待 P5 实验验证” |
| `expected_gain_pct` | 有热点证据时给区间；否则 `null` |
| `measurement_plan` | P5 小实验怎么验证、看哪个指标、判定阈值 |
| `risk` / `precision_impact` | 精度、语义、显存、通信风险 |
| `rollback` | 关闭开关、恢复原实现或回滚 patch |

## 6. 不应直接立项的代码发现

- 代码看起来冗余，但不在稳态 hot path 上（首步、初始化、每 N 步一次、step 之外的落盘）；
- 改动会改变模型语义/输出，但用户未授权 `allow_invasive`；
- 依赖当前 CANN/torch_npu 版本不存在的接口；
- 单条微优化同时低于双轨阈值（全局 `< max(2.0%, noise_floor_pct)` 且阶段内 `< 10%`）且无法按算子族聚合；
- 无法定位具体 `file:line`，或只能靠“理论上更快”解释而没有代码事实/可测量指标支撑；
- 预计无法通过精度门（`cosine >= 0.999`）且没有精度补偿方案。

这类发现写入 `do_not_pursue[]`，并写清 `reason` 与代码/证据引用。

## 7. P4 / P5 职责边界

- **P4 `npu-optimization-analysis` 负责“想清楚做什么”**：代码审查 + profiling 交叉验证，确定优化点、优先级、预期收益（可空）、测量方案与回退方式，输出 `optimization_analysis.json`。P4 不执行实验、不改代码。
- **P5 `npu-op-optimize` 负责实验与叠加**：P5a 按 `items[]` 逐项并行单点实验（一项实验 = 一个 Agent = 一个变量 = 一张独占空闲卡，同一冻结基线），每项返回独立小报告，写清 `standalone_gain`、性能、精度、抖动、`p6_gate` 与是否达到预期；P5b 由 `manage_stack_p5b.py` 托管（跨层 Layer 0→4、同层按 P5a 实测降序），只叠加 P4 `accept` 项，每步复测 P2 完整 E2E + P6（冲突走 Tier 1/Tier 2 专家分诊与实测胜者置换）。P5 不自行判定“固化收益”，也不替 P4 做取舍。
- **P4 复核 P5 报告**：对照该 item 的 `expected_gain_pct` / `confidence` / `measurement_plan` 与 `p6_gate`，判断是否符合预期，给出 `accept`（含 `partial_accept`）/ `promote_to_full` / `retry` / `rollback` / `replan`（含 `compound_replan`）/ `inconclusive`；只有 `accept` 项进入 P5b 叠加候选，`promote_to_full` 补跑完整 E2E，`retry` / `replan` 回待实验/重分析队列，`rollback` 与 `drop_no_e2e_gain` 恢复原实现（局部无收益不写死为全局 `anti_pattern`）。

## 8. 外部参考

- CANN Bot Skills：<https://gitcode.com/cann/cannbot-skills>
  - 仅作为算子级优化知识参考（AICPU、transdata、MatMul/Attention、融合算子）；
  - 不直接复用其执行流程；本 SOP 的 P4 仍按“代码证据 + profiling 证据”筛选，P5 仍按单变量、精度门禁和回退规则执行；
  - 引用时记录适用 CANN/torch_npu 版本与算子接口边界，禁止照抄结论。
