# P1 · 静态分析：调用链拆解与打点位置

目标：从**启动脚本**追到真正执行计算的位置，产出一张可打点的调用链 + **模型结构图 + 模型结构与调用映射表**，并画出带打点位置的 Markdown 纯文本流程图。这些图和映射表是后续所有打点、profiling 归因、融合算子替换和报告的统一依据。

## 怎么追踪：四层调用链

必须按下面的顺序追，不能只看启动脚本里的阶段名：

1. **启动脚本层**：读启动脚本（`.sh` / `run.py` / `benchmark.py` / `torchrun` 命令行），记录：
   - 设置了哪些环境变量（尤其是 `ASCEND_RT_VISIBLE_DEVICES`、`TASK_QUEUE_ENABLE`、`PYTORCH_NPU_ALLOC_CONF`）
   - 真正调用的 Python 入口文件/模块与参数
2. **Pipeline 层**：找到编排整个推理/训练流程的类或函数。
   - 推理：`DiffusionPipeline` / `WanPipeline` / 自研 `pipeline.py` 的 `__call__` / `forward` / `generate`；
   - 训练：训练循环里的 `train_step` / 单个 step 函数 / `forward`；
   - 记录 pipeline 的定义 `file:line` 和启动脚本里的调用点。自研框架没有标准 Pipeline 类时，找 `main()` 里真正顺序执行模型调用的编排函数，不要按目录名猜。
3. **模型调用层**：在 pipeline 内按执行顺序找每个模型组件的调用点：
   - `text_encoder`（tokenizer / T5 / CLIP 等）
   - `image_encoder` 或 VAE encoder（参考图/源视频，如有）
   - `DiT` / `transformer`（去噪循环）
   - `vae_decode` / VAE decoder
   - 其他条件编码器（音频、视觉、VLM 等）
   - 每个组件记录：构造/加载点（`from_pretrained` / `AutoModel` / `build_model` / `load_checkpoint`）→ pipeline 调用点 `file:line`。
4. **模型实现层**：进入每个模型类/函数的定义，记录：
   - 模型类/函数名与定义 `file:line`、forward 入口 `file:line`；
   - 关键子模块和算子位置：Attention（QKV / softmax / out proj）、Norm（RMSNorm / LayerNorm / Add+Norm）、RoPE、FFN / 激活（SwiGLU / GELU）、VAE 卷积 / 逐元素；
   - 这些位置就是 P5 融合算子替换和侵入性候选的落点，必须能精确回指；
   - **注意**：上述算子位置只用于静态定位与融合算子规划，不参与阶段拆解/计时；阶段拆解的最小粒度是模型组件（text_encoder / DiT / VAE / 前处理 / 后处理；训练加 optimizer / scheduler）。
5. **切分阶段**：把执行路径切成有序的、可观测的阶段，判定推理还是训练。
   - 推理：拆出整条流水线每一部分及它使用的模型/模块；
   - 训练：拆出一个 step 的各部分。
6. **记录打点位置**：每个阶段“开始前 / 结束后”各一个时间点，标到 `file:line`；扩散循环额外记录 `dit_step` 单步打点。
7. **判定先验热点**：哪段最重（大模型 forward、循环 `num_steps`、逐样本 Python 循环、numpy 聚类等），给 P4 profiling 一个预期。

> 外部包/已安装框架：记录包名、版本与 `external:<package>==<version>`；能读源码时继续记录 `file:line`，不能读时明确标注，不要编造位置。

> 以 diffusers 为例：`run.sh` → `demo.py` 构造 `pipe = DiffusionPipeline.from_pretrained(...)` → `pipe(...)` 进入 `DiffusionPipeline.__call__` → `pipe.text_encoder(...)` / `pipe.transformer(...)` / `pipe.vae.decode(...)`；再进入各自模型类 forward 定位算子。更多框架模式见 `framework-patterns.md`。

## 输出结构：`pipeline_breakdown.md`

正式格式以 `../assets/pipeline-breakdown-template.md` 为准，完整示例见 `../assets/pipeline-breakdown-example.md`。必须包含以下五节：

### 1. 启动入口与运行模式

记录启动脚本/命令、实际 Python 入口、用户确认的 `inference` / `training`、关键参数、环境变量与模式判定证据。

### 2. 阶段切分表

| 阶段 | 模型/模块 | 源码 file:line | 输入 → 输出 | 打点位置 | 先验热点 |
|---|---|---|---|---|---|
| preprocess | 输入读取 / 解码 / 前处理 | `pipeline.py:95` | 原始输入 → 模型输入 | T0: `pipeline.py:92`, T1: `pipeline.py:98` | 低 |
| prompt_encode | text_encoder + tokenizer | `pipeline.py:120` | prompt → embeds | T2: `pipeline.py:118`, T3: `pipeline.py:125` | 低 |
| image_encode | VAE encoder | `pipeline.py:130` | 参考图 → latent | T4: `pipeline.py:128`, T5: `pipeline.py:136` | 中 |
| dit_denoise | DiT transformer | `pipeline.py:180` | latent → latent | T6: `pipeline.py:178`, T7: `pipeline.py:238` | 高 |
| dit_step | DiT 单步循环体（`dit_denoise` 子项） | `pipeline.py:205` | latent + timestep → latent | T8: `pipeline.py:201`, T9: `pipeline.py:218` | 高 |
| vae_decode | VAE decoder | `pipeline.py:240` | latent → 输出 | T10: `pipeline.py:238`, T11: `pipeline.py:250` | 中 |
| postprocess | 格式转换 / 视频封装 / 保存 | `pipeline.py:260` | 模型输出 → 最终输出 | T12: `pipeline.py:258`, T13: `pipeline.py:270` | 低 |

> 阶段拆解的最小粒度是模型组件维度：`preprocess`（前处理）、`prompt_encode`（text encoder）、`image_encode`（VAE encoder，如有）、`dit_denoise`（DiT）、`vae_decode`（VAE decoder）、`postprocess`（后处理）。不要继续拆组件内部（如 DiT 的 attention / FFN / block、VAE 内部层）；更细粒度热点交给 profiling。

### 3. 模型结构拆解（结构图 + 映射表，必须）

#### 3.1 模型结构图

用 Markdown 纯文本代码块（` ```text `）画模型层级树，关键节点附 `file:line`：

```text
WanPipeline
├── text_encoder: T5EncoderModel  # external:transformers==4.44.0
├── transformer: WanTransformer3DModel  # models/transformer.py:88
│   └── WanTransformerBlock × N
│       ├── self_attn: Attention
│       └── feed_forward: FeedForward
└── vae: AutoencoderKL  # external:diffusers==0.31.0
```

> 模型结构图用于理解模型的层级组成与数据流，**不参与第 2 节的阶段拆解与计时**；第 2 节仍止于模型组件维度，组件内部不设阶段、不设打点。

#### 3.2 组件与源码映射表

| 组件 | 模型类/函数 | 定义 file:line | 构造/加载点 | pipeline 调用点 | forward 入口 | 关键算子/融合候选 | 证据/置信度 |
|---|---|---|---|---|---|---|---|
| text_encoder | `T5EncoderModel` | `external:transformers==4.44.0` | `pipeline.py:92` | `pipeline.py:120` | `external:transformers==4.44.0` | LayerNorm / FFN | external/medium |
| DiT / transformer | `WanTransformer3DModel` | `models/transformer.py:88` | `pipeline.py:101` | `pipeline.py:210` | `models/transformer.py:400` | Attention / RMSNorm / RoPE / FFN | source/high |
| VAE decoder | `AutoencoderKL` | `external:diffusers==0.31.0` | `pipeline.py:110` | `pipeline.py:265` | `external:diffusers==0.31.0` | conv / elementwise | external/medium |

> 这张表是 P4 profiling 热点回查源码、P5 融合算子替换定位 `file:line` 的桥梁；没有它，融合算子候选和侵入性清单只能停在“某阶段”，无法执行和评估精度影响范围。

### 4. Markdown 流程图（必须标注打点位置）

在报告中用 Markdown 纯文本代码块（` ```text `）画调用链，并在每个阶段后标注 `[Tn/Tn+1]` 打点位置；**不要使用 Mermaid**：

```text
启动脚本 run.sh
        │
        ▼
python main.py --config ...
        │
        ▼
prompt_encode  [T1/T2]  text_encoder + tokenizer
        │
        ▼
image_encode  [T3/T4]  VAE encoder
        │
        ▼
dit_denoise  [T5/T6]  DiT × num_steps
        │
        ├──▶ dit_step  [T7/T8]  DiT 单步循环体
        │
        ▼
vae_decode  [T9/T10]  VAE decoder
        │
        ▼
后处理 / 保存输出
```

> 如果调用链有分支（如 CFG、不同输入路径、条件分支），把分支画出来；计时点放在“每次都会经过的边界”上。循环体（`num_steps`、逐样本 for）要单独标出，因为它常是隐蔽热点。
>
> 阶段图只画到模型组件级（text_encoder / DiT / VAE / 前处理 / 后处理）；组件内部的关键算子位置记录在第 3 节映射表中供融合算子替换定位，不再单独展开为阶段图或计时点。

### 5. 未解决项与假设

动态注册、反射、外部包或无法静态确认的位置必须保留在 `unresolved` 一节，写清 `file:line`、原因和建议的运行时回退方式。不要用猜测填补。

## 扩散模型拆解模板（重点）

以视频/图像编辑模型为例，pipeline 一般由三部分组成：

| 阶段 | 包含内容 | 说明 |
|---|---|---|
| `preprocess` | 输入读取 / 解码 / tokenizer 前处理 | 前处理阶段；若启动脚本将其计入 E2E，必须单独列出 |
| `prompt_encode` | tokenizer + text_encoder | prompt / 文本编码，通常每次请求执行一次 |
| `image_encode` | VAE encoder（参考图/源视频编码） | 图像编辑、图生视频、视频编辑场景有；纯文生图可能没有 |
| `dit_denoise` | DiT transformer × `num_inference_steps` | 去噪循环，通常是最重阶段；需记录总耗时和 DiT 单步时间（5 步预热后逐 step 采集） |
| `vae_decode` | VAE decoder | latent → 最终图像/视频帧 |
| `postprocess` | 格式转换 / 视频封装 / 保存 | 后处理阶段；若计入 E2E 必须单独列出 |

如果模型有额外的音频编码器、视觉编码器等独立模型组件，也作为独立阶段列出，不要混进 `prompt_encode`；组件内部的子层不再继续拆。

## 训练模型拆解模板

| # | 阶段 | 说明 |
|---|---|---|
| 1 | dataloader / batch fetch | 含数据加载、预处理、H2D 拷贝（常是空泡来源）；若前处理独立于 dataloader，可单列 `preprocess` |
| 1.1 | preprocess（可选） | 独立的 CPU/GPU 前处理；只有计入 `s_per_step` 时才单列并计时 |
| 2 | forward | 前向总时间（含 loss） |
| 2.1 | forward.text_encode | text encoder / tokenizer 文本编码 |
| 2.2 | forward.vae_encode | VAE encoder（forward 内在线编码图像/视频时） |
| 2.3 | forward.dit | DiT / transformer 主体前向 |
| 2.4 | forward.vae_decode | VAE decoder（训练 forward 含重建/解码时） |
| 2.5 | forward.loss | loss 计算（如与 DiT 分开） |
| 3 | backward | 反向（含梯度计算与反向传播；DDP all-reduce 在这里） |
| 4 | optimizer.step() | 更新权重（含梯度累积 / DDP/HCCL 通信） |
| 5 | scheduler.step() | 学习率调度等（如框架在 step 内执行） |
| 6 | zero_grad() | 清零 |
| 7 | postprocess（可选） | 独立的 CPU 后处理；只有计入 `s_per_step` 时才单列并计时 |
| 8 | save_io（可选） | 视频/图像落盘、编码与同步写；只有计入 `s_per_step` 时才单列并计时 |

`forward` 必须拆到模型组件级，不能只留一个总数；`forward.text_encode` / `forward.vae_encode`（或 `forward.vae_decode`）/ `forward.dit` / `forward.loss` 是训练侧主要优化点，也是 P2 打点 `Tn` 的规划依据。**模型组件就是最小粒度，不再向组件内部（DiT 的 attention / FFN / block、VAE 内部层）继续拆**；若还有独立的音频/视觉等条件编码器，按模型组件继续列出。更细粒度的组件内热点交给 `npu-profiling`。`preprocess` / `postprocess` / `save_io` 是可选阶段：只有在训练 step 内实际执行且被 `s_per_step` 计时覆盖时才列出，否则不得计入阶段表，也不能把它们的优化收益算进 step 收益。

多卡/多进程：标注哪些阶段含通信（DDP all-reduce、HCCL）；把 `torchrun` 启动方式、rank 数、并行策略写进 P0 记录。

## 注意事项

- 模型定义必须落到类/函数和 `file:line`；只记录 pipeline 阶段或脚本参数不够，P5 的融合算子替换需要这些位置。
- 拆解要到“可观测的边界”：最小粒度就是模型组件维度（text_encoder / DiT / VAE / 前处理 / 后处理；训练再加 optimizer / scheduler / zero_grad 以及可选的 preprocess / postprocess / save_io），不再拆组件内部子层或单个算子（那是 profiling 的事），但要能回答“时间花在哪一段、这段用哪个模型”。
- 自研框架（如 cosmos-framework）没有标准 pipeline 类时，从启动脚本的 `main()` 和配置构建处开始追，找到实际执行循环；不要按框架名字猜。
- 静态分析看不清的地方，用 `torch_npu.profiler` 的 `with_stack=True` 抓一次调用栈来校正；具体步骤见 `runtime-fallback.md`。
- 记录 batch / seq / dtype / 并行配置，报告和复现都要用。
