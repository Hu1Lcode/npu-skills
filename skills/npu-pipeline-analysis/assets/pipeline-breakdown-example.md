# WanDemo Pipeline Breakdown

> 这是一个用于说明格式的合成示例（不是真实模型结论）。实际报告必须替换为当前仓库的源码证据。

## 1. 启动入口与运行模式

| 项 | 值 |
|---|---|
| 启动脚本/命令 | `examples/wan_demo/run_infer.sh` |
| 实际 Python 入口 | `examples/wan_demo/infer.py:42` |
| 运行模式 | `inference`（用户确认） |
| 关键参数 | `num_inference_steps=10`、`height=720`、`width=1280`、`batch=1` |
| 环境变量 | `ASCEND_RT_VISIBLE_DEVICES=0`、`TASK_QUEUE_ENABLE=1` |
| 模式判定证据 | `run_infer.sh:3` 的 `python infer.py --num_inference_steps 10`；`infer.py:55` 的 `for step in range(num_inference_steps)` |

## 2. 阶段切分表

| 阶段 | 模型/模块 | 源码 file:line | 输入 → 输出 | 打点位置 | 先验热点 |
|---|---|---|---|---|---|
| preprocess | 输入读取 / 解码 | `examples/wan_demo/pipeline.py:96` | 原始输入 → 模型输入 | T0: `pipeline.py:94`, T1: `pipeline.py:99` | 低 |
| prompt_encode | text_encoder + tokenizer | `examples/wan_demo/pipeline.py:118` | prompt → embeds | T2: `pipeline.py:116`, T3: `pipeline.py:124` | 低 |
| dit_denoise | DiT transformer | `examples/wan_demo/pipeline.py:180` | latent → latent | T4: `pipeline.py:178`, T5: `pipeline.py:238` | 高 |
| dit_step | DiT 单步循环体（`dit_denoise` 子项） | `examples/wan_demo/pipeline.py:205` | latent + timestep → latent | T6: `pipeline.py:201`, T7: `pipeline.py:218` | 高 |
| vae_decode | VAE decoder | `examples/wan_demo/pipeline.py:260` | latent → 输出视频 | T8: `pipeline.py:258`, T9: `pipeline.py:270` | 中 |
| postprocess | 视频封装 / 保存 | `examples/wan_demo/pipeline.py:280` | 模型输出 → 最终视频 | T10: `pipeline.py:278`, T11: `pipeline.py:288` | 低 |

## 3. 模型结构拆解

### 3.1 模型结构图

```text
WanPipeline
├── text_encoder: T5EncoderModel  # external:transformers==4.44.0
├── transformer: WanTransformer3DModel  # models/transformer.py:88
│   └── WanTransformerBlock × N
│       ├── self_attn: Attention
│       └── feed_forward: FeedForward
└── vae: AutoencoderKL  # external:diffusers==0.31.0
```

### 3.2 组件与源码映射表

| 组件 | 模型类/函数 | 定义 file:line | 构造/加载点 | pipeline 调用点 | forward 入口 | 关键算子/融合候选 | 证据/置信度 |
|---|---|---|---|---|---|---|---|
| text_encoder | `T5EncoderModel` | `external:transformers==4.44.0` | `pipeline.py:92` | `pipeline.py:120` | `external:transformers==4.44.0` | LayerNorm / FFN | external/medium |
| DiT / transformer | `WanTransformer3DModel` | `models/transformer.py:88` | `pipeline.py:101` | `pipeline.py:210` | `models/transformer.py:400` | Attention / RMSNorm / RoPE / FFN | source/high |
| VAE decoder | `AutoencoderKL` | `external:diffusers==0.31.0` | `pipeline.py:110` | `pipeline.py:265` | `external:diffusers==0.31.0` | conv / elementwise | external/medium |

## 4. 调用流程图与打点位置

```text
examples/wan_demo/run_infer.sh
        │
        ▼
examples/wan_demo/infer.py · main
        │
        ▼
WanPipeline.__call__
        │
        ▼
preprocess  [T0/T1]  输入读取 / 解码
        │
        ▼
prompt_encode  [T2/T3]  text_encoder + tokenizer
        │
        ▼
dit_denoise  [T4/T5]  WanTransformer3DModel × 10
        │
        ├──▶ dit_step  [T6/T7]  DiT 单步循环体
        │
        ▼
vae_decode  [T8/T9]  AutoencoderKL
        │
        ▼
postprocess  [T10/T11]  封装 / 保存视频
```

## 5. 未解决项与假设

- `dynamic_registry` `examples/wan_demo/pipeline.py:101`：模型组件通过配置字符串动态构建，静态分析无法确认具体类；建议用 `with_stack=True` 抓一次调用栈复核。
