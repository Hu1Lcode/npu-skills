# <模型名> Pipeline Breakdown

> 本模板由 `npu-pipeline-analysis` 使用。所有 `<...>` 必须替换为源码实证；无法确认的位置标 `external:<package>==<version>` 或写入第 5 节未解决项，禁止编造 `file:line`。

## 1. 启动入口与运行模式

| 项 | 值 |
|---|---|
| 启动脚本/命令 | `<启动脚本路径或完整命令>` |
| 实际 Python 入口 | `<file:line 或 module>` |
| 运行模式 | `inference` / `training`（用户确认） |
| 关键参数 | `<分辨率、步数、batch、并行配置等>` |
| 环境变量 | `<ASCEND_RT_VISIBLE_DEVICES、TASK_QUEUE_ENABLE、PYTORCH_NPU_ALLOC_CONF 等>` |
| 模式判定证据 | `<启动脚本/代码 file:line>` |

## 2. 阶段切分表

| 阶段 | 模型/模块 | 源码 file:line | 输入 → 输出 | 打点位置 | 先验热点 |
|---|---|---|---|---|---|
| `<prompt_encode>` | `<text_encoder + tokenizer>` | `<file:line>` | `<prompt → embeds>` | `T1: <file:line>, T2: <file:line>` | `<低/中/高>` |
| `<dit_denoise>` | `<DiT / transformer>` | `<file:line>` | `<latent → latent>` | `T3: <file:line>, T4: <file:line>` | `<高>` |
| `<vae_decode>` | `<VAE decoder>` | `<file:line>` | `<latent → 输出>` | `T5: <file:line>, T6: <file:line>` | `<中>` |

> 每个阶段必须有一对开始/结束打点。扩散循环要额外拆出 `dit_step` 单步打点（5 步预热后）。训练模式：一级阶段为 `dataloader` / `forward` / `backward` / `optimizer` / `zero_grad`，且 `forward` 必须继续拆出 `forward.text_encode` / `forward.vae_encode`（或 `forward.vae_decode`）/ `forward.dit` / `forward.loss` 等组件子阶段，每行分别标注 `Tn` 打点位。

## 3. 模型结构与调用映射

| 组件 | 模型类/函数 | 定义 file:line | 构造/加载点 | pipeline 调用点 | forward 入口 | 关键算子/融合候选 | 证据/置信度 |
|---|---|---|---|---|---|---|---|
| `<text_encoder>` | `<T5EncoderModel>` | `<file:line>` | `<file:line>` | `<file:line>` | `<file:line>` | `<LayerNorm / FFN>` | `<source/high>` |
| `<DiT / transformer>` | `<WanTransformer3DModel>` | `<file:line>` | `<file:line>` | `<file:line>` | `<file:line>` | `<Attention / RMSNorm / RoPE / FFN>` | `<source/high>` |
| `<VAE decoder>` | `<AutoencoderKL>` | `<external:diffusers==0.31.0>` | `<file:line>` | `<file:line>` | `<external:diffusers==0.31.0>` | `<conv / elementwise>` | `<external/medium>` |

> 组件、定义位置、构造点、pipeline 调用点与 forward 入口缺一不可。外部包记录包名与版本，不编造行号。

## 4. Mermaid 调用图与打点位置

```mermaid
flowchart TD
    A[启动脚本] --> B[Python 入口]
    B --> C[构建 Pipeline / 加载模型]
    C --> D["prompt_encode<br/>text_encoder + tokenizer"]
    D --> E["dit_denoise<br/>DiT × num_steps"]
    E --> F["vae_decode<br/>VAE decoder"]
    F --> G[后处理 / 保存输出]

    D -.-> T1((T1/T2))
    E -.-> T3((T3/T4))
    F -.-> T5((T5/T6))

    classDef probe fill:#ffe,stroke:#e90,stroke-width:2px;
    class T1,T3,T5 probe;
```

> 有分支（CFG、不同输入路径、条件分支）时把分支画出来；计时点放在每次都会经过的边界上。

## 5. 未解决项与假设

- `dynamic_registry` `<file:line>`：`<原因>`；建议：`<with_stack=True / import tracing / 人工确认>`。
- 若无未解决项，写“无”，不要留空。
