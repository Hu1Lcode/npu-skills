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
| `<preprocess>` | `<输入读取 / 解码 / tokenizer 前处理>` | `<file:line>` | `<原始输入 → 模型输入>` | `T0: <file:line>, T1: <file:line>` | `<低/中>` |
| `<prompt_encode>` | `<text_encoder + tokenizer>` | `<file:line>` | `<prompt → embeds>` | `T2: <file:line>, T3: <file:line>` | `<低/中/高>` |
| `<image_encode>` | `<VAE encoder，如有>` | `<file:line>` | `<参考图 → latent>` | `T4: <file:line>, T5: <file:line>` | `<中>` |
| `<dit_denoise>` | `<DiT / transformer>` | `<file:line>` | `<latent → latent>` | `T6: <file:line>, T7: <file:line>` | `<高>` |
| `<vae_decode>` | `<VAE decoder>` | `<file:line>` | `<latent → 输出>` | `T8: <file:line>, T9: <file:line>` | `<中>` |
| `<postprocess>` | `<格式转换 / 视频封装 / 保存>` | `<file:line>` | `<模型输出 → 最终输出>` | `T10: <file:line>, T11: <file:line>` | `<低/中>` |

> 每个阶段必须有一对开始/结束打点。**阶段最小粒度为模型组件维度**：推理按 `preprocess` / `prompt_encode`（text_encoder）/ `image_encode`（如有）/ `dit_denoise`（DiT）/ `vae_decode`（VAE）/ `postprocess` 拆分；训练一级阶段为 `dataloader` / `forward` / `backward` / `optimizer` / `scheduler` / `zero_grad`，`forward` 只拆到 `forward.text_encode` / `forward.vae_encode`（或 `forward.vae_decode`）/ `forward.dit` / `forward.loss` 等模型组件级，不再向组件内部（DiT 的 attention / FFN / block、VAE 内部层）继续拆。扩散循环可额外记录 `dit_step` 单步子项（5 步预热后）。每行分别标注 `Tn` 打点位。

## 3. 模型结构拆解

### 3.1 模型结构图

用 Markdown 纯文本代码块（` ```text `）画模型结构树；节点写在 `├──` / `└──` 后，关键节点附 `file:line`：

```text
<顶层模型类>
├── <组件 A>  # <file:line>
├── <组件 B>  # <file:line>
│   └── <子模块>
└── <组件 C>  # <file:line>
```

> 模型结构图只用于理解模型层级与数据流，**不参与第 2 节的阶段拆解与计时**；第 2 节仍止于模型组件维度。

### 3.2 组件与源码映射表

| 组件 | 模型类/函数 | 定义 file:line | 构造/加载点 | pipeline 调用点 | forward 入口 | 关键算子/融合候选 | 证据/置信度 |
|---|---|---|---|---|---|---|---|
| `<text_encoder>` | `<T5EncoderModel>` | `<file:line>` | `<file:line>` | `<file:line>` | `<file:line>` | `<LayerNorm / FFN>` | `<source/high>` |
| `<DiT / transformer>` | `<WanTransformer3DModel>` | `<file:line>` | `<file:line>` | `<file:line>` | `<file:line>` | `<Attention / RMSNorm / RoPE / FFN>` | `<source/high>` |
| `<VAE decoder>` | `<AutoencoderKL>` | `<external:diffusers==0.31.0>` | `<file:line>` | `<file:line>` | `<external:diffusers==0.31.0>` | `<conv / elementwise>` | `<external/medium>` |

> 组件、定义位置、构造点、pipeline 调用点与 forward 入口缺一不可。外部包记录包名与版本，不编造行号。“关键算子/融合候选”列只作静态定位信息（供 P5 融合算子替换），不表示阶段拆解要拆到算子级。

## 4. 调用流程图与打点位置

用 Markdown 纯文本代码块（` ```text `）画流程图，不要使用 Mermaid：

```text
<启动脚本>
    │
    ▼
<Python 入口>
    │
    ▼
preprocess  [T0/T1]  <输入读取 / 解码>
    │
    ▼
prompt_encode  [T2/T3]  <text_encoder + tokenizer>
    │
    ▼
image_encode  [T4/T5]  <VAE encoder，如有>
    │
    ▼
dit_denoise  [T6/T7]  <DiT / transformer × num_steps>
    │
    ▼
vae_decode  [T8/T9]  <VAE decoder>
    │
    ▼
postprocess  [T10/T11]  <格式转换 / 保存>
```

> 有分支（CFG、不同输入路径、条件分支）时在图中画出分支；计时点放在每次都会经过的边界上。图中每个阶段后的 `[Tn/Tn+1]` 必须与第 2 节阶段表的打点位一一对应。

## 5. 未解决项与假设

- `dynamic_registry` `<file:line>`：`<原因>`；建议：`<with_stack=True / import tracing / 人工确认>`。
- 若无未解决项，写“无”，不要留空。
