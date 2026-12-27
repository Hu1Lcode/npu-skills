# P2 · 无打点基线与 Pipeline 分段拆解规范

目标：先量出**当前无打点的权威基线**，再按 P1 拆出的调用链打点，解释基线由哪些 pipeline 阶段构成。基线数字与阶段拆解必须分两阶段采集，不能混为一谈。

## 0. 两阶段铁律

| 阶段 | 是否打点 | 用途 | 权威性 |
|---|---|---|---|
| A. 无打点基线 | **否**（不应用 probes，`NPU_TUNE_PROBE=0`） | 推理 3 次平均值 / 训练后 10 step 平均值 | **唯一权威性能数字** |
| B. 打点拆解 | **是**（`NPU_TUNE_PROBE=1`） | 按 `pipeline_breakdown.md` 的 `T1`/`T2`… 拆各阶段耗时与占比 | 仅解释性数据，不参与性能结论 |

原因：`StageTimer` 在每个阶段前后执行设备同步，会打断 NPU 异步流水并引入额外开销。若先打点再拿阶段总和当基线，会系统性高估耗时；若用打点关闭的代码测阶段，又拿不到阶段边界。因此必须先测无打点基线，再单独做打点拆解。

## 1. 无打点基线：推理

### 1.1 协议

1. 确认目标卡空闲：`<skills_root>/npu-model-tuning/scripts/check_cards.py --devices <ids>`。
2. 确认没有应用 `probes.patch`，且 `NPU_TUNE_PROBE=0`。
3. 使用**原始启动脚本/命令**跑 **1 次完整 warmup**，不计入结果。
4. 随后用完全相同的启动脚本、输入、seed、dtype、环境变量连续跑 **3 次**。
5. 记录每次**完整推理 E2E 毫秒值**，3 次全部写入 `baseline.json` 的 `runs[]`。
6. 基线 = 3 次 E2E 的**算术平均值**。

E2E 计时边界必须写清楚：是否包含模型加载、输入读取、tokenizer、后处理、视频编码。默认应包含从调用 pipeline 前到拿到最终输出（若启动脚本每次重新加载模型，需注明包含加载时间）。

### 1.2 抖动门禁

```text
jitter_pct = (max(e2e_ms) - min(e2e_ms)) / mean(e2e_ms) × 100%
```

- 默认阈值 `5%`（并输出 `cv_pct` 与 `noise_floor_pct` 噪声地板）（可通过输入 `jitter_threshold_pct` 调整）。
- `jitter_pct <= 阈值`：`baseline.valid = true`，可作为基线。
- `jitter_pct > 阈值`：`baseline.valid = false`，报告中必须明确写“**该性能不能作为基线**”。先排查抢卡、降频/温度、首次编译、输入不一致、缓存状态，再重新采集；不得拿无效基线进入优化对比。
- 3 次必须连续、同机同卡同配置完成，不能跨时段拼接。

### 1.3 `baseline.json` 推理结构

```json
{
  "schema_version": 1,
  "mode": "inference",
  "device": {"chip": "Ascend910", "cards": 1},
  "command": "bash run.sh ...",
  "protocol": {
    "warmup_runs": 1,
    "measured_runs": 3,
    "denoise_steps": 10,
    "jitter_threshold_pct": 5,
    "probe_enabled": false
  },
  "runs": [
    {"run": 1, "e2e_ms": 1234.5},
    {"run": 2, "e2e_ms": 1240.2},
    {"run": 3, "e2e_ms": 1228.7}
  ],
  "baseline": {
    "metric": "e2e_ms",
    "mean_ms": 1234.47,
    "min_ms": 1228.7,
    "max_ms": 1240.2,
    "jitter_pct": 0.93,
    "jitter_threshold_pct": 5,
    "valid": true
  },
  "stage_breakdown": {
    "probe_enabled": true,
    "run_count": 1,
    "source": "artifacts/stages.instrumented.json",
    "stages": [
      {"name": "preprocess", "mean_ms": 60.0, "share_pct": 4.9},
      {"name": "prompt_encode", "mean_ms": 45.2, "share_pct": 3.7},
      {"name": "image_encode", "mean_ms": 120.0, "share_pct": 9.7},
      {"name": "dit_denoise", "mean_ms": 900.0, "share_pct": 72.9},
      {"name": "vae_decode", "mean_ms": 169.3, "share_pct": 13.7},
      {"name": "postprocess", "mean_ms": 30.0, "share_pct": 2.4}
    ]
  }
}
```

> `protocol.denoise_steps` 记录本次启动脚本实际使用的去噪步数；基线、拆解、后续复测必须保持同一步数。若为缩短时间调整步数，必须经用户确认并写入协议。

## 2. 无打点基线：训练

### 2.1 协议

1. 用原始启动脚本启动 **1 个 20-step 训练任务**，不改 batch、优化器、并行策略与精度配置。
2. 前 **10 step** 为 warmup，不统计。
3. 后 **10 step** 逐 step 记录耗时（ms），全部写入 `baseline.json` 的 `step_times[]`。
4. 单步性能基线 = 后 10 step 耗时的**算术平均值**，换算为 `s/step`。
5. 同时记录这 10 步的抖动 `(max-min)/mean` 作为稳定性参考；若波动异常，说明数据加载、通信或降频有问题，报告中必须注明。

逐 step 时间优先取训练框架日志（`s/step`、`iter_time`、`metrics.jsonl`、`summary.json`）。如果框架不打印逐 step 时间，使用外层 step 计时：每个 step 开始/结束取一次 wall-clock 时间戳，**不要**在模型内部逐阶段 `synchronize()`——那属于打点阶段。

### 2.2 `baseline.json` 训练结构

```json
{
  "schema_version": 1,
  "mode": "training",
  "device": {"chip": "Ascend910", "cards": 8},
  "command": "bash train.sh ...",
  "protocol": {
    "total_steps": 20,
    "warmup_steps": 10,
    "measure_steps": 10,
    "jitter_threshold_pct": 5,
    "probe_enabled": false
  },
  "step_times": [
    {"step": 11, "time_ms": 2630.0},
    {"step": 12, "time_ms": 2645.0},
    {"step": 13, "time_ms": 2628.0},
    {"step": 14, "time_ms": 2652.0},
    {"step": 15, "time_ms": 2638.0},
    {"step": 16, "time_ms": 2641.0},
    {"step": 17, "time_ms": 2635.0},
    {"step": 18, "time_ms": 2648.0},
    {"step": 19, "time_ms": 2633.0},
    {"step": 20, "time_ms": 2644.0}
  ],
  "baseline": {
    "metric": "s_per_step",
    "mean_s_per_step": 2.6394,
    "min_s_per_step": 2.628,
    "max_s_per_step": 2.652,
    "jitter_pct": 0.91,
    "jitter_threshold_pct": 5,
    "valid": true
  },
  "stage_breakdown": {
    "probe_enabled": true,
    "run_count": 1,
    "source": "artifacts/stages.instrumented.json",
    "stages": [
      {"name": "dataloader", "mean_ms": 120.0, "share_pct": 4.3},
      {"name": "preprocess", "mean_ms": 30.0, "share_pct": 1.1},
      {"name": "forward", "mean_ms": 1500.0, "share_pct": 54.1},
      {"name": "forward.text_encode", "parent": "forward", "mean_ms": 60.0, "share_pct": 4.0},
      {"name": "forward.vae_encode", "parent": "forward", "mean_ms": 120.0, "share_pct": 8.0},
      {"name": "forward.dit", "parent": "forward", "mean_ms": 1200.0, "share_pct": 80.0},
      {"name": "forward.loss", "parent": "forward", "mean_ms": 60.0, "share_pct": 4.0},
      {"name": "backward", "mean_ms": 900.0, "share_pct": 32.4},
      {"name": "optimizer", "mean_ms": 100.0, "share_pct": 3.6},
      {"name": "scheduler", "mean_ms": 15.0, "share_pct": 0.5},
      {"name": "zero_grad", "mean_ms": 20.0, "share_pct": 0.7},
      {"name": "postprocess", "mean_ms": 40.0, "share_pct": 1.4},
      {"name": "save_io", "mean_ms": 50.0, "share_pct": 1.8}
    ]
  }
}
```

> 训练没有 E2E 任务时间指标；`baseline.mean_s_per_step` 是唯一性能基线。P50/P99/吞吐不属于 P2 的强制口径，若训练日志能提供，可作为附加信息记录在 `baseline_report.md`。

## 3. 打点拆解：按 P1 调用链注入

### 3.1 打点位置

只按 `<out_dir>/pipeline_breakdown.md` 第 2 节阶段表和第 4 节 Markdown 调用流程图中的 `T1`/`T2`… 打点位插入。典型推理阶段：

| 阶段 | 计时边界 |
|---|---|
| `preprocess` | 输入读取/解码/前处理开始 → 模型输入准备好（如计入 E2E 必须明确） |
| `prompt_encode` | tokenizer 开始 → text_encoder 输出拿到 |
| `image_encode` | 参考图/源视频预处理开始 → VAE encoder 输出拿到（如无此阶段则跳过） |
| `dit_denoise` | 第一个 denoise step 前 → 最后一个 denoise step 后（总时间） |
| `dit_step` | 单个 denoise step；前 5 个 denoise step 预热后逐 step 记录，作为 `dit_denoise` 子项 |
| `vae_decode` | VAE decoder 调用前 → 输出张量拿到 |
| `postprocess` | 后处理/格式转换开始 → 结束（如计入 E2E 必须明确） |

> **最小粒度 = 模型组件维度**：推理到 `preprocess` / `prompt_encode` / `image_encode`（如有）/ `dit_denoise` / `vae_decode` / `postprocess` 为止，不再拆组件内部（如 DiT 的 attention / FFN / block）。

训练阶段必须做**两级拆解**：

- 一级（step 内）：`dataloader`（含数据加载/前处理/H2D，若前处理独立可单列 `preprocess`）、`forward`、`backward`、`optimizer`、`scheduler`、`zero_grad`；若 `preprocess` / `postprocess` / `save_io` 在 step 内且被 `s_per_step` 计时覆盖，则作为可选一级阶段单列，否则不列且不得计入收益；
- 二级（`forward` 内，必拆，模型组件级）：`forward.text_encode`（text encoder / tokenizer）、`forward.vae_encode`（VAE encoder，若 forward 内在线编码）、`forward.vae_decode`（VAE decoder，若训练 forward 含解码/重建）、`forward.dit`（DiT / transformer 主体）、`forward.loss`（若 loss 单独计算）。这些组件才是训练侧的主要优化点，**不能只报一个 `forward` 总数**；**模型组件即最小粒度，不再向组件内部（DiT 的 attention / FFN / block、VAE 内部层）继续拆**；若有独立的音频/视觉等条件编码器，按模型组件继续列出。

| 训练子阶段 | 计时边界 |
|---|---|
| `forward.text_encode` | 文本 tokenizer/预处理开始 → text encoder 输出拿到 |
| `forward.vae_encode` | VAE encoder 调用前 → latent / 条件张量拿到（如在线编码） |
| `forward.dit` | DiT / transformer forward 调用前 → 模型输出拿到 |
| `forward.vae_decode` | VAE decoder 调用前 → 重建输出拿到（如 forward 含解码） |
| `forward.loss` | loss 计算开始 → loss 标量拿到（如与 DiT 分开） |

> `stage_breakdown.stages` 中一级阶段按单步总时间计算 `share_pct`；`forward` 子阶段使用 `"parent": "forward"`，其 `share_pct` 以 `forward` 的平均耗时为分母（不要直接采用 `forward_timer.summary()` 内部相对子项总和的 `share_pct`，需在写入 `baseline.json` 前按 `forward` 均值重算），避免与一级占比混用。建议用独立的 `forward_timer`（`StageTimer` 实例）记录子阶段，避免子阶段与 `forward` 总数在同一 timer 内重复累计。

### 3.2 `StageTimer` 用法

`scripts/stage_timer.py` 提供：
- `StageTimer(enabled=None)`：默认读环境变量 `NPU_TUNE_PROBE`，`0` 关闭、`1` 开启；
- `stage(name)` 上下文管理器：每次进入/退出自动执行设备同步；
- `begin_step(step, measure=True)`：warmup step 设 `measure=False`，只测不计；
- `summary()` / `print_table()` / `dump(path)`：输出 count / mean / median / min / max / 占比 / 抖动。

```python
from stage_timer import StageTimer

timer = StageTimer()          # 一级阶段：仅在 NPU_TUNE_PROBE=1 时生效
forward_timer = StageTimer()  # forward 组件子阶段，独立实例避免与 forward 总数重复累计

for step in range(20):
    timer.begin_step(step, measure=(step >= 10))
    forward_timer.begin_step(step, measure=(step >= 10))
    with timer.stage("dataloader"):
        batch = next(loader)
    with timer.stage("forward"):
        with forward_timer.stage("text_encode"):
            text_emb = text_encoder(batch["text"])
        with forward_timer.stage("vae_encode"):
            latents = vae.encode(batch["frames"])
        with forward_timer.stage("dit"):
            pred = dit(latents, text_emb)
        with forward_timer.stage("loss"):
            loss = criterion(pred, batch["target"])
    with timer.stage("backward"):
        loss.backward()
    with timer.stage("optimizer"):
        optimizer.step()
    with timer.stage("scheduler"):
        lr_scheduler.step()
    with timer.stage("zero_grad"):
        optimizer.zero_grad()
```

> 示例中的 `vae_encode` / `vae_decode` 按训练 forward 实际调用链取用：在线编码图像/视频时拆 `vae_encode`；含重建或解码分支时再拆 `vae_decode`。`forward.text_encode` / `forward.vae_encode` / `forward.vae_decode` / `forward.dit` / `forward.loss` 就是最小粒度，**不要继续拆组件内部（如 DiT 的 attention / FFN / block）**；组件内热点交给 `npu-profiling`。

推理的 `dit_step` 子项建议使用独立 `StageTimer` 实例，避免与 `dit_denoise` 总时间重复计入阶段占比：

```python
dit_timer = StageTimer()
for i in range(num_steps):
    dit_timer.begin_step(i, measure=(i >= 5))
    with dit_timer.stage("dit_step"):
        latent = transformer(...)
dit_timer.dump(".../artifacts/dit_step.json")
```

### 3.3 打点代码如何注入（probes.patch）

打点代码只能以独立 patch 的形式存在，绝不进入最终交付的 `all.patch`。推荐流程：

```bash
# 1. 确认工作区干净（在 P0 的调优分支上）
git status --porcelain

# 2. 在 P1 标注的位置临时插入打点（import StageTimer + with timer.stage(...)）
#    可复用的代码片段建议放到 artifacts/probe_snippets.py 备查

# 3. 生成 probes patch（新建文件先 git add -N，否则 diff 不含 untracked）
git add -N path/to/probe_file.py 2>/dev/null || true
git diff > perf_reports/<date>/artifacts/probes.patch

# 4. 还原代码，保持基线 commit 干净
git checkout -- .

# 5. 测量时应用 / 测完还原
git apply perf_reports/<date>/artifacts/probes.patch
NPU_TUNE_PROBE=1 bash run.sh ...
git apply -R perf_reports/<date>/artifacts/probes.patch
```

注意：
- **非 git 仓库**：先用 `cp` 保留原文件，在副本上打点；用 `diff -uN --label a/<rel> --label b/<rel>` 生成 `probes.patch`，测量时 `patch -p1` 应用、`patch -R -p1` 还原，并记录到 `changes.log`。
- 后续若有优化 commit，`probes.patch` 可能因上下文变化失效；每次正式复测前在**当前固化状态**上重新生成，或在 `artifacts/` 按版本保存（`probes-v1.patch`、`probes-v2.patch`）。
- 最终检查：`grep -n "StageTimer\|NPU_TUNE_PROBE" <all.patch>` 必须无输出。

## 4. `baseline_stats.py`

```bash
# 从 baseline.json 读取并校验（推理 3 个 e2e_ms；训练 10 个 step）
python scripts/baseline_stats.py \
  --baseline perf_reports/<date>/baseline.json \
  --json-out perf_reports/<date>/artifacts/baseline_stats.json

# 直接给测量值
python scripts/baseline_stats.py --values 1234.5 1240.2 1228.7 --label e2e_ms
```

输出包含 `values`、`count`、`mean`、`median`、`min`、`max`、`jitter_pct`、`threshold_pct`、`valid`。退出码 `0` 表示基线有效；`1` 表示超阈值或输入不完整，不能作为基线。

## 5. 报告要求（`baseline_report.md`）

必须按下面顺序给出：

1. **无打点基线**：
   - 推理：warmup 1 次 + 3 次测量表格，逐次列出 `run` / `e2e_ms`，并给出 `mean_ms`、`min_ms`、`max_ms`、`jitter_pct`、`valid`；
   - 训练：20-step 协议说明，逐行列出 step 11–20 的 `time_ms`，并给出 `mean_s_per_step`、`min/max`、`jitter_pct`。
2. **抖动结论**：明确写“有效，可作为基线”或“抖动超阈值，该性能不能作为基线”。
3. **Pipeline 阶段拆解**：基于打点运行，列出阶段 `mean_ms` / `share_pct` / 数据来源；说明阶段总和与无打点 E2E 的差异原因。推理场景给出 `preprocess` / `prompt_encode` / `image_encode`（如有）/ `dit_denoise` / `vae_decode` / `postprocess` 的模型组件级表格。训练场景必须同时给出：
   - 一级阶段表：`dataloader` / `forward` / `backward` / `optimizer` / `scheduler` / `zero_grad`（以及被 `s_per_step` 覆盖的可选 `preprocess` / `postprocess` / `save_io`）；
   - **`forward` 组件子表（必填）**：`forward.text_encode` / `forward.vae_encode`（或 `forward.vae_decode`）/ `forward.dit` / `forward.loss` 等实际存在的模型组件，列出各自 `mean_ms` 与占 `forward` 的比例，并指出主要优化点；模型组件即最小粒度，不拆组件内部。
4. **证据与限制**：命令、卡号、seed、dtype、denoise steps / total steps、是否包含模型加载与后处理、probe patch 路径。

## 6. 陷阱

- `npu-smi` 在高负载下可能很慢甚至卡住 → 加超时，别在计时循环里调用。
- 首个 step / 首次推理通常包含编译与预热，必须跳过；推理 warmup 1 次、`dit_step` 至少跳过前 5 个 denoise step。
- 同一组测量要连续完成，避免跨时段拼接；基线 3 次必须同环境连续执行。
- 逻辑 device 序 ↔ 物理卡号映射要确认（`ASCEND_RT_VISIBLE_DEVICES`）。
- **无打点基线阶段禁止启用 `StageTimer`**；正式性能数字只用 `protocol.probe_enabled=false` 的数据。
- 阶段拆解之和与 E2E 不相等是预期现象；需要占比时用阶段均值 / 无打点 E2E 均值说明口径，不要把同步后的阶段总和冒充 E2E。
- 训练只拆到 `forward` 总数、不拆 `forward.text_encode` / `forward.vae_encode` / `forward.dit` / `forward.loss`，会导致无法定位主要优化点；这是不合格的训练阶段拆解。
- 反过来，把 `forward.dit` 继续拆成 `forward.dit.attention` / `forward.dit.ffn` 等属于过度拆解：模型组件就是最小粒度，组件内部热点交给 `npu-profiling`。
- `forward` 子阶段必须用独立 `StageTimer` 或 `parent` 标记与总数区分，避免 `share_pct` 重复累计。
