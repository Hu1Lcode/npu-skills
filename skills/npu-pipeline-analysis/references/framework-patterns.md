# 框架调用链模式库

用于 `scan_pipeline.py` 给出候选后的**源码核实**。候选扫描只是线索，不能替代阅读实际执行路径。

## 1. diffusers（DiffusionPipeline）

典型链路：

```text
run_infer.sh
  → python infer.py --num_inference_steps 10
  → pipe = DiffusionPipeline.from_pretrained(...)
  → pipe(prompt=..., num_inference_steps=...)
  → DiffusionPipeline.__call__
      → pipe.text_encoder(...)
      → pipe.transformer(...) / pipe.unet(...) × steps
      → pipe.vae.decode(...)
```

核对点：

- `DiffusionPipeline.from_pretrained` 的 `pipe` 变量与 `pipe(...)` 调用点；
- `pipe.text_encoder` / `pipe.transformer` / `pipe.unet` / `pipe.vae` 是否为组合组件；
- `__call__` 中的 `num_inference_steps` 循环边界与 scheduler 的 `step`；
- 自定义 `*.py` 中的 `Pipeline` 子类或 `from_pretrained` 包装器；
- `output_type="latent"`、`return_dict` 等分支会改变后续解码路径。

常见目录：`src/diffusers/pipelines/<family>/pipeline_*.py`、`models/transformers/*.py`、`models/autoencoders/*.py`。

## 2. transformers

典型链路：

```text
AutoTokenizer.from_pretrained(...)
  → AutoModel.from_pretrained(...)
  → model(...) 或 model.generate(...)
  → model.forward(...)
```

核对点：

- `AutoModel` / `AutoModelForCausalLM` / `T5EncoderModel` / `CLIPTextModel` 的具体类；
- `generate` 内部的 `forward` 循环（LLM 解码时可能是隐蔽热点）；
- `past_key_values` / KV cache 分支；
- 外部分包时记录 `external:transformers==<version>`，不伪造源码行号。

## 3. 自研 Pipeline / cosmos 类 World Model

没有标准 `DiffusionPipeline` 时：

1. 从启动脚本的 `main()`、`run()`、`build_*()` 找实际编排函数；
2. 找配置文件加载点（`yaml` / `OmegaConf` / `hydra` / `argparse`）；
3. 找 `for step in range(...)`、`while`、`train_step` 或 `inference_step`；
4. 把“配置字段 → 实际类/函数”的映射写进第 3 节表格；
5. 不要按目录名猜模块（`models/` 下不一定就是 DiT）。

常见模式：

```python
def main(config):
    model = build_model(config.model)
    pipeline = Pipeline(model=model, vae=build_vae(config.vae))
    for batch in loader:
        pipeline.train_step(batch)
```

## 4. torchrun / DDP / HCCL 训练

```text
torchrun --nproc_per_node=8 train.py --config config.yaml
  → train.py main()
  → DataLoader
  → train_step()
      → forward()
      → loss.backward()
      → optimizer.step()
      → scheduler.step()
      → zero_grad()
```

核对点：

- `torchrun` 的 `--nproc_per_node`、`--nnodes` 与 rank 设置；
- `DistributedDataParallel` / `FullyShardedDataParallel` 包装位置；
- `all_reduce` / `all_gather` / `broadcast` 与 HCCL 通信段；
- 梯度累积（`gradient_accumulation_steps`）会改变“单步”口径；
- 训练日志中的 `s/step`、P50/P99、吞吐应在完整训练任务中读取，不由打点推算。

## 5. 动态注册表 / importlib / 配置驱动

高风险模式：

```python
module = importlib.import_module(config.module)
cls = getattr(module, config.class_name)
model = cls(**config.kwargs)
```

或：

```python
target = hydra.utils.get_class(config._target_)
```

静态扫描通常只能找到注册函数和配置键，不能确定最终类。处理方式：

- 在 `pipeline_scan.json` / 第 5 节记录 `dynamic_registry`；
- 查注册表文件、`__init__.py` 导出、配置 YAML；
- 必要时用 `with_stack=True` 抓运行时调用栈（见 `runtime-fallback.md`）；
- 报告中写“静态未确认 + 运行时证据”，不要编造 `file:line`。

## 6. 快速搜索命令

```bash
# 找 Pipeline 类与调用
rg -n "class .*Pipeline|from_pretrained|def __call__|def forward" <repo>

# 找组件构造与调用
rg -n "text_encoder|image_encoder|transformer|unet|vae|decode\(" <repo>

# 找训练循环
rg -n "train_step|optimizer\.step|backward\(|DataLoader|torchrun" <repo>

# 找动态注册
rg -n "importlib|getattr\(|_target_|register_|build_model|build_.*\(" <repo>
```

> 搜索命令只用于定位候选；最终以实际调用的 Python 对象与源码顺序为准。
