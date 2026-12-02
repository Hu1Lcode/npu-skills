# 静态分析不确定时的运行时回退

静态分析是默认路径；遇到动态注册、反射、编译期生成代码或入口无法解析时，用最小运行时证据补齐。运行时回退只用于**确认真实调用路径**，不替代 `pipeline_breakdown.md` 的源码映射。

## 1. 先做最小化

- 使用 smoke/短步数配置（如 `num_inference_steps=2`、训练 `steps=2`）；
- 固定 `ASCEND_RT_VISIBLE_DEVICES`，避免多卡调度引入无关路径；
- 保留启动命令、环境变量、git commit；
- 输出只抓一次，不改变正式 baseline 口径。

## 2. `torch_npu.profiler` + `with_stack=True`

在入口附近加一次性 profiler（不要进入最终 patch）：

```python
import torch_npu

with torch_npu.profiler.profile(
    activities=[torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU],
    with_stack=True,
    record_shapes=False,
) as prof:
    run_one_step()
prof.export_chrome_trace("perf_reports/stack_trace.json")
```

查看 Chrome trace 的 Python call stack，确认：

- 启动脚本实际进入哪个 Python 文件/函数；
- `pipeline(...)` 后真正调用哪个组件；
- 动态注册最终实例化的类；
- 循环边界（`num_inference_steps`、`for batch in loader`）是否与静态判断一致。

将证据写入报告第 5 节，例如：`runtime_stack: perf_reports/stack_trace.json, event "transformer.forward"`。

## 3. import / 构造追踪

### Python import tracing

```bash
python -X importtime -u infer.py --num_inference_steps 2 2> importtime.log
```

用于确认实际加载了哪些框架包（`diffusers` / `transformers` / 自研包）以及版本冲突。

### 临时 wrapper

在**不改业务代码**的前提下，用 `sitecustomize.py` 或启动器包装记录构造：

```python
import builtins
original_import = builtins.__import__

def tracing_import(name, *args, **kwargs):
    module = original_import(name, *args, **kwargs)
    if name.startswith(("diffusers", "transformers")):
        print(f"[import] {name}")
    return module

builtins.__import__ = tracing_import
```

该脚本只放在临时目录，通过 `PYTHONPATH` 注入，记录后删除。

## 4. 函数级 tracing（小范围）

```python
import sys

def tracer(frame, event, arg):
    if event == "call" and frame.f_code.co_filename.endswith(("pipeline.py", "transformer.py")):
        print(f"[call] {frame.f_code.co_filename}:{frame.f_lineno} {frame.f_code.co_name}")
    return tracer

sys.settrace(tracer)
run_one_step()
sys.settrace(None)
```

开销很大，只用于短 smoke；不要用于性能测量。

## 5. 动态入口的处理顺序

1. 先查注册表/配置文件（大多数“动态”最终仍能在仓库内找到映射）；
2. 查 `__init__.py` 的 `__all__` 与工厂函数；
3. 查 `hydra` / `omegaconf` 的 `_target_` 字段；
4. 再用 `with_stack=True` 或函数 tracing 确认；
5. 仍无法确认时，在 `pipeline_scan.json` 的 `unresolved[]` 与报告第 5 节保留：

```json
{
  "kind": "dynamic_registry",
  "file": "src/pipeline.py",
  "line": 101,
  "reason": "组件由配置字符串动态实例化，静态无法确定具体类",
  "suggested_fallback": "检查 configs/model.yaml 的 _target_，并用 with_stack=True 复核"
}
```

## 6. 证据记录模板

| 结论 | 静态证据 | 运行时证据 | 置信度 |
|---|---|---|---|
| `pipeline` 实际为 `WanPipeline` | `pipeline.py:88` 类定义 | trace 中 `WanPipeline.__call__` | high |
| `transformer` 为自研 DiT | `models/transformer.py:88` | trace 中 `WanTransformer3DModel.forward` | high |
| text encoder 来自外部包 | `external:transformers==4.44.0` | importtime 日志 | medium |

> 运行时证据只用于校正调用链；正式性能数字仍由 `npu-baseline-benchmark` / `npu-profiling` 按统一口径采集。
