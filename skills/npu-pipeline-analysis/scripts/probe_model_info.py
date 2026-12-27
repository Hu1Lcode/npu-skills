#!/usr/bin/env python3
"""1-step PyTorch Forward Hook 模型信息采样器 -> 生成 Roofline v2 兼容 model_info.json。

用法:
  1) 作为 Python 库嵌入 1-step smoke 脚本自动采样真实 shape / 调用次数 / 参数量:
       from probe_model_info import ModelInfoProber
       prober = ModelInfoProber(model_name="Wan2.1", mode="inference")
       prober.attach(text_encoder=pipe.text_encoder, dit=pipe.transformer, vae=pipe.vae)
       pipe(prompt=...)
       prober.detach()
       prober.save("artifacts/model_info.json")

  2) 作为 CLI 将采样 trace JSON 转换为标准 model_info.json:
       python probe_model_info.py --from-json trace.json --out artifacts/model_info.json --model-name Wan2.1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any


def _extract_shapes(obj: Any) -> list[list[int]]:
    shapes: list[list[int]] = []
    if obj is None:
        return shapes
    if hasattr(obj, "shape") and hasattr(obj, "dtype"):
        try:
            shapes.append([int(x) for x in obj.shape])
        except Exception:
            pass
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            shapes.extend(_extract_shapes(item))
    elif isinstance(obj, dict):
        for val in obj.values():
            shapes.extend(_extract_shapes(val))
    return shapes


def _extract_dtype(obj: Any) -> str | None:
    if hasattr(obj, "dtype"):
        return str(obj.dtype).replace("torch.", "")
    if isinstance(obj, (tuple, list)):
        for item in obj:
            dt = _extract_dtype(item)
            if dt:
                return dt
    elif isinstance(obj, dict):
        for val in obj.values():
            dt = _extract_dtype(val)
            if dt:
                return dt
    return None


def _build_stage_entry(stats: dict[str, Any]) -> dict[str, Any]:
    return {
        "params": int(stats.get("params", 0)),
        "calls": int(stats.get("calls", 0)),
        "input_shapes": stats.get("input_shapes", []),
        "output_shapes": stats.get("output_shapes", []),
        "dtype": stats.get("dtype", "unknown"),
        "source": stats.get("source", "forward_hook_probe"),
    }


_PASSTHROUGH_FIELDS = (
    "layers", "num_layers", "hidden_size", "seq_len", "cfg_mult", "cfg_multiplier",
    "steps", "denoise_steps", "num_heads", "patch_size", "batch_size", "flops",
    "hbm_bytes", "bytes", "ffn_dim", "intermediate_size", "mlp_ratio",
    "vocab_size", "in_channels", "out_channels",
)
_ALIAS_PAIRS = (
    ("num_layers", "layers"),
    ("denoise_steps", "steps"),
    ("cfg_multiplier", "cfg_mult"),
    ("bytes", "hbm_bytes"),
)


def _sync_roofline_aliases(entry: dict[str, Any]) -> None:
    """对齐 Roofline v2 (compute_slo_bounds.py) 规范键名与兼容别名，消除跨脚本字段失配。"""
    for canonical, alias in _ALIAS_PAIRS:
        if canonical in entry and alias not in entry:
            entry[alias] = entry[canonical]
        elif alias in entry and canonical not in entry:
            entry[canonical] = entry[alias]


def build_model_info(
    trace: dict[str, Any],
    *,
    model_name: str,
    mode: str = "inference",
    framework: str = "torch_npu",
    model_type: str = "DiT",
    parallel_strategy: str = "single_card",
    code_version: str = "unknown",
) -> dict[str, Any]:
    stages = trace.get("stages", trace) if isinstance(trace, dict) else {}
    standard_keys = ("text_encoder", "dit", "vae")
    extra_keys = [
        k for k, v in stages.items()
        if k not in standard_keys and isinstance(v, dict)
    ] if isinstance(stages, dict) else []
    stage_keys = [k for k in standard_keys if isinstance(stages, dict) and isinstance(stages.get(k), dict)] + extra_keys

    info: dict[str, Any] = {
        "model_name": model_name,
        "model_type": model_type,
        "framework": framework,
        "mode": mode,
        "structure": list(stage_keys),
        "dtype": trace.get("dtype", "unknown") if isinstance(trace, dict) else "unknown",
        "input_spec": trace.get("input_spec", {}) if isinstance(trace, dict) else {},
        "parallel_strategy": parallel_strategy,
        "code_version": code_version,
        "probe_source": "probe_model_info.py",
    }

    for stage_key in stage_keys:
        raw = stages.get(stage_key)
        if not isinstance(raw, dict):
            continue
        entry = _build_stage_entry(raw)
        if info["dtype"] == "unknown" and entry["dtype"] != "unknown":
            info["dtype"] = entry["dtype"]
        # 透传 Roofline v2 常用的显式结构参数（若 trace 提供）
        for field in _PASSTHROUGH_FIELDS:
            if field in raw:
                entry[field] = raw[field]
        if stage_key == "dit" and mode == "inference" and entry.get("calls", 0) > 0:
            if "denoise_steps" not in entry and "steps" not in entry:
                entry["denoise_steps"] = entry["calls"]
                entry["steps"] = entry["calls"]
        _sync_roofline_aliases(entry)
        info[stage_key] = entry

    return info


def _extract_module_config(module: Any) -> dict[str, Any]:
    """启发式从 module.config 或常见属性提取 num_layers/hidden_size/num_heads，减少手工填写。"""
    extracted: dict[str, Any] = {}
    cfg = getattr(module, "config", None)
    sources = [s for s in (cfg, module) if s is not None]

    def _pick_int(names: tuple[str, ...]) -> int | None:
        for src in sources:
            for attr in names:
                val = src.get(attr) if isinstance(src, dict) else getattr(src, attr, None)
                if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                    return val
        return None

    num_layers = _pick_int(("num_layers", "num_hidden_layers", "n_layer", "depth", "num_blocks", "num_transformer_layers"))
    if num_layers is None:
        for attr in ("blocks", "layers", "transformer_blocks", "single_transformer_blocks"):
            seq = getattr(module, attr, None)
            if seq is not None and hasattr(seq, "__len__"):
                try:
                    n = len(seq)
                    if n > 0:
                        num_layers = int(n)
                        break
                except Exception:
                    pass
    if num_layers is not None:
        extracted["num_layers"] = num_layers
        extracted["layers"] = num_layers

    hidden = _pick_int(("hidden_size", "d_model", "embed_dim", "dim", "inner_dim"))
    if hidden is not None:
        extracted["hidden_size"] = hidden

    heads = _pick_int(("num_heads", "num_attention_heads", "n_head"))
    if heads is not None:
        extracted["num_heads"] = heads

    ffn = _pick_int(("intermediate_size", "ffn_dim", "mlp_dim"))
    if ffn is not None:
        extracted["ffn_dim"] = ffn

    return extracted


class ModelInfoProber:
    """轻量 1-step PyTorch Forward Hook 采样器（惰性依赖 torch）。"""

    def __init__(self, model_name: str, mode: str = "inference", framework: str = "torch_npu") -> None:
        self.model_name = model_name
        self.mode = mode
        self.framework = framework
        self._handles: list[Any] = []
        self._stats: dict[str, dict[str, Any]] = {}

    def attach(self, **modules: Any) -> "ModelInfoProber":
        for name, module in modules.items():
            if module is None or not hasattr(module, "register_forward_hook"):
                continue
            params = 0
            if hasattr(module, "parameters"):
                try:
                    params = sum(int(p.numel()) for p in module.parameters())
                except Exception:
                    params = 0
            self._stats[name] = {
                "params": params,
                "calls": 0,
                "input_shapes": [],
                "output_shapes": [],
                "dtype": "unknown",
                "source": "forward_hook_probe",
                **_extract_module_config(module),
            }

            def _make_hook(stage_name: str):
                def _hook(_mod: Any, inputs: Any, outputs: Any) -> None:
                    st = self._stats[stage_name]
                    st["calls"] += 1
                    if not st["input_shapes"]:
                        shapes = _extract_shapes(inputs)
                        st["input_shapes"] = shapes
                        if shapes and len(shapes[0]) >= 2:
                            st.setdefault("batch_size", shapes[0][0])
                            if len(shapes[0]) == 3:
                                st.setdefault("seq_len", shapes[0][1])
                                st.setdefault("hidden_size", shapes[0][2])
                            elif len(shapes[0]) == 2:
                                st.setdefault("seq_len", shapes[0][1])
                    if not st["output_shapes"]:
                        st["output_shapes"] = _extract_shapes(outputs)
                    if st["dtype"] == "unknown":
                        dt = _extract_dtype(outputs) or _extract_dtype(inputs)
                        if dt:
                            st["dtype"] = dt
                return _hook

            self._handles.append(module.register_forward_hook(_make_hook(name)))
        return self

    def detach(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()

    def to_model_info(self) -> dict[str, Any]:
        return build_model_info(
            {"stages": self._stats},
            model_name=self.model_name,
            mode=self.mode,
            framework=self.framework,
        )

    def save(self, out_path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(self.to_model_info(), handle, ensure_ascii=False, indent=2)
        return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="从 1-step forward hook trace 生成 Roofline v2 model_info.json")
    parser.add_argument("--from-json", required=True, help="采样 trace JSON 路径")
    parser.add_argument("--out", required=True, help="输出 model_info.json 路径")
    parser.add_argument("--model-name", required=True, help="模型名称")
    parser.add_argument("--mode", choices=("inference", "training"), default="inference")
    parser.add_argument("--framework", default="torch_npu")
    parser.add_argument("--model-type", default="DiT")
    parser.add_argument("--parallel-strategy", default="single_card")
    parser.add_argument("--code-version", default="unknown")
    args = parser.parse_args()

    with open(args.from_json, "r", encoding="utf-8") as handle:
        trace = json.load(handle)
    info = build_model_info(
        trace,
        model_name=args.model_name,
        mode=args.mode,
        framework=args.framework,
        model_type=args.model_type,
        parallel_strategy=args.parallel_strategy,
        code_version=args.code_version,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(info, handle, ensure_ascii=False, indent=2)
    print(json.dumps({
        "ok": True,
        "out": os.path.abspath(args.out),
        "structure": info["structure"],
        "dtype": info["dtype"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

