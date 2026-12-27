#!/usr/bin/env python3
"""Roofline 计算前置步骤：实测 Ascend NPU 四维可持续峰值，并与芯片规格表比对检测硬件异常。

用法:
    # 上板实测（NPU 机器）
    python calibrate_hardware.py --chip Ascend910C --dtype bf16 --device 0 \
        --out <out_dir>/artifacts/hardware_calibration.json

    # 离线比对（给定实测 JSON）
    python calibrate_hardware.py --chip Ascend910B1 --dtype bf16 \
        --measured-json measured.json --out hardware_calibration.json

退出码:
    0 = 硬件正常（实测值与规格一致）
    3 = 检测到硬件异常（降频/功耗墙/HBM 异常/芯片型号不符），必须上报用户
    1 = 参数或运行错误
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SPEC_TABLE = os.path.join(os.path.dirname(SCRIPT_DIR), "assets", "hardware_specs.json")
ANOMALY_MAX_RATIO = 1.35


def _norm(name: str) -> str:
    return re.sub(r"[\s_\-]+", "", str(name or "").lower())


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} 顶层必须是对象")
    return data


def detect_chip_from_npu_smi() -> str | None:
    try:
        out = subprocess.check_output(["npu-smi", "info"], text=True, stderr=subprocess.DEVNULL, timeout=10)
    except Exception:  # noqa: BLE001
        return None
    for pattern in (
        r"(Ascend\s*910[A-Z0-9_]*)",
        r"(Ascend\s*950[A-Z0-9_]*)",
        r"(?<![A-Za-z0-9])(910B[1-4]|910C|910_93\d{2}|950[A-Z0-9_]*)(?![A-Za-z0-9])",
    ):
        m = re.search(pattern, out, flags=re.IGNORECASE)
        if m:
            tok = m.group(1).replace(" ", "")
            if not tok.lower().startswith("ascend"):
                tok = f"Ascend{tok}"
            return tok
    return None


def resolve_chip_spec(chip: str, dtype: str, spec_table_path: str = DEFAULT_SPEC_TABLE,
                      override_spec: dict | None = None) -> tuple[str, dict]:
    table = load_json(spec_table_path)
    chips = table.get("chips") or {}
    default_factors = table.get("default_achievable_factors") or {
        "cube": 0.80, "vector": 0.70, "hbm": 0.80, "comm": 0.80
    }
    default_min_ratio = float(table.get("default_anomaly_min_ratio", 0.50))

    target_norm = _norm(chip)
    canonical = None
    raw = None
    for key, entry in chips.items():
        if _norm(key) == target_norm:
            canonical, raw = key, entry
            break
        aliases = entry.get("aliases") or []
        if any(_norm(a) == target_norm for a in aliases):
            canonical, raw = key, entry
            break
    # Fallback prefix match: only match when target is MORE specific than a known key/alias
    # (e.g. Ascend910_9391 -> Ascend910_93 alias) or conservative median SKU for generic family name.
    if raw is None:
        specific_matches = []
        family_matches = []
        for key, entry in chips.items():
            key_norm = _norm(key)
            alias_norms = [_norm(a) for a in (entry.get("aliases") or [])]
            if any(target_norm.startswith(cand) for cand in [key_norm, *alias_norms] if cand):
                specific_matches.append((len(key_norm), key, entry))
            elif key_norm.startswith(target_norm):
                family_matches.append((key, entry))
        if specific_matches:
            specific_matches.sort(key=lambda t: -t[0])
            canonical, raw = specific_matches[0][1], specific_matches[0][2]
        elif len(family_matches) == 1:
            canonical, raw = family_matches[0]
        elif len(family_matches) > 1:
            # 泛指型号（如 Ascend910B）匹配多个子 SKU 时取中位算力 SKU，避免默认落到顶配误报降频
            family_matches.sort(
                key=lambda kv: float((kv[1].get("cube_peak_tflops") or {}).get("bf16") or 0.0)
            )
            canonical, raw = family_matches[len(family_matches) // 2]
    if raw is None and not override_spec:
        raise ValueError(f"规格表中未找到芯片 {chip!r}（请提供 --hardware-spec 或检查 assets/hardware_specs.json）")

    raw = raw or {}
    dt = dtype.lower().split()[0]
    cube_map = raw.get("cube_peak_tflops") or {}
    vec_map = raw.get("vector_peak_tflops") or {}
    ic_map = raw.get("interconnect_bandwidth_gbps") or {}
    spec = {
        "cube_peak_tflops": cube_map.get(dt) or cube_map.get("bf16") or cube_map.get("fp16"),
        "vector_peak_tflops": vec_map.get(dt) or vec_map.get("fp16") or vec_map.get("bf16"),
        "peak_hbm_bandwidth_gbps": raw.get("peak_hbm_bandwidth_gbps"),
        "comm_bandwidth_gbps": ic_map.get("hccs_uni") or ic_map.get("hccs_bi") or ic_map.get("roce"),
        "hccs_bi_gbps": ic_map.get("hccs_bi"),
        "roce_gbps": ic_map.get("roce"),
        "achievable_factors": dict(raw.get("achievable_factors") or default_factors),
        "anomaly_min_ratio": float(raw.get("anomaly_min_ratio", default_min_ratio)),
        "notes": raw.get("notes", ""),
    }

    if override_spec:
        for src_key, dst_key in (
            ("cube_peak_tflops", "cube_peak_tflops"),
            ("peak_tflops", "cube_peak_tflops"),
            ("vector_peak_tflops", "vector_peak_tflops"),
            ("peak_hbm_bandwidth_gbps", "peak_hbm_bandwidth_gbps"),
            ("hbm_bandwidth_gbps", "peak_hbm_bandwidth_gbps"),
            ("comm_bandwidth_gbps", "comm_bandwidth_gbps"),
        ):
            val = override_spec.get(src_key)
            if isinstance(val, dict):
                val = val.get(dt) or val.get("bf16") or val.get("fp16") or val.get("default")
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                spec[dst_key] = float(val)
        if isinstance(override_spec.get("achievable_factors"), dict):
            spec["achievable_factors"].update(override_spec["achievable_factors"])
    return canonical or chip, spec


def run_npu_microbench(dtype: str = "bf16", device_index: int = 0) -> dict:
    dt_key = dtype.lower().split()[0]
    if dt_key not in ("bf16", "fp16", "fp32"):
        raise ValueError(
            f"在线微基准暂仅支持 bf16/fp16/fp32，不支持 --dtype {dtype!r}（避免用 BF16 GEMM 对标 INT8/FP8 峰值；"
            "请改用 --measured-json 提供真实量化基准或切回 bf16/fp16 校准）"
        )
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(device_index)
    dev = f"npu:{device_index}"
    dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dt_key]

    # 1. Cube GEMM (4096x4096)
    m = n = k = 4096
    a = torch.randn((m, k), dtype=dt, device=dev)
    b = torch.randn((k, n), dtype=dt, device=dev)
    for _ in range(5):
        _ = torch.matmul(a, b)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    iters = 20
    for _ in range(iters):
        _ = torch.matmul(a, b)
    torch.npu.synchronize()
    gemm_sec = (time.perf_counter() - t0) / iters
    cube_tflops = (2.0 * m * n * k) / gemm_sec / 1e12

    # 2. HBM STREAM copy (256 MB; initialize to avoid zero-page / uninitialized artifacts)
    numel = (256 * 1024 * 1024) // a.element_size()
    src = torch.ones(numel, dtype=dt, device=dev)
    dst = torch.zeros(numel, dtype=dt, device=dev)
    for _ in range(5):
        dst.copy_(src)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        dst.copy_(src)
    torch.npu.synchronize()
    copy_sec = (time.perf_counter() - t0) / iters
    hbm_gbps = (2.0 * numel * a.element_size()) / copy_sec / 1e9

    # 3. Vector compute-bound microbench (L2/UB-resident 1M elems, chained FMA to avoid HBM ceiling)
    vnumel = 1024 * 1024
    inner_steps = 32
    alpha = 1.0001
    beta = 0.0001
    vx = torch.randn(vnumel, dtype=dt, device=dev)
    def _vec_kernel(x):
        acc = x
        for _ in range(inner_steps):
            acc = acc * alpha + beta
        return acc
    for _ in range(5):
        _ = _vec_kernel(vx)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = _vec_kernel(vx)
    torch.npu.synchronize()
    vec_sec = (time.perf_counter() - t0) / iters
    # 2 FLOPs (mul + add) per element per inner FMA step -> ~16 FLOP/byte arithmetic intensity
    vec_tflops = (2.0 * vnumel * inner_steps) / vec_sec / 1e12

    return {
        "cube_tflops": round(cube_tflops, 3),
        "vector_tflops": round(vec_tflops, 3),
        "hbm_bandwidth_gbps": round(hbm_gbps, 3),
        "vector_bench_mode": "eager_chained_fma",
        "method": "torch_npu_microbench",
        "device": dev,
    }


def evaluate_calibration(chip: str, dtype: str, spec: dict, measured: dict,
                         min_ratio: float | None = None) -> dict:
    threshold = float(min_ratio if min_ratio is not None else spec.get("anomaly_min_ratio", 0.50))
    ratios = {}
    anomalies = []
    advisory_notes = []

    pairs = (
        ("cube", "cube_tflops", "cube_peak_tflops", "Cube 算力"),
        ("hbm", "hbm_bandwidth_gbps", "peak_hbm_bandwidth_gbps", "HBM 带宽"),
        ("vector", "vector_tflops", "vector_peak_tflops", "Vector 算力"),
        ("comm", "comm_bandwidth_gbps", "comm_bandwidth_gbps", "互联带宽"),
    )
    def _pos_num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0

    for short, m_key, s_key, label in pairs:
        m_val = measured.get(m_key)
        s_val = spec.get(s_key)
        if _pos_num(m_val) and isinstance(s_val, (int, float)) and not isinstance(s_val, bool) and s_val > 0:
            r = round(float(m_val) / float(s_val), 4)
            ratios[short] = r
            if r < threshold:
                if short == "vector" and measured.get("vector_bench_mode") != "fused_kernel":
                    advisory_notes.append(
                        f"{label} Eager 微基准低于理论峰值：{m_val} vs spec {s_val}（ratio={r:.2%} < {threshold:.0%}）；"
                        "PyTorch Eager 小算子受下发/HBM 开销限制，不作为硬件故障判定依据，健康门禁锚定 Cube GEMM 与 HBM Copy"
                    )
                else:
                    anomalies.append(
                        f"{label} 实测严重低于规格：{m_val} vs spec {s_val}（ratio={r:.2%} < {threshold:.0%}），"
                        "怀疑存在降频/功耗墙/温度过高/其他进程抢占或硬件故障，请先排查设备状态"
                    )
            elif r > ANOMALY_MAX_RATIO:
                anomalies.append(
                    f"{label} 实测显著高于规格：{m_val} vs spec {s_val}（ratio={r:.2%} > {ANOMALY_MAX_RATIO:.0%}），"
                    "怀疑芯片型号/die 口径与规格表不匹配，请核对 npu-smi 型号"
                )

    factors = spec.get("achievable_factors") or {}
    def _pick_ach(m_key, s_key, factor_key, default_factor):
        mv = measured.get(m_key)
        if _pos_num(mv) and float(mv) > 0:
            return float(mv)
        sv = spec.get(s_key)
        return round(float(sv) * factors.get(factor_key, default_factor), 3) if sv else None

    vec_fallback = (
        spec.get("vector_peak_tflops")
        and measured.get("vector_bench_mode") != "fused_kernel"
        and ratios.get("vector", 1.0) < threshold
    )
    achievable_peaks = {
        "cube_tflops": _pick_ach("cube_tflops", "cube_peak_tflops", "cube", 0.80),
        "vector_tflops": (
            round(spec["vector_peak_tflops"] * factors.get("vector", 0.70), 3)
            if vec_fallback
            else _pick_ach("vector_tflops", "vector_peak_tflops", "vector", 0.70)
        ),
        "hbm_bandwidth_gbps": _pick_ach("hbm_bandwidth_gbps", "peak_hbm_bandwidth_gbps", "hbm", 0.80),
        "comm_bandwidth_gbps": _pick_ach("comm_bandwidth_gbps", "comm_bandwidth_gbps", "comm", 0.80),
    }

    return {
        "schema_version": "2.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chip": chip,
        "dtype": dtype,
        "spec": spec,
        "measured": measured,
        "ratios": ratios,
        "anomaly_threshold_ratio": threshold,
        "hardware_anomaly": bool(anomalies),
        "anomaly_reasons": anomalies,
        "advisory_notes": advisory_notes,
        "achievable_peaks": achievable_peaks,
        "status": "anomaly" if anomalies else "ok",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Ascend NPU 硬件实测标定与规格一致性异常检测")
    parser.add_argument("--chip", default="auto", help="芯片型号（如 Ascend910B1 / Ascend910C / Ascend950 / auto）")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--spec-table", default=DEFAULT_SPEC_TABLE)
    parser.add_argument("--hardware-spec", default=None, help="可选：用户自定义规格覆盖 JSON")
    parser.add_argument("--measured-json", default=None, help="可选：离线实测 JSON（跳过上板压测）")
    parser.add_argument("--anomaly-ratio", type=float, default=None, help="异常下限比例（默认读规格表 0.50）")
    parser.add_argument("--out", required=True, help="输出 hardware_calibration.json 路径")
    args = parser.parse_args()

    try:
        chip = args.chip
        if chip.lower() == "auto":
            detected = detect_chip_from_npu_smi()
            if not detected:
                raise RuntimeError("无法通过 npu-smi 自动识别芯片型号，请显式指定 --chip")
            chip = detected

        override = load_json(args.hardware_spec) if args.hardware_spec else None
        canonical_chip, spec = resolve_chip_spec(chip, args.dtype, args.spec_table, override)
        if args.measured_json:
            measured = load_json(args.measured_json)
        else:
            measured = run_npu_microbench(args.dtype, args.device)
        payload = evaluate_calibration(canonical_chip, args.dtype, spec, measured, args.anomaly_ratio)
    except Exception as exc:  # noqa: BLE001
        print(f"[calibrate_hardware] ERROR: {exc}", file=sys.stderr)
        return 1

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 3 if payload["hardware_anomaly"] else 0


if __name__ == "__main__":
    sys.exit(main())

