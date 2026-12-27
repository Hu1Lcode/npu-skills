#!/usr/bin/env python3
"""Roofline v2.0：Ascend NPU 四维规格 + 实测标定异常检测 + DiT/TextEncoder/VAE/CPU 分段可加 Roofline。

用法:
    python compute_slo_bounds.py \
        --baseline <out_dir>/baseline.json \
        --profile-dir <out_dir>/prof/baseline \
        --model-info <out_dir>/artifacts/model_info.json \
        --hardware-spec <out_dir>/artifacts/hardware_spec.json \
        --calibration <out_dir>/artifacts/hardware_calibration.json \
        --chip Ascend910C \
        --metric e2e_ms --target "<= 800" --unit ms \
        --out <out_dir>/artifacts/slo_feasibility.json

约束:
  - 只接受绝对时间 SLO；`>= 1.20x` 这类相对加速比会直接报错。
  - `T_emp` 缺失时退出码 2，不生成 JSON（P3 阻断）。
  - `T_hw` 缺失时仍生成 JSON，status=undetermined。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import calibrate_hardware as calib  # noqa: E402

SCHEMA_VERSION = "2.0"
BEST_EFFORT_ALIASES = {"best_effort", "no_slo", "none"}
METRIC_UNIT = {"e2e_ms": "ms", "s_per_step": "s"}
ELIMINABLE_OP_RE = re.compile(r"(transdata|transpose|contiguous|(?:^|[^a-z])cast(?:[^a-z]|$)|aclnncast|(?<![a-z])pad(?![a-z])|(?<![a-z])slice(?![a-z])|copy_)", re.IGNORECASE)
ELIMINABLE_EXCLUDE_RE = re.compile(r"(?:conv\d*d?|matmul|bmm|gemm)_?transpose", re.IGNORECASE)
COMM_OP_RE = re.compile(r"(hccl|hcom|allreduce|allgather|reducescatter|alltoall|broadcast|(?<![a-z])send(?![a-z])|(?<![a-z])recv(?![a-z]))", re.IGNORECASE)


def _rel(path, root):
    try:
        value = os.path.relpath(os.path.abspath(path), os.path.abspath(root))
        return value.replace(os.sep, "/")
    except ValueError:
        return str(path)


def find_file(root, name, rank=None):
    candidates = []
    for dirpath, _dirs, files in os.walk(root):
        for filename in files:
            if filename == name or filename.lower() == name.lower():
                candidates.append(os.path.join(dirpath, filename))
    candidates.sort()
    if rank is not None:
        pattern = re.compile(rf"(?:^|[/_.-])(?:worker|rank|device)[_-]?{rank}(?!\d)", re.IGNORECASE)
        for candidate in candidates:
            if pattern.search(candidate.replace("\\", "/")):
                return candidate
        return candidates[0] if len(candidates) == 1 else None
    return candidates[0] if candidates else None


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        return [], []
    return rows[0], rows[1:]


def pick(header, *candidates):
    lowered = {}
    for index, name in enumerate(header):
        lowered.setdefault(name.lower().strip(), index)
    for candidate in candidates:
        key = candidate.lower().strip()
        if key in lowered:
            return lowered[key]
    for candidate in candidates:
        for name, index in lowered.items():
            if candidate.lower().strip() in name:
                return index
    return None


def to_float(value):
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def positive_number(value):
    number = to_float(value)
    return number if number is not None and number > 0 else None


def load_json(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else None


def is_best_effort_target(target, no_slo=False):
    return bool(no_slo) or str(target or "").strip().lower() in BEST_EFFORT_ALIASES


def parse_target(target, target_value, expected_unit="ms"):
    text = str(target or "").strip()
    number = None
    operator = None
    unit = None
    match = re.fullmatch(r"(<=|>=|<|>|=)\s*([0-9]+(?:\.[0-9]+)?)?\s*([A-Za-z/]+)?", text)
    if match:
        operator = match.group(1)
        unit = (match.group(3) or "").lower() or None
        if match.group(2) is not None:
            number = float(match.group(2))
        elif target_value is not None:
            number = float(target_value)
    elif target_value is not None:
        try:
            number = float(target_value)
            operator = "<="
        except (TypeError, ValueError):
            number = None
    if operator != "<=":
        raise ValueError("SLO 只接受绝对时间目标并使用 `<=`；例如 `<= 800`（推理 ms）或 `<= 2.5`（训练 s）")
    if number is None or number <= 0:
        raise ValueError("SLO 目标值必须是正数；请提供 --target-value 或在 --target 中写 `<= <值>`")
    if unit:
        if unit not in ("ms", "s"):
            raise ValueError("SLO 单位只支持 `ms` 或 `s`")
        if unit != expected_unit:
            number = number * 1000.0 if unit == "s" else number / 1000.0
    return number


def baseline_info(payload):
    if not isinstance(payload, dict):
        raise ValueError("baseline.json 顶层必须是对象")
    mode = payload.get("mode")
    if mode not in ("inference", "training"):
        raise ValueError(f"baseline.json mode 非法: {mode!r}")
    baseline = payload.get("baseline")
    if not isinstance(baseline, dict):
        raise ValueError("baseline.json 缺少 baseline 对象")
    if baseline.get("valid") is not True:
        raise ValueError("baseline.json baseline.valid != true：基线无效或抖动超阈值")
    if mode == "inference":
        value = positive_number(baseline.get("mean_ms"))
        if value is None:
            raise ValueError("推理 baseline.json 缺少有效 baseline.mean_ms")
        return {"mode": mode, "metric": "e2e_ms", "unit": "ms", "value": value,
                "value_ms": value, "source": "baseline.json", "payload": payload}
    value = positive_number(baseline.get("mean_s_per_step"))
    if value is None:
        raise ValueError("训练 baseline.json 缺少有效 baseline.mean_s_per_step")
    return {"mode": mode, "metric": "s_per_step", "unit": "s", "value": value,
            "value_ms": value * 1000.0, "source": "baseline.json", "payload": payload}


def summarize_step_trace(profile_dir, mode, out_dir):
    path = find_file(profile_dir, "step_trace_time.csv")
    if not path:
        return None
    header, body = read_rows(path)
    comp_idx = pick(header, "computing")
    comm_idx = pick(header, "communication(not overlapped)", "communication")
    free_idx = pick(header, "free")
    if comp_idx is None or comm_idx is None or free_idx is None:
        return None
    rows = []
    for row in body:
        def value(index):
            if index is None or index >= len(row):
                return 0.0
            return to_float(row[index]) or 0.0

        comp = value(comp_idx)
        comm = value(comm_idx)
        free = value(free_idx)
        if comp + comm + free <= 0:
            continue
        rows.append({"computing_us": comp, "communication_us": comm, "free_us": free})
    if not rows:
        return None
    if mode == "training":
        divisor = float(len(rows))
        components = {
            "computing_ms": round(sum(r["computing_us"] for r in rows) / divisor / 1000.0, 6),
            "communication_ms": round(sum(r["communication_us"] for r in rows) / divisor / 1000.0, 6),
            "free_ms": round(sum(r["free_us"] for r in rows) / divisor / 1000.0, 6),
        }
        detail = f"step_trace_time.csv: {len(rows)} 个有效 step 取平均"
    else:
        components = {
            "computing_ms": round(sum(r["computing_us"] for r in rows) / 1000.0, 6),
            "communication_ms": round(sum(r["communication_us"] for r in rows) / 1000.0, 6),
            "free_ms": round(sum(r["free_us"] for r in rows) / 1000.0, 6),
        }
        detail = f"step_trace_time.csv: {len(rows)} 个 profile step 合计"
    t_emp_ms = components["computing_ms"] + components["communication_ms"]
    return {
        "t_emp_ms": round(t_emp_ms, 6),
        "profile_total_ms": round(sum(components.values()), 6),
        "step_count": len(rows),
        "method": "computing_plus_communication",
        "confidence": "high",
        "detail": detail,
        "components": components,
        "source_files": [_rel(path, out_dir)],
    }


def kernel_duration(profile_dir, out_dir):
    path = find_file(profile_dir, "kernel_details.csv")
    if not path:
        return None
    header, body = read_rows(path)
    duration_idx = pick(header, "duration(us)", "duration", "total time(us)", "time(us)")
    if duration_idx is None:
        return None
    total_us = 0.0
    valid = 0
    for row in body:
        if duration_idx >= len(row):
            continue
        duration = to_float(row[duration_idx])
        if duration is not None and duration >= 0:
            total_us += duration
            valid += 1
    if valid == 0:
        return None
    return {"total_us": total_us, "valid_rows": valid, "source_file": _rel(path, out_dir)}


def adjust_t_emp_for_profiler_overhead(t_emp, profile_total_ms, baseline_ms):
    if not positive_number(profile_total_ms) or not positive_number(baseline_ms):
        return t_emp, 1.0
    if profile_total_ms <= baseline_ms:
        return t_emp, 1.0
    raw = float(t_emp["value_ms"])
    scale = baseline_ms / profile_total_ms
    adjusted = round(raw * scale, 6)
    overhead_pct = round((profile_total_ms / baseline_ms - 1.0) * 100.0, 2)
    updated = dict(t_emp)
    updated.update({
        "value_ms": adjusted,
        "raw_value_ms": round(raw, 6),
        "profile_total_ms": round(profile_total_ms, 6),
        "profiler_overhead_pct": overhead_pct,
        "normalization": "baseline/profile_total",
    })
    return updated, scale


def _norm_ratio(val, is_pct_scale=False):
    r = to_float(val)
    if r is None or r < 0:
        return 0.0
    if is_pct_scale or r > 1.5:
        r /= 100.0
    return max(0.0, min(1.0, r))


def _col_is_pct_scale(body, col_idx):
    if col_idx is None:
        return False
    for row in body:
        if col_idx < len(row):
            v = to_float(row[col_idx])
            if v is not None and v > 1.5:
                return True
    return False


def analyze_kernel_roofline(profile_dir, mode, out_dir, step_count_hint=None, scale=1.0):
    """修复版 kernel_details 6 桶 Roofline 分析：
    1) 训练模式按有效 step 数平均（不跨 step 直接求和）；
    2) 乘以 profiler 开销归一系数 scale；
    3) 通信算子优先识别（避免 hcom_broadcast 被误判为 Cast/eliminable），
       AICPU / TransData / Cast / Transpose（排除 ConvTranspose/MatMulTranspose）归入 eliminable_overhead，不计入硬件下界。
    """
    path = find_file(profile_dir, "kernel_details.csv")
    if not path:
        return None
    header, body = read_rows(path)
    duration_idx = pick(header, "duration(us)", "duration", "total time(us)", "time(us)")
    if duration_idx is None:
        return None
    task_idx = pick(header, "task type", "accelerator core", "core type", "type")
    name_idx = pick(header, "name", "op name", "kernel name")
    step_idx = pick(header, "step id", "step_id", "step")

    cube_idx = pick(header, "aic_mac_ratio", "mac_ratio")
    vec_idx = pick(header, "aiv_vec_ratio", "vec_ratio")
    mte2_idx = pick(header, "mte2_ratio")
    mte3_idx = pick(header, "mte3_ratio")

    cube_pct = _col_is_pct_scale(body, cube_idx)
    vec_pct = _col_is_pct_scale(body, vec_idx)
    mte2_pct = _col_is_pct_scale(body, mte2_idx)
    mte3_pct = _col_is_pct_scale(body, mte3_idx)

    invalid_steps = {"", "n/a", "na", "-", "-1", "none", "total", "average", "avg", "mean", "sum"}
    distinct_steps = set()
    buckets = {
        "cube_compute": {"duration_us": 0.0, "floor_us": 0.0, "count": 0},
        "vector_compute": {"duration_us": 0.0, "floor_us": 0.0, "count": 0},
        "memory_bound": {"duration_us": 0.0, "floor_us": 0.0, "count": 0},
        "launch_or_latency_bound": {"duration_us": 0.0, "floor_us": 0.0, "count": 0},
        "comm": {"duration_us": 0.0, "floor_us": 0.0, "count": 0},
        "eliminable_overhead": {"duration_us": 0.0, "floor_us": 0.0, "count": 0},
    }

    for row in body:
        if duration_idx >= len(row):
            continue
        dur = to_float(row[duration_idx])
        if dur is None or dur <= 0:
            continue
        if step_idx is not None and step_idx < len(row):
            sv = str(row[step_idx]).strip()
            if sv.lower() not in invalid_steps:
                distinct_steps.add(sv)
        task = str(row[task_idx]).strip().upper() if task_idx is not None and task_idx < len(row) else ""
        op_name = str(row[name_idx]).strip() if name_idx is not None and name_idx < len(row) else ""

        c_r = _norm_ratio(row[cube_idx], cube_pct) if cube_idx is not None and cube_idx < len(row) else 0.0
        v_r = _norm_ratio(row[vec_idx], vec_pct) if vec_idx is not None and vec_idx < len(row) else 0.0
        m_r = max(
            _norm_ratio(row[mte2_idx], mte2_pct) if mte2_idx is not None and mte2_idx < len(row) else 0.0,
            _norm_ratio(row[mte3_idx], mte3_pct) if mte3_idx is not None and mte3_idx < len(row) else 0.0,
        )

        is_eliminable_op = bool(ELIMINABLE_OP_RE.search(op_name)) and not bool(ELIMINABLE_EXCLUDE_RE.search(op_name))
        if "HCCL" in task or COMM_OP_RE.search(op_name):
            bname = "comm"
            floor = dur * 0.5
        elif "AICPU" in task or "AI_CPU" in task or is_eliminable_op:
            bname = "eliminable_overhead"
            floor = 0.0  # 可消除开销绝不计入物理硬件下界
        elif max(c_r, v_r, m_r) == 0.0:
            # 无任何 pipe ratio 数据的 device 小算子视作下发/延迟受限
            bname = "launch_or_latency_bound"
            floor = 0.0
        elif max(c_r, v_r, m_r) < 0.20:
            bname = "launch_or_latency_bound"
            floor = dur * max(c_r, v_r, m_r)
        elif c_r >= max(v_r, m_r):
            bname = "cube_compute"
            floor = dur * c_r
        elif v_r >= m_r:
            bname = "vector_compute"
            floor = dur * v_r
        else:
            bname = "memory_bound"
            floor = dur * m_r

        buckets[bname]["duration_us"] += dur
        buckets[bname]["floor_us"] += floor
        buckets[bname]["count"] += 1

    if mode == "training":
        step_divisor = float(len(distinct_steps) or step_count_hint or 1)
    else:
        step_divisor = 1.0

    total_ms = 0.0
    total_floor_ms = 0.0
    by_bucket = {}
    for bname, vals in buckets.items():
        dur_ms = (vals["duration_us"] / step_divisor / 1000.0) * scale
        fl_ms = (vals["floor_us"] / step_divisor / 1000.0) * scale
        total_ms += dur_ms
        total_floor_ms += fl_ms
        by_bucket[bname] = {
            "count": vals["count"],
            "duration_ms": round(dur_ms, 6),
            "floor_ms": round(fl_ms, 6),
            "headroom_ms": round(max(0.0, dur_ms - fl_ms), 6),
        }
    if total_ms <= 0:
        return None
    for vals in by_bucket.values():
        vals["share_pct"] = round(vals["duration_ms"] / total_ms * 100.0, 2)

    return {
        "source_file": _rel(path, out_dir),
        "step_divisor": step_divisor,
        "scale_applied": round(scale, 6),
        "total_duration_ms": round(total_ms, 6),
        "estimated_floor_ms": round(total_floor_ms, 6),
        "by_bucket": by_bucket,
    }


def _stage_actual_map(baseline_payload):
    out = {}
    breakdown = baseline_payload.get("stage_breakdown") if isinstance(baseline_payload, dict) else None
    stages = breakdown.get("stages") if isinstance(breakdown, dict) else None
    if not isinstance(stages, list):
        return out
    for st in stages:
        if isinstance(st, dict) and st.get("name") and isinstance(st.get("mean_ms"), (int, float)):
            out[str(st["name"])] = float(st["mean_ms"])
    return out


def resolve_hardware(args, model_info, hardware_spec):
    """按 标定实测 > 用户覆写 > 内置规格表 解析四维硬件参数。"""
    calibration = load_json(args.calibration) if args.calibration else None
    chip = args.chip or (calibration.get("chip") if calibration else None) \
        or (hardware_spec.get("chip") if hardware_spec else None) \
        or (model_info.get("chip") if model_info else None)
    dtype = str((model_info or {}).get("dtype") or (hardware_spec or {}).get("dtype") or "bf16").split()[0].lower()

    spec = None
    spec_source = "none"
    canonical_chip = chip or "unknown"

    if calibration and isinstance(calibration.get("spec"), dict):
        canonical_chip = calibration.get("chip", canonical_chip)
        spec = dict(calibration["spec"])
        spec_source = "calibration+spec_table"
    elif chip:
        try:
            canonical_chip, spec = calib.resolve_chip_spec(chip, dtype, args.spec_table, hardware_spec)
            spec_source = "builtin_spec+override" if hardware_spec else "builtin_spec"
        except ValueError:
            spec = None

    if spec is None and hardware_spec:
        def _pv(d, *keys):
            for k in keys:
                v = d.get(k)
                if isinstance(v, dict):
                    for c in (dtype, "bf16", "fp16", "default"):
                        n = positive_number(v.get(c))
                        if n is not None:
                            return n
                else:
                    n = positive_number(v)
                    if n is not None:
                        return n
            return None

        cube = _pv(hardware_spec, "cube_peak_tflops", "peak_tflops", "peak_compute_tflops")
        hbm = _pv(hardware_spec, "peak_hbm_bandwidth_gbps", "hbm_bandwidth_gbps")
        vec = _pv(hardware_spec, "vector_peak_tflops")
        comm = _pv(hardware_spec, "comm_bandwidth_gbps")
        if cube or hbm:
            spec = {
                "cube_peak_tflops": cube,
                "vector_peak_tflops": vec,
                "peak_hbm_bandwidth_gbps": hbm,
                "comm_bandwidth_gbps": comm,
                "achievable_factors": dict(hardware_spec.get("achievable_factors") or {
                    "cube": 0.80, "vector": 0.70, "hbm": 0.80, "comm": 0.80
                }),
            }
            spec_source = "user_hardware_spec"

    achievable = None
    if spec:
        f = spec.get("achievable_factors") or {"cube": 0.80, "vector": 0.70, "hbm": 0.80, "comm": 0.80}
        cal_ach = (calibration or {}).get("achievable_peaks") if calibration else {}
        achievable = {
            "cube_tflops": (cal_ach or {}).get("cube_tflops") or (
                spec["cube_peak_tflops"] * f.get("cube", 0.80) if spec.get("cube_peak_tflops") else None
            ),
            "vector_tflops": (cal_ach or {}).get("vector_tflops") or (
                spec["vector_peak_tflops"] * f.get("vector", 0.70) if spec.get("vector_peak_tflops") else None
            ),
            "hbm_bandwidth_gbps": (cal_ach or {}).get("hbm_bandwidth_gbps") or (
                spec["peak_hbm_bandwidth_gbps"] * f.get("hbm", 0.80) if spec.get("peak_hbm_bandwidth_gbps") else None
            ),
            "comm_bandwidth_gbps": (cal_ach or {}).get("comm_bandwidth_gbps") or (
                spec["comm_bandwidth_gbps"] * f.get("comm", 0.80) if spec.get("comm_bandwidth_gbps") else None
            ),
        }

    cal_info = {
        "status": calibration.get("status", "not_run") if calibration else "not_run",
        "dtype": calibration.get("dtype") if calibration else None,
        "hardware_anomaly": bool(calibration.get("hardware_anomaly")) if calibration else False,
        "anomaly_reasons": list(calibration.get("anomaly_reasons") or []) if calibration else [],
        "advisory_notes": list(calibration.get("advisory_notes") or []) if calibration else [],
        "ratios": dict(calibration.get("ratios") or {}) if calibration else {},
    }
    return {
        "chip": canonical_chip,
        "dtype": dtype,
        "spec_source": spec_source,
        "spec": spec,
        "achievable": achievable,
        "calibration": cal_info,
    }


def _elem_bytes(dtype: str) -> float:
    d = str(dtype or "bf16").lower()
    if "fp32" in d or "float32" in d:
        return 4.0
    if "fp8" in d or "int8" in d:
        return 1.0
    return 2.0


def _times_ms(cube_flops, vec_flops, hbm_bytes, comm_bytes, hw_spec, hw_ach):
    def _div(num, denom, scale):
        if num and denom and denom > 0:
            return (num / (denom * scale)) * 1000.0
        return 0.0

    c_spec = _div(cube_flops, hw_spec.get("cube_peak_tflops"), 1e12)
    v_spec = _div(vec_flops, hw_spec.get("vector_peak_tflops") or hw_spec.get("cube_peak_tflops"), 1e12)
    m_spec = _div(hbm_bytes, hw_spec.get("peak_hbm_bandwidth_gbps"), 1e9)
    k_spec = _div(comm_bytes, hw_spec.get("comm_bandwidth_gbps"), 1e9)

    c_ach = _div(cube_flops, hw_ach.get("cube_tflops"), 1e12)
    v_ach = _div(vec_flops, hw_ach.get("vector_tflops") or hw_ach.get("cube_tflops"), 1e12)
    m_ach = _div(hbm_bytes, hw_ach.get("hbm_bandwidth_gbps"), 1e9)
    k_ach = _div(comm_bytes, hw_ach.get("comm_bandwidth_gbps"), 1e9)

    t_spec = max(c_spec, v_spec, m_spec, k_spec)
    t_ach = max(c_ach, v_ach, m_ach) + k_ach
    comp_map = {"compute": max(c_spec, v_spec), "memory": m_spec, "comm": k_spec}
    lim = max(comp_map, key=lambda k: comp_map[k])
    if lim == "compute" and v_spec > c_spec:
        lim = "vector"
    return {
        "t_cube_ms": round(c_spec, 6),
        "t_vec_ms": round(v_spec, 6),
        "t_hbm_ms": round(m_spec, 6),
        "t_comm_ms": round(k_spec, 6),
        "t_spec_ms": round(t_spec, 6),
        "t_achievable_ms": round(max(t_spec, t_ach), 6),
        "limiting_resource": lim,
    }


def _transformer_stage_cost(cfg, mode, eb, default_steps=1, default_cfg_mult=1.0):
    b = float(cfg.get("batch_size", 1))
    s = float(cfg.get("seq_len", 1024))
    d = float(cfg.get("hidden_size", 1024))
    l = float(cfg.get("num_layers") if cfg.get("num_layers") is not None else cfg.get("layers", 1))
    mlp_ratio = float(cfg.get("mlp_ratio", 4.0))
    num_heads = float(cfg.get("num_heads") or max(1, int(d // 128)))
    tp = max(1.0, float(cfg.get("tp", 1)))
    sp = max(1.0, float(cfg.get("sp", 1)))
    dp = max(1.0, float(cfg.get("dp", 1)))
    steps = float(cfg.get("denoise_steps") if cfg.get("denoise_steps") is not None else cfg.get("steps", default_steps))
    cfg_mult = float(cfg.get("cfg_multiplier") if cfg.get("cfg_multiplier") is not None else cfg.get("cfg_mult", default_cfg_mult))
    recompute = bool(cfg.get("recompute", False))

    s_local = s / sp
    # Per-layer forward Cube FLOPs (per rank): QKV + Out + Attention + 2*MLP
    attn_proj_flops = 8.0 * b * s_local * d * d / tp
    attn_core_flops = 4.0 * b * s * s_local * d / tp  # Ulysses/Ring approx
    mlp_flops = 4.0 * b * s_local * d * (d * mlp_ratio) / tp
    fwd_cube = (attn_proj_flops + attn_core_flops + mlp_flops) * l

    # Per-layer Vector FLOPs: Norm/RoPE/AdaLN/SiLU + multi-head Softmax (5 * B * H * S * S_local / TP)
    fwd_vec = (24.0 * b * s_local * d + 5.0 * b * num_heads * s * s_local / tp) * l

    # Per-layer params & bytes
    layer_params = (4.0 * d * d + 2.0 * d * (d * mlp_ratio)) / tp
    total_params = layer_params * l
    fwd_hbm = (total_params * eb + 16.0 * b * s_local * d * l * eb)

    # TP AllReduce + SP AllToAll (per layer)
    comm_bytes = 0.0
    if tp > 1:
        comm_bytes += 4.0 * b * s_local * d * eb * l * (tp - 1) / tp
    if sp > 1:
        comm_bytes += 4.0 * b * s_local * d * eb * l * (sp - 1) / sp

    if mode == "training":
        scale = 3.0 + (1.0 if recompute else 0.0)
        comm_scale = 2.0  # fwd + bwd
        dp_comm = (2.0 * total_params * eb * (dp - 1) / dp) if dp > 1 else 0.0
        return (
            fwd_cube * scale,
            fwd_vec * scale,
            fwd_hbm * (2.5 + (1.0 if recompute else 0.0)),
            comm_bytes * comm_scale + dp_comm,
            total_params * tp,
        )
    mult = steps * cfg_mult
    return fwd_cube * mult, fwd_vec * mult, fwd_hbm * mult, comm_bytes * mult, total_params * tp


def compute_piecewise_roofline(model_info, hw, mode, baseline_payload, components):
    """分段可加 Roofline：覆盖 DiT + Text Encoder + VAE + Optimizer(训练) + CPU 框架调度。"""
    if not isinstance(model_info, dict) or not hw.get("spec") or not hw.get("achievable"):
        return None
    if not any(k in model_info for k in ("dit", "text_encoder", "vae")):
        return None

    eb = _elem_bytes(hw["dtype"])
    actuals = _stage_actual_map(baseline_payload)
    stage_bounds = []
    dit_total_params = 0.0

    # 1. Text Encoder
    te = model_info.get("text_encoder")
    if isinstance(te, dict):
        explicit_te_bytes = positive_number(te.get("bytes")) or positive_number(te.get("hbm_bytes"))
        if positive_number(te.get("flops")) or explicit_te_bytes:
            cf = float(te.get("flops") or 0.0)
            hb = float(explicit_te_bytes or 0.0)
            tm = _times_ms(cf, 0.0, hb, 0.0, hw["spec"], hw["achievable"])
            src = "analytical_explicit"
        else:
            cf, vf, hb, cb, _ = _transformer_stage_cost(te, "inference", eb, default_steps=1, default_cfg_mult=1.0)
            tm = _times_ms(cf, vf, hb, cb, hw["spec"], hw["achievable"])
            src = "analytical_transformer"
        actual = actuals.get("prompt_encode") or actuals.get("forward.text_encode")
        tm.update({
            "stage": "text_encoder", "source": src,
            "actual_ms": round(actual, 6) if actual is not None else None,
            "headroom_ms": round(max(0.0, actual - tm["t_achievable_ms"]), 6) if actual is not None else None,
        })
        stage_bounds.append(tm)

    # 2. DiT backbone
    dit = model_info.get("dit")
    if isinstance(dit, dict):
        explicit_dit_bytes = positive_number(dit.get("bytes")) or positive_number(dit.get("hbm_bytes"))
        if positive_number(dit.get("flops")) or explicit_dit_bytes:
            cf = float(dit.get("flops") or 0.0)
            hb = float(explicit_dit_bytes or 0.0)
            tm = _times_ms(cf, 0.0, hb, 0.0, hw["spec"], hw["achievable"])
            dit_total_params = float(dit.get("params") or 0.0)
            src = "analytical_explicit"
        else:
            cf, vf, hb, cb, dit_total_params = _transformer_stage_cost(dit, mode, eb)
            tm = _times_ms(cf, vf, hb, cb, hw["spec"], hw["achievable"])
            src = "analytical_dit"
        if mode == "training":
            fwd_dit = actuals.get("forward.dit")
            bwd_ms = actuals.get("backward")
            if fwd_dit is not None and bwd_ms is not None:
                actual = fwd_dit + bwd_ms
            else:
                actual = fwd_dit or actuals.get("dit_denoise")
        else:
            actual = actuals.get("dit_denoise") or actuals.get("forward.dit")
        tm.update({
            "stage": "dit", "source": src,
            "actual_ms": round(actual, 6) if actual is not None else None,
            "headroom_ms": round(max(0.0, actual - tm["t_achievable_ms"]), 6) if actual is not None else None,
        })
        stage_bounds.append(tm)

    # 3. VAE
    vae = model_info.get("vae")
    if isinstance(vae, dict):
        explicit_vae_bytes = positive_number(vae.get("bytes")) or positive_number(vae.get("hbm_bytes"))
        if positive_number(vae.get("flops")) or explicit_vae_bytes:
            cf = float(vae.get("flops") or 0.0)
            hb = float(explicit_vae_bytes or 0.0)
            src = "analytical_explicit"
        else:
            out_elems = float(vae.get("output_elements", 1 * 3 * 512 * 512))
            ch = float(vae.get("channels", 128))
            blocks = float(vae.get("num_blocks", 8))
            cf = out_elems * ch * blocks * 18.0
            hb = out_elems * ch * blocks * eb * 4.0
            src = "analytical_vae"
        tm = _times_ms(cf, 0.0, hb, 0.0, hw["spec"], hw["achievable"])
        actual = actuals.get("vae_decode") or actuals.get("forward.vae_encode") or actuals.get("forward.vae_decode")
        tm.update({
            "stage": "vae", "source": src,
            "actual_ms": round(actual, 6) if actual is not None else None,
            "headroom_ms": round(max(0.0, actual - tm["t_achievable_ms"]), 6) if actual is not None else None,
        })
        stage_bounds.append(tm)

    # 4. Optimizer (training only)
    if mode == "training":
        opt = model_info.get("optimizer") if isinstance(model_info.get("optimizer"), dict) else {}
        params = float(opt.get("param_count") or dit_total_params or 0.0)
        dp = max(1.0, float(opt.get("dp") or (dit or {}).get("dp", 1)))
        tp = max(1.0, float(opt.get("tp") or (dit or {}).get("tp", 1)))
        shard_divisor = dp * tp
        if params > 0:
            # AdamW fp32 master + m + v + fp16/bf16 weight/grad read-write approx 24 bytes/param
            hb = 24.0 * params / shard_divisor
            tm = _times_ms(0.0, params / shard_divisor * 8.0, hb, 0.0, hw["spec"], hw["achievable"])
            actual = actuals.get("optimizer")
            tm.update({
                "stage": "optimizer", "source": "analytical_adamw",
                "actual_ms": round(actual, 6) if actual is not None else None,
                "headroom_ms": round(max(0.0, actual - tm["t_achievable_ms"]), 6) if actual is not None else None,
            })
            stage_bounds.append(tm)

    # 5. CPU framework dispatch & pre/postprocess/dataloader
    cpu_cfg = model_info.get("cpu_overhead") if isinstance(model_info.get("cpu_overhead"), dict) else {}
    free_ms = float((components or {}).get("free_ms", 0.0) or 0.0)
    if mode == "inference":
        host_stage_ms = float(actuals.get("preprocess", 0.0)) + float(actuals.get("postprocess", 0.0))
        observed_cpu_ms = host_stage_ms + free_ms
        cpu_ach_est = 0.5 * host_stage_ms + 0.15 * free_ms
    else:
        # 训练模式 dataloader 往往包含在 profiler Free 时间内，避免重复累加
        host_stage_ms = float(actuals.get("dataloader", 0.0)) + float(actuals.get("preprocess", 0.0))
        observed_cpu_ms = max(host_stage_ms, free_ms)
        cpu_ach_est = max(0.5 * host_stage_ms, 0.15 * free_ms)

    if positive_number(cpu_cfg.get("min_floor_ms")) is not None:
        cpu_spec_ms = float(cpu_cfg["min_floor_ms"])
        cpu_ach_ms = max(cpu_spec_ms, cpu_ach_est)
    else:
        cpu_spec_ms = 0.0
        cpu_ach_ms = cpu_ach_est

    if observed_cpu_ms > 0 or cpu_spec_ms > 0:
        stage_bounds.append({
            "stage": "cpu_framework_overhead",
            "source": "host_dispatch_and_io",
            "t_cube_ms": 0.0, "t_vec_ms": 0.0, "t_hbm_ms": 0.0, "t_comm_ms": 0.0,
            "t_spec_ms": round(cpu_spec_ms, 6),
            "t_achievable_ms": round(max(cpu_spec_ms, cpu_ach_ms), 6),
            "actual_ms": round(observed_cpu_ms, 6),
            "headroom_ms": round(max(0.0, observed_cpu_ms - cpu_ach_ms), 6),
            "limiting_resource": "cpu_dispatch",
        })

    if not stage_bounds:
        return None

    total_spec = round(sum(s["t_spec_ms"] for s in stage_bounds), 6)
    total_ach = round(max(total_spec, sum(s["t_achievable_ms"] for s in stage_bounds)), 6)
    resource_totals = {
        "compute": sum(s["t_cube_ms"] for s in stage_bounds),
        "vector": sum(s["t_vec_ms"] for s in stage_bounds),
        "memory": sum(s["t_hbm_ms"] for s in stage_bounds),
        "comm": sum(s["t_comm_ms"] for s in stage_bounds),
    }
    limiting = max(resource_totals, key=lambda k: resource_totals[k])
    return {
        "stage_bounds": stage_bounds,
        "t_spec_ms": total_spec,
        "t_achievable_ms": total_ach,
        "limiting_resource": limiting,
        "detail": (
            f"piecewise roofline ({len(stage_bounds)} stages): "
            f"T_hw_spec={total_spec:.4f} ms, T_hw_achievable={total_ach:.4f} ms, chip={hw['chip']}"
        ),
    }


def flat_roofline_bound(model_info, hw):
    """兼容旧版 model_info.json 的 flat theoretical_flops_per_step / theoretical_bytes_per_step。"""
    if not isinstance(model_info, dict) or not hw.get("spec"):
        return None
    flops = positive_number(model_info.get("theoretical_flops_per_step"))
    bytes_moved = positive_number(model_info.get("theoretical_bytes_per_step"))
    peak_tflops = hw["spec"].get("cube_peak_tflops")
    bandwidth = hw["spec"].get("peak_hbm_bandwidth_gbps")
    missing = []
    if flops is None:
        missing.append("theoretical_flops_per_step")
    if bytes_moved is None:
        missing.append("theoretical_bytes_per_step")
    if peak_tflops is None:
        missing.append("peak_tflops")
    if bandwidth is None:
        missing.append("peak_hbm_bandwidth_gbps")
    if missing:
        return {"missing": missing}

    compute_ms = flops / (peak_tflops * 1e12) * 1000.0
    memory_ms = bytes_moved / (bandwidth * 1e9) * 1000.0
    ach = hw.get("achievable") or {}
    c_ach = flops / (ach["cube_tflops"] * 1e12) * 1000.0 if ach.get("cube_tflops") else compute_ms
    m_ach = bytes_moved / (ach["hbm_bandwidth_gbps"] * 1e9) * 1000.0 if ach.get("hbm_bandwidth_gbps") else memory_ms
    limiting = "compute" if compute_ms >= memory_ms else "memory"
    t_spec = max(compute_ms, memory_ms)
    t_ach = max(t_spec, max(c_ach, m_ach))
    return {
        "value_ms": round(t_spec, 6),
        "achievable_ms": round(t_ach, 6),
        "method": "roofline",
        "status": "estimated",
        "confidence": "medium",
        "limiting_resource": limiting,
        "detail": (
            f"compute={compute_ms:.6f} ms, memory={memory_ms:.6f} ms; "
            f"flops={flops:.3g}, bytes={bytes_moved:.3g}, peak_tflops={peak_tflops}, "
            f"peak_hbm_bandwidth_gbps={bandwidth}"
        ),
        "source_files": ["artifacts/model_info.json", "artifacts/hardware_spec.json"],
    }


def build_diagnosis(stage_bounds, kernel_rf, t_hw_lim):
    directions = []
    bound_profile = {}
    if kernel_rf and isinstance(kernel_rf.get("by_bucket"), dict):
        b = kernel_rf["by_bucket"]
        bound_profile = {k: v["share_pct"] for k, v in b.items()}
        if b.get("eliminable_overhead", {}).get("share_pct", 0) >= 5.0:
            directions.append("消除 AICPU / TransData / Cast / Transpose 冗余搬运与 dtype 转换")
        if b.get("launch_or_latency_bound", {}).get("share_pct", 0) >= 10.0:
            directions.append("启用 ACLGraph / torch.compile(npugraph_ex) 消除小算子下发瓶颈")
        if b.get("memory_bound", {}).get("share_pct", 0) >= 15.0:
            directions.append("优先融合访存受限算子（RMSNorm / RoPE / SwiGLU / AdaLN）")
        if b.get("comm", {}).get("share_pct", 0) >= 10.0:
            directions.append("优化计算-通信掩盖或调整 TP×SP 并行拓扑")
        if b.get("cube_compute", {}).get("share_pct", 0) >= 45.0:
            directions.append("Cube 利用率主导：先检查 16/32 对齐、通算重叠与 npu_prefetch；若仍不足，有损方案（W8A8/FP8 量化、DiT Cache）须经用户批准 --allow-lossy")
    if not directions:
        fallback_map = {
            "compute": "Cube 计算主导：先做无损对齐/重叠/预取；有损量化或 DiT Cache 须用户批准 --allow-lossy",
            "vector": "Vector 计算主导：优先融合 RMSNorm/RoPE/激活算子",
            "memory": "HBM 访存主导：优先融合算子与消除冗余 TransData/Cast",
            "comm": "通信主导：优先做计算-通信重叠与并行切分调整",
        }
        directions.append(fallback_map.get(t_hw_lim, "补充 kernel_details.csv 后细化优化方向"))

    top_stages = []
    if stage_bounds:
        ranked = sorted(
            [s for s in stage_bounds if isinstance(s.get("headroom_ms"), (int, float))],
            key=lambda x: -x["headroom_ms"],
        )
        top_stages = [{"stage": s["stage"], "headroom_ms": s["headroom_ms"], "limiting_resource": s["limiting_resource"]}
                      for s in ranked[:3]]
    return {
        "bound_profile": bound_profile,
        "top_headroom_stages": top_stages,
        "recommended_directions": directions,
    }


def limiting_stage(baseline_payload):
    breakdown = baseline_payload.get("stage_breakdown") if isinstance(baseline_payload, dict) else None
    stages = breakdown.get("stages") if isinstance(breakdown, dict) else None
    if not isinstance(stages, list):
        return None
    candidates = [
        (str(st.get("name")), float(st.get("mean_ms")))
        for st in stages
        if isinstance(st, dict) and st.get("name") and isinstance(st.get("mean_ms"), (int, float))
    ]
    return max(candidates, key=lambda item: item[1])[0] if candidates else None


def decide_verdict(target_ms, t_emp_ms, t_hw):
    if target_ms is None:
        return (
            "best_effort",
            "无 SLO（best_effort 模式）：已完成硬件标定与 Roofline v2.0 三层下界计算，"
            "不设绝对时间门槛，放行进入 P4/P5 按工程可达上限（T_hw_achievable）收敛",
        )
    t_hw_value = t_hw.get("value_ms") if isinstance(t_hw, dict) else None
    if target_ms >= t_emp_ms:
        return "feasible", "target >= T_emp：当前实现可覆盖目标，优化空间充足"
    if t_hw_value is not None:
        if target_ms < t_hw_value:
            return "infeasible", "target < T_hw：低于硬件 Roofline 理论下界，物理不可达"
        return "marginal", "T_hw <= target < T_emp：需要算子/融合/通信或架构优化，需用户确认"
    return "undetermined", "T_hw 缺失且 target < T_emp：证据不足，不能判定 SLO 可行"


def build_payload(args):
    out_dir = os.path.dirname(os.path.dirname(os.path.abspath(args.out)))
    baseline_payload = load_json(args.baseline)
    baseline = baseline_info(baseline_payload)
    if args.metric != baseline["metric"]:
        raise ValueError(f"--metric={args.metric} 与 baseline.json 的 {baseline['metric']} 不一致")
    expected_unit = METRIC_UNIT[baseline["metric"]]
    if args.unit and args.unit != expected_unit:
        raise ValueError(f"{baseline['metric']} 的单位必须是 {expected_unit}，不能是 {args.unit}")
    if is_best_effort_target(args.target, getattr(args, "no_slo", False)):
        slo_mode = "best_effort"
        target_value = None
        target_ms = None
    else:
        slo_mode = "target"
        target_value = parse_target(args.target, args.target_value, expected_unit)
        target_ms = target_value * 1000.0 if expected_unit == "s" else target_value

    model_info = load_json(args.model_info)
    hardware_spec = load_json(args.hardware_spec)
    hw = resolve_hardware(args, model_info, hardware_spec)

    unresolved = []
    source_files = []
    step_trace = summarize_step_trace(args.profile_dir, baseline["mode"], out_dir)
    if step_trace:
        t_emp = {
            "value_ms": step_trace["t_emp_ms"],
            "method": step_trace["method"],
            "confidence": step_trace["confidence"],
            "detail": step_trace["detail"],
        }
        components = step_trace["components"]
        source_files.extend(step_trace["source_files"])
        profile_total_ms = step_trace["profile_total_ms"]
        step_count_hint = step_trace["step_count"]
    else:
        if baseline["mode"] == "training":
            raise ValueError("训练模式缺少有效 step_trace_time.csv：无法计算单 step T_emp，P3 阻断")
        kernels = kernel_duration(args.profile_dir, out_dir)
        if not kernels:
            raise ValueError("缺少有效 step_trace_time.csv 与 kernel_details.csv：无法计算 T_emp，P3 阻断")
        t_emp = {
            "value_ms": round(kernels["total_us"] / 1000.0, 6),
            "method": "kernel_total",
            "confidence": "medium",
            "detail": f"step_trace_time.csv 缺失，回退 kernel_details.csv 合计（{kernels['valid_rows']} 个 kernel）",
        }
        components = {"computing_ms": None, "communication_ms": None, "free_ms": None}
        source_files.append(kernels["source_file"])
        unresolved.append("step_trace_time.csv 缺失，T_emp 回退为 kernel_details.csv 总耗时")
        profile_total_ms = t_emp["value_ms"]
        step_count_hint = 1

    t_emp, scale = adjust_t_emp_for_profiler_overhead(t_emp, profile_total_ms, baseline["value_ms"])
    if scale < 1.0 and isinstance(components, dict):
        components = {
            k: (round(float(v) * scale, 6) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
            for k, v in components.items()
        }
    if "normalization" in t_emp:
        unresolved.append(
            f"profile 总耗时 {t_emp['profile_total_ms']} ms 高于无打点 baseline {baseline['value_ms']} ms"
            f"（开销 +{t_emp['profiler_overhead_pct']}%），T_emp 及 components 已按 baseline/profile_total 归一"
        )
    cal_dt = hw["calibration"].get("dtype")
    if cal_dt and str(cal_dt).lower().split()[0] != hw["dtype"]:
        unresolved.append(
            f"硬件标定 dtype ({cal_dt}) 与模型 dtype ({hw['dtype']}) 不一致，请按同 dtype 重新校准"
        )

    kernel_rf = analyze_kernel_roofline(args.profile_dir, baseline["mode"], out_dir, step_count_hint, scale)
    if kernel_rf and kernel_rf["source_file"] not in source_files:
        source_files.append(kernel_rf["source_file"])

    # Compute T_hw & T_hw_achievable: 1) Piecewise DiT+TE+VAE+CPU, 2) Flat Roofline, 3) Fixed kernel_roofline, 4) Undetermined
    stage_bounds = []
    piecewise = compute_piecewise_roofline(model_info, hw, baseline["mode"], baseline_payload, components)
    if piecewise:
        stage_bounds = piecewise["stage_bounds"]
        t_hw = {
            "value_ms": piecewise["t_spec_ms"],
            "method": "piecewise_roofline",
            "status": "estimated",
            "confidence": "high" if hw["calibration"]["status"] == "ok" else "medium",
            "limiting_resource": piecewise["limiting_resource"],
            "detail": piecewise["detail"],
        }
        t_hw_achievable = {
            "value_ms": piecewise["t_achievable_ms"],
            "method": "piecewise_roofline_achievable",
            "status": "measured" if hw["calibration"]["status"] == "ok" else "estimated",
            "confidence": "high" if hw["calibration"]["status"] == "ok" else "medium",
            "detail": piecewise["detail"],
        }
    else:
        flat = flat_roofline_bound(model_info, hw)
        if flat and "missing" not in flat:
            t_hw = {
                "value_ms": flat["value_ms"],
                "method": "roofline",
                "status": "estimated",
                "confidence": "high" if hw["calibration"]["status"] == "ok" else "medium",
                "limiting_resource": flat["limiting_resource"],
                "detail": flat["detail"],
            }
            t_hw_achievable = {
                "value_ms": flat["achievable_ms"],
                "method": "roofline_achievable",
                "status": "measured" if hw["calibration"]["status"] == "ok" else "estimated",
                "confidence": "high" if hw["calibration"]["status"] == "ok" else "medium",
                "detail": f"achievable={flat['achievable_ms']:.6f} ms (spec={flat['value_ms']:.6f} ms)",
            }
        else:
            if flat and flat.get("missing"):
                unresolved.append("Roofline 缺少字段：" + ", ".join(flat["missing"]))
            if kernel_rf and kernel_rf["estimated_floor_ms"] > 0:
                b = kernel_rf["by_bucket"]
                res_floors = {
                    "compute": b["cube_compute"]["floor_ms"],
                    "vector": b["vector_compute"]["floor_ms"],
                    "memory": b["memory_bound"]["floor_ms"],
                    "comm": b["comm"]["floor_ms"],
                }
                lim_res = max(res_floors, key=lambda k: res_floors[k])
                t_hw = {
                    "value_ms": kernel_rf["estimated_floor_ms"],
                    "method": "utilization_normalized",
                    "status": "estimated",
                    "confidence": "low",
                    "limiting_resource": lim_res,
                    "detail": (
                        f"kernel_details.csv 修复版 6 桶下界（step_divisor={kernel_rf['step_divisor']}, "
                        f"scale={kernel_rf['scale_applied']}, 剔除 eliminable_overhead）"
                    ),
                }
                t_hw_achievable = {
                    "value_ms": kernel_rf["estimated_floor_ms"],
                    "method": "utilization_normalized",
                    "status": "estimated",
                    "confidence": "low",
                    "detail": t_hw["detail"],
                }
            else:
                t_hw = {
                    "value_ms": None,
                    "method": "undetermined",
                    "status": "undetermined",
                    "confidence": "low",
                    "limiting_resource": "unknown",
                    "detail": "缺少理论 FLOPs/Bytes、模型结构参数、硬件峰值或可用 pipe 利用率",
                }
                t_hw_achievable = {
                    "value_ms": None,
                    "method": "undetermined",
                    "status": "undetermined",
                    "confidence": "low",
                    "detail": t_hw["detail"],
                }

    state, reason = decide_verdict(target_ms, t_emp["value_ms"], t_hw)
    required_speedup = baseline["value_ms"] / target_ms if target_ms else None
    speedup_ceiling = baseline["value_ms"] / t_emp["value_ms"] if t_emp["value_ms"] else None
    t_hw_confidence = t_hw.get("confidence", "low")
    confidence = "high"
    if t_emp["confidence"] != "high" or t_hw_confidence != "high":
        confidence = "medium"
    if t_hw.get("status") == "undetermined" or t_hw_confidence == "low":
        confidence = "low"

    reasons = [reason]
    if hw["calibration"]["hardware_anomaly"]:
        msg = "检测到硬件标定异常：" + "；".join(hw["calibration"]["anomaly_reasons"])
        reasons.append(msg)
        unresolved.append(msg)
    if state == "marginal":
        reasons.append(
            f"需要至少 {required_speedup:.3f}x 加速；相对经验下界的上限为 {speedup_ceiling:.3f}x，余量有限"
        )
    if state == "infeasible":
        reasons.append("建议放宽 SLO 或调整模型/算法/精度；不要进入 P5 执行")
    if state == "undetermined":
        reasons.append("先补齐 T_hw 证据后再判断；当前不能证明目标可达")
    if t_hw.get("status") == "undetermined":
        unresolved.append("T_hw 缺失，判定置信度为 low")
    if isinstance(t_hw.get("value_ms"), (int, float)) and t_hw["value_ms"] > t_emp["value_ms"] * 1.05:
        unresolved.append(
            f"解析估算 T_hw ({t_hw['value_ms']:.2f} ms) 高于实测 T_emp ({t_emp['value_ms']:.2f} ms)，"
            "请核对 model_info.json 中的 seq_len / num_layers / tp / sp / denoise_steps / dtype 口径"
        )

    diagnosis = build_diagnosis(stage_bounds, kernel_rf, t_hw.get("limiting_resource", "unknown"))

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": baseline["mode"],
        "analysis_scope": args.analysis_scope,
        "profile_scope": args.profile_scope,
        "hardware": hw,
        "slo": {
            "mode": slo_mode,
            "metric": baseline["metric"],
            "comparison": "<=" if slo_mode == "target" else None,
            "target_value": target_value,
            "unit": expected_unit,
        },
        "baseline": {
            "value": baseline["value"],
            "unit": baseline["unit"],
            "source": "baseline.json",
            "protocol": "p2_baseline",
        },
        "profile": {
            "ref": _rel(args.profile_dir, out_dir),
            "source_files": source_files,
        },
        "components": components,
        "bounds": {
            "T_emp": t_emp,
            "T_hw": {
                "value_ms": t_hw.get("value_ms"),
                "method": t_hw.get("method"),
                "status": t_hw.get("status", "undetermined"),
                "confidence": t_hw_confidence,
                "detail": t_hw.get("detail", ""),
            },
            "T_hw_achievable": t_hw_achievable,
        },
        "stage_bounds": stage_bounds,
        "kernel_roofline": kernel_rf,
        "roofline_diagnosis": diagnosis,
        "verdict": {
            "state": state,
            "required_speedup": round(required_speedup, 4) if required_speedup else None,
            "speedup_ceiling": round(speedup_ceiling, 4) if speedup_ceiling else None,
            "limiting_resource": t_hw.get("limiting_resource", "unknown"),
            "limiting_stage": limiting_stage(baseline_payload),
            "confidence": confidence,
            "reasons": reasons,
        },
        "assumptions": [
            "T_emp 仅统计 device 侧 Computing + Communication，不含 Host 侧预处理/后处理",
            "训练 T_emp 与 kernel_roofline 均按有效 step 取平均，不跨 step 求和",
            "AICPU / TransData / Cast / Transpose 归入 eliminable_overhead，不计入硬件物理下界",
            "分段可加 Roofline 覆盖 DiT + Text Encoder + VAE + Optimizer(训练) + CPU 框架调度",
            (
                "当前为无 SLO（best_effort）模式：不设 target 门槛，仍强制计算硬件标定与 Roofline v2.0 三层下界并按 T_hw_achievable 收敛"
                if slo_mode == "best_effort"
                else "SLO 为绝对时间目标，comparison 固定 <=；加速比由 baseline/target 派生"
            ),
        ],
        "unresolved": unresolved,
    }


def main():
    parser = argparse.ArgumentParser(description="Roofline v2.0：Ascend NPU SLO 可行性与三层性能下界")
    parser.add_argument("--baseline", required=True, help="baseline.json")
    parser.add_argument("--profile-dir", required=True, help="prof/baseline 目录")
    parser.add_argument("--model-info", default=None, help="artifacts/model_info.json（可选）")
    parser.add_argument("--hardware-spec", default=None, help="artifacts/hardware_spec.json（可选）")
    parser.add_argument("--calibration", default=None, help="artifacts/hardware_calibration.json（可选）")
    parser.add_argument("--chip", default=None, help="芯片型号（匹配 assets/hardware_specs.json）")
    parser.add_argument("--spec-table", default=calib.DEFAULT_SPEC_TABLE)
    parser.add_argument("--metric", required=True, choices=["e2e_ms", "s_per_step"])
    parser.add_argument("--target", default=None, help='绝对时间目标，如 "<= 800"；无 SLO 时填 "best_effort" 或传 --no-slo')
    parser.add_argument("--no-slo", action="store_true", help="无 SLO 压榨模式（等价 --target best_effort），仍强制计算硬件校准与 Roofline v2.0 三层下界")
    parser.add_argument("--target-value", type=float, default=None, help="目标数值（当 --target 只写 <= 时使用）")
    parser.add_argument("--unit", choices=["ms", "s"], default=None)
    parser.add_argument("--out", required=True, help="输出 slo_feasibility.json")
    parser.add_argument("--analysis-scope", choices=["slo", "both"], default="both")
    parser.add_argument("--profile-scope", choices=["single_rank", "multi_rank"], default="single_rank")
    args = parser.parse_args()

    try:
        payload = build_payload(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"[compute_slo_bounds] {exc}", file=sys.stderr)
        return 2
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

