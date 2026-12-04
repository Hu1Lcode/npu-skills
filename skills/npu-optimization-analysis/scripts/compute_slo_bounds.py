#!/usr/bin/env python3
"""计算 Ascend NPU 的 SLO 可行性：T_emp 经验下界、T_hw 理论下界与判定。

用法:
    python compute_slo_bounds.py \
        --baseline <out_dir>/baseline.json \
        --profile-dir <out_dir>/prof/baseline \
        --model-info <out_dir>/artifacts/model_info.json \
        --hardware-spec <out_dir>/artifacts/hardware_spec.json \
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

SCHEMA_VERSION = "1.0"
METRIC_UNIT = {"e2e_ms": "ms", "s_per_step": "s"}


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


def parse_target(target, target_value, expected_unit="ms"):
    """Accept '<= 800', '<= 0.8 s', '<=', plus --target-value 800, or '<=' plus value."""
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
        total = comp + comm + free
        if total <= 0:
            continue
        rows.append({"computing_us": comp, "communication_us": comm, "free_us": free})
    if not rows:
        return None
    if mode == "training":
        divisor = float(len(rows))
        components = {
            "computing_ms": round(sum(row["computing_us"] for row in rows) / divisor / 1000.0, 6),
            "communication_ms": round(sum(row["communication_us"] for row in rows) / divisor / 1000.0, 6),
            "free_ms": round(sum(row["free_us"] for row in rows) / divisor / 1000.0, 6),
        }
        t_emp_ms = components["computing_ms"] + components["communication_ms"]
        detail = f"step_trace_time.csv: {len(rows)} 个有效 step 取平均"
    else:
        components = {
            "computing_ms": round(sum(row["computing_us"] for row in rows) / 1000.0, 6),
            "communication_ms": round(sum(row["communication_us"] for row in rows) / 1000.0, 6),
            "free_ms": round(sum(row["free_us"] for row in rows) / 1000.0, 6),
        }
        t_emp_ms = components["computing_ms"] + components["communication_ms"]
        detail = f"step_trace_time.csv: {len(rows)} 个 profile step 合计"
    return {
        "t_emp_ms": round(t_emp_ms, 6),
        "profile_total_ms": round(sum(components.values()), 6),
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
    return {
        "total_us": total_us,
        "valid_rows": valid,
        "source_file": _rel(path, out_dir),
    }


def utilization_bound(profile_dir, out_dir):
    """Fallback: infer a rough T_hw from duration × pipe utilization."""
    path = find_file(profile_dir, "kernel_details.csv")
    if not path:
        return None
    header, body = read_rows(path)
    duration_idx = pick(header, "duration(us)", "duration", "total time(us)", "time(us)")
    if duration_idx is None:
        return None
    ratio_fields = []
    for resource, keys in (
        ("compute", ("aic_mac_ratio", "aiv_vec_ratio")),
        ("memory", ("mte2_ratio", "mte3_ratio")),
    ):
        for key in keys:
            index = pick(header, key)
            if index is not None:
                ratio_fields.append((resource, key, index))
    if not ratio_fields:
        return None
    floor_us = 0.0
    resource_us = {"compute": 0.0, "memory": 0.0}
    valid = 0
    for row in body:
        if duration_idx >= len(row):
            continue
        duration = to_float(row[duration_idx])
        if duration is None or duration <= 0:
            continue
        best = 0.0
        best_resource = None
        for resource, _key, index in ratio_fields:
            if index >= len(row):
                continue
            ratio = to_float(row[index])
            if ratio is None:
                continue
            if ratio > 1.5:
                ratio /= 100.0
            if ratio <= 0:
                continue
            if ratio > best:
                best = ratio
                best_resource = resource
        if best <= 0 or best_resource is None:
            continue
        floor_us += duration * best
        resource_us[best_resource] += duration * best
        valid += 1
    if valid == 0 or floor_us <= 0:
        return None
    limiting = "compute" if resource_us["compute"] >= resource_us["memory"] else "memory"
    return {
        "value_ms": round(floor_us / 1000.0, 6),
        "method": "utilization_normalized",
        "status": "estimated",
        "confidence": "low",
        "limiting_resource": limiting,
        "detail": f"kernel_details.csv: {valid} 个 kernel 按 pipe 利用率反推（粗略下界）",
        "source_files": [_rel(path, out_dir)],
    }


def _peak_value(spec, key, dtype):
    value = spec.get(key)
    if isinstance(value, dict):
        for candidate in (dtype, "bf16", "fp16", "default"):
            number = positive_number(value.get(candidate))
            if number is not None:
                return number
        return None
    return positive_number(value)


def roofline_bound(model_info, hardware_spec):
    if not isinstance(model_info, dict) or not isinstance(hardware_spec, dict):
        return None
    flops = positive_number(model_info.get("theoretical_flops_per_step"))
    bytes_moved = positive_number(model_info.get("theoretical_bytes_per_step"))
    dtype = str(model_info.get("dtype") or "bf16").split()[0].lower()
    peak_tflops = _peak_value(hardware_spec, "peak_tflops", dtype)
    if peak_tflops is None:
        peak_tflops = _peak_value(hardware_spec, "peak_compute_tflops", dtype)
    bandwidth = _peak_value(hardware_spec, "peak_hbm_bandwidth_gbps", dtype)
    if bandwidth is None:
        bandwidth = _peak_value(hardware_spec, "hbm_bandwidth_gbps", dtype)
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
    limiting = "compute" if compute_ms >= memory_ms else "memory"
    return {
        "value_ms": round(max(compute_ms, memory_ms), 6),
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


def limiting_stage(baseline_payload):
    breakdown = baseline_payload.get("stage_breakdown") if isinstance(baseline_payload, dict) else None
    stages = breakdown.get("stages") if isinstance(breakdown, dict) else None
    if not isinstance(stages, list):
        return None
    candidates = [
        (str(stage.get("name")), float(stage.get("mean_ms")))
        for stage in stages
        if isinstance(stage, dict) and stage.get("name") and isinstance(stage.get("mean_ms"), (int, float))
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[1])[0]


def decide_verdict(target_ms, t_emp_ms, t_hw):
    t_hw_value = t_hw.get("value_ms") if isinstance(t_hw, dict) else None
    t_hw_status = t_hw.get("status") if isinstance(t_hw, dict) else "undetermined"
    if target_ms >= t_emp_ms:
        return "feasible", "target >= T_emp：当前实现可覆盖目标，优化空间充足"
    if t_hw_value is not None:
        if target_ms < t_hw_value:
            return "infeasible", "target < T_hw：低于硬件 Roofline 理论下界，物理不可达"
        return "marginal", "T_hw <= target < T_emp：需提升 kernel/算子效率或减少计算"
    return "undetermined", "T_hw 缺失且 target < T_emp：证据不足，需补充理论计算量/访存量或硬件峰值"


def adjust_t_emp_for_profiler_overhead(t_emp, profile_total_ms, baseline_ms):
    """按无打点基线归一 T_emp，避免 profiler 采集开销扭曲 speedup_ceiling。

    当 profile 总耗时（Computing + Communication + Free）高于无打点 baseline 时，
    直接用 profile 的 Computing + Communication 计算 `baseline / T_emp` 会小于 1，
    物理意义错误。此时按 `baseline/profile_total` 同比例缩放 T_emp，原始值保留在
    `raw_value_ms`，采集开销记录在 `profiler_overhead_pct`。
    """
    if not profile_total_ms or not baseline_ms or profile_total_ms <= baseline_ms:
        return t_emp
    scale = baseline_ms / profile_total_ms
    overhead_pct = (profile_total_ms / baseline_ms - 1.0) * 100.0
    raw_value = t_emp["value_ms"]
    adjusted = dict(t_emp)
    adjusted["raw_value_ms"] = raw_value
    adjusted["profile_total_ms"] = round(profile_total_ms, 6)
    adjusted["profiler_overhead_pct"] = round(overhead_pct, 2)
    adjusted["normalization"] = "baseline/profile_total"
    adjusted["value_ms"] = round(raw_value * scale, 6)
    detail = t_emp.get("detail") or ""
    adjusted["detail"] = (
        f"{detail}；profile 总耗时 {profile_total_ms:.3f} ms 比 baseline 高 {overhead_pct:.2f}%，"
        f"T_emp 已按 baseline/profile_total={scale:.6f} 归一"
    ).lstrip("；")
    return adjusted


def build_payload(args):
    out_dir = os.path.dirname(os.path.dirname(os.path.abspath(args.out)))
    baseline_payload = load_json(args.baseline)
    baseline = baseline_info(baseline_payload)
    if args.metric != baseline["metric"]:
        raise ValueError(f"--metric={args.metric} 与 baseline mode={baseline['mode']} 不匹配（应为 {baseline['metric']}）")
    expected_unit = METRIC_UNIT[baseline["metric"]]
    if args.unit and args.unit != expected_unit:
        raise ValueError(f"--unit={args.unit} 与 metric 不匹配（应为 {expected_unit}）")
    target_value = parse_target(args.target, args.target_value, expected_unit)
    target_ms = target_value if baseline["unit"] == "ms" else target_value * 1000.0

    if not os.path.isdir(args.profile_dir):
        raise ValueError(f"profile dir 不存在: {args.profile_dir}")
    step_result = summarize_step_trace(args.profile_dir, baseline["mode"], out_dir)
    if step_result is not None:
        t_emp = {
            "value_ms": step_result["t_emp_ms"],
            "method": step_result["method"],
            "confidence": step_result["confidence"],
            "detail": step_result["detail"],
        }
        components = step_result["components"]
        source_files = list(step_result["source_files"])
    else:
        if baseline["mode"] == "training":
            raise ValueError(
                "训练 T_emp 缺失：prof/baseline/ 中找不到可解析的 step_trace_time.csv；"
                "训练不能用 kernel_details 回退，P3 阻断"
            )
        kernel = kernel_duration(args.profile_dir, out_dir)
        if kernel is None:
            raise ValueError(
                "T_emp 缺失：prof/baseline/ 中既无 step_trace_time.csv，也无可用 kernel_details.csv"
            )
        t_emp = {
            "value_ms": round(kernel["total_us"] / 1000.0, 6),
            "method": "kernel_total",
            "confidence": "medium",
            "detail": f"kernel_details.csv: {kernel['valid_rows']} 个 kernel 合计（推理回退）",
        }
        components = {
            "computing_ms": None,
            "communication_ms": None,
            "free_ms": None,
        }
        source_files = [kernel["source_file"]]

    profile_total_ms = step_result.get("profile_total_ms") if step_result is not None else None
    t_emp = adjust_t_emp_for_profiler_overhead(t_emp, profile_total_ms, baseline["value_ms"])

    model_info = load_json(args.model_info) if args.model_info else None
    hardware_spec = load_json(args.hardware_spec) if args.hardware_spec else None
    t_hw = roofline_bound(model_info, hardware_spec)
    unresolved = []
    if t_hw is None:
        t_hw = utilization_bound(args.profile_dir, out_dir)
        if t_hw is None:
            t_hw = {
                "value_ms": None,
                "method": None,
                "status": "undetermined",
                "confidence": "low",
                "detail": "缺少理论计算量/访存量与硬件峰值，且 profiler 无可用 pipe 利用率列",
            }
            unresolved.append(
                "T_hw 无法计算：请补充 model_info.theoretical_flops_per_step / theoretical_bytes_per_step "
                "与 artifacts/hardware_spec.json（peak_tflops、peak_hbm_bandwidth_gbps）"
            )
    elif "missing" in t_hw:
        missing = t_hw["missing"]
        fallback = utilization_bound(args.profile_dir, out_dir)
        if fallback is not None:
            t_hw = fallback
            unresolved.append(f"Roofline 缺少 {missing}，T_hw 使用 profiler pipe 利用率估算（低置信度）")
        else:
            t_hw = {
                "value_ms": None,
                "method": None,
                "status": "undetermined",
                "confidence": "low",
                "detail": f"Roofline 缺少 {missing}，且无可用 pipe 利用率列",
            }
            unresolved.append(f"T_hw 无法计算：缺少 {missing}")
    for path in (t_hw.get("source_files") or []):
        if path not in source_files:
            source_files.append(path)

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
    if state == "marginal":
        reasons.append(
            f"需要至少 {required_speedup:.3f}x 加速；相对经验下界的上限为 "
            f"{speedup_ceiling:.3f}x，余量有限"
        )
    if state == "infeasible":
        reasons.append("建议放宽 SLO 或调整模型/算法/精度；不要进入 P5 执行")
    if state == "undetermined":
        reasons.append("先补齐 T_hw 证据后再判断；当前不能证明目标可达")
    if t_hw.get("status") == "undetermined":
        unresolved.append("T_hw 缺失，判定置信度为 low")

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": baseline["mode"],
        "analysis_scope": args.analysis_scope,
        "profile_scope": args.profile_scope,
        "slo": {
            "metric": baseline["metric"],
            "comparison": "<=",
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
        },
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
            "训练 T_emp 按有效 step 取平均，不跨 step 求和；推理按一次完整 profile 汇总",
            "若 profile 总耗时高于无打点基线，T_emp 按 baseline/profile_total 归一以扣除采集开销；raw_value_ms 保留原始值",
            "SLO 为绝对时间目标，comparison 固定 <=；加速比由 baseline/target 派生",
        ],
        "unresolved": unresolved,
    }


def main():
    parser = argparse.ArgumentParser(description="计算 Ascend NPU SLO 可行性与两层性能下界")
    parser.add_argument("--baseline", required=True, help="baseline.json")
    parser.add_argument("--profile-dir", required=True, help="prof/baseline 目录")
    parser.add_argument("--model-info", default=None, help="artifacts/model_info.json（可选）")
    parser.add_argument("--hardware-spec", default=None, help="artifacts/hardware_spec.json（可选）")
    parser.add_argument("--metric", required=True, choices=["e2e_ms", "s_per_step"])
    parser.add_argument("--target", required=True, help='绝对时间目标，如 "<= 800"')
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
