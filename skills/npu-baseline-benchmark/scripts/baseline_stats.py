#!/usr/bin/env python3
"""校验无打点基线并计算平均值、抖动，以及 AB/BA 配对对照统计显著性。

口径（与 docs/artifact-contracts.md 一致）：
  - 推理：1 次 warmup + 3 次测量，3 个 e2e_ms 取平均值作为基线；
  - 训练：1 个 20-step 任务，前 10 步 warmup，后 10 步逐 step 取平均值作为 s/step 基线；
  - 抖动 = (max - min) / mean * 100%，超过阈值（默认 5%）时基线无效；
  - 同时输出 cv_pct（变异系数 = stdev/mean*100%）与 noise_floor_pct（max(jitter, 2*cv)），供 P4/P5 显著性对照；
  - 配对模式（--control + --candidate）：计算逐对相对收益、95% Student-t 置信区间、
    t 统计量、AB/BA 交替平衡性检查与 verdict_hint（pass / regression / inconclusive）。

用法:
    # 直接给测量值（推理通常是 3 个 e2e ms；训练是 10 个 step 秒数）
    python baseline_stats.py --values 1234.5 1240.2 1228.7 --label e2e_ms

    # 从 baseline.json 读取
    python baseline_stats.py --baseline perf_reports/20260101/baseline.json

    # AB/BA 配对对照统计显著性
    python baseline_stats.py --control 100.0 101.0 99.5 100.5 \
        --candidate 94.0 95.0 93.8 94.6 --order AB,BA,AB,BA --label e2e_ms

    # 自定义阈值并写 JSON
    python baseline_stats.py --values 2.64 2.66 2.63 --threshold 5 --json-out stats.json

退出码: 0=有效, 1=无效/输入错误。
"""
import argparse
import json
import math
import os
import statistics
import sys

# Two-sided 95% Student-t critical values for df = 1..30 (fallback 1.96 for df > 30)
T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def compute(values, threshold):
    if not values:
        raise ValueError("至少需要 1 个测量值")
    if any(not math.isfinite(float(v)) for v in values):
        raise ValueError("测量值包含 NaN 或 Inf")
    mean = statistics.fmean(values)
    stdev = statistics.stdev(values) if len(values) >= 2 else 0.0
    if mean > 0:
        jitter = (max(values) - min(values)) / mean * 100.0
        cv_pct = stdev / mean * 100.0
        noise_floor_pct = max(jitter, 2.0 * cv_pct)
        jitter_out = round(jitter, 3)
        cv_out = round(cv_pct, 3)
        nf_out = round(noise_floor_pct, 3)
        valid = jitter <= threshold
    else:
        jitter_out = None
        cv_out = None
        nf_out = None
        valid = False
    return {
        "values": values,
        "count": len(values),
        "mean": mean,
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "jitter_pct": jitter_out,
        "cv_pct": cv_out,
        "noise_floor_pct": nf_out,
        "threshold_pct": threshold,
        "valid": valid,
    }


def _check_order(order_str, pair_count):
    if not order_str:
        return None, None
    tokens = [tok.strip().upper() for tok in order_str.split(",") if tok.strip()]
    if not tokens:
        return None, None
    for tok in tokens:
        if tok not in ("AB", "BA"):
            raise ValueError(f"--order 仅支持 AB/BA 逗号分隔序列，非法项: {tok!r}")
    if len(tokens) != pair_count:
        raise ValueError(f"--order 长度 ({len(tokens)}) 必须等于配对数量 ({pair_count})")
    balanced = ("AB" in tokens) and ("BA" in tokens)
    return tokens, balanced


def compute_paired(
    control_values,
    candidate_values,
    threshold,
    min_gain_pct=1.0,
    higher_is_better=False,
    order=None,
):
    if not control_values or not candidate_values:
        raise ValueError("配对模式需要同时提供 --control 和 --candidate")
    if len(control_values) != len(candidate_values):
        raise ValueError(
            f"--control ({len(control_values)}) 与 --candidate ({len(candidate_values)}) 长度必须一致"
        )
    n = len(control_values)
    if n < 2:
        raise ValueError("配对模式至少需要 2 组配对样本")
    if any(c == 0 for c in control_values):
        raise ValueError("--control 中存在 0 值，无法计算相对收益")

    order_tokens, alternating_balanced = _check_order(order, n)

    control = compute(control_values, threshold)
    candidate = compute(candidate_values, threshold)
    if control["mean"] == 0:
        raise ValueError("--control 均值为 0，无法计算相对收益")

    if higher_is_better:
        pair_gains = [(d - c) / c * 100.0 for c, d in zip(control_values, candidate_values)]
        gain_pct = (candidate["mean"] - control["mean"]) / control["mean"] * 100.0
    else:
        pair_gains = [(c - d) / c * 100.0 for c, d in zip(control_values, candidate_values)]
        gain_pct = (control["mean"] - candidate["mean"]) / control["mean"] * 100.0

    paired_mean_pct = statistics.fmean(pair_gains)
    paired_std_pct = statistics.stdev(pair_gains)
    se = paired_std_pct / math.sqrt(n)
    df = n - 1
    t_crit = T_CRIT_95.get(df, 1.96)

    if se == 0.0:
        if paired_mean_pct == 0.0:
            t_stat = 0.0
        else:
            t_stat = None
        ci_low = paired_mean_pct
        ci_high = paired_mean_pct
    else:
        t_stat = round(paired_mean_pct / se, 3)
        ci_low = paired_mean_pct - t_crit * se
        ci_high = paired_mean_pct + t_crit * se

    jitter_valid = bool(control["valid"] and candidate["valid"])
    if not jitter_valid or abs(gain_pct) < min_gain_pct:
        significant = False
    elif n >= 3:
        significant = (ci_low > 0.0 and gain_pct > 0.0) or (ci_high < 0.0 and gain_pct < 0.0)
    else:
        same_sign = all((g > 0.0 if gain_pct > 0.0 else g < 0.0) for g in pair_gains)
        max_jit = max(control["jitter_pct"] or 0.0, candidate["jitter_pct"] or 0.0)
        significant = same_sign and abs(gain_pct) > max_jit

    if gain_pct < 0.0 and significant:
        verdict_hint = "regression"
    elif gain_pct > 0.0 and significant:
        verdict_hint = "pass"
    else:
        verdict_hint = "inconclusive"

    ctrl_nf = control["noise_floor_pct"] if control["noise_floor_pct"] is not None else 0.0
    return {
        "mode": "paired",
        "control": control,
        "candidate": candidate,
        "pair_count": n,
        "pair_gains_pct": [round(g, 3) for g in pair_gains],
        "gain_pct": round(gain_pct, 3),
        "paired_mean_pct": round(paired_mean_pct, 3),
        "paired_std_pct": round(paired_std_pct, 3),
        "ci_95_pct": [round(ci_low, 3), round(ci_high, 3)],
        "t_stat": t_stat,
        "t_crit_95": t_crit,
        "min_gain_pct": min_gain_pct,
        "baseline_noise_floor_pct": control["noise_floor_pct"],
        "effective_min_gain_pct": round(max(min_gain_pct, ctrl_nf), 3),
        "exceeds_unpaired_noise_floor": bool(abs(gain_pct) >= max(min_gain_pct, ctrl_nf)),
        "significance_basis": "paired_student_t_95ci" if n >= 3 else "paired_same_sign_gt_jitter",
        "higher_is_better": bool(higher_is_better),
        "order": order_tokens,
        "alternating_balanced": alternating_balanced,
        "significant": bool(significant),
        "paired_significant": bool(significant),
        "verdict_hint": verdict_hint,
        "all_valid": jitter_valid,
    }


def _measurements_from_baseline(data):
    """从新的 baseline.json 提取无打点原始测量值。"""
    mode = data.get("mode")
    protocol = data.get("protocol") or {}
    if protocol.get("probe_enabled") is True:
        raise ValueError("baseline.json 是无打点基线，protocol.probe_enabled 必须为 false")

    if mode == "inference":
        runs = data.get("runs")
        if not isinstance(runs, list) or len(runs) != 3:
            raise ValueError("推理基线 runs 必须恰好 3 项（1 次 warmup 之外的 3 次测量）")
        values = []
        for index, run in enumerate(runs, 1):
            if not isinstance(run, dict) or "e2e_ms" not in run:
                raise ValueError(f"推理基线 runs[{index}] 缺少 e2e_ms")
            values.append(float(run["e2e_ms"]))
        return values, "e2e_ms", "ms"

    if mode == "training":
        steps = data.get("step_times")
        if not isinstance(steps, list) or len(steps) != 10:
            raise ValueError("训练基线 step_times 必须恰好 10 项（前 10 步 warmup，后 10 步测量）")
        values = []
        for index, item in enumerate(steps, 1):
            if not isinstance(item, dict) or "time_ms" not in item:
                raise ValueError(f"训练基线 step_times[{index}] 缺少 time_ms")
            values.append(float(item["time_ms"]) / 1000.0)
        return values, "s_per_step", "s/step"

    raise ValueError(f"baseline.json mode 非法: {mode!r}")


def from_baseline(path):
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return _measurements_from_baseline(data)


def threshold_from_baseline(path, default=5.0):
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    thr = (data.get("protocol") or {}).get("jitter_threshold_pct")
    if isinstance(thr, (int, float)) and not isinstance(thr, bool) and math.isfinite(float(thr)) and float(thr) > 0:
        return float(thr)
    return float(default)


def main():
    parser = argparse.ArgumentParser(description="无打点基线平均值、抖动校验与 AB/BA 配对统计")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--values", nargs="+", type=float,
                        help="测量值（推理 3 个 e2e ms；训练 10 个 step 秒数）")
    source.add_argument("--baseline", help="baseline.json 路径")
    source.add_argument("--control", nargs="+", type=float,
                        help="配对模式 control 测量值（需配合 --candidate 使用）")
    parser.add_argument("--candidate", nargs="+", type=float, default=None,
                        help="配对模式 candidate 测量值")
    parser.add_argument("--order", default=None,
                        help="可选：AB/BA 配对执行顺序，如 AB,BA,AB,BA")
    parser.add_argument("--min-gain-pct", type=float, default=1.0,
                        help="配对模式最小显著收益阈值%%，默认 1.0")
    parser.add_argument("--higher-is-better", action="store_true",
                        help="配对模式指标越大越好（默认耗时类越小越好）")
    parser.add_argument("--label", default="metric", help="指标名，默认 metric")
    parser.add_argument("--unit", default="", help="单位（可选）")
    parser.add_argument("--threshold", type=float, default=None,
                        help="抖动阈值%%（未指定时 --baseline 优先读取 protocol.jitter_threshold_pct，否则默认 5）")
    parser.add_argument("--json-out", default=None, help="结果写入 JSON 文件")
    args = parser.parse_args()

    try:
        if args.control is not None:
            if args.candidate is None:
                raise ValueError("使用 --control 时必须同时提供 --candidate")
            eff_threshold = 5.0 if args.threshold is None else args.threshold
            result = compute_paired(
                args.control,
                args.candidate,
                eff_threshold,
                min_gain_pct=args.min_gain_pct,
                higher_is_better=args.higher_is_better,
                order=args.order,
            )
            result["label"] = args.label
            result["unit"] = args.unit
        else:
            if args.candidate is not None:
                raise ValueError("--candidate 仅能与 --control 配合使用")
            if args.baseline:
                values, label, unit = from_baseline(args.baseline)
                eff_threshold = (
                    threshold_from_baseline(args.baseline, default=5.0)
                    if args.threshold is None else args.threshold
                )
            else:
                values, label, unit = args.values, args.label, args.unit
                eff_threshold = 5.0 if args.threshold is None else args.threshold
            result = compute(values, eff_threshold)
            result["label"] = label
            result["unit"] = unit
            result["all_valid"] = result["valid"]
    except Exception as exc:  # noqa: BLE001
        print(f"[baseline_stats] ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
    return 0 if result["all_valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
