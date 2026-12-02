#!/usr/bin/env python3
"""校验无打点基线并计算平均值与抖动。

口径（与 docs/artifact-contracts.md 一致）：
  - 推理：1 次 warmup + 3 次测量，3 个 e2e_ms 取平均值作为基线；
  - 训练：1 个 20-step 任务，前 10 步 warmup，后 10 步逐 step 取平均值作为 s/step 基线；
  - 抖动 = (max - min) / mean * 100%，超过阈值（默认 10%）时基线无效。

用法:
    # 直接给测量值（推理通常是 3 个 e2e ms；训练是 10 个 step 秒数）
    python baseline_stats.py --values 1234.5 1240.2 1228.7 --label e2e_ms

    # 从 baseline.json 读取
    python baseline_stats.py --baseline perf_reports/20260101/baseline.json

    # 自定义阈值并写 JSON
    python baseline_stats.py --values 2.64 2.66 2.63 --threshold 10 --json-out stats.json

退出码: 0=有效, 1=无效/输入错误。
"""
import argparse
import json
import statistics
import sys


def compute(values, threshold):
    if not values:
        raise ValueError("至少需要 1 个测量值")
    mean = statistics.fmean(values)
    jitter = ((max(values) - min(values)) / mean * 100.0) if mean else float("inf")
    return {
        "values": values,
        "count": len(values),
        "mean": mean,
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "jitter_pct": round(jitter, 3),
        "threshold_pct": threshold,
        "valid": jitter <= threshold,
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


def main():
    parser = argparse.ArgumentParser(description="无打点基线平均值与抖动校验")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--values", nargs="+", type=float,
                        help="测量值（推理 3 个 e2e ms；训练 10 个 step 秒数）")
    source.add_argument("--baseline", help="baseline.json 路径")
    parser.add_argument("--label", default="metric", help="指标名，默认 metric")
    parser.add_argument("--threshold", type=float, default=10.0, help="抖动阈值%%，默认 10")
    parser.add_argument("--json-out", default=None, help="结果写入 JSON 文件")
    args = parser.parse_args()

    try:
        if args.baseline:
            values, label, unit = from_baseline(args.baseline)
        else:
            values, label, unit = args.values, args.label, ""
        result = compute(values, args.threshold)
        result["label"] = label
        result["unit"] = unit
        result["all_valid"] = result["valid"]
    except Exception as exc:  # noqa: BLE001
        print(f"[baseline_stats] ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
    return 0 if result["all_valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
