#!/usr/bin/env python3
"""多 Shape / 动态分辨率泛化冒烟门禁（防 ACLGraph 重编译、OOM 与精度掉点）。

输入 JSON 示例:
{
  "runs": [
    {
      "shape": "1024x1024x1",
      "is_primary": true,
      "oom": false,
      "precision_passed": true,
      "baseline_ms": 1200.0,
      "first_run_ms": 1220.0,
      "steady_ms": 1000.0,
      "recompile_count": 0
    }
  ]
}

退出码: 0=全部通过, 1=存在失败项, 2=输入错误。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any


def evaluate_runs(
    payload: dict[str, Any],
    *,
    max_recompile_ratio: float = 1.5,
    max_regression_pct: float = 10.0,
) -> dict[str, Any]:
    runs = payload.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("输入 JSON 必须包含非空 runs 数组")

    results: list[dict[str, Any]] = []
    failed_count = 0

    for idx, run in enumerate(runs, 1):
        if not isinstance(run, dict):
            raise ValueError(f"runs[{idx}] 必须是对象")
        shape = str(run.get("shape") or f"shape_{idx}")
        issues: list[str] = []

        if run.get("oom") is True:
            issues.append("OOM")
        if run.get("precision_passed") is False:
            issues.append("precision_failed")

        recompile_count = int(run.get("recompile_count") or 0)
        if recompile_count > 0:
            issues.append(f"recompile_count={recompile_count} > 0")

        first_ms = run.get("first_run_ms")
        steady_ms = run.get("steady_ms")
        recompile_ratio = None
        if isinstance(first_ms, (int, float)) and isinstance(steady_ms, (int, float)) and steady_ms > 0:
            recompile_ratio = round(float(first_ms) / float(steady_ms), 4)
            if recompile_ratio > max_recompile_ratio:
                issues.append(
                    f"recompile_ratio={recompile_ratio} > {max_recompile_ratio}"
                )

        baseline_ms = run.get("baseline_ms")
        regression_pct = None
        if isinstance(baseline_ms, (int, float)) and isinstance(steady_ms, (int, float)) and baseline_ms > 0:
            regression_pct = round((float(steady_ms) - float(baseline_ms)) / float(baseline_ms) * 100.0, 2)
            if regression_pct > max_regression_pct:
                issues.append(
                    f"latency_regression={regression_pct}% > {max_regression_pct}%"
                )

        passed = not issues
        if not passed:
            failed_count += 1
        results.append({
            "shape": shape,
            "is_primary": bool(run.get("is_primary", False)),
            "passed": passed,
            "recompile_count": recompile_count,
            "recompile_ratio": recompile_ratio,
            "regression_pct": regression_pct,
            "issues": issues,
        })

    return {
        "schema_version": "1.0",
        "ok": failed_count == 0,
        "total_shapes": len(results),
        "passed_shapes": len(results) - failed_count,
        "failed_shapes": failed_count,
        "thresholds": {
            "max_recompile_ratio": max_recompile_ratio,
            "max_regression_pct": max_regression_pct,
        },
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="多 Shape / 动态分辨率泛化冒烟门禁")
    parser.add_argument("--input", required=True, help="多 shape 冒烟运行结果 JSON")
    parser.add_argument("--out", default=None, help="输出校验报告 JSON 路径")
    parser.add_argument("--max-recompile-ratio", type=float, default=1.5)
    parser.add_argument("--max-regression-pct", type=float, default=10.0)
    args = parser.parse_args()

    try:
        with open(args.input, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        report = evaluate_runs(
            payload,
            max_recompile_ratio=args.max_recompile_ratio,
            max_regression_pct=args.max_regression_pct,
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
