#!/usr/bin/env python3
"""DiT 训练语义不变量校验：防止通过改变有效 batch size / 跳过更新 / 降精度来伪造加速。

用法:
    python check_training_invariants.py --baseline base_train.json --candidate cand_train.json \
        [--max-loss-rel-diff-pct 5.0] [--json out.json]

退出码: 0=全部不变量通过, 1=存在违背或输入错误。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} 顶层必须是 JSON 对象")
    return data


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_finite(value) -> bool:
    return _is_number(value) and math.isfinite(float(value))


def compute_global_batch_size(data: dict):
    if _is_number(data.get("global_batch_size")):
        return int(data["global_batch_size"])
    mbs = data.get("micro_batch_size")
    ga = data.get("grad_accum_steps", 1)
    dp = data.get("dp_world_size", 1)
    if _is_number(mbs) and _is_number(ga) and _is_number(dp):
        return int(mbs) * int(ga) * int(dp)
    return None


def check_invariants(baseline: dict, candidate: dict, max_loss_rel_diff_pct: float = 5.0) -> dict:
    checks = []
    errors = []

    def record(name: str, passed: bool, detail: str):
        checks.append({"name": name, "passed": passed, "detail": detail})
        if not passed:
            errors.append(f"{name}: {detail}")

    base_gbs = compute_global_batch_size(baseline)
    cand_gbs = compute_global_batch_size(candidate)
    if base_gbs is not None and cand_gbs is not None:
        record("global_batch_size", base_gbs == cand_gbs, f"baseline={base_gbs}, candidate={cand_gbs}")

    for key in ("optimizer_steps", "effective_steps"):
        if key in baseline and key in candidate:
            record(key, baseline[key] == candidate[key], f"baseline={baseline[key]}, candidate={candidate[key]}")

    for key in ("dtype", "amp_enabled"):
        if key in baseline and key in candidate:
            record(key, baseline[key] == candidate[key], f"baseline={baseline[key]!r}, candidate={candidate[key]!r}")

    if "loss" in candidate:
        cand_loss = candidate["loss"]
        if not _is_finite(cand_loss):
            record("loss_finite", False, f"candidate loss 非有限值: {cand_loss!r}")
        else:
            record("loss_finite", True, f"candidate loss={cand_loss}")
            if "loss" in baseline and _is_finite(baseline["loss"]):
                base_loss = float(baseline["loss"])
                denom = max(abs(base_loss), 1e-12)
                rel_diff_pct = abs(float(cand_loss) - base_loss) / denom * 100.0
                record(
                    "loss_rel_diff_pct",
                    rel_diff_pct <= max_loss_rel_diff_pct,
                    f"baseline={base_loss}, candidate={cand_loss}, rel_diff_pct={rel_diff_pct:.3f}% (limit={max_loss_rel_diff_pct}%)",
                )
    elif "loss" in baseline:
        record("loss_finite", False, "candidate 缺少 loss 字段")

    if "grad_norm" in candidate:
        gn = candidate["grad_norm"]
        if not _is_finite(gn):
            record("grad_norm_finite", False, f"candidate grad_norm 非有限值: {gn!r}")
        else:
            record("grad_norm_finite", True, f"candidate grad_norm={gn}")

    return {"ok": not errors, "checks": checks, "errors": errors}


def main():
    parser = argparse.ArgumentParser(description="DiT 训练语义不变量校验")
    parser.add_argument("--baseline", required=True, help="基线训练摘要 JSON")
    parser.add_argument("--candidate", required=True, help="候选训练摘要 JSON")
    parser.add_argument("--max-loss-rel-diff-pct", type=float, default=5.0,
                        help="允许的最大 loss 相对偏差%%，默认 5.0")
    parser.add_argument("--json", default=None, help="输出 JSON 文件路径")
    args = parser.parse_args()

    try:
        baseline = load_json(args.baseline)
        candidate = load_json(args.candidate)
        result = check_invariants(baseline, candidate, args.max_loss_rel_diff_pct)
    except Exception as exc:  # noqa: BLE001
        payload = {"ok": False, "checks": [], "errors": [str(exc)]}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 1

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
