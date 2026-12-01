#!/usr/bin/env python3
"""按阶段校验 `<out_dir>` 产物齐全性与关键字段合法性。

用法:
    python validate_artifacts.py --out-dir perf_reports/20260101 --stage P0
    python validate_artifacts.py --out-dir perf_reports/20260101 --stage P7.5
    python validate_artifacts.py --out-dir perf_reports/20260101 --stage all --json artifacts/validation.json

退出码: 0=通过, 1=有错误。`--strict` 会把 warning 也视为失败。
"""
import argparse
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sop_state import PHASES, validate_state  # noqa: E402

VERIFICATION_STATUSES = {"verified", "mechanism_verified", "time_only", "failed"}
BASELINE_MODES = {"inference", "training"}
CANDIDATE_CATEGORIES = {"non_invasive", "invasive_pending_decision"}
INTRUSION_LEVELS = {"none", "low", "medium", "high"}
FINAL_SUMMARY_REQUIRED = {
    "schema_version", "model", "mode", "baseline", "final",
    "precision", "p7_5", "patches", "conclusion", "generated_at",
}
MANIFEST_REQUIRED = {
    "purpose", "command", "env", "warmup", "profiler_config",
    "versions", "model", "rank", "input_spec", "timestamp",
}
MANIFEST_COMPARE_KEYS = ("profiler_config", "rank", "warmup", "active", "denoise_steps", "input_spec")


def load_json(path, errors, warnings, label):
    if not os.path.exists(path):
        errors.append(f"缺少 {label}: {path}")
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"{label} 无法解析 ({path}): {exc}")
        return None


def require_file(out_dir, relative, errors):
    path = os.path.join(out_dir, relative)
    if not os.path.exists(path):
        errors.append(f"缺少文件: {relative}")


def require_keys(payload, keys, label, errors):
    missing = keys - set(payload or {})
    if missing:
        errors.append(f"{label} 缺少字段: {sorted(missing)}")


def check_baseline(payload, errors, warnings):
    if not isinstance(payload, dict):
        errors.append("baseline.json 顶层必须是对象")
        return
    mode = payload.get("mode", "inference")
    if mode not in BASELINE_MODES:
        errors.append(f"baseline.json mode 非法: {mode!r}")
        return
    runs = payload.get("runs")
    if not isinstance(runs, list) or len(runs) < 3:
        errors.append("baseline.json runs 至少需要 3 项")
        return
    if mode == "inference":
        if "denoise_steps" not in payload:
            errors.append("推理 baseline.json 缺少 denoise_steps")
        for index, run in enumerate(runs, 1):
            if not isinstance(run, dict):
                errors.append(f"baseline.json runs[{index}] 不是对象")
                continue
            if "e2e_ms" not in run:
                errors.append(f"baseline.json runs[{index}] 缺少 e2e_ms")
            if "dit_step_ms_median" not in run and "dit_step_ms" not in run:
                errors.append(f"baseline.json runs[{index}] 缺少 dit_step_ms_median（或别名 dit_step_ms）")
    else:
        for index, run in enumerate(runs, 1):
            if not isinstance(run, dict):
                errors.append(f"baseline.json runs[{index}] 不是对象")
                continue
            for key in ("s_per_step", "p50_s_per_step", "p99_s_per_step", "samples_per_s"):
                if key not in run:
                    errors.append(f"baseline.json runs[{index}] 缺少 {key}")
    # 抖动提示：有 baseline_stats 时以脚本结果为准，否则仅提示。
    values = []
    key = "e2e_ms" if mode == "inference" else "s_per_step"
    for run in runs:
        try:
            values.append(float(run[key]))
        except (KeyError, TypeError, ValueError):
            pass
    if len(values) >= 3:
        median = statistics.median(values)
        jitter = ((max(values) - min(values)) / median * 100.0) if median else float("inf")
        if jitter > 10.0:
            warnings.append(f"baseline {key} 抖动 {jitter:.2f}% > 10%，需检查 baseline_stats 是否判定无效")


def check_manifest(path, purpose, errors):
    payload = load_json(path, errors, [], os.path.basename(path))
    if not isinstance(payload, dict):
        return None
    require_keys(payload, MANIFEST_REQUIRED, os.path.basename(path), errors)
    if payload.get("purpose") != purpose:
        errors.append(f"{path} purpose 应为 {purpose!r}，实际 {payload.get('purpose')!r}")
    if "active" not in payload and "active_steps" not in payload:
        errors.append(f"{path} 缺少 active（或 active_steps）")
    if "denoise_steps" not in payload and "active" not in payload and "active_steps" not in payload:
        errors.append(f"{path} 缺少 active/denoise_steps")
    return payload


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def check_manifest_equality(baseline, final, errors):
    for key in MANIFEST_COMPARE_KEYS:
        left = baseline.get(key, baseline.get("active_steps") if key == "active" else None)
        right = final.get(key, final.get("active_steps") if key == "active" else None)
        if left is None and right is None:
            continue
        if canonical(left) != canonical(right):
            errors.append(f"baseline/final manifest 不同口径: {key}: {left!r} != {right!r}")


def check_optimization_verification(path, errors):
    if not os.path.exists(path):
        errors.append("缺少 optimization_verification.md")
        return {}
    status_col = None
    counts = {}
    rows = 0
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line.startswith("|") or not line.endswith("|"):
                continue
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if status_col is None:
                if "状态" in cells:
                    status_col = cells.index("状态")
                continue
            if not cells or all(set(cell) <= {"-", ":", " "} for cell in cells):
                continue
            if status_col >= len(cells):
                continue
            status = cells[status_col]
            if status not in VERIFICATION_STATUSES:
                errors.append(f"optimization_verification.md 非法状态: {status!r}")
                continue
            rows += 1
            counts[status] = counts.get(status, 0) + 1
            if status == "failed":
                errors.append("optimization_verification.md 存在 failed 项，P8 前必须回查/回滚")
            if status == "time_only" and not any(
                word in " ".join(cells).lower() for word in ("p7", "result.json", "成对", "paired")
            ):
                errors.append("optimization_verification.md 的 time_only 项缺少 P7 同卡成对性能证据")
    if status_col is None:
        errors.append("optimization_verification.md 找不到「状态」表头")
    elif rows == 0:
        errors.append("optimization_verification.md 没有有效优化点行")
    return counts


def check_candidates(path, errors):
    payload = load_json(path, errors, [], "optimization_candidates.json")
    if not isinstance(payload, dict):
        return
    require_keys(payload, {"mode", "items"}, "optimization_candidates.json", errors)
    if payload.get("mode") not in BASELINE_MODES:
        errors.append(f"optimization_candidates.json mode 非法: {payload.get('mode')!r}")
    items = payload.get("items")
    if not isinstance(items, list):
        errors.append("optimization_candidates.json items 必须是数组")
        return
    seen_ids = set()
    ranks = set()
    for index, item in enumerate(items, 1):
        if not isinstance(item, dict):
            errors.append(f"optimization_candidates.json items[{index}] 不是对象")
            continue
        required = {"id", "category", "priority_rank", "name", "why", "change",
                    "expected_gain", "expected_gain_basis", "change_scope", "rollback"}
        require_keys(item, required, f"optimization_candidates.json items[{index}]", errors)
        if item.get("category") not in CANDIDATE_CATEGORIES:
            errors.append(f"候选 {item.get('id')} category 非法: {item.get('category')!r}")
        if item.get("intrusion") not in INTRUSION_LEVELS:
            errors.append(f"候选 {item.get('id')} intrusion 非法: {item.get('intrusion')!r}")
        if item.get("id") in seen_ids:
            errors.append(f"optimization_candidates.json 重复 id: {item.get('id')}")
        seen_ids.add(item.get("id"))
        rank = item.get("priority_rank")
        if rank in ranks:
            errors.append(f"optimization_candidates.json 重复 priority_rank: {rank}")
        ranks.add(rank)
        if item.get("category") == "non_invasive" and not isinstance(item.get("experiment_spec"), dict):
            errors.append(f"非侵入候选 {item.get('id')} 缺少 experiment_spec")


def check_final_summary(payload, errors):
    if not isinstance(payload, dict):
        errors.append("final_summary.json 顶层必须是对象")
        return
    require_keys(payload, FINAL_SUMMARY_REQUIRED, "final_summary.json", errors)
    for key in ("baseline", "final", "precision", "p7_5"):
        if key in payload and not isinstance(payload[key], dict):
            errors.append(f"final_summary.json {key} 必须是对象")
    if not isinstance(payload.get("patches"), list):
        errors.append("final_summary.json patches 必须是数组")


def check_report(path, errors):
    if not os.path.exists(path):
        errors.append("缺少 final_report.md")
        return
    text = open(path, "r", encoding="utf-8").read()
    sections = re.findall(r"^##\s*([1-8])\.", text, flags=re.MULTILINE)
    if len(sections) != 8:
        errors.append(f"final_report.md 必须包含 1–8 共 8 节，实际找到 {sections}")
    for required in ("P7.5", "优化后 vs 基线"):
        if required not in text:
            errors.append(f"final_report.md 缺少关键内容: {required}")


def check_stage(out_dir, stage, errors, warnings):
    if stage == "P0":
        for relative in ("agent/plan.md", "agent/state.json", "artifacts/env_info.json",
                         "artifacts/model_info.json", "env_intake_report.md"):
            require_file(out_dir, relative, errors)
        state = load_json(os.path.join(out_dir, "agent/state.json"), errors, warnings, "state.json")
        if isinstance(state, dict):
            errors.extend(validate_state(state))
        model = load_json(os.path.join(out_dir, "artifacts/model_info.json"), errors, warnings, "model_info.json")
        if isinstance(model, dict):
            require_keys(model, {"model_name", "model_type", "framework", "structure",
                                 "dtype", "input_spec", "parallel_strategy", "code_version"},
                         "model_info.json", errors)
    elif stage == "P1":
        require_file(out_dir, "pipeline_breakdown.md", errors)
    elif stage == "P2":
        for relative in ("baseline.json", "baseline_report.md", "artifacts/probes.patch",
                         "artifacts/baseline_stats.json"):
            require_file(out_dir, relative, errors)
        baseline = load_json(os.path.join(out_dir, "baseline.json"), errors, warnings, "baseline.json")
        check_baseline(baseline, errors, warnings)
        stats = load_json(os.path.join(out_dir, "artifacts/baseline_stats.json"), errors, warnings, "baseline_stats.json")
        if isinstance(stats, dict) and stats.get("all_valid") is False:
            errors.append("baseline_stats.json all_valid=false：基线抖动超阈值")
        if os.path.exists(os.path.join(out_dir, "prof/baseline/manifest.json")):
            check_manifest(os.path.join(out_dir, "prof/baseline/manifest.json"), "baseline", errors)
        else:
            warnings.append("缺少 prof/baseline/manifest.json（SOP P2 应采集；单点子流程可忽略）")
    elif stage == "P3":
        require_file(out_dir, "artifacts/env.applied.sh", errors)
        if os.path.exists(os.path.join(out_dir, "artifacts/fusion_ops.json")):
            fusion = load_json(os.path.join(out_dir, "artifacts/fusion_ops.json"), errors, warnings, "fusion_ops.json")
            if not isinstance(fusion, (dict, list)):
                errors.append("fusion_ops.json 必须是对象或数组")
        else:
            warnings.append("缺少 artifacts/fusion_ops.json（如未做融合算子扫描可忽略）")
    elif stage == "P4":
        require_file(out_dir, "profiling_analysis.md", errors)
    elif stage == "P5":
        for relative in ("optimization_ledger.md", "artifacts/optimization_candidates.json"):
            require_file(out_dir, relative, errors)
        check_candidates(os.path.join(out_dir, "artifacts/optimization_candidates.json"), errors)
        if not os.path.exists(os.path.join(out_dir, "artifacts/env.applied.sh")):
            warnings.append("缺少 artifacts/env.applied.sh（P5 若有环境变量优化点应产出）")
    elif stage == "P7":
        require_file(out_dir, "stack_verification.md", errors)
        require_file(out_dir, "patches/stack_verify.json", errors)
        stack = load_json(os.path.join(out_dir, "patches/stack_verify.json"), errors, warnings, "stack_verify.json")
        if isinstance(stack, dict):
            require_keys(stack, {"repo", "base", "patches", "command", "command_returncode", "ok"},
                         "stack_verify.json", errors)
            if stack.get("ok") is not True:
                errors.append("stack_verify.json ok != true：patch 栈未通过验证")
            for item in stack.get("patches", []):
                if isinstance(item, dict) and item.get("applied") is not True:
                    errors.append(f"patch 未应用: {item.get('patch')}")
        precision = os.path.join(out_dir, "artifacts/precision/precision_report.json")
        if os.path.exists(precision):
            payload = load_json(precision, errors, warnings, "precision_report.json")
            if isinstance(payload, dict):
                require_keys(payload, {"cosine", "pass"}, "precision_report.json", errors)
                if payload.get("pass") is not True:
                    errors.append("precision_report.json pass != true")
        else:
            warnings.append("缺少 artifacts/precision/precision_report.json")
    elif stage == "P7.5":
        baseline_manifest_path = os.path.join(out_dir, "prof/baseline/manifest.json")
        final_manifest_path = os.path.join(out_dir, "prof/final/manifest.json")
        baseline_manifest = check_manifest(baseline_manifest_path, "baseline", errors)
        final_manifest = check_manifest(final_manifest_path, "final", errors)
        if isinstance(baseline_manifest, dict) and isinstance(final_manifest, dict):
            check_manifest_equality(baseline_manifest, final_manifest, errors)
        for relative in ("final_profiling_analysis.md", "artifacts/profile_compare.json",
                         "optimization_verification.md"):
            require_file(out_dir, relative, errors)
        compare = load_json(os.path.join(out_dir, "artifacts/profile_compare.json"), errors,
                            warnings, "profile_compare.json")
        if isinstance(compare, dict):
            require_keys(compare, {"baseline", "final", "delta", "task_type_share_pct",
                                   "new_top_kernels", "missing_top_kernels",
                                   "new_top_ops", "missing_top_ops"},
                         "profile_compare.json", errors)
        counts = check_optimization_verification(os.path.join(out_dir, "optimization_verification.md"), errors)
        if counts.get("failed"):
            warnings.append(f"optimization_verification.md failed 项数={counts['failed']}（已阻断）")
    elif stage == "P8":
        require_file(out_dir, "final_report.md", errors)
        check_report(os.path.join(out_dir, "final_report.md"), errors)
        for relative in ("final_summary.json", "patches/index.json", "patches/all.patch"):
            require_file(out_dir, relative, errors)
        summary = load_json(os.path.join(out_dir, "final_summary.json"), errors, warnings, "final_summary.json")
        check_final_summary(summary, errors)
        index = load_json(os.path.join(out_dir, "patches/index.json"), errors, warnings, "patches/index.json")
        if isinstance(index, list):
            for item in index:
                if isinstance(item, dict):
                    require_keys(item, {"number", "commit", "subject", "patch"},
                                 "patches/index.json item", errors)
        else:
            errors.append("patches/index.json 必须是数组")


def main():
    parser = argparse.ArgumentParser(description="按阶段校验 SOP 产物")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--stage", choices=PHASES + ["all"], default="all")
    parser.add_argument("--json", default=None, help="结果写入 JSON")
    parser.add_argument("--strict", action="store_true", help="warning 也视为失败")
    args = parser.parse_args()

    stages = PHASES if args.stage == "all" else [args.stage]
    errors = []
    warnings = []
    for stage in stages:
        check_stage(args.out_dir, stage, errors, warnings)
    ok = not errors and (not args.strict or not warnings)
    report = {
        "out_dir": os.path.abspath(args.out_dir),
        "stage": args.stage,
        "ok": ok,
        "errors": errors,
        "warnings": warnings,
    }
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
