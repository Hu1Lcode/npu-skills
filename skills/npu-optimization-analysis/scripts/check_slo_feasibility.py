#!/usr/bin/env python3
"""校验 P3 SLO 可行性产物：slo_feasibility.json + slo_feasibility.md。

用法:
    python check_slo_feasibility.py --out-dir <out_dir> [--json <check.json>]

退出码: 0=通过, 1=有错误。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

VERDICTS = {"feasible", "marginal", "infeasible", "undetermined", "best_effort"}
T_HW_STATUSES = {"measured", "estimated", "undetermined"}
CONFIDENCES = {"high", "medium", "low"}
METRIC_UNIT = {"e2e_ms": "ms", "s_per_step": "s"}
REQUIRED_JSON = {
    "schema_version", "mode", "analysis_scope", "profile_scope", "slo",
    "baseline", "profile", "components", "bounds", "verdict",
    "assumptions", "unresolved",
}
REQUIRED_VERDICT = {
    "state", "required_speedup", "speedup_ceiling", "limiting_resource",
    "limiting_stage", "confidence", "reasons",
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_payload(payload):
    errors = []
    if not isinstance(payload, dict):
        return ["slo_feasibility.json 顶层必须是对象"]
    missing = REQUIRED_JSON - set(payload)
    if missing:
        errors.append(f"slo_feasibility.json 缺少字段: {sorted(missing)}")
    mode = payload.get("mode")
    if mode not in ("inference", "training"):
        errors.append(f"mode 非法: {mode!r}")
    if payload.get("analysis_scope") not in ("slo", "both"):
        errors.append(f"analysis_scope 非法: {payload.get('analysis_scope')!r}")
    if payload.get("profile_scope") not in ("single_rank", "multi_rank"):
        errors.append(f"profile_scope 非法: {payload.get('profile_scope')!r}")

    slo = payload.get("slo") if isinstance(payload.get("slo"), dict) else {}
    baseline = payload.get("baseline") if isinstance(payload.get("baseline"), dict) else {}
    verdict_pre = payload.get("verdict") if isinstance(payload.get("verdict"), dict) else {}
    is_best_effort = (
        slo.get("mode") == "best_effort"
        or (verdict_pre.get("state") == "best_effort" and slo.get("target_value") is None)
    )
    expected_metric = "e2e_ms" if mode == "inference" else "s_per_step"
    if slo.get("metric") != expected_metric:
        errors.append(f"slo.metric 应为 {expected_metric!r}，实际 {slo.get('metric')!r}")
    if is_best_effort:
        if slo.get("target_value") is not None:
            errors.append("best_effort 模式下 slo.target_value 必须为 null")
    else:
        if slo.get("comparison") != "<=":
            errors.append("slo.comparison 必须为 '<='（只接受绝对时间 SLO）")
        if not number(slo.get("target_value")) or slo.get("target_value") <= 0:
            errors.append("slo.target_value 必须是正数")
    if slo.get("unit") != METRIC_UNIT.get(expected_metric):
        errors.append(f"slo.unit 应为 {METRIC_UNIT.get(expected_metric)!r}，实际 {slo.get('unit')!r}")
    if not number(baseline.get("value")) or baseline.get("value") <= 0:
        errors.append("baseline.value 必须是正数")
    if baseline.get("source") != "baseline.json":
        errors.append("baseline.source 应为 'baseline.json'")
    if baseline.get("protocol") != "p2_baseline":
        errors.append("baseline.protocol 应为 'p2_baseline'")

    profile = payload.get("profile") if isinstance(payload.get("profile"), dict) else {}
    if not isinstance(profile.get("source_files"), list) or not profile.get("source_files"):
        errors.append("profile.source_files 必须是非空数组")
    components = payload.get("components") if isinstance(payload.get("components"), dict) else {}
    for key in ("computing_ms", "communication_ms", "free_ms"):
        if key not in components:
            errors.append(f"components 缺少 {key}")
        elif components[key] is not None and (not number(components[key]) or components[key] < 0):
            errors.append(f"components.{key} 必须是非负数或 null")

    bounds = payload.get("bounds") if isinstance(payload.get("bounds"), dict) else {}
    t_emp = bounds.get("T_emp") if isinstance(bounds.get("T_emp"), dict) else {}
    if not number(t_emp.get("value_ms")) or t_emp.get("value_ms") <= 0:
        errors.append("bounds.T_emp.value_ms 必须是正数（缺失时 P3 应阻断）")
    if t_emp.get("method") not in ("computing_plus_communication", "kernel_total"):
        errors.append(f"bounds.T_emp.method 非法: {t_emp.get('method')!r}")
    elif mode == "training" and t_emp.get("method") == "kernel_total":
        errors.append("训练模式禁止 bounds.T_emp.method='kernel_total'（必须由 step_trace_time.csv 按单 step 计算）")
    if t_emp.get("confidence") not in CONFIDENCES:
        errors.append(f"bounds.T_emp.confidence 非法: {t_emp.get('confidence')!r}")

    t_hw = bounds.get("T_hw") if isinstance(bounds.get("T_hw"), dict) else {}
    status = t_hw.get("status")
    if status not in T_HW_STATUSES:
        errors.append(f"bounds.T_hw.status 非法: {status!r}")
    if status == "undetermined":
        if t_hw.get("value_ms") is not None:
            errors.append("bounds.T_hw.status=undetermined 时 value_ms 必须为 null")
    elif not number(t_hw.get("value_ms")) or t_hw.get("value_ms") <= 0:
        errors.append("bounds.T_hw.value_ms 必须是正数")
    if status == "estimated" and t_hw.get("method") not in ("roofline", "piecewise_roofline", "utilization_normalized"):
        errors.append(f"bounds.T_hw.method 非法: {t_hw.get('method')!r}")
    if status == "measured" and t_hw.get("method") not in ("roofline", "piecewise_roofline"):
        errors.append("bounds.T_hw.status=measured 时 method 应为 roofline")
    if t_hw.get("confidence") not in CONFIDENCES:
        errors.append(f"bounds.T_hw.confidence 非法: {t_hw.get('confidence')!r}")

    if payload.get("schema_version") == "2.0":
        for key in ("hardware", "stage_bounds", "roofline_diagnosis"):
            if key not in payload:
                errors.append(f"schema_version=2.0 缺少字段: {key}")
        if "stage_bounds" in payload and not isinstance(payload.get("stage_bounds"), list):
            errors.append("schema_version=2.0 stage_bounds 必须是数组")
        t_ach = bounds.get("T_hw_achievable")
        if not isinstance(t_ach, dict):
            errors.append("schema_version=2.0 缺少 bounds.T_hw_achievable")
        else:
            if status != "undetermined" and (not number(t_ach.get("value_ms")) or t_ach["value_ms"] <= 0):
                errors.append("schema_version=2.0 当 T_hw 已确定时 bounds.T_hw_achievable.value_ms 必须是正数")
            if number(t_hw.get("value_ms")) and number(t_ach.get("value_ms")):
                if t_ach["value_ms"] + 1e-6 < t_hw["value_ms"]:
                    errors.append(
                        f"bounds.T_hw_achievable ({t_ach['value_ms']}) 不得小于 bounds.T_hw ({t_hw['value_ms']})"
                    )
        hw = payload.get("hardware")
        if isinstance(hw, dict):
            cal = hw.get("calibration")
            if isinstance(cal, dict) and cal.get("hardware_anomaly") is True:
                if not isinstance(cal.get("anomaly_reasons"), list) or not cal.get("anomaly_reasons"):
                    errors.append("hardware.calibration.hardware_anomaly=true 时必须填写 anomaly_reasons")
        diag = payload.get("roofline_diagnosis")
        if isinstance(diag, dict):
            if not isinstance(diag.get("recommended_directions"), list):
                errors.append("roofline_diagnosis.recommended_directions 必须是数组")

    verdict = payload.get("verdict") if isinstance(payload.get("verdict"), dict) else {}
    missing = REQUIRED_VERDICT - set(verdict)
    if missing:
        errors.append(f"verdict 缺少字段: {sorted(missing)}")
    if verdict.get("state") not in VERDICTS:
        errors.append(f"verdict.state 非法: {verdict.get('state')!r}")
    if not isinstance(verdict.get("reasons"), list) or not verdict.get("reasons"):
        errors.append("verdict.reasons 必须是非空数组")
    if verdict.get("confidence") not in CONFIDENCES:
        errors.append(f"verdict.confidence 非法: {verdict.get('confidence')!r}")

    # Verdict consistency, only when the numeric inputs are available.
    if is_best_effort:
        if verdict.get("state") != "best_effort":
            errors.append(f"best_effort 模式下 verdict.state 必须为 'best_effort'，实际 {verdict.get('state')!r}")
        if verdict.get("required_speedup") is not None:
            errors.append("best_effort 模式下 verdict.required_speedup 必须为 null")
    target_value = slo.get("target_value")
    target_ms = target_value * 1000.0 if expected_metric == "s_per_step" and number(target_value) else target_value
    t_emp_value = t_emp.get("value_ms")
    t_hw_value = t_hw.get("value_ms")
    if (not is_best_effort) and number(target_ms) and number(t_emp_value):
        expected = None
        if target_ms >= t_emp_value:
            expected = "feasible"
        elif number(t_hw_value):
            expected = "infeasible" if target_ms < t_hw_value else "marginal"
        else:
            expected = "undetermined"
        if verdict.get("state") != expected:
            errors.append(f"verdict.state 与阈值不一致：期望 {expected!r}，实际 {verdict.get('state')!r}")
    return errors


def check_report(path):
    errors = []
    if not os.path.exists(path):
        return [f"缺少文件: {path}"]
    text = open(path, "r", encoding="utf-8").read()
    required = ("## 1.", "## 2.", "## 3.", "## 4.", "T_emp", "T_hw")
    for item in required:
        if item not in text:
            errors.append(f"slo_feasibility.md 缺少关键内容: {item}")
    if not any(tok in text for tok in ("SLO 判定", "Best-Effort", "best_effort")):
        errors.append("slo_feasibility.md 缺少关键内容: SLO 判定 / Best-Effort")
    return errors


def main():
    parser = argparse.ArgumentParser(description="校验 SLO 可行性产物")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    json_path = os.path.join(args.out_dir, "artifacts", "slo_feasibility.json")
    report_path = os.path.join(args.out_dir, "slo_feasibility.md")
    errors = []
    if not os.path.exists(json_path):
        errors.append(f"缺少文件: {json_path}")
    else:
        try:
            errors.extend(check_payload(load_json(json_path)))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"slo_feasibility.json 无法解析: {exc}")
    errors.extend(check_report(report_path))
    payload = {"out_dir": os.path.abspath(args.out_dir), "ok": not errors, "errors": errors}
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
