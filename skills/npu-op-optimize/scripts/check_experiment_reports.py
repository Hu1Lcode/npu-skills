#!/usr/bin/env python3
"""校验 P5 逐项实验报告：artifacts/experiment_reports.json + experiment_reports/<id>.md。

用法:
    python check_experiment_reports.py --out-dir <out_dir> [--json <check.json>]

退出码: 0=通过, 1=有错误。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

STATUSES = {"completed", "failed", "blocked"}
EXPERIMENT_TYPES = {"env_group", "fusion_op", "attention_backend", "code_logic", "invasive"}
ANALYSIS_TRACKS = {"both", "code_logic", "profiling"}
REQUIRED_TOP = {"schema_version", "mode", "optimization_analysis_ref", "reports"}
REQUIRED_REPORT = {
    "id", "status", "experiment_type", "analysis_track", "change_summary",
    "change_scope", "rollback",
}
REQUIRED_PERFORMANCE = {
    "metric", "baseline_value", "candidate_value", "gain_pct", "jitter_pct",
    "jitter_threshold_pct", "repeat_count", "significant",
}
REQUIRED_PRECISION = {"checked", "metric", "threshold", "passed"}
REQUIRED_MARKDOWN = ("## 1.", "## 4. 性能结果", "## 5. 精度结果", "## 7. 结论与建议", "## 8. 回退")


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_top(payload, errors):
    if not isinstance(payload, dict):
        errors.append("experiment_reports.json 顶层必须是对象")
        return []
    missing = REQUIRED_TOP - set(payload)
    if missing:
        errors.append(f"experiment_reports.json 缺少字段: {sorted(missing)}")
    if payload.get("mode") not in ("inference", "training"):
        errors.append(f"mode 非法: {payload.get('mode')!r}")
    if not isinstance(payload.get("optimization_analysis_ref"), str) or not payload.get("optimization_analysis_ref", "").strip():
        errors.append("optimization_analysis_ref 必须是非空字符串")
    reports = payload.get("reports")
    if not isinstance(reports, list):
        errors.append("reports 必须是数组")
        return []
    return reports


def check_report(report, index, errors):
    if not isinstance(report, dict):
        errors.append(f"reports[{index}] 不是对象")
        return None
    missing = REQUIRED_REPORT - set(report)
    if missing:
        errors.append(f"reports[{index}] 缺少字段: {sorted(missing)}")
        return report.get("id")
    report_id = report.get("id")
    if not isinstance(report_id, str) or not report_id.strip():
        errors.append(f"reports[{index}].id 必须是非空字符串")
    status = report.get("status")
    if status not in STATUSES:
        errors.append(f"reports[{index}].status 非法: {status!r}")
    if report.get("experiment_type") not in EXPERIMENT_TYPES:
        errors.append(f"reports[{index}].experiment_type 非法: {report.get('experiment_type')!r}")
    if report.get("analysis_track") not in ANALYSIS_TRACKS:
        errors.append(f"reports[{index}].analysis_track 非法: {report.get('analysis_track')!r}")
    if not isinstance(report.get("change_summary"), str) or not report.get("change_summary", "").strip():
        errors.append(f"reports[{index}].change_summary 不能为空")
    change_scope = report.get("change_scope")
    if not isinstance(change_scope, list) or not change_scope:
        errors.append(f"reports[{index}].change_scope 必须是非空数组")
    if not isinstance(report.get("rollback"), str) or not report.get("rollback", "").strip():
        errors.append(f"reports[{index}].rollback 不能为空")

    if status != "completed":
        if not isinstance(report.get("failure_reason"), str) or not report.get("failure_reason", "").strip():
            errors.append(f"reports[{index}].status={status!r} 时必须写 failure_reason")
        return report_id

    performance = report.get("performance")
    if not isinstance(performance, dict):
        errors.append(f"reports[{index}].performance 必须是对象")
        performance = {}
    missing = REQUIRED_PERFORMANCE - set(performance)
    if missing:
        errors.append(f"reports[{index}].performance 缺少字段: {sorted(missing)}")
    if performance.get("metric") not in ("e2e_ms", "s_per_step"):
        errors.append(f"reports[{index}].performance.metric 非法: {performance.get('metric')!r}")
    for key in ("baseline_value", "candidate_value", "gain_pct", "jitter_pct", "jitter_threshold_pct"):
        if not number(performance.get(key)):
            errors.append(f"reports[{index}].performance.{key} 必须是数值")
    repeat_count = performance.get("repeat_count")
    if not isinstance(repeat_count, int) or isinstance(repeat_count, bool) or repeat_count < 2:
        errors.append(f"reports[{index}].performance.repeat_count 必须是 >=2 的整数")
    if not isinstance(performance.get("significant"), bool):
        errors.append(f"reports[{index}].performance.significant 必须是布尔值")
    jitter = performance.get("jitter_pct")
    threshold = performance.get("jitter_threshold_pct")
    if number(jitter) and number(threshold) and jitter > threshold:
        errors.append(
            f"reports[{index}] 抖动 {jitter}% 超过阈值 {threshold}%：实验无效，需重测"
        )

    precision = report.get("precision")
    if not isinstance(precision, dict):
        errors.append(f"reports[{index}].precision 必须是对象")
        precision = {}
    missing = REQUIRED_PRECISION - set(precision)
    if missing:
        errors.append(f"reports[{index}].precision 缺少字段: {sorted(missing)}")
    if not isinstance(precision.get("checked"), bool):
        errors.append(f"reports[{index}].precision.checked 必须是布尔值")
    if precision.get("metric") != "cosine":
        errors.append(f"reports[{index}].precision.metric 目前只接受 'cosine'")
    if not number(precision.get("threshold")):
        errors.append(f"reports[{index}].precision.threshold 必须是数值")
    if not isinstance(precision.get("passed"), bool):
        errors.append(f"reports[{index}].precision.passed 必须是布尔值")
    if precision.get("checked") is True and precision.get("passed") is not True:
        errors.append(f"reports[{index}] 精度未通过，不得作为 completed 实验固化")

    expectation = report.get("expectation")
    if not isinstance(expectation, dict):
        errors.append(f"reports[{index}].expectation 必须是对象")
        expectation = {}
    for key in ("expected_gain_pct", "met", "reason"):
        if key not in expectation:
            errors.append(f"reports[{index}].expectation 缺少 {key}")
    if expectation.get("met") not in ("yes", "no", "partial", "not_quantified"):
        errors.append(f"reports[{index}].expectation.met 非法: {expectation.get('met')!r}")
    if not isinstance(expectation.get("reason"), str) or not expectation.get("reason", "").strip():
        errors.append(f"reports[{index}].expectation.reason 不能为空")
    expected = expectation.get("expected_gain_pct")
    if expected is not None:
        if not isinstance(expected, list) or len(expected) != 2 or not all(number(item) for item in expected):
            errors.append(f"reports[{index}].expectation.expected_gain_pct 必须是 [下限, 上限] 或 null")
        elif expected[0] > expected[1]:
            errors.append(f"reports[{index}].expectation.expected_gain_pct 下限不能大于上限")
    return report_id


def check_markdown(out_dir, report_id, errors):
    path = os.path.join(out_dir, "experiment_reports", f"{report_id}.md")
    if not os.path.exists(path):
        errors.append(f"缺少文件: {path}")
        return
    text = open(path, "r", encoding="utf-8").read()
    for token in REQUIRED_MARKDOWN:
        if token not in text:
            errors.append(f"experiment_reports/{report_id}.md 缺少关键内容: {token}")


def check_payload(payload, out_dir):
    errors = []
    reports = check_top(payload, errors)
    seen = set()
    report_ids = []
    for index, report in enumerate(reports, 1):
        report_id = check_report(report, index, errors)
        if isinstance(report_id, str) and report_id.strip():
            if report_id in seen:
                errors.append(f"reports 重复 id: {report_id}")
            seen.add(report_id)
            report_ids.append(report_id)
    analysis_path = os.path.join(out_dir, "artifacts", "optimization_analysis.json")
    analysis_ids = None
    if os.path.exists(analysis_path):
        try:
            analysis = load_json(analysis_path)
            analysis_ids = {
                item.get("id") for item in analysis.get("items", [])
                if isinstance(item, dict) and isinstance(item.get("id"), str)
            }
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"无法读取 optimization_analysis.json 做覆盖校验: {exc}")
    if analysis_ids is not None:
        missing = sorted(analysis_ids - set(report_ids))
        unknown = sorted(set(report_ids) - analysis_ids)
        if missing:
            errors.append(f"以下优化点缺少实验报告: {missing}")
        if unknown:
            errors.append(f"以下实验报告找不到对应优化点: {unknown}")
    for report_id in report_ids:
        check_markdown(out_dir, report_id, errors)
    return errors


def main():
    parser = argparse.ArgumentParser(description="校验 P5 逐项实验报告")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    path = os.path.join(args.out_dir, "artifacts", "experiment_reports.json")
    errors = []
    if not os.path.exists(path):
        errors.append(f"缺少文件: {path}")
    else:
        try:
            errors.extend(check_payload(load_json(path), args.out_dir))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"experiment_reports.json 无法解析: {exc}")
    payload = {"out_dir": os.path.abspath(args.out_dir), "ok": not errors, "errors": errors}
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
