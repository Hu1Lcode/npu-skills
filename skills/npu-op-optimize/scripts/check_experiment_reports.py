#!/usr/bin/env python3
"""校验 P5 逐项实验报告：artifacts/experiment_reports.json + experiment_reports/<id>.md。

用法:
    python check_experiment_reports.py --out-dir <out_dir> [--json <check.json>]

退出码: 0=通过, 1=有错误。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

_PLACEHOLDER_PATHS = {"none", "null", "n/a", "na", "todo", "tbd", "-"}
_SAFE_REPORT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")

STATUSES = {"completed", "failed", "blocked", "inconclusive"}
EXPERIMENT_TYPES = {"env_group", "fusion_op", "attention_backend", "code_logic", "invasive"}
ANALYSIS_TRACKS = {"both", "code_logic", "profiling"}
EXPERT_ROLES = {"cpu_host", "npu_compute", "comm_parallel", "memory_graph"}
EDIT_LAYERS = {0, 1, 2, 3, 4}
REQUIRED_TOP = {"schema_version", "mode", "optimization_analysis_ref", "reports"}
REQUIRED_REPORT = {
    "id", "status", "experiment_type", "analysis_track", "change_summary",
    "change_scope", "rollback",
}
REQUIRED_EXECUTION = {"phase", "device", "worktree", "cards_before", "cards_after"}
REQUIRED_DEVICE = {"npu_id", "ascend_rt_visible_devices", "exclusive"}
REQUIRED_PERFORMANCE = {
    "metric", "baseline_value", "candidate_value", "gain_pct", "jitter_pct",
    "jitter_threshold_pct", "repeat_count", "significant",
}
REQUIRED_PRECISION = {"checked", "metric", "threshold", "passed"}
REQUIRED_P6_GATE = {"passed", "precision_passed", "other_impacts", "notes"}
REQUIRED_MARKDOWN = (
    "## 1.", "## 4. 性能结果", "## 5. 精度结果", "## 6. P6 安全实施红线",
    "## 8. 结论与建议", "## 9. 回退",
)


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def check_execution(report, index, out_dir, errors):
    execution = report.get("execution")
    if not isinstance(execution, dict):
        errors.append(f"reports[{index}].execution 必须是对象（记录独占卡与 worktree）")
        return
    missing = REQUIRED_EXECUTION - set(execution)
    if missing:
        errors.append(f"reports[{index}].execution 缺少字段: {sorted(missing)}")
    if execution.get("phase") not in ("screening", "stacking"):
        errors.append(f"reports[{index}].execution.phase 非法: {execution.get('phase')!r}")
    device = execution.get("device")
    if not isinstance(device, dict):
        errors.append(f"reports[{index}].execution.device 必须是对象")
    else:
        missing = REQUIRED_DEVICE - set(device)
        if missing:
            errors.append(f"reports[{index}].execution.device 缺少字段: {sorted(missing)}")
        npu_id = device.get("npu_id")
        if not isinstance(npu_id, int) or isinstance(npu_id, bool) or npu_id < 0:
            errors.append(f"reports[{index}].execution.device.npu_id 必须是 >=0 的整数")
        if not isinstance(device.get("ascend_rt_visible_devices"), str) or not device.get("ascend_rt_visible_devices", "").strip():
            errors.append(f"reports[{index}].execution.device.ascend_rt_visible_devices 不能为空")
        if device.get("exclusive") is not True:
            errors.append(f"reports[{index}].execution.device.exclusive 必须为 true：每个实验必须独占一张空闲卡")
    for key in ("worktree", "cards_before", "cards_after"):
        val = execution.get(key)
        if not isinstance(val, str) or not val.strip() or val.strip().lower() in _PLACEHOLDER_PATHS:
            errors.append(f"reports[{index}].execution.{key} 不能为空或占位符")
            continue
        if key in ("cards_before", "cards_after"):
            candidate_path = val if os.path.isabs(val) else os.path.join(out_dir, val)
            if os.path.isfile(candidate_path):
                try:
                    snap = load_json(candidate_path)
                    if not isinstance(snap, dict):
                        errors.append(f"reports[{index}].execution.{key} 必须是有效 JSON 对象: {val}")
                    elif key == "cards_before" and snap.get("all_idle") is False:
                        errors.append(f"reports[{index}].execution.cards_before 显示实验前卡未空闲 (all_idle=false)")
                except (OSError, json.JSONDecodeError) as exc:
                    errors.append(f"reports[{index}].execution.{key} 无法解析 JSON ({val}): {exc}")


def check_p6_gate(report, index, precision, errors):
    gate = report.get("p6_gate")
    if not isinstance(gate, dict):
        errors.append(f"reports[{index}].p6_gate 必须是对象")
        return
    missing = REQUIRED_P6_GATE - set(gate)
    if missing:
        errors.append(f"reports[{index}].p6_gate 缺少字段: {sorted(missing)}")
    if not isinstance(gate.get("passed"), bool):
        errors.append(f"reports[{index}].p6_gate.passed 必须是布尔值")
    if not isinstance(gate.get("precision_passed"), bool):
        errors.append(f"reports[{index}].p6_gate.precision_passed 必须是布尔值")
    if not isinstance(gate.get("notes"), str) or not gate.get("notes", "").strip():
        errors.append(f"reports[{index}].p6_gate.notes 不能为空")

    impacts = gate.get("other_impacts")
    all_impacts_passed = True
    if not isinstance(impacts, list) or not impacts:
        errors.append(f"reports[{index}].p6_gate.other_impacts 必须是非空数组")
        all_impacts_passed = False
    else:
        for impact_index, impact in enumerate(impacts):
            if not isinstance(impact, dict):
                errors.append(f"reports[{index}].p6_gate.other_impacts[{impact_index}] 必须是对象")
                all_impacts_passed = False
                continue
            for key in ("name", "detail"):
                if not isinstance(impact.get(key), str) or not impact.get(key, "").strip():
                    errors.append(
                        f"reports[{index}].p6_gate.other_impacts[{impact_index}].{key} 不能为空"
                    )
            if not isinstance(impact.get("passed"), bool):
                errors.append(f"reports[{index}].p6_gate.other_impacts[{impact_index}].passed 必须是布尔值")
                all_impacts_passed = False
            elif impact.get("passed") is not True:
                all_impacts_passed = False

    precision_passed = precision.get("passed") is True
    if gate.get("precision_passed") is not precision_passed:
        errors.append(
            f"reports[{index}].p6_gate.precision_passed 必须与 reports[{index}].precision.passed 一致"
        )
    expected_passed = precision_passed and all_impacts_passed
    if gate.get("passed") is not expected_passed:
        errors.append(
            f"reports[{index}].p6_gate.passed 必须等于（精度通过 且 其他影响全部通过）"
        )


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


def check_report(report, index, mode, out_dir, errors, warnings):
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
    elif not _SAFE_REPORT_ID_RE.match(report_id.strip()) or ".." in report_id:
        errors.append(f"reports[{index}].id 包含非法路径字符: {report_id!r}")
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

    if "retry_count" in report:
        rc = report.get("retry_count")
        if not isinstance(rc, int) or isinstance(rc, bool) or rc < 0:
            errors.append(f"reports[{index}].retry_count 必须是 >=0 的整数")
    if "tier" in report and report.get("tier") not in ("screen", "full"):
        errors.append(f"reports[{index}].tier 非法: {report.get('tier')!r}（允许 'screen'/'full'）")
    if "paired_stats" in report and not isinstance(report.get("paired_stats"), dict):
        errors.append(f"reports[{index}].paired_stats 必须是对象")
    if "expert_role" in report and report.get("expert_role") not in EXPERT_ROLES:
        errors.append(
            f"reports[{index}].expert_role 非法: {report.get('expert_role')!r}（允许 {sorted(EXPERT_ROLES)}）"
        )
    if "edit_layer" in report:
        el = report.get("edit_layer")
        if not isinstance(el, int) or isinstance(el, bool) or el not in EDIT_LAYERS:
            errors.append(f"reports[{index}].edit_layer 非法: {el!r}（允许 0..4 整数）")
    if "compound_hint" in report and not isinstance(report.get("compound_hint"), str):
        errors.append(f"reports[{index}].compound_hint 必须是字符串")
    if "coupling_detected" in report and not isinstance(report.get("coupling_detected"), bool):
        errors.append(f"reports[{index}].coupling_detected 必须是布尔值")
    if "round" in report:
        rn = report.get("round")
        if not isinstance(rn, int) or isinstance(rn, bool) or not (1 <= rn <= 3):
            errors.append(f"reports[{index}].round 必须是 1..3 的整数: {rn!r}")
    if "unit_gain_pct" in report and not number(report.get("unit_gain_pct")):
        errors.append(f"reports[{index}].unit_gain_pct 必须是数值")
    if "retention_role" in report and report.get("retention_role") not in ("direct_gain", "enabler"):
        errors.append(f"reports[{index}].retention_role 非法: {report.get('retention_role')!r}（允许 direct_gain/enabler）")
    if "enables_item_ids" in report:
        eids = report.get("enables_item_ids")
        if not isinstance(eids, list) or not all(isinstance(x, str) and x.strip() for x in eids):
            errors.append(f"reports[{index}].enables_item_ids 必须是非空字符串数组")
    if "compound_e2e_gain_pct" in report and not number(report.get("compound_e2e_gain_pct")):
        errors.append(f"reports[{index}].compound_e2e_gain_pct 必须是数值")
    if report.get("retention_role") == "enabler":
        eids = report.get("enables_item_ids")
        if not isinstance(eids, list) or not eids:
            errors.append(f"reports[{index}] retention_role='enabler' 必须填写非空 enables_item_ids")

    if status != "completed":
        if status == "inconclusive":
            has_reason = any(
                isinstance(report.get(k), str) and report.get(k, "").strip()
                for k in ("failure_reason", "notes", "recommendation")
            )
            if not has_reason:
                errors.append(f"reports[{index}].status='inconclusive' 时必须写 failure_reason/notes/recommendation")
        elif not isinstance(report.get("failure_reason"), str) or not report.get("failure_reason", "").strip():
            errors.append(f"reports[{index}].status={status!r} 时必须写 failure_reason")
        return report_id

    check_execution(report, index, out_dir, errors)
    execution = report.get("execution") if isinstance(report.get("execution"), dict) else {}
    phase = execution.get("phase") or "screening"

    performance = report.get("performance")
    if not isinstance(performance, dict):
        errors.append(f"reports[{index}].performance 必须是对象")
        performance = {}
    missing = REQUIRED_PERFORMANCE - set(performance)
    if missing:
        errors.append(f"reports[{index}].performance 缺少字段: {sorted(missing)}")
    expected_metric = "e2e_ms" if mode == "inference" else ("s_per_step" if mode == "training" else None)
    if performance.get("metric") not in ("e2e_ms", "s_per_step"):
        errors.append(f"reports[{index}].performance.metric 非法: {performance.get('metric')!r}")
    elif expected_metric and performance.get("metric") != expected_metric:
        errors.append(f"reports[{index}].performance.metric={performance.get('metric')!r} 与顶层 mode={mode!r}（应为 {expected_metric!r}）不一致")
    for key in ("baseline_value", "candidate_value", "gain_pct", "jitter_pct", "jitter_threshold_pct"):
        if not number(performance.get(key)):
            errors.append(f"reports[{index}].performance.{key} 必须是有限数值")
    base_v = performance.get("baseline_value")
    cand_v = performance.get("candidate_value")
    gain_v = performance.get("gain_pct")
    if number(base_v) and base_v <= 0:
        errors.append(f"reports[{index}].performance.baseline_value 必须为正数")
    if number(cand_v) and cand_v <= 0:
        errors.append(f"reports[{index}].performance.candidate_value 必须为正数")
    if number(base_v) and number(cand_v) and number(gain_v) and base_v > 0:
        calc_gain = (float(base_v) - float(cand_v)) / float(base_v) * 100.0
        if abs(float(gain_v) - calc_gain) > 1.0:
            warnings.append(
                f"reports[{index}] gain_pct={gain_v}% 与 (baseline-candidate)/baseline={calc_gain:.2f}% 偏差超过 1.0%"
            )
    repeat_count = performance.get("repeat_count")
    if not isinstance(repeat_count, int) or isinstance(repeat_count, bool) or repeat_count < 2:
        errors.append(f"reports[{index}].performance.repeat_count 必须是 >=2 的整数")
    if not isinstance(performance.get("significant"), bool):
        errors.append(f"reports[{index}].performance.significant 必须是布尔值")
    jitter = performance.get("jitter_pct")
    threshold = performance.get("jitter_threshold_pct")
    if number(jitter) and number(threshold) and jitter > threshold:
        if phase == "stacking":
            errors.append(
                f"reports[{index}] P5b stacking 抖动 {jitter}% 超过阈值 {threshold}%：实验无效，需重测"
            )
        else:
            warnings.append(
                f"reports[{index}] P5a screening 抖动 {jitter}% 超过阈值 {threshold}%，将由 P4 review_experiment_reports.py 判定 retry/inconclusive"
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
    elif precision.get("checked") is not True:
        errors.append(f"reports[{index}] completed 报告必须完成精度验证 (precision.checked=true)")
    allowed_metrics = {"cosine", "max_abs_diff", "psnr", "ssim", "tiered"}
    if precision.get("metric") not in allowed_metrics:
        errors.append(
            f"reports[{index}].precision.metric 非法: {precision.get('metric')!r}（允许 {sorted(allowed_metrics)}）"
        )
    if "gate_tier" in precision and precision.get("gate_tier") not in ("lossless", "op_approx", "algorithmic"):
        errors.append(
            f"reports[{index}].precision.gate_tier 非法: {precision.get('gate_tier')!r}（允许 lossless/op_approx/algorithmic）"
        )
    if not number(precision.get("threshold")):
        errors.append(f"reports[{index}].precision.threshold 必须是数值")
    if not isinstance(precision.get("passed"), bool):
        errors.append(f"reports[{index}].precision.passed 必须是布尔值")
    # P5a screening 允许携带精度失败事实流转至 P4 review 判 rollback（须满足 p6_gate 自洽）；P5b stacking 严禁精度失败固化
    if precision.get("checked") is True and precision.get("passed") is not True:
        if phase == "stacking":
            errors.append(f"reports[{index}] P5b stacking 精度未通过，不得作为 completed 实验固化")
        else:
            warnings.append(
                f"reports[{index}] P5a screening 精度未通过，将由 P4 review_experiment_reports.py 判定 rollback"
            )

    check_p6_gate(report, index, precision, errors)

    if phase == "stacking":
        if report.get("tier") == "screen":
            errors.append(
                f"reports[{index}] P5b 串行叠加（phase='stacking'）禁止使用 tier='screen' 快筛，"
                "必须使用完整端到端（tier='full'）口径"
            )
        p6_gate = report.get("p6_gate") if isinstance(report.get("p6_gate"), dict) else {}
        if p6_gate.get("passed") is not True:
            errors.append(f"reports[{index}] P5b stacking 的 p6_gate.passed 必须为 true")
        gain = performance.get("gain_pct")
        sig = performance.get("significant")
        if (number(gain) and gain <= 0) or sig is not True:
            if report.get("retention_role") != "enabler":
                errors.append(
                    f"reports[{index}] P5b 叠加项端到端无显著正收益（gain_pct={gain}, significant={sig}），"
                    "默认必须回滚，不得作为 completed 留存（若为前置依赖项须标注 retention_role='enabler'、"
                    "enables_item_ids 及正向 compound_e2e_gain_pct）"
                )
            else:
                cg = report.get("compound_e2e_gain_pct")
                if not (number(cg) and cg > 0):
                    errors.append(
                        f"reports[{index}] retention_role='enabler' 的零收益叠加项必须附正向 compound_e2e_gain_pct 证据"
                    )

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
    if not _SAFE_REPORT_ID_RE.match(report_id.strip()) or ".." in report_id:
        return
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
    warnings = []
    reports = check_top(payload, errors)
    mode = payload.get("mode") if isinstance(payload, dict) else None
    seen = set()
    report_ids = []
    for index, report in enumerate(reports, 1):
        report_id = check_report(report, index, mode, out_dir, errors, warnings)
        if isinstance(report_id, str) and report_id.strip():
            if report_id in seen:
                errors.append(f"reports 重复 id: {report_id}（同一 item 从 screen 晋升 full 或进入 P5b stacking 时请原地更新条目，勿重复追加）")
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
    deferred_lossy_ids = set()
    unassigned_ids = set()
    planned_roles = {}
    lossless_only = True
    plan_path = os.path.join(out_dir, "artifacts", "expert_plan.json")
    if os.path.exists(plan_path):
        try:
            plan = load_json(plan_path)
            if isinstance(plan, dict):
                lossless_only = bool(plan.get("lossless_only", True))
                deferred_lossy_ids = {
                    it.get("id") for it in plan.get("deferred_lossy_items", [])
                    if isinstance(it, dict) and isinstance(it.get("id"), str)
                }
                unassigned_ids = {
                    it.get("id") for it in plan.get("unassigned_items", [])
                    if isinstance(it, dict) and isinstance(it.get("id"), str)
                }
                planned_roles = {
                    it.get("id"): it.get("expert_role")
                    for it in plan.get("stack_order", [])
                    if isinstance(it, dict) and isinstance(it.get("id"), str) and isinstance(it.get("expert_role"), str)
                }
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"无法读取 expert_plan.json 做无损与专家一致性校验: {exc}")
    if lossless_only and deferred_lossy_ids:
        violated = sorted(set(report_ids) & deferred_lossy_ids)
        if violated:
            errors.append(f"越权执行了 expert_plan.json 拦截的有损项: {violated}")
    if planned_roles:
        for index, report in enumerate(reports, 1):
            if not isinstance(report, dict):
                continue
            rid = report.get("id")
            role = report.get("expert_role")
            if isinstance(rid, str) and rid in planned_roles and isinstance(role, str) and role != planned_roles[rid]:
                errors.append(
                    f"reports[{index}].expert_role={role!r} 与 expert_plan.json 分配角色 {planned_roles[rid]!r} 不一致"
                )
    if analysis_ids is not None:
        exempt_ids = deferred_lossy_ids | unassigned_ids
        missing = sorted((analysis_ids - exempt_ids) - set(report_ids))
        unknown = sorted(set(report_ids) - analysis_ids)
        if missing:
            errors.append(f"以下优化点缺少实验报告: {missing}")
        if unknown:
            errors.append(f"以下实验报告找不到对应优化点: {unknown}（跨轮进入 Round 2/3 时请先将上轮报告归档至 artifacts/rounds/round_<k>/）")
    for report_id in report_ids:
        check_markdown(out_dir, report_id, errors)
    return errors, warnings


def main():
    parser = argparse.ArgumentParser(description="校验 P5 逐项实验报告")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--json", default=None)
    parser.add_argument("--strict", action="store_true", help="warning 也视为失败")
    args = parser.parse_args()
    path = os.path.join(args.out_dir, "artifacts", "experiment_reports.json")
    errors = []
    warnings = []
    if not os.path.exists(path):
        errors.append(f"缺少文件: {path}")
    else:
        try:
            errs, warns = check_payload(load_json(path), args.out_dir)
            errors.extend(errs)
            warnings.extend(warns)
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"experiment_reports.json 无法解析: {exc}")
    ok = not errors and (not args.strict or not warnings)
    payload = {"out_dir": os.path.abspath(args.out_dir), "ok": ok, "errors": errors, "warnings": warnings}
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

