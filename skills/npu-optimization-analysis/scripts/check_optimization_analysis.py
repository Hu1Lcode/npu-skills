#!/usr/bin/env python3
"""校验 P4 优化点分析产物：optimization_analysis.json + optimization_analysis.md。

用法:
    python check_optimization_analysis.py --out-dir <out_dir> [--json <check.json>]

退出码: 0=通过, 1=有错误。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

CATEGORIES = {
    "env", "fusion", "attention_backend", "parallel", "graph",
    "quantization", "memory", "dataloader", "io", "other",
}
ANALYSIS_TRACKS = {"code_logic", "profiling", "both"}
GAIN_BASES = {
    "profiling_share_x_elimination", "experience", "theoretical", "pending_measurement",
}
CONFIDENCES = {"high", "medium", "low"}
INTRUSIONS = {"none", "low", "medium", "high"}
EFFORTS = {"low", "medium", "high"}
EVIDENCE_TYPES = {"profiling", "stage", "experience", "code"}
EXPERT_ROLES = {"cpu_host", "npu_compute", "comm_parallel", "memory_graph"}
COVERAGE_STATUSES = {"has_candidates", "verified_clean"}
REQUIRED = {
    "schema_version", "mode", "baseline_ref", "profile_ref", "pipeline_ref",
    "profiling_analysis_ref", "summary", "items", "do_not_pursue",
    "assumptions", "unresolved",
}
REQUIRED_ITEM = {
    "id", "priority_rank", "name", "analysis_track", "category", "stage", "component",
    "file_line", "evidence", "expected_gain_pct", "gain_basis", "confidence", "intrusion",
    "effort", "risk", "dependencies", "rollback",
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_gain(value, label, errors, allow_none=False):
    if value is None:
        if not allow_none:
            errors.append(f"{label} 不能为空；无量化收益时必须写 null + gain_basis=pending_measurement")
        return
    if not isinstance(value, list) or len(value) != 2:
        errors.append(f"{label} 必须是 [下限, 上限] 两项数组，或 null（待测量）")
        return
    low, high = value
    if not number(low) or not number(high):
        errors.append(f"{label} 两项必须是数值")
        return
    if low < 0 or high < 0:
        errors.append(f"{label} 不能为负数")
    if low > high:
        errors.append(f"{label} 下限不能大于上限")
    if high > 100:
        errors.append(f"{label} 上限不能超过 100（热点占比 × 消除比例）")


def check_payload(payload, require_component_coverage=False):
    errors = []
    if not isinstance(payload, dict):
        return ["optimization_analysis.json 顶层必须是对象"]
    missing = REQUIRED - set(payload)
    if missing:
        errors.append(f"optimization_analysis.json 缺少字段: {sorted(missing)}")
    if payload.get("mode") not in ("inference", "training"):
        errors.append(f"mode 非法: {payload.get('mode')!r}")
    for key in ("baseline_ref", "profile_ref", "pipeline_ref", "profiling_analysis_ref"):
        if not isinstance(payload.get(key), str) or not payload.get(key).strip():
            errors.append(f"{key} 必须是非空字符串")
    items = payload.get("items")
    if not isinstance(items, list):
        errors.append("items 必须是数组")
        items = []
    do_not_pursue = payload.get("do_not_pursue")
    if not isinstance(do_not_pursue, list):
        errors.append("do_not_pursue 必须是数组")
        do_not_pursue = []
    assumptions = payload.get("assumptions")
    if not isinstance(assumptions, list):
        errors.append("assumptions 必须是数组")
    unresolved = payload.get("unresolved")
    if not isinstance(unresolved, list):
        errors.append("unresolved 必须是数组")

    seen_ids = set()
    ranks = set()
    for index, item in enumerate(items, 1):
        if not isinstance(item, dict):
            errors.append(f"items[{index}] 不是对象")
            continue
        missing = REQUIRED_ITEM - set(item)
        if missing:
            errors.append(f"items[{index}] 缺少字段: {sorted(missing)}")
            continue
        item_id = item.get("id")
        if not isinstance(item_id, str) or not item_id.strip():
            errors.append(f"items[{index}].id 必须是非空字符串")
        elif item_id in seen_ids:
            errors.append(f"items 重复 id: {item_id}")
        seen_ids.add(item_id)
        rank = item.get("priority_rank")
        if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1:
            errors.append(f"items[{index}].priority_rank 必须是正整数")
        elif rank in ranks:
            errors.append(f"items 重复 priority_rank: {rank}")
        ranks.add(rank)
        if item.get("analysis_track") not in ANALYSIS_TRACKS:
            errors.append(f"items[{index}].analysis_track 非法: {item.get('analysis_track')!r}")
        if item.get("category") not in CATEGORIES:
            errors.append(f"items[{index}].category 非法: {item.get('category')!r}")
        if not isinstance(item.get("name"), str) or not item.get("name").strip():
            errors.append(f"items[{index}].name 不能为空")
        if not isinstance(item.get("stage"), str) or not item.get("stage").strip():
            errors.append(f"items[{index}].stage 不能为空")
        if not isinstance(item.get("component"), str) or not item.get("component").strip():
            errors.append(f"items[{index}].component 不能为空")
        file_line = item.get("file_line")
        if (
            not isinstance(file_line, str)
            or not file_line.strip()
            or file_line.strip().lower() == "unknown"
            or not re.search(r"[^:\s]+:[1-9]\d*", file_line)
        ):
            errors.append(
                f"items[{index}].file_line 必须是具体 `file:line`（如 model/norm.py:42，行号 >= 1）；"
                "无法定位代码时进 do_not_pursue"
            )
        evidence = item.get("evidence")
        evidence_types = set()
        if not isinstance(evidence, list) or not evidence:
            errors.append(f"items[{index}].evidence 必须是非空数组")
        else:
            for ev_index, ev in enumerate(evidence, 1):
                if not isinstance(ev, dict):
                    errors.append(f"items[{index}].evidence[{ev_index}] 不是对象")
                    continue
                if ev.get("type") not in EVIDENCE_TYPES:
                    errors.append(f"items[{index}].evidence[{ev_index}].type 非法: {ev.get('type')!r}")
                evidence_types.add(ev.get("type"))
                if not isinstance(ev.get("ref"), str) or not ev.get("ref").strip():
                    errors.append(f"items[{index}].evidence[{ev_index}].ref 不能为空")
                if not isinstance(ev.get("detail"), str) or not ev.get("detail").strip():
                    errors.append(f"items[{index}].evidence[{ev_index}].detail 不能为空")
        track = item.get("analysis_track")
        if track == "code_logic" and "code" not in evidence_types:
            errors.append(f"items[{index}].analysis_track=code_logic 时必须包含 code 证据")
        if track == "profiling" and "profiling" not in evidence_types:
            errors.append(f"items[{index}].analysis_track=profiling 时必须包含 profiling 证据")
        if track == "both" and not {"code", "profiling"} <= evidence_types:
            errors.append(f"items[{index}].analysis_track=both 时必须同时包含 code 与 profiling 证据")
        gain_basis = item.get("gain_basis")
        if gain_basis not in GAIN_BASES:
            errors.append(f"items[{index}].gain_basis 非法: {gain_basis!r}")
        check_gain(
            item.get("expected_gain_pct"),
            f"items[{index}].expected_gain_pct",
            errors,
            allow_none=gain_basis == "pending_measurement",
        )
        if gain_basis == "pending_measurement":
            if item.get("expected_gain_pct") is not None:
                errors.append(f"items[{index}].gain_basis=pending_measurement 时 expected_gain_pct 必须为 null")
            plan = item.get("measurement_plan")
            if not isinstance(plan, str) or not plan.strip():
                errors.append(f"items[{index}].gain_basis=pending_measurement 时必须写 measurement_plan")
            if item.get("confidence") == "low":
                errors.append(
                    f"items[{index}].gain_basis=pending_measurement 时 confidence 至少为 medium；"
                    "没有把握的代码猜测应进 do_not_pursue"
                )
        elif "measurement_plan" in item and not isinstance(item.get("measurement_plan"), str):
            errors.append(f"items[{index}].measurement_plan 必须是字符串")
        if item.get("confidence") not in CONFIDENCES:
            errors.append(f"items[{index}].confidence 非法: {item.get('confidence')!r}")
        if item.get("intrusion") not in INTRUSIONS:
            errors.append(f"items[{index}].intrusion 非法: {item.get('intrusion')!r}")
        if item.get("effort") not in EFFORTS:
            errors.append(f"items[{index}].effort 非法: {item.get('effort')!r}")
        if not isinstance(item.get("risk"), str):
            errors.append(f"items[{index}].risk 必须是字符串")
        if not isinstance(item.get("dependencies"), list):
            errors.append(f"items[{index}].dependencies 必须是数组")
        if not isinstance(item.get("rollback"), str) or not item.get("rollback").strip():
            errors.append(f"items[{index}].rollback 不能为空")
        if "expert_role" in item and item.get("expert_role") not in EXPERT_ROLES:
            errors.append(f"items[{index}].expert_role 非法: {item.get('expert_role')!r}")
        if "stage_gain_pct" in item:
            check_gain(item.get("stage_gain_pct"), f"items[{index}].stage_gain_pct", errors, allow_none=True)
        if "round" in item:
            rn = item.get("round")
            if not isinstance(rn, int) or isinstance(rn, bool) or not (1 <= rn <= 3):
                errors.append(f"items[{index}].round 必须是 1..3 的整数: {rn!r}")
        if "compound_of" in item:
            cof = item.get("compound_of")
            if not isinstance(cof, list) or not all(isinstance(x, str) and x.strip() for x in cof):
                errors.append(f"items[{index}].compound_of 必须是非空字符串数组")
        if "auto_execute" in item and not isinstance(item.get("auto_execute"), bool):
            errors.append(f"items[{index}].auto_execute 必须是布尔值")

    for index, item in enumerate(do_not_pursue, 1):
        if not isinstance(item, dict):
            errors.append(f"do_not_pursue[{index}] 不是对象")
            continue
        for key in ("name", "reason", "evidence"):
            if key not in item:
                errors.append(f"do_not_pursue[{index}] 缺少 {key}")
        if not isinstance(item.get("evidence"), list):
            errors.append(f"do_not_pursue[{index}].evidence 必须是数组")

    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    if summary.get("candidate_count") != len(items):
        errors.append("summary.candidate_count 必须等于 items 数量")
    if summary.get("do_not_pursue_count") != len(do_not_pursue):
        errors.append("summary.do_not_pursue_count 必须等于 do_not_pursue 数量")
    if items:
        top_priority = summary.get("top_priority")
        ranked = sorted(
            (item for item in items if isinstance(item, dict) and isinstance(item.get("priority_rank"), int)),
            key=lambda item: item["priority_rank"],
        )
        if ranked and top_priority != ranked[0].get("id"):
            errors.append("summary.top_priority 必须等于 priority_rank=1 的 id")
        quantified = [
            item for item in items
            if isinstance(item, dict) and isinstance(item.get("expected_gain_pct"), list)
        ]
        pending = [
            item for item in items
            if isinstance(item, dict) and item.get("gain_basis") == "pending_measurement"
        ]
        if quantified and pending:
            max_quantified = max(item.get("priority_rank", 0) for item in quantified)
            min_pending = min(item.get("priority_rank", 0) for item in pending)
            if min_pending < max_quantified:
                errors.append("pending_measurement 项必须排在所有已量化项之后")
        allow_null_total = not quantified
    else:
        allow_null_total = True
    check_gain(
        summary.get("expected_total_gain_pct"),
        "summary.expected_total_gain_pct",
        errors,
        allow_none=allow_null_total,
    )
    if summary.get("confidence") not in CONFIDENCES:
        errors.append(f"summary.confidence 非法: {summary.get('confidence')!r}")
    coverage = payload.get("component_coverage")
    if coverage is None:
        if require_component_coverage:
            errors.append("缺少 component_coverage 组件覆盖矩阵")
    elif not isinstance(coverage, list):
        errors.append("component_coverage 必须是数组")
    else:
        if require_component_coverage and not coverage:
            errors.append("component_coverage 不能为空数组（至少覆盖必扫组件）")
        for ci, entry in enumerate(coverage, 1):
            if not isinstance(entry, dict):
                errors.append(f"component_coverage[{ci}] 不是对象")
                continue
            for key in ("component", "stage", "share_pct", "status"):
                if key not in entry:
                    errors.append(f"component_coverage[{ci}] 缺少 {key}")
            st = entry.get("status")
            if st not in COVERAGE_STATUSES:
                errors.append(f"component_coverage[{ci}].status 非法: {st!r}")
            elif st == "has_candidates":
                iids = entry.get("item_ids")
                if not isinstance(iids, list) or not iids:
                    errors.append(f"component_coverage[{ci}] has_candidates 时 item_ids 必须非空")
                else:
                    unknown = [x for x in iids if x not in seen_ids]
                    if unknown:
                        errors.append(f"component_coverage[{ci}].item_ids 包含不存在的 ID: {unknown}")
            elif st == "verified_clean":
                evr = str(entry.get("evidence_ref") or "").strip()
                if not evr or not (re.search(r":\d+", evr) or evr.startswith("external:")):
                    errors.append(f"component_coverage[{ci}] verified_clean 必须提供 file:line 或 external: 的 evidence_ref")
    return errors


def check_report(path):
    errors = []
    if not os.path.exists(path):
        return [f"缺少文件: {path}"]
    text = open(path, "r", encoding="utf-8").read()
    required = ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "分析轨道", "来源", "预期收益", "do_not_pursue")
    for item in required:
        if item not in text:
            errors.append(f"optimization_analysis.md 缺少关键内容: {item}")
    return errors


def main():
    parser = argparse.ArgumentParser(description="校验优化点分析产物")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--json", default=None)
    parser.add_argument("--require-component-coverage", action="store_true")
    args = parser.parse_args()
    json_path = os.path.join(args.out_dir, "artifacts", "optimization_analysis.json")
    report_path = os.path.join(args.out_dir, "optimization_analysis.md")
    errors = []
    if not os.path.exists(json_path):
        errors.append(f"缺少文件: {json_path}")
    else:
        try:
            errors.extend(check_payload(load_json(json_path), require_component_coverage=args.require_component_coverage))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"optimization_analysis.json 无法解析: {exc}")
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
