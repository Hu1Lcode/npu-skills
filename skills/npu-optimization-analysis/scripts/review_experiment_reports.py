#!/usr/bin/env python3
"""P4 实验复核：对照 optimization_analysis.json 逐项审阅 P5 experiment_reports.json。

用法:
    python review_experiment_reports.py --out-dir <out_dir> [--json <out>]

输出:
    <out_dir>/artifacts/experiment_review.json
    <out_dir>/experiment_review.md

退出码: 0=生成成功, 1=输入缺失或无法解析。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

OOM_COUPLING_RE = re.compile(
    r"\boom\b|out of memory|expandable_segments|fragmentation|allocator|aclrtmalloc|显存不足|碎片",
    re.I,
)
BOUNDARY_COUPLING_RE = re.compile(
    r"offload|staging|boundary|resident|hook|边界|整块搬运|卸载",
    re.I,
)
SIDE_EFFECT_COUPLING_RE = re.compile(
    r"transdata|cast|contiguous|host.?sync|synchronize|fallback|offset|抵消",
    re.I,
)
from datetime import datetime, timezone


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def fmt_gain(value):
    return "待测量" if value is None else f"{value}%"


def fmt_expected(value):
    if isinstance(value, list) and len(value) == 2:
        return f"{value[0]}% ~ {value[1]}%"
    return "待测量"


def _detect_compound_coupling(item, report):
    expected = item.get('expected_gain_pct')
    upper = None
    if isinstance(expected, list) and len(expected) == 2 and number(expected[1]):
        upper = float(expected[1])
    unit_gain = report.get('unit_gain_pct')
    is_high_potential = (
        (upper is not None and upper >= 10.0)
        or item.get('high_potential') is True
        or (number(unit_gain) and float(unit_gain) >= 5.0 and report.get('coupling_detected') is True)
    )
    if not is_high_potential:
        return None
    precision = report.get('precision') if isinstance(report.get('precision'), dict) else {}
    if precision.get('checked') is True and precision.get('passed') is False:
        return None
    p6 = report.get('p6_gate') if isinstance(report.get('p6_gate'), dict) else {}
    parts = [
        str(report.get('failure_reason') or ''),
        str(report.get('notes') or ''),
        str(report.get('recommendation') or ''),
        str(report.get('compound_hint') or ''),
        str(p6.get('notes') or ''),
    ]
    for imp in p6.get('other_impacts') or []:
        if isinstance(imp, dict) and imp.get('passed') is not True:
            parts.append(str(imp.get('name') or ''))
            parts.append(str(imp.get('detail') or ''))
    raw_text = ' '.join(parts)
    # Strip negated healthy assertions (e.g. 'no OOM', '无新增 fallback', 'no offload') to avoid false coupling triggers
    text = re.sub(
        r'(?:no|without|zero|无新增|未出现|未触发|未见|无|非)[\s_-]*(?:[a-zA-Z0-9_]+\s+){0,1}'
        r'(?:oom|out of memory|fallback|transdata|cast|contiguous|host.?sync|synchronize|fragmentation|offload|staging|boundary|hook|碎片|显存不足|同步|抵消|卸载)',
        ' ',
        raw_text,
        flags=re.I,
    )
    explicit_hint = str(report.get('compound_hint') or '').strip()
    trigger = None
    if explicit_hint or report.get('coupling_detected') is True:
        trigger = 'explicit_coupling'
    elif OOM_COUPLING_RE.search(text):
        trigger = 'oom_or_allocator_coupling'
    elif BOUNDARY_COUPLING_RE.search(text):
        trigger = 'boundary_or_offload_coupling'
    elif SIDE_EFFECT_COUPLING_RE.search(text):
        trigger = 'side_effect_offset_coupling'
    if not trigger:
        return None
    if trigger == 'oom_or_allocator_coupling':
        default_pairing = '搭配 expandable_segments:True / VAE 常驻省显存 / 选择性重计算配对复测'
    elif trigger == 'side_effect_offset_coupling':
        default_pairing = '排查新增 TransData/Cast/同步/显存重映射副作用后配对消除复测'
    else:
        default_pairing = '排查请求边界 offload/staging Hook 与常驻层配置后配对复测'
    return {
        'source_item_id': item.get('id'),
        'high_potential_upper_pct': upper,
        'trigger': trigger,
        'suggested_pairing': explicit_hint or default_pairing,
    }


def _recompute_p6_passed(precision, p6_gate):
    """基于 precision.passed 与 p6_gate.other_impacts 独立重算 P6 安全门，防止篡改 p6_gate.passed=true。"""
    if not isinstance(p6_gate, dict) or not p6_gate:
        return False
    if not isinstance(precision, dict) or precision.get("passed") is not True:
        return False
    if p6_gate.get("passed") is not True:
        return False
    if p6_gate.get("precision_passed") is False:
        return False
    if "other_impacts" in p6_gate:
        impacts = p6_gate.get("other_impacts")
        if not isinstance(impacts, list) or not impacts:
            return False
        if not all(isinstance(imp, dict) and imp.get("passed") is True for imp in impacts):
            return False
    return True


def review_one(
    item,
    report,
    max_retries=2,
    min_accept_gain_pct=1.0,
    *,
    is_deferred_lossy=False,
    is_unassigned=False,
):
    item_id = item.get("id")
    expected = item.get("expected_gain_pct")
    retry_count = (
        report.get("retry_count")
        if isinstance(report, dict)
        and isinstance(report.get("retry_count"), int)
        and not isinstance(report.get("retry_count"), bool)
        and report.get("retry_count") >= 0
        else 0
    )
    raw_tier = report.get("tier") if isinstance(report, dict) else None
    tier = str(raw_tier if raw_tier is not None else "full").strip().lower()
    review = {
        "id": item_id,
        "name": item.get("name"),
        "report_status": None,
        "tier": tier,
        "requires_full_e2e": False,
        "expected_gain_pct": expected,
        "actual_gain_pct": None,
        "precision_passed": False,
        "p6_passed": False,
        "partial_accept": False,
        "enabler_accept": False,
        "retry_count": retry_count,
        "verdict": "retry",
        "reason": "",
        "next_action": "",
    }
    if is_deferred_lossy:
        if isinstance(report, dict):
            review["report_status"] = report.get("status")
            review["verdict"] = "rollback"
            review["next_action"] = "rollback"
            review["reason"] = "越权执行了 expert_plan.json 拦截的有损项（lossless_only=true），必须回滚"
            return review
        review["verdict"] = "deferred_lossy"
        review["next_action"] = "deferred_lossy"
        review["reason"] = "已由 expert_plan.json 默认无损门禁拦截，暂不执行"
        return review
    if is_unassigned and not isinstance(report, dict):
        review["verdict"] = "inconclusive"
        review["next_action"] = "skipped_pruned"
        review["reason"] = "所属专家已由 expert_plan.json 裁剪，无需执行"
        return review
    if not isinstance(report, dict):
        review["reason"] = "未找到该优化点的实验报告，需返回 P5 补实验"
        review["next_action"] = "retry"
        return review

    status = report.get("status")
    review["report_status"] = status
    if status == "blocked":
        coupling = _detect_compound_coupling(item, report)
        review["verdict"] = "replan"
        if coupling:
            review["compound_replan"] = coupling
            review["next_action"] = "compound_replan"
            review["reason"] = (
                f"高潜项被耦合阻塞（{coupling['trigger']}）：{report.get('failure_reason') or '未说明原因'}；"
                f"晋升至下一轮配对组合实验：{coupling['suggested_pairing']}"
            )
        else:
            review["reason"] = f"实验被阻塞：{report.get('failure_reason') or '未说明原因'}；原方案不可行或依赖不满足"
            review["next_action"] = "replan"
        return review
    if status == "inconclusive":
        review["verdict"] = "inconclusive"
        review["reason"] = f"实验无结论（INCONCLUSIVE）：{report.get('failure_reason') or '信号未超过测量噪声'}；保留证据，不进入 P5b"
        review["next_action"] = "inconclusive"
        return review
    if status == "failed":
        coupling = _detect_compound_coupling(item, report)
        if coupling and (
            retry_count >= max_retries
            or coupling["trigger"] in (
                "oom_or_allocator_coupling",
                "boundary_or_offload_coupling",
                "side_effect_offset_coupling",
                "explicit_coupling",
            )
        ):
            review["verdict"] = "replan"
            review["compound_replan"] = coupling
            review["next_action"] = "compound_replan"
            review["reason"] = (
                f"高潜项失败并命中耦合（{coupling['trigger']}）：{report.get('failure_reason') or '未说明原因'}；"
                f"晋升至下一轮配对组合实验：{coupling['suggested_pairing']}"
            )
        elif retry_count >= max_retries:
            review["verdict"] = "replan"
            review["reason"] = (
                f"实验失败且已达重试上限 ({retry_count}/{max_retries})："
                f"{report.get('failure_reason') or '未说明原因'}；升级为 replan"
            )
            review["next_action"] = "replan"
        else:
            review["verdict"] = "retry"
            review["reason"] = f"实验失败：{report.get('failure_reason') or '未说明原因'}；返回 P5 修正实现或换方案再测"
            review["next_action"] = "retry"
        return review
    if status != "completed":
        review["verdict"] = "replan" if retry_count >= max_retries else "retry"
        review["next_action"] = review["verdict"]
        review["reason"] = f"实验报告 status={status!r} 非法或未完成，不得放行"
        return review

    performance = report.get("performance") if isinstance(report.get("performance"), dict) else {}
    precision = report.get("precision") if isinstance(report.get("precision"), dict) else {}
    p6_gate = report.get("p6_gate") if isinstance(report.get("p6_gate"), dict) else {}
    actual = performance.get("gain_pct")
    review["actual_gain_pct"] = actual
    review["precision_passed"] = precision.get("passed") is True
    p6_ok = _recompute_p6_passed(precision, p6_gate)
    review["p6_passed"] = p6_ok

    jitter = performance.get("jitter_pct")
    jitter_threshold = performance.get("jitter_threshold_pct")
    if number(jitter) and number(jitter_threshold) and jitter > jitter_threshold:
        if retry_count >= max_retries:
            review["verdict"] = "inconclusive"
            review["reason"] = (
                f"实验抖动 {jitter}% 超过阈值 {jitter_threshold}% 且已达重试上限 "
                f"({retry_count}/{max_retries})，标记为 inconclusive"
            )
            review["next_action"] = "inconclusive"
        else:
            review["verdict"] = "retry"
            review["reason"] = f"实验抖动 {jitter}% 超过阈值 {jitter_threshold}%，测量无效，需重测"
            review["next_action"] = "retry"
        return review
    if precision.get("checked") is not True:
        review["verdict"] = "replan" if retry_count >= max_retries else "retry"
        review["next_action"] = review["verdict"]
        review["reason"] = "实验未执行精度验证，不能判定通过"
        return review
    if precision.get("passed") is not True:
        review["verdict"] = "rollback"
        review["reason"] = "精度未通过门禁，必须回滚"
        review["next_action"] = "rollback"
        return review
    if not p6_gate:
        review["verdict"] = "replan" if retry_count >= max_retries else "retry"
        review["next_action"] = review["verdict"]
        review["reason"] = "缺少 P6 安全门结果，不能进入 P4 accept；需补做 P6 检查"
        return review
    if not p6_ok:
        coupling = _detect_compound_coupling(item, report)
        if coupling and (
            retry_count >= max_retries
            or coupling["trigger"] in (
                "oom_or_allocator_coupling",
                "boundary_or_offload_coupling",
                "side_effect_offset_coupling",
                "explicit_coupling",
            )
        ):
            review["verdict"] = "replan"
            review["compound_replan"] = coupling
            review["next_action"] = "compound_replan"
            review["reason"] = (
                f"高潜项 P6 非精度项触发耦合（{coupling['trigger']}），"
                f"晋升至下一轮配对组合实验：{coupling['suggested_pairing']}"
            )
        elif retry_count >= max_retries:
            review["verdict"] = "rollback"
            review["next_action"] = "rollback"
            review["reason"] = f"P6 安全红线未通过且已达重试上限 ({retry_count}/{max_retries})，回滚该改动"
        else:
            review["verdict"] = "retry"
            review["reason"] = "P6 安全红线未通过（非精度项或 other_impacts 未全过），修复影响后重测；无法修复则回滚"
            review["next_action"] = "retry"
        return review
    if not number(actual):
        review["verdict"] = "replan" if retry_count >= max_retries else "retry"
        review["next_action"] = review["verdict"]
        review["reason"] = "报告缺少有效实际收益数值，需补测"
        return review
    if tier not in ("full", "screen"):
        review["verdict"] = "replan" if retry_count >= max_retries else "retry"
        review["next_action"] = review["verdict"]
        review["reason"] = f"实验报告 tier={tier!r} 非法（仅允许 full/screen），不得放行"
        return review
    # P5a enabler pass-through: verified prerequisite item with positive compound E2E evidence
    if report.get("retention_role") == "enabler":
        raw_enables = report.get("enables_item_ids")
        enables_ids = (
            [x.strip() for x in raw_enables if isinstance(x, str) and x.strip() and x.strip() != item_id]
            if isinstance(raw_enables, list)
            else []
        )
        comp_gain = report.get("compound_e2e_gain_pct")
        if actual < -5.0:
            review["verdict"] = "rollback"
            review["next_action"] = "rollback"
            review["reason"] = f"Enabler 单点退化过大 ({actual}% < -5.0%)，必须回滚或重新设计"
            return review
        if not enables_ids or not (number(comp_gain) and float(comp_gain) >= min_accept_gain_pct):
            review["verdict"] = "replan" if retry_count >= max_retries else "retry"
            review["next_action"] = review["verdict"]
            review["reason"] = (
                f"标注了 retention_role='enabler' 但缺少有效非自指 enables_item_ids "
                f"或 compound_e2e_gain_pct >= {min_accept_gain_pct}% 配对实测证据"
            )
            return review
        if tier == "screen":
            review["verdict"] = "promote_to_full"
            review["requires_full_e2e"] = True
            review["next_action"] = "verify_full_e2e"
            review["reason"] = (
                f"前置 Enabler（支持 {enables_ids}，组合 E2E +{comp_gain}%）仅通过 tier=screen 快筛，"
                "须补跑 tier=full 完整 E2E 后再进 P5b"
            )
            return review
        review["verdict"] = "accept"
        review["enabler_accept"] = True
        review["next_action"] = "accept"
        review["reason"] = (
            f"前置 Enabler（支持 {enables_ids}，组合 E2E 净收益 +{comp_gain}%），"
            "精度与 P6 安全门通过，放行进入 P5b 作为 kept_enabler"
        )
        return review
    if actual < 0:
        coupling = _detect_compound_coupling(item, report)
        if coupling:
            review["verdict"] = "replan"
            review["compound_replan"] = coupling
            review["next_action"] = "compound_replan"
            review["reason"] = (
                f"高潜项单测退化 {actual}% 但命中耦合（{coupling['trigger']}），"
                f"晋升至下一轮配对组合实验而非直接丢弃：{coupling['suggested_pairing']}"
            )
            return review
        review["verdict"] = "rollback"
        review["reason"] = f"实际收益 {actual}% 为负，回滚该改动"
        review["next_action"] = "rollback"
        return review
    if performance.get("significant") is not True:
        coupling = _detect_compound_coupling(item, report)
        if coupling:
            review["verdict"] = "replan"
            review["compound_replan"] = coupling
            review["next_action"] = "compound_replan"
            review["reason"] = (
                f"端到端收益 {actual}% 未显著但命中耦合（{coupling['trigger']}），"
                f"晋升至下一轮配对组合实验：{coupling['suggested_pairing']}"
            )
        elif retry_count >= max_retries:
            review["verdict"] = "inconclusive"
            review["next_action"] = "drop_no_e2e_gain"
            review["reason"] = (
                f"实际收益 {actual}% 未超过噪声/显著性门槛且已达重试上限 ({retry_count}/{max_retries})，"
                "端到端无显著收益，默认回滚不留存零收益补丁（仅作为前置 Enabler 时可配对复测；不写死为全局反模式，其他场景仍需实测）"
            )
        else:
            review["verdict"] = "retry"
            review["reason"] = f"实际收益 {actual}% 未超过噪声/显著性门槛，建议增加 AB/BA 配对块重测"
            review["next_action"] = "retry"
        return review

    def _apply_screen_gate(accept_reason: str, is_partial: bool = False) -> None:
        if tier == "screen":
            review["verdict"] = "promote_to_full"
            review["requires_full_e2e"] = True
            review["partial_accept"] = False
            review["next_action"] = "verify_full_e2e"
            review["reason"] = (
                f"L1 快筛/单测（tier=screen）实测收益 {actual}%，精度与 P6 通过；"
                "快筛不能直接固化进 P5b，须以完整端到端（tier=full）口径复测显著收益后再晋升 accept"
            )
        else:
            review["verdict"] = "accept"
            review["partial_accept"] = is_partial
            review["reason"] = accept_reason
            review["next_action"] = "accept"

    expectation = report.get("expectation") if isinstance(report.get("expectation"), dict) else {}
    if isinstance(expected, list) and len(expected) == 2 and number(expected[0]):
        lower = expected[0]
        if actual >= lower:
            _apply_screen_gate(f"实际收益 {actual}% 达到预期下限 {lower}%，精度与 P6 安全门通过")
        elif actual >= min_accept_gain_pct and (retry_count >= max_retries or expectation.get("met") == "partial"):
            _apply_screen_gate(
                f"实际收益 {actual}% 低于预期下限 {lower}%，但为显著正收益（>= {min_accept_gain_pct}%），"
                "且精度与 P6 安全门通过，按部分收益采纳（partial_accept）",
                is_partial=True,
            )
        elif retry_count >= max_retries:
            coupling = _detect_compound_coupling(item, report)
            if coupling:
                review["verdict"] = "replan"
                review["compound_replan"] = coupling
                review["next_action"] = "compound_replan"
                review["reason"] = (
                    f"端到端收益 {actual}% 低于最小采纳阈值但命中耦合（{coupling['trigger']}），"
                    f"晋升至下一轮配对组合实验：{coupling['suggested_pairing']}"
                )
            else:
                review["verdict"] = "inconclusive"
                review["next_action"] = "drop_no_e2e_gain"
                review["reason"] = (
                    f"实际收益 {actual}% 低于最小采纳阈值 {min_accept_gain_pct}% 且已达重试上限 ({retry_count}/{max_retries})，"
                    "端到端无显著收益，默认回滚不留存零收益补丁（仅作为前置 Enabler 时可配对复测；不写死为全局反模式，其他场景仍需实测）"
                )
        else:
            review["verdict"] = "retry"
            review["reason"] = f"实际收益 {actual}% 低于预期下限 {lower}%，但为正收益，可调整方案再测"
            review["next_action"] = "retry"
    else:
        if actual >= min_accept_gain_pct:
            _apply_screen_gate(f"待测量项实测收益 {actual}% >= {min_accept_gain_pct}%、显著，且精度与 P6 安全门通过")
        elif retry_count >= max_retries:
            review["verdict"] = "inconclusive"
            review["next_action"] = "drop_no_e2e_gain"
            review["reason"] = (
                f"待测量项实测收益 {actual}% 低于最小采纳阈值 {min_accept_gain_pct}% 且已达重试上限 ({retry_count}/{max_retries})，"
                "端到端无显著收益，默认回滚（不写死为全局反模式）"
            )
        else:
            review["verdict"] = "retry"
            review["next_action"] = "retry"
            review["reason"] = f"待测量项实测收益 {actual}% 低于最小采纳阈值 {min_accept_gain_pct}%，请优化方案或补测"
    return review


def write_markdown(path, payload):
    reviews = payload["reviews"]
    summary = payload["summary"]
    lines = [
        "# P4 · 实验复核报告（`experiment_review.md`）",
        "",
        "> P4 消费 P5 的逐项实验小报告，对照 `optimization_analysis.json` 判断是否符合预期。",
        "> P4 只复核，不重跑实验、不修改 P5 报告。机器可读结果见 `artifacts/experiment_review.json`。",
        "",
        "## 1. 复核口径与输入",
        "",
        f"- 运行模式：`{payload['mode']}`",
        "- 优化点清单：`artifacts/optimization_analysis.json`",
        f"- 实验报告：`artifacts/experiment_reports.json`（`{summary['total']}` 份）",
        f"- 复核时间：`{payload['generated_at']}`",
        "- 判定口径：实际收益 ≥ 预期下限且精度与 P6 安全门通过 → `accept`；显著正收益（≥ min_accept_gain_pct）低于预期下限且标记 partial 或达重试上限 → `accept (partial_accept)`；抖动/不显著/失败达重试上限或实验自报无结论 → `inconclusive` / `replan`；实际收益 < 0 或精度失败 → `rollback`；阻塞/方案不可行 → `replan`",
        "",
        "## 2. 逐项复核结论",
        "",
        "| 优化点 | 档位 (`tier`) | 实验状态 | P6 安全门 | 预期收益 | 实际收益 | 精度 | 复核结论 | 下一步 (`next_action`) / 理由 |",
        "|---|---|---|---|---|---:|---:|---|---|",
    ]
    for item in reviews:
        precision = "pass" if item["precision_passed"] else "fail/未验证"
        p6 = "pass" if item["p6_passed"] else "fail/未验证"
        tier_str = item.get("tier") or "—"
        action_reason = f"`{item.get('next_action') or '-'}`：{item['reason']}"
        lines.append(
            "| `{id}` | {tier} | {status} | {p6} | {expected} | {actual} | {precision} | {verdict} | {reason} |".format(
                id=item["id"],
                tier=tier_str,
                status=item["report_status"] or "missing",
                p6=p6,
                expected=fmt_expected(item["expected_gain_pct"]),
                actual=fmt_gain(item["actual_gain_pct"]),
                precision=precision,
                verdict=item["verdict"],
                reason=action_reason.replace("|", "\\|"),
            )
        )
    lines += [
        "",
        "## 3. 汇总",
        "",
        f"- `accept`：{summary['accept']} 项（其中 `partial_accept`：{summary.get('partial_accept', 0)} 项，`enabler_accept`：{summary.get('enabler_accept', 0)} 项）",
        f"- `promote_to_full`：{summary.get('promote_to_full', 0)} 项",
        f"- `retry`：{summary['retry']} 项",
        f"- `rollback`：{summary['rollback']} 项",
        f"- `replan`：{summary['replan']} 项（其中 `compound_replan`：{summary.get('compound_replan', 0)} 项）",
        f"- `inconclusive`：{summary.get('inconclusive', 0)} 项（其中 `drop_no_e2e_gain`：{summary.get('drop_no_e2e_gain', 0)} 项）",
        f"- `deferred_lossy`：{summary.get('deferred_lossy', 0)} 项",
        f"- P6 安全门未通过：{summary['p6_failed']} 项",
        f"- 未产出报告 / 报告状态非 completed：{summary['non_completed']} 项",
        "",
        "## 4. 后续动作",
        "",
        "- `accept`：进入 P5b 串行叠加候选；每叠加一个点都要重新跑 P2 性能与 P6 安全门，最终以全栈复测为准；",
        "- `promote_to_full`：仅通过 L1 快筛/单测（`tier=screen`），须在完整端到端（`tier=full`）口径下复测显著收益后再晋升 `accept`；",
        "- `retry`：按修改后的实验方案返回 P5a 再测；P6 非精度项失败的先修复影响；",
        "- `rollback`：恢复原实现，记录到 `optimization_ledger.md`；",
        "- `replan`：回到 P4 优化点分析，修正或替换该优化点（`compound_replan` 自动进入下一轮配对组合侦察）。",
        "",
    ]
    compound_list = payload.get("compound_replan_candidates") or []
    if compound_list:
        lines += [
            "## 5. 高潜耦合复盘派生候选（Compound Replan）",
            "",
            "| 源优化点 | 预期上限 | 耦合类型 | 建议配对策略 |",
            "|---|---:|---|---|",
        ]
        for c in compound_list:
            up = f"{c['high_potential_upper_pct']}%" if c.get("high_potential_upper_pct") is not None else "-"
            lines.append(
                f"| `{c.get('source_item_id', '-')}` | {up} | `{c.get('trigger', '-')}` | {str(c.get('suggested_pairing', '')).replace('|', '/')} |"
            )
        lines.append("")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="P4 实验复核")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--json", default=None)
    parser.add_argument("--max-retries", type=int, default=2, help="单项最大重试次数，默认 2")
    parser.add_argument("--min-accept-gain-pct", type=float, default=1.0,
                        help="部分收益采纳最小显著收益阈值%%，默认 1.0")
    args = parser.parse_args()

    analysis_path = os.path.join(args.out_dir, "artifacts", "optimization_analysis.json")
    reports_path = os.path.join(args.out_dir, "artifacts", "experiment_reports.json")
    errors = []
    for path in (analysis_path, reports_path):
        if not os.path.exists(path):
            errors.append(f"缺少文件: {path}")
    if errors:
        print(json.dumps({"out_dir": os.path.abspath(args.out_dir), "ok": False, "errors": errors},
                         ensure_ascii=False, indent=2))
        return 1
    try:
        analysis = load_json(analysis_path)
        reports_payload = load_json(reports_path)
    except (OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"out_dir": os.path.abspath(args.out_dir), "ok": False,
                          "errors": [f"无法解析输入: {exc}"]}, ensure_ascii=False, indent=2))
        return 1

    items = analysis.get("items") if isinstance(analysis, dict) else []
    reports = reports_payload.get("reports") if isinstance(reports_payload, dict) else []
    if not isinstance(items, list):
        items = []
    if not isinstance(reports, list):
        reports = []
    report_by_id = {
        report.get("id"): report for report in reports
        if isinstance(report, dict) and isinstance(report.get("id"), str)
    }

    deferred_lossy_ids = set()
    unassigned_ids = set()
    lossless_only = True
    plan_path = os.path.join(args.out_dir, "artifacts", "expert_plan.json")
    if os.path.exists(plan_path):
        try:
            plan_obj = load_json(plan_path)
            if isinstance(plan_obj, dict):
                lossless_only = bool(plan_obj.get("lossless_only", True))
                deferred_lossy_ids = {
                    it.get("id") for it in (plan_obj.get("deferred_lossy_items") or [])
                    if isinstance(it, dict) and isinstance(it.get("id"), str)
                }
                unassigned_ids = {
                    it.get("id") for it in (plan_obj.get("unassigned_items") or [])
                    if isinstance(it, dict) and isinstance(it.get("id"), str)
                }
        except (OSError, json.JSONDecodeError):
            pass

    reviews = [
        review_one(
            item,
            report_by_id.get(item.get("id")),
            max_retries=args.max_retries,
            min_accept_gain_pct=args.min_accept_gain_pct,
            is_deferred_lossy=lossless_only and (item.get("id") in deferred_lossy_ids),
            is_unassigned=(item.get("id") in unassigned_ids),
        )
        for item in items if isinstance(item, dict)
    ]
    compound_candidates = [
        item["compound_replan"] for item in reviews if isinstance(item.get("compound_replan"), dict)
    ]
    summary = {
        "total": len(reviews),
        "accept": sum(1 for item in reviews if item["verdict"] == "accept"),
        "promote_to_full": sum(1 for item in reviews if item["verdict"] == "promote_to_full"),
        "partial_accept": sum(1 for item in reviews if item.get("partial_accept") is True),
        "enabler_accept": sum(1 for item in reviews if item.get("enabler_accept") is True),
        "retry": sum(1 for item in reviews if item["verdict"] == "retry"),
        "rollback": sum(1 for item in reviews if item["verdict"] == "rollback"),
        "replan": sum(1 for item in reviews if item["verdict"] == "replan"),
        "compound_replan": len(compound_candidates),
        "inconclusive": sum(1 for item in reviews if item["verdict"] == "inconclusive"),
        "drop_no_e2e_gain": sum(1 for item in reviews if item.get("next_action") == "drop_no_e2e_gain"),
        "deferred_lossy": sum(1 for item in reviews if item["verdict"] == "deferred_lossy"),
        "p6_failed": sum(1 for item in reviews if item["report_status"] == "completed" and item["p6_passed"] is not True),
        "non_completed": sum(1 for item in reviews if item["report_status"] != "completed" and item["verdict"] != "deferred_lossy"),
    }
    payload = {
        "schema_version": "1.0",
        "round": analysis.get("round", 1) if isinstance(analysis, dict) else 1,
        "mode": analysis.get("mode"),
        "optimization_analysis_ref": "artifacts/optimization_analysis.json",
        "experiment_reports_ref": "artifacts/experiment_reports.json",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": summary,
        "compound_replan_candidates": compound_candidates,
        "reviews": reviews,
    }
    out_json = args.json or os.path.join(args.out_dir, "artifacts", "experiment_review.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    write_markdown(os.path.join(args.out_dir, "experiment_review.md"), payload)
    print(json.dumps({"out_dir": os.path.abspath(args.out_dir), "ok": True, "summary": summary,
                      "json": os.path.abspath(out_json)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
