#!/usr/bin/env python3
"""生成离线自包含 HTML 总报告（final_report.html）并按白名单清理临时实验产物。

核心呈现：
  - 顶部 KPI（Baseline / Final / 加速比 / Roofline 理论极限 T_hw / 理论上限达成率 / 精度门禁 / Patch 数）
  - 第 1 节：性能对比与 Roofline v2.0 理论最大值（三层下界条形图、理论最大加速比/吞吐/达成率总表、
    芯片硬件理论峰值 vs 实测校准表、分段 Roofline 理论上限表、6 桶诊断与优化建议）
  - 第 2 节：14 份各阶段 Markdown 详细报告索引表 + 可折叠 final_report.md 原文
  - 第 3 节：4-Expert 无损多 Agent 优化摘要（含拦截的有损项）
  - 第 4 节：最优性能 Profiling（prof/final/）与 Baseline vs Final 指标对比
  - 可选：Cost Ledger 成本账本

默认保留白名单：final_report.html + 阶段 MD 报告 + prof/final/ + patches/（--no-keep-patches 可一并移除）。
仅使用 Python 标准库；零外部 CDN 依赖。
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from typing import Any

STAGE_REPORTS: list[tuple[str, str, str]] = [
    ("P0", "env_intake_report.md", "环境接入、卡状态、模型口径与经验召回"),
    ("P1", "pipeline_breakdown.md", "调用链、模型结构图、file:line 与打点位"),
    ("P2", "baseline_report.md", "无打点权威基线、抖动校验与分段拆解"),
    ("P3", "slo_feasibility.md", "Roofline v2.0 硬件校准与 SLO 可行性判定"),
    ("P4", "profiling_analysis.md", "Baseline Profiling 瓶颈分型与热点算子"),
    ("P4", "optimization_analysis.md", "双轨优化点分析、排序与 do_not_pursue"),
    ("P4", "experiment_review.md", "独立裁判实验复核结论（accept/retry/rollback）"),
    ("P5", "expert_plan.md", "4-Expert 无损路由、冲突组与 Wave 租约计划"),
    ("P5", "optimization_ledger.md", "P5a 单点 / P5b 串行叠加实验台账"),
    ("P5", "invasive_candidates.md", "未自动实施的侵入性优化决策清单"),
    ("P7", "precision_report.md", "分级精度门禁对比与逐层排查轨迹"),
    ("P7", "stack_verification.md", "Patch 栈集成验证与全栈复测报告"),
    ("P7.5", "final_profiling_analysis.md", "Baseline vs Final 瓶颈迁移分析"),
    ("P7.5", "optimization_verification.md", "逐优化点 Profiling 机制生效矩阵"),
]

STAGE_REPORT_FILENAMES = {fname for _, fname, _ in STAGE_REPORTS}


def _load_json(path: str) -> dict[str, Any] | None:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _load_text(path: str) -> str:
    if not os.path.isfile(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return handle.read()
    except OSError:
        return ""


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else "-"), quote=True)


def _fmt_num(val: Any, suffix: str = "") -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if abs(val) >= 100:
            return f"{val:.2f}{suffix}"
        if abs(val) >= 1:
            return f"{val:.3f}{suffix}"
        return f"{val:.4f}{suffix}"
    return "-"


def _fmt_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _extract_metric_value(obj: Any, *keys: str) -> float | None:
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return float(obj)
    if isinstance(obj, dict):
        for k in keys:
            v = obj.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
    return None


def _parse_bound_from_md(md_text: str, bound_name: str) -> float | None:
    if not md_text:
        return None
    pat = re.compile(rf"`?{re.escape(bound_name)}`?[^\n|]*\|\s*`?([0-9]+(?:\.[0-9]+)?)\s*(?:ms)?`?", re.I)
    m = pat.search(md_text)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def _extract_roofline(
    slo: dict[str, Any],
    final_summary: dict[str, Any],
    slo_md: str,
) -> dict[str, Any]:
    """3 级回退提取 Roofline 数据：slo_feasibility.json -> final_summary['roofline'] -> slo_feasibility.md。"""
    bounds = slo.get("bounds") if isinstance(slo.get("bounds"), dict) else {}
    rf_sum = final_summary.get("roofline") if isinstance(final_summary.get("roofline"), dict) else {}

    t_emp = _extract_metric_value(bounds.get("T_emp"), "value_ms")
    if t_emp is None:
        t_emp = _extract_metric_value(rf_sum, "t_emp_ms", "T_emp_ms")
    if t_emp is None:
        t_emp = _parse_bound_from_md(slo_md, "T_emp")

    t_hw_ach = _extract_metric_value(bounds.get("T_hw_achievable"), "value_ms")
    if t_hw_ach is None:
        t_hw_ach = _extract_metric_value(rf_sum, "t_hw_achievable_ms", "T_hw_achievable_ms")
    if t_hw_ach is None:
        t_hw_ach = _parse_bound_from_md(slo_md, "T_hw_achievable")

    t_hw = _extract_metric_value(bounds.get("T_hw"), "value_ms")
    if t_hw is None:
        t_hw = _extract_metric_value(rf_sum, "t_hw_ms", "T_hw_ms")
    if t_hw is None:
        t_hw = _parse_bound_from_md(slo_md, "T_hw")

    verdict = slo.get("verdict") if isinstance(slo.get("verdict"), dict) else {}
    hw = slo.get("hardware") if isinstance(slo.get("hardware"), dict) else {}
    spec = hw.get("spec") if isinstance(hw.get("spec"), dict) else {}
    ach = hw.get("achievable") if isinstance(hw.get("achievable"), dict) else {}
    cal = hw.get("calibration") if isinstance(hw.get("calibration"), dict) else {}
    ratios = cal.get("ratios") if isinstance(cal.get("ratios"), dict) else {}
    if not spec and isinstance(rf_sum.get("hardware_peak"), dict):
        spec = rf_sum["hardware_peak"]

    t_hw_info = bounds.get("T_hw") if isinstance(bounds.get("T_hw"), dict) else {}
    t_hw_method = t_hw_info.get("method") or rf_sum.get("method") or "-"
    t_hw_status = t_hw_info.get("status") or rf_sum.get("status") or "-"

    stage_bounds = slo.get("stage_bounds") if isinstance(slo.get("stage_bounds"), list) else []
    diag = slo.get("roofline_diagnosis") if isinstance(slo.get("roofline_diagnosis"), dict) else {}
    bound_profile = diag.get("bound_profile") if isinstance(diag.get("bound_profile"), dict) else {}
    directions = diag.get("recommended_directions") if isinstance(diag.get("recommended_directions"), list) else []

    return {
        "chip": hw.get("chip") or rf_sum.get("chip") or "-",
        "dtype": hw.get("dtype") or "-",
        "slo_state": verdict.get("state") or rf_sum.get("slo_state") or "-",
        "limiting_resource": verdict.get("limiting_resource") or rf_sum.get("limiting_resource") or "-",
        "limiting_stage": verdict.get("limiting_stage") or rf_sum.get("limiting_stage") or "-",
        "t_emp": t_emp,
        "t_hw_ach": t_hw_ach,
        "t_hw": t_hw,
        "t_hw_method": t_hw_method,
        "t_hw_status": t_hw_status,
        "spec": spec,
        "ach": ach,
        "cal_status": cal.get("status") or "-",
        "ratios": ratios,
        "stage_bounds": stage_bounds,
        "bound_profile": bound_profile,
        "directions": directions,
    }


def _bar_row(label: str, value_ms: float | None, max_ms: float, color: str, note: str = "") -> str:
    if value_ms is None or max_ms <= 0:
        return ""
    pct = max(2.0, min(100.0, value_ms / max_ms * 100.0))
    return (
        f'<div class="bar-row">'
        f'<div class="bar-head"><span>{_esc(label)}</span>'
        f'<span class="mono">{_fmt_num(value_ms, " ms")}'
        f'{" · " + _esc(note) if note else ""}</span></div>'
        f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;background:{color};"></div></div>'
        f'</div>'
    )


def build_html_report(out_dir: str, keep_patches: bool = True) -> str:
    final_summary = _load_json(os.path.join(out_dir, "final_summary.json")) or {}
    baseline_doc = _load_json(os.path.join(out_dir, "baseline.json")) or {}
    slo = _load_json(os.path.join(out_dir, "artifacts", "slo_feasibility.json")) or {}
    slo_md = _load_text(os.path.join(out_dir, "slo_feasibility.md"))
    expert_plan = _load_json(os.path.join(out_dir, "artifacts", "expert_plan.json")) or {}
    prof_compare = _load_json(os.path.join(out_dir, "artifacts", "profile_compare.json")) or {}
    cost_ledger = _load_json(os.path.join(out_dir, "artifacts", "cost_ledger.json")) or {}
    final_manifest = _load_json(os.path.join(out_dir, "prof", "final", "manifest.json")) or {}
    final_md = _load_text(os.path.join(out_dir, "final_report.md"))

    # Executive metadata
    model_raw = final_summary.get("model")
    if isinstance(model_raw, dict):
        model_name = model_raw.get("name") or model_raw.get("model_name") or "-"
    else:
        model_name = model_raw or slo.get("model") or "-"
    mode = final_summary.get("mode") or baseline_doc.get("mode") or slo.get("mode") or expert_plan.get("mode") or "-"
    tput_unit = "steps/s" if mode == "training" else "runs/s"

    # Baseline & Final latency extraction (all schema variants)
    base_obj_sum = final_summary.get("baseline")
    base_ms = _extract_metric_value(base_obj_sum, "value_ms", "mean_ms", "e2e_ms_mean", "value")
    if base_ms is None and isinstance(base_obj_sum, dict):
        s_step = _extract_metric_value(base_obj_sum, "s_per_step_mean")
        if s_step is not None:
            base_ms = s_step * 1000.0
    if base_ms is None:
        base_ms = _extract_metric_value(final_summary, "baseline_ms", "baseline_p2_ms")
    if base_ms is None:
        base_obj = baseline_doc.get("baseline") if isinstance(baseline_doc.get("baseline"), dict) else {}
        base_ms = _extract_metric_value(base_obj, "mean_ms")
        if base_ms is None:
            s_step = _extract_metric_value(base_obj, "mean_s_per_step")
            if s_step is not None:
                base_ms = s_step * 1000.0
    if base_ms is None:
        base_ms = _extract_metric_value(slo.get("baseline"), "value_ms", "value")

    final_obj_sum = final_summary.get("final")
    final_ms = _extract_metric_value(final_obj_sum, "value_ms", "mean_ms", "e2e_ms_mean", "value")
    if final_ms is None and isinstance(final_obj_sum, dict):
        s_step = _extract_metric_value(final_obj_sum, "s_per_step_mean")
        if s_step is not None:
            final_ms = s_step * 1000.0
    if final_ms is None:
        final_ms = _extract_metric_value(final_summary, "final_ms")

    best_ms = _extract_metric_value(final_obj_sum, "best_ms")
    if best_ms is None:
        best_ms = _extract_metric_value(final_summary, "final_best_ms")

    speedup = _extract_metric_value(final_obj_sum, "speedup")
    if speedup is None and base_ms and final_ms and final_ms > 0:
        speedup = base_ms / final_ms

    gain_pct = None
    if base_ms and final_ms and base_ms > 0:
        gain_pct = (base_ms - final_ms) / base_ms * 100.0

    # Precision (supports precision.cosine and precision.value)
    prec_obj = final_summary.get("precision") if isinstance(final_summary.get("precision"), dict) else {}
    prec_pass = prec_obj.get("pass")
    if prec_pass is None:
        prec_pass = prec_obj.get("passed")
    prec_label = "PASS" if prec_pass is True else ("FAIL" if prec_pass is False else "N/A")
    prec_cls = "ok" if prec_pass is True else ("bad" if prec_pass is False else "muted")
    prec_cos = _extract_metric_value(prec_obj, "cosine", "value")

    # Patches count
    patches_raw = final_summary.get("patches")
    if isinstance(patches_raw, list):
        patch_count: Any = len(patches_raw)
    elif isinstance(patches_raw, dict):
        patch_count = patches_raw.get("count")
        if patch_count is None and isinstance(patches_raw.get("applied"), list):
            patch_count = len(patches_raw["applied"])
        if patch_count is None:
            patch_count = patches_raw.get("applied_count", "-")
    else:
        patches_dir = os.path.join(out_dir, "patches")
        if os.path.isdir(patches_dir):
            patch_count = len([f for f in os.listdir(patches_dir) if f.endswith(".patch") and f != "all.patch"])
        else:
            patch_count = "-"

    # Roofline v2.0 theoretical maximum metrics
    rf = _extract_roofline(slo, final_summary, slo_md)
    t_emp = rf["t_emp"]
    t_hw_ach = rf["t_hw_ach"]
    t_hw = rf["t_hw"]

    theo_max_speedup = (base_ms / t_hw) if (base_ms and t_hw and t_hw > 0) else None
    ach_max_speedup = (base_ms / t_hw_ach) if (base_ms and t_hw_ach and t_hw_ach > 0) else None
    theo_max_tput = (1000.0 / t_hw) if (t_hw and t_hw > 0) else None
    final_hw_att = (t_hw / final_ms * 100.0) if (t_hw and final_ms and final_ms > 0) else None
    final_ach_att = (t_hw_ach / final_ms * 100.0) if (t_hw_ach and final_ms and final_ms > 0) else None

    # Theoretical KPI cards
    rf_kpi_val = _fmt_num(t_hw, " ms") if t_hw is not None else "未产出"
    rf_kpi_sub = (
        f'理论最大 {theo_max_speedup:.2f}x · {theo_max_tput:.3f} {tput_unit}'
        if (theo_max_speedup and theo_max_tput is not None)
        else ("请运行 P3 compute_slo_bounds.py" if t_hw is None else f"method={rf['t_hw_method']}")
    )
    att_kpi_val = f"{final_hw_att:.1f}%" if final_hw_att is not None else "-"
    att_kpi_sub = f"工程可达达成率 {final_ach_att:.1f}%" if final_ach_att is not None else "物理 T_hw / Final 实测"

    # Visual bars
    vals_for_max = [v for v in (base_ms, final_ms, t_emp, t_hw_ach, t_hw) if v is not None and v > 0]
    max_ms = max(vals_for_max) if vals_for_max else 0.0
    bars_html = "".join([
        _bar_row("Baseline（优化前实测）", base_ms, max_ms, "#3b82f6"),
        _bar_row(
            "Final（最终优化实测）",
            final_ms,
            max_ms,
            "#10b981",
            (f"加速 {speedup:.2f}x / 提速 {gain_pct:.2f}%" if speedup and gain_pct is not None else "")
            + (f"（best {_fmt_num(best_ms, ' ms')}）" if best_ms is not None else ""),
        ),
        _bar_row("T_emp（经验下界 · Computing + Comm）", t_emp, max_ms, "#06b6d4"),
        _bar_row(
            "T_hw_achievable（工程可达最优 · 含 CPU）",
            t_hw_ach,
            max_ms,
            "#f59e0b",
            f"工程最大加速 {ach_max_speedup:.2f}x" if ach_max_speedup else "",
        ),
        _bar_row(
            "T_hw（物理理论极限 · Roofline）",
            t_hw,
            max_ms,
            "#22c55e",
            f"理论最大加速 {theo_max_speedup:.2f}x（{rf['t_hw_status']} / {rf['t_hw_method']}）"
            if theo_max_speedup else "",
        ),
    ]) or '<p class="muted">暂无可用的性能与 Roofline 数值。</p>'

    # Theoretical maximum summary table
    def _tier_row(label: str, ms_val: float | None, badge: str = "") -> str:
        if ms_val is None or ms_val <= 0:
            return f'<tr><td>{_esc(label)} {badge}</td><td class="mono">-</td><td class="mono">-</td><td class="mono">-</td><td class="mono">-</td><td class="mono">-</td></tr>'
        tput = 1000.0 / ms_val
        sp = f"{base_ms / ms_val:.2f}x" if base_ms else "-"
        att = f"{t_hw / ms_val * 100.0:.1f}%" if t_hw else "-"
        gap = f"{ms_val - t_hw:.2f} ms" if (t_hw is not None and ms_val >= t_hw) else ("0.00 ms" if t_hw is not None else "-")
        return (
            f'<tr><td>{_esc(label)} {badge}</td>'
            f'<td class="mono">{_fmt_num(ms_val, " ms")}</td>'
            f'<td class="mono">{tput:.3f} {tput_unit}</td>'
            f'<td class="mono">{sp}</td>'
            f'<td class="mono">{att}</td>'
            f'<td class="mono">{gap}</td></tr>'
        )

    theo_table_html = (
        '<h3>理论最大性能与达成率对比总表（Roofline Theoretical Maximum）</h3>'
        '<table><thead><tr>'
        f'<th>性能档位</th><th>时延 / 步时 (ms)</th><th>等效吞吐 ({tput_unit})</th>'
        '<th>相对基线加速比</th><th>物理理论达成率 (T_hw / T)</th><th>距物理极限剩余空间</th>'
        '</tr></thead><tbody>'
        + _tier_row("Baseline（调优前基线）", base_ms)
        + _tier_row("Final（当前最优实测）", final_ms, '<span class="pill ok">实测</span>')
        + _tier_row("T_emp（经验下界）", t_emp, '<span class="pill info">经验</span>')
        + _tier_row("T_hw_achievable（工程可达最优）", t_hw_ach, '<span class="pill warn">可达</span>')
        + _tier_row("T_hw（物理理论极限）", t_hw, '<span class="pill ok">理论最大</span>')
        + '</tbody></table>'
        + f'<p class="muted">主导限制资源：<code class="mono">{_esc(rf["limiting_resource"])}</code> · 主导受限阶段：<code class="mono">{_esc(rf["limiting_stage"])}</code> · 计算方式：<code class="mono">{_esc(rf["t_hw_method"])}</code>（状态：<code class="mono">{_esc(rf["t_hw_status"])}</code>）</p>'
    )

    # Hardware theoretical peaks vs calibrated table
    hw_table_html = ""
    spec = rf["spec"]
    ach = rf["ach"]
    ratios = rf["ratios"]
    if spec or ach:
        hw_dims = [
            ("Cube 峰值算力 (TFLOPS)", "cube_peak_tflops", "cube_tflops", "cube"),
            ("Vector 峰值算力 (TFLOPS)", "vector_peak_tflops", "vector_tflops", "vector"),
            ("HBM 显存带宽 (GB/s)", "peak_hbm_bandwidth_gbps", "hbm_bandwidth_gbps", "hbm"),
            ("互联带宽 (GB/s)", "comm_bandwidth_gbps", "comm_bandwidth_gbps", "comm"),
        ]
        rows = []
        for label, s_key, a_key, r_key in hw_dims:
            s_val = spec.get(s_key)
            a_val = ach.get(a_key)
            r_val = ratios.get(r_key)
            if s_val is None and a_val is None:
                continue
            r_str = f"{r_val * 100.0:.1f}%" if isinstance(r_val, (int, float)) else "-"
            status_pill = '<span class="pill ok">正常</span>'
            if isinstance(r_val, (int, float)) and (r_val < 0.50 or r_val > 1.35):
                status_pill = '<span class="pill bad">异常</span>'
            elif r_val is None:
                status_pill = '<span class="pill muted">规格表</span>'
            rows.append(
                f'<tr><td>{_esc(label)}</td>'
                f'<td class="mono">{_fmt_num(s_val)}</td>'
                f'<td class="mono">{_fmt_num(a_val)}</td>'
                f'<td class="mono">{r_str}</td>'
                f'<td>{status_pill}</td></tr>'
            )
        if rows:
            hw_table_html = (
                f'<h3>芯片硬件理论峰值 vs 实测校准（{_esc(rf["chip"])} / {_esc(rf["dtype"])} · 状态: {_esc(rf["cal_status"])}）</h3>'
                '<table><thead><tr><th>硬件维度</th><th>理论规格峰值</th><th>实测 / 可达峰值</th><th>实测/规格比</th><th>状态</th></tr></thead>'
                f'<tbody>{"".join(rows)}</tbody></table>'
            )

    # Piecewise stage_bounds table
    stage_bounds_html = ""
    if rf["stage_bounds"]:
        sb_rows = "".join(
            f'<tr><td class="mono bold">{_esc(s.get("stage"))}</td>'
            f'<td class="mono">{_fmt_num(s.get("t_cube_ms"))}</td>'
            f'<td class="mono">{_fmt_num(s.get("t_vec_ms"))}</td>'
            f'<td class="mono">{_fmt_num(s.get("t_hbm_ms"))}</td>'
            f'<td class="mono">{_fmt_num(s.get("t_comm_ms"))}</td>'
            f'<td class="mono">{_fmt_num(s.get("t_spec_ms"))}</td>'
            f'<td class="mono">{_fmt_num(s.get("t_achievable_ms"))}</td>'
            f'<td class="mono">{_fmt_num(s.get("actual_ms"))}</td>'
            f'<td class="mono">{_fmt_num(s.get("headroom_ms"))}</td>'
            f'<td class="mono">{_esc(s.get("limiting_resource"))}</td></tr>'
            for s in rf["stage_bounds"]
            if isinstance(s, dict)
        )
        if sb_rows:
            stage_bounds_html = (
                '<h3>分段 Roofline 理论上限（Piecewise Stage Bounds）</h3>'
                '<table><thead><tr>'
                '<th>组件阶段</th><th>Cube (ms)</th><th>Vector (ms)</th><th>HBM (ms)</th><th>Comm (ms)</th>'
                '<th>理论物理下界</th><th>工程可达下界</th><th>实测耗时</th><th>优化空间</th><th>受限维</th>'
                f'</tr></thead><tbody>{sb_rows}</tbody></table>'
            )

    # Roofline 6-bucket diagnosis
    bucket_html = ""
    if rf["bound_profile"]:
        cells = "".join(
            f'<div class="mini-card"><div class="mono bold">{_esc(k)}</div>'
            f'<div class="val">{_fmt_num(v, "%")}</div></div>'
            for k, v in rf["bound_profile"].items()
        )
        dir_html = (
            '<ul class="list">' + "".join(f'<li>{_esc(d)}</li>' for d in rf["directions"]) + '</ul>'
            if rf["directions"] else ""
        )
        bucket_html = f'<h3>Roofline v2.0 6 桶诊断</h3><div class="mini-grid">{cells}</div>{dir_html}'

    # 4-Expert section
    expert_html = ""
    if expert_plan:
        active_ex = expert_plan.get("active_experts", [])
        pruned_ex = [p.get("expert_role") for p in expert_plan.get("pruned_experts", []) if isinstance(p, dict)]
        deferred = expert_plan.get("deferred_lossy_items", [])
        stack_order = expert_plan.get("stack_order", [])
        stack_rows = "".join(
            f'<tr><td class="mono">{_esc(s.get("order"))}</td>'
            f'<td class="mono">L{_esc(s.get("edit_layer"))}</td>'
            f'<td class="mono">{_esc(s.get("id"))}</td>'
            f'<td>{_esc(s.get("name"))}</td>'
            f'<td class="mono">{_esc(s.get("expert_role"))}</td>'
            f'<td class="mono">{_esc(s.get("precision_gate"))}</td></tr>'
            for s in stack_order
        )
        def_rows = "".join(
            f'<li><span class="mono bold">{_esc(d.get("id"))}</span> {_esc(d.get("name"))} '
            f'<span class="muted">（{_esc(d.get("reason"))}）</span></li>'
            for d in deferred
        )
        expert_html = (
            '<section class="card">'
            '<h2>3. 4-Expert 无损多 Agent 优化摘要</h2>'
            '<div class="pill-row">'
            f'<span class="pill ok">lossless_only={_esc(expert_plan.get("lossless_only", True))}</span>'
            f'<span class="pill info">活跃专家: {_esc(", ".join(active_ex) or "-")}</span>'
            f'<span class="pill muted">已裁剪: {_esc(", ".join(str(x) for x in pruned_ex) or "无")}</span>'
            f'<span class="pill warn">拦截有损项: {len(deferred)}</span>'
            '</div>'
            + (
                f'<table><thead><tr><th>顺序</th><th>Layer</th><th>ID</th><th>优化项</th><th>专家</th><th>精度门禁</th></tr></thead>'
                f'<tbody>{stack_rows}</tbody></table>'
                if stack_rows else '<p class="muted">无叠加项记录。</p>'
            )
            + (f'<h3>已拦截有损项（默认不执行）</h3><ul class="list">{def_rows}</ul>' if def_rows else '')
            + '</section>'
        )

    # Profile compare delta (supports both nested step_trace_time from profile_compare.py and flat numeric dicts)
    prof_delta_html = ""
    if prof_compare:
        b_raw = prof_compare.get("baseline") if isinstance(prof_compare.get("baseline"), dict) else {}
        f_raw = prof_compare.get("final") if isinstance(prof_compare.get("final"), dict) else {}
        d_raw = prof_compare.get("delta") if isinstance(prof_compare.get("delta"), dict) else {}
        if isinstance(b_raw.get("step_trace_time"), dict) or isinstance(f_raw.get("step_trace_time"), dict):
            b = b_raw.get("step_trace_time") if isinstance(b_raw.get("step_trace_time"), dict) else {}
            f = f_raw.get("step_trace_time") if isinstance(f_raw.get("step_trace_time"), dict) else {}
            d_ms = d_raw.get("step_trace_time_ms") if isinstance(d_raw.get("step_trace_time_ms"), dict) else {}
            d_pct = d_raw.get("step_trace_time_pct") if isinstance(d_raw.get("step_trace_time_pct"), dict) else {}
            keys = sorted(set(b) | set(f) | set(d_ms))
            numeric_keys = [
                k for k in keys
                if (isinstance(b.get(k), (int, float)) and not isinstance(b.get(k), bool))
                or (isinstance(f.get(k), (int, float)) and not isinstance(f.get(k), bool))
            ]
            if numeric_keys:
                rows = []
                for k in numeric_keys[:16]:
                    bv, fv = b.get(k), f.get(k)
                    dv = d_ms.get(k)
                    if dv is None and isinstance(bv, (int, float)) and isinstance(fv, (int, float)):
                        dv = fv - bv
                    dp = d_pct.get(k)
                    d_str = _fmt_num(dv)
                    if isinstance(dp, (int, float)) and not isinstance(dp, bool):
                        d_str = f"{d_str} ({dp:+.1f}%)"
                    rows.append(
                        f'<tr><td class="mono">{_esc(k)}</td>'
                        f'<td class="mono">{_fmt_num(bv)}</td>'
                        f'<td class="mono">{_fmt_num(fv)}</td>'
                        f'<td class="mono">{_esc(d_str)}</td></tr>'
                    )
                prof_delta_html = (
                    '<h3>Baseline vs Final Profile 指标对比（step_trace_time）</h3>'
                    '<table><thead><tr><th>指标</th><th>Baseline</th><th>Final</th><th>Delta</th></tr></thead>'
                    f'<tbody>{"".join(rows)}</tbody></table>'
                )
        else:
            b, f, d = b_raw, f_raw, d_raw
            keys = sorted(set(b) | set(f) | set(d))
            numeric_keys = [
                k for k in keys
                if (isinstance(b.get(k), (int, float)) and not isinstance(b.get(k), bool))
                or (isinstance(f.get(k), (int, float)) and not isinstance(f.get(k), bool))
            ]
            if numeric_keys:
                rows = "".join(
                    f'<tr><td class="mono">{_esc(k)}</td>'
                    f'<td class="mono">{_fmt_num(b.get(k))}</td>'
                    f'<td class="mono">{_fmt_num(f.get(k))}</td>'
                    f'<td class="mono">{_fmt_num(d.get(k))}</td></tr>'
                    for k in numeric_keys[:12]
                )
                prof_delta_html = (
                    '<h3>Baseline vs Final Profile 指标对比</h3>'
                    '<table><thead><tr><th>指标</th><th>Baseline</th><th>Final</th><th>Delta</th></tr></thead>'
                    f'<tbody>{rows}</tbody></table>'
                )

    # Per-stage Markdown reports table
    stage_rows_list = []
    present_md_count = 0
    for stage, fname, desc in STAGE_REPORTS:
        fpath = os.path.join(out_dir, fname)
        if os.path.isfile(fpath):
            present_md_count += 1
            size = _fmt_size(os.path.getsize(fpath))
            link = f'<a href="{_esc(fname)}">{_esc(fname)}</a>'
            status = '<span class="pill ok">已生成</span>'
        else:
            size = "-"
            link = f'<span class="muted mono">{_esc(fname)}</span>'
            status = '<span class="pill muted">未生成</span>'
        stage_rows_list.append(
            f'<tr><td class="mono bold">{_esc(stage)}</td>'
            f'<td class="mono">{link}</td>'
            f'<td>{_esc(desc)}</td>'
            f'<td class="mono">{size}</td>'
            f'<td>{status}</td></tr>'
        )
    stage_rows_html = "".join(stage_rows_list)

    # Best-performance profiling directory
    prof_final_dir = os.path.join(out_dir, "prof", "final")
    if os.path.isdir(prof_final_dir):
        items = []
        for root, _, files in os.walk(prof_final_dir):
            for name in sorted(files):
                rel = os.path.relpath(os.path.join(root, name), out_dir).replace(os.sep, "/")
                sz = _fmt_size(os.path.getsize(os.path.join(root, name)))
                items.append(f'<li><a class="mono" href="{_esc(rel)}">{_esc(rel)}</a> <span class="muted">({sz})</span></li>')
        manifest_rows = "".join(
            f'<tr><td class="mono">{_esc(k)}</td><td class="mono">{_esc(json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)}</td></tr>'
            for k, v in final_manifest.items()
        )
        prof_files_html = (
            f'<p><span class="pill ok">已保留</span> 最优性能 Profiling 目录：<a class="mono" href="prof/final/">prof/final/</a>（共 {len(items)} 个文件）</p>'
            + (f'<h3>prof/final/manifest.json 摘要</h3><table><thead><tr><th>字段</th><th>值</th></tr></thead><tbody>{manifest_rows}</tbody></table>' if manifest_rows else '')
            + (f'<details><summary>展开文件列表（{len(items)}）</summary><ul class="list">{"".join(items)}</ul></details>' if items else '')
        )
    else:
        prof_files_html = '<p class="muted">未检测到 <code>prof/final/</code> 目录。</p>'

    # Optional Cost Ledger (supports both legacy totals dict and cost_ledger.py entries list)
    cost_html = ""
    if cost_ledger:
        if isinstance(cost_ledger.get("totals"), dict):
            totals = cost_ledger["totals"]
        elif isinstance(cost_ledger.get("entries"), list):
            entries = [e for e in cost_ledger["entries"] if isinstance(e, dict)]
            total_ch = sum(float(e.get("card_hours", 0.0) or 0.0) for e in entries)
            accepted_ch = sum(float(e.get("card_hours", 0.0) or 0.0) for e in entries if e.get("outcome") == "accepted")
            wasted_ch = sum(float(e.get("card_hours", 0.0) or 0.0) for e in entries if e.get("outcome") in ("rejected", "failed", "inconclusive"))
            overhead_ch = sum(float(e.get("card_hours", 0.0) or 0.0) for e in entries if e.get("outcome") == "overhead")
            total_in = sum(int(e.get("llm_input_tokens", 0) or 0) for e in entries)
            total_out = sum(int(e.get("llm_output_tokens", 0) or 0) for e in entries)
            total_tok = sum(int(e.get("llm_tokens", int(e.get("llm_input_tokens", 0) or 0) + int(e.get("llm_output_tokens", 0) or 0)) or 0) for e in entries)
            totals = {
                "entry_count": len(entries),
                "total_card_hours": round(total_ch, 6),
                "accepted_card_hours": round(accepted_ch, 6),
                "wasted_card_hours": round(wasted_ch, 6),
                "overhead_card_hours": round(overhead_ch, 6),
                "wasted_card_hours_pct": round(wasted_ch / total_ch * 100.0, 2) if total_ch > 0 else 0.0,
                "total_llm_input_tokens": total_in,
                "total_llm_output_tokens": total_out,
                "total_llm_tokens": total_tok,
            }
        else:
            totals = cost_ledger
        rows = "".join(
            f'<tr><td class="mono">{_esc(k)}</td><td class="mono">{_esc(v)}</td></tr>'
            for k, v in totals.items()
            if not isinstance(v, (dict, list))
        )
        if rows:
            cost_html = (
                '<section class="card"><h2>5. 成本账本摘要（Cost Ledger）</h2>'
                f'<table><thead><tr><th>指标</th><th>数值</th></tr></thead><tbody>{rows}</tbody></table></section>'
            )

    conclusion_raw = final_summary.get("conclusion")
    conclusion_text = conclusion_raw if isinstance(conclusion_raw, str) else json.dumps(conclusion_raw, ensure_ascii=False) if conclusion_raw else ""
    md_details_html = (
        f'<details><summary>展开原始终局报告（final_report.md，{len(final_md)} 字符）</summary>'
        f'<pre class="md-pre">{_esc(final_md)}</pre></details>'
        if final_md else ""
    )

    patches_note = "已保留（patches/）" if keep_patches else "已按 --no-keep-patches 移除"
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    deliverable_meta = {
        "schema_version": 1,
        "model": model_name,
        "mode": mode,
        "baseline_ms": base_ms,
        "final_ms": final_ms,
        "best_ms": best_ms,
        "speedup": round(speedup, 4) if speedup is not None else None,
        "gain_pct": round(gain_pct, 2) if gain_pct is not None else None,
        "roofline": {
            "chip": rf["chip"],
            "dtype": rf["dtype"],
            "slo_state": rf["slo_state"],
            "T_emp_ms": t_emp,
            "T_hw_achievable_ms": t_hw_ach,
            "T_hw_ms": t_hw,
            "limiting_resource": rf["limiting_resource"],
            "limiting_stage": rf["limiting_stage"],
        },
        "precision": {"pass": prec_pass, "cosine": prec_cos},
        "patch_count": patch_count,
        "stage_reports_present": present_md_count,
        "generated_at": generated_at,
    }
    embedded_meta_json = json.dumps(deliverable_meta, ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>NPU 调优总体报告 · {_esc(model_name)}</title>
  <style>
    :root {{
      --bg: #f8fafc; --card: #ffffff; --sub: #f1f5f9; --border: #e2e8f0;
      --fg: #0f172a; --muted: #475569; --accent: #2563eb;
      --ok-bg: #dcfce7; --ok-fg: #166534; --warn-bg: #fef3c7; --warn-fg: #92400e;
      --bad-bg: #fee2e2; --bad-fg: #991b1b; --info-bg: #dbeafe; --info-fg: #1e40af;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #0b1120; --card: #111827; --sub: #1f2937; --border: #334155;
        --fg: #f1f5f9; --muted: #94a3b8; --accent: #60a5fa;
        --ok-bg: #052e16; --ok-fg: #86efac; --warn-bg: #451a03; --warn-fg: #fcd34d;
        --bad-bg: #450a0a; --bad-fg: #fca5a5; --info-bg: #172554; --info-fg: #93c5fd;
      }}
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--fg); line-height: 1.55; }}
    .wrap {{ max-width: 1160px; margin: 0 auto; padding: 24px 16px 48px; display: flex; flex-direction: column; gap: 18px; }}
    header.card {{ border-top: 4px solid var(--accent); }}
    .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; }}
    h1 {{ margin: 4px 0 6px; font-size: 22px; }}
    h2 {{ margin: 0 0 12px; font-size: 16px; border-bottom: 1px solid var(--border); padding-bottom: 8px; }}
    h3 {{ margin: 16px 0 8px; font-size: 14px; color: var(--muted); }}
    p {{ margin: 6px 0; }}
    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.5px; }}
    .bold {{ font-weight: 600; }}
    .muted {{ color: var(--muted); font-size: 13px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-top: 12px; }}
    .kpi {{ background: var(--sub); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
    .kpi.highlight {{ border-color: var(--accent); }}
    .kpi .k {{ font-size: 12px; color: var(--muted); }}
    .kpi .v {{ font-size: 18px; font-weight: 700; margin-top: 3px; font-variant-numeric: tabular-nums; }}
    .kpi .s {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
    .pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }}
    .pill {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
    .pill.ok {{ background: var(--ok-bg); color: var(--ok-fg); }}
    .pill.warn {{ background: var(--warn-bg); color: var(--warn-fg); }}
    .pill.bad {{ background: var(--bad-bg); color: var(--bad-fg); }}
    .pill.info {{ background: var(--info-bg); color: var(--info-fg); }}
    .pill.muted {{ background: var(--sub); color: var(--muted); border: 1px solid var(--border); }}
    .bar-row {{ margin: 10px 0; }}
    .bar-head {{ display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 4px; gap: 8px; flex-wrap: wrap; }}
    .bar-track {{ height: 12px; background: var(--sub); border-radius: 6px; overflow: hidden; border: 1px solid var(--border); }}
    .bar-fill {{ height: 100%; border-radius: 6px; }}
    .mini-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 8px; }}
    .mini-card {{ background: var(--sub); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }}
    .mini-card .val {{ font-size: 15px; font-weight: 700; margin-top: 2px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 13px; display: block; overflow-x: auto; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; }}
    th {{ background: var(--sub); color: var(--muted); font-weight: 600; }}
    ul.list {{ margin: 6px 0; padding-left: 18px; font-size: 13px; }}
    ul.list li {{ margin: 4px 0; }}
    details {{ margin-top: 10px; }}
    summary {{ cursor: pointer; font-size: 13px; font-weight: 600; color: var(--accent); }}
    pre.md-pre {{ background: var(--sub); border: 1px solid var(--border); border-radius: 8px; padding: 12px; overflow-x: auto; white-space: pre-wrap; font-size: 12px; line-height: 1.5; }}
    footer {{ font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; padding-top: 6px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header class="card">
      <div class="pill-row">
        <span class="pill info">Ascend NPU · npu-skills</span>
        <span class="pill muted">mode: {_esc(mode)}</span>
        {("<span class=\"pill info\">模式: Best-Effort（无 SLO · 按 Roofline 工程上限收敛）</span>" if rf["slo_state"] == "best_effort" else f"<span class=\"pill muted\">SLO: {_esc(rf['slo_state'])}</span>")}
        <span class="pill ok">阶段 MD: {present_md_count}/{len(STAGE_REPORTS)}</span>
      </div>
      <h1>Ascend NPU 性能调优总体报告 · {_esc(model_name)}</h1>
      <p class="muted">本文件为离线自包含 HTML 总报告（零外部依赖），汇总端到端实测指标、<strong>Roofline v2.0 理论最大值与达成率</strong>、4-Expert 无损优化轨迹、各阶段 Markdown 详细报告链接与最优性能 Profiling。</p>
      <div class="kpi-grid">
        <div class="kpi"><div class="k">Baseline 基线</div><div class="v">{_fmt_num(base_ms, " ms")}</div></div>
        <div class="kpi"><div class="k">Final 最优实测</div><div class="v">{_fmt_num(final_ms, " ms")}</div><div class="s">{f"best {_fmt_num(best_ms, ' ms')}" if best_ms is not None else ""}</div></div>
        <div class="kpi"><div class="k">端到端加速比</div><div class="v">{f"{speedup:.2f}x" if speedup else "-"}</div><div class="s">{f"降幅 {gain_pct:.2f}%" if gain_pct is not None else ""}</div></div>
        <div class="kpi highlight"><div class="k">Roofline 理论极限 (T_hw)</div><div class="v">{_esc(rf_kpi_val)}</div><div class="s">{_esc(rf_kpi_sub)}</div></div>
        <div class="kpi highlight"><div class="k">理论上限达成率</div><div class="v">{_esc(att_kpi_val)}</div><div class="s">{_esc(att_kpi_sub)}</div></div>
        <div class="kpi"><div class="k">精度门禁</div><div class="v"><span class="pill {prec_cls}">{_esc(prec_label)}</span></div><div class="s">{f"cos={prec_cos:.4f}" if prec_cos is not None else ""}</div></div>
        <div class="kpi"><div class="k">已固化 Patch</div><div class="v">{_esc(patch_count)}</div></div>
      </div>
      {f'<p style="margin-top:12px;"><strong>总评结论：</strong>{_esc(conclusion_text)}</p>' if conclusion_text else ''}
    </header>

    <section class="card">
      <h2>1. 性能对比与 Roofline v2.0 理论最大值（Theoretical Maximum）</h2>
      {bars_html}
      {theo_table_html}
      {hw_table_html}
      {stage_bounds_html}
      {bucket_html}
    </section>

    <section class="card">
      <h2>2. 各阶段详细 Markdown 报告索引</h2>
      <p class="muted">以下报告均以独立 Markdown 文档保留在当前交付目录中，点击即可打开：</p>
      <table>
        <thead><tr><th>阶段</th><th>Markdown 报告</th><th>核心内容</th><th>大小</th><th>状态</th></tr></thead>
        <tbody>{stage_rows_html}</tbody>
      </table>
      {md_details_html}
    </section>

    {expert_html}

    <section class="card">
      <h2>4. 最优性能 Profiling（prof/final/）</h2>
      {prof_files_html}
      {prof_delta_html}
    </section>

    {cost_html}

    <footer>
      <span>生成时间：{_esc(generated_at)}</span>
      <span>交付保留策略：final_report.html + 阶段 MD 报告 + prof/final/ · patches/: {_esc(patches_note)}</span>
    </footer>
  </div>
  <script type="application/json" id="npu-skills-deliverable-meta">{embedded_meta_json}</script>
</body>
</html>
"""


def _is_kept_path(rel_posix: str, keep_patches: bool) -> bool:
    if rel_posix == "final_report.html":
        return True
    if rel_posix in STAGE_REPORT_FILENAMES:
        return True
    if rel_posix == "prof/final" or rel_posix.startswith("prof/final/"):
        return True
    if keep_patches and (rel_posix == "patches" or rel_posix.startswith("patches/")):
        return True
    return False


def _plan_prune(out_dir: str, keep_patches: bool) -> tuple[list[str], list[str]]:
    kept: list[str] = []
    removed: list[str] = []

    for entry in sorted(os.listdir(out_dir)):
        full = os.path.join(out_dir, entry)
        if entry == "prof" and os.path.isdir(full):
            for sub in sorted(os.listdir(full)):
                rel = f"prof/{sub}"
                if sub == "final":
                    kept.append(rel + ("/" if os.path.isdir(os.path.join(full, sub)) else ""))
                else:
                    removed.append(rel + ("/" if os.path.isdir(os.path.join(full, sub)) else ""))
            continue
        if _is_kept_path(entry, keep_patches):
            kept.append(entry + ("/" if os.path.isdir(full) else ""))
        else:
            removed.append(entry + ("/" if os.path.isdir(full) else ""))

    return kept, removed


def _execute_prune(out_dir: str, removed: list[str]) -> list[str]:
    deleted: list[str] = []
    for rel in removed:
        clean_rel = rel.rstrip("/")
        target = os.path.join(out_dir, clean_rel)
        if not os.path.lexists(target):
            continue
        if os.path.isdir(target) and not os.path.islink(target):
            shutil.rmtree(target)
        else:
            os.unlink(target)
        deleted.append(rel)

    prof_dir = os.path.join(out_dir, "prof")
    if os.path.isdir(prof_dir) and not os.listdir(prof_dir):
        os.rmdir(prof_dir)
    return deleted


def _check_prune_safety(out_dir: str) -> None:
    p5b_path = os.path.join(out_dir, "artifacts", "p5b_stack.json")
    if os.path.isfile(p5b_path):
        p5b = _load_json(p5b_path) or {}
        if p5b.get("pending_triage") is not None:
            raise RuntimeError(
                "P5b 存在未结案冲突分诊 (pending_triage)，禁止 --prune；请先完成 manage_stack_p5b.py resolve 或显式传 --force-prune"
            )
        triaging = [q.get("id") for q in (p5b.get("queue") or []) if isinstance(q, dict) and q.get("status") == "triaging"]
        if triaging:
            raise RuntimeError(
                f"P5b 队列存在 triaging 未结案项 {triaging}，禁止 --prune；请先完成分诊或显式传 --force-prune"
            )
    r5_markers = (
        os.path.join(out_dir, "agent", "experience_recall.json"),
        os.path.join(out_dir, "agent", "experience_recall_history.json"),
        os.path.join(out_dir, "agent", "experience_candidates.json"),
    )
    if any(os.path.isfile(p) for p in r5_markers):
        harvest_path = os.path.join(out_dir, "agent", "experience_harvest.json")
        harvest = _load_json(harvest_path) if os.path.isfile(harvest_path) else None
        if not isinstance(harvest, dict) or harvest.get("status") not in ("updated", "partial", "no_update"):
            raise RuntimeError(
                "检测到尚未完成 R5 经验回收（缺少有效 agent/experience_harvest.json），禁止 --prune 提前删除 agent/；"
                "请先运行 harvest_experience.py 完成 R5，或显式传 --force-prune"
            )


_SOURCE_ARTIFACTS = (
    "final_summary.json",
    "baseline.json",
    "final_report.md",
    os.path.join("artifacts", "slo_feasibility.json"),
    os.path.join("artifacts", "expert_plan.json"),
    os.path.join("artifacts", "profile_compare.json"),
    os.path.join("artifacts", "cost_ledger.json"),
)


def _archive_removed(out_dir: str, removed: list[str], archive_dir: str) -> list[str]:
    archived: list[str] = []
    os.makedirs(archive_dir, exist_ok=True)
    for rel in removed:
        clean_rel = rel.rstrip("/")
        src = os.path.join(out_dir, clean_rel)
        if not os.path.lexists(src):
            continue
        dst = os.path.join(archive_dir, clean_rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.isdir(src) and not os.path.islink(src):
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
        archived.append(rel)
    return archived


def finalize(
    out_dir: str,
    *,
    prune: bool = False,
    dry_run: bool = False,
    keep_patches: bool = True,
    force_prune: bool = False,
    archive_dir: str | None = None,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    if not os.path.isdir(out_dir):
        raise FileNotFoundError(f"输出目录不存在: {out_dir}")

    warnings: list[str] = []
    html_path = os.path.join(out_dir, "final_report.html")
    if not os.path.isdir(os.path.join(out_dir, "prof", "final")):
        warnings.append("未找到 prof/final/ 最优性能 Profiling 目录")

    has_any_source = any(os.path.isfile(os.path.join(out_dir, rel)) for rel in _SOURCE_ARTIFACTS)
    existing_html = _load_text(html_path)
    already_pruned = (
        not force_rebuild
        and not has_any_source
        and bool(existing_html.strip())
        and ("</html>" in existing_html.lower())
        and ("npu-skills-deliverable-meta" in existing_html or "Ascend NPU 性能调优总体报告" in existing_html)
    )

    rebuilt_html = False
    if already_pruned:
        html_content = existing_html
        warnings.append("检测到目录已清理且已有有效 final_report.html，已幂等保留原报告（如需强制重建请传 --force-rebuild）")
    else:
        html_content = build_html_report(out_dir, keep_patches=keep_patches)
        if not dry_run:
            with open(html_path, "w", encoding="utf-8") as handle:
                handle.write(html_content)
            if not os.path.isfile(html_path) or os.path.getsize(html_path) == 0:
                raise RuntimeError("final_report.html 生成失败或为空，已中止清理")
            rebuilt_html = True

    kept, removed = _plan_prune(out_dir, keep_patches=keep_patches)
    if "final_report.html" not in kept:
        kept.insert(0, "final_report.html")

    archived: list[str] = []
    pruned = False
    if prune and not dry_run:
        if not force_prune:
            _check_prune_safety(out_dir)
        if archive_dir and removed:
            archived = _archive_removed(out_dir, removed, os.path.abspath(archive_dir))
        removed = _execute_prune(out_dir, removed)
        pruned = True

    return {
        "ok": True,
        "out_dir": os.path.abspath(out_dir),
        "final_report_html": os.path.abspath(html_path),
        "html_bytes": len(html_content.encode("utf-8")),
        "keep_patches": keep_patches,
        "dry_run": dry_run,
        "already_pruned": already_pruned,
        "rebuilt_html": rebuilt_html,
        "pruned": pruned,
        "archive_dir": os.path.abspath(archive_dir) if archive_dir else None,
        "archived": archived,
        "kept": kept,
        "removed": removed,
        "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="生成离线 HTML 总报告并按白名单清理临时实验产物")
    parser.add_argument("--out-dir", required=True, help="调优输出目录（如 perf_reports/20261223）")
    parser.add_argument("--prune", action="store_true", help="生成 final_report.html 后删除白名单外的临时产物")
    parser.add_argument("--dry-run", action="store_true", help="仅预览将保留/删除的内容，不落盘不删除")
    parser.add_argument("--no-keep-patches", action="store_true", help="清理时一并删除 patches/ 目录")
    parser.add_argument("--force-prune", action="store_true", help="跳过 R5/P5b 前置完成度检查强制清理")
    parser.add_argument("--archive-dir", default=None, help="清理前先将被删原始产物归档复制到该目录")
    parser.add_argument("--force-rebuild", action="store_true", help="即使目录已清理仍强制重建 final_report.html")
    args = parser.parse_args()

    try:
        result = finalize(
            args.out_dir,
            prune=args.prune,
            dry_run=args.dry_run,
            keep_patches=not args.no_keep_patches,
            force_prune=args.force_prune,
            archive_dir=args.archive_dir,
            force_rebuild=args.force_rebuild,
        )
    except (OSError, RuntimeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
