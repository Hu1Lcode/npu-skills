#!/usr/bin/env python3
"""按阶段校验 `<out_dir>` 产物齐全性与关键字段合法性。

用法:
    python validate_artifacts.py --out-dir perf_reports/20260101 --stage P0
    python validate_artifacts.py --out-dir perf_reports/20260101 --stage P7.5
    python validate_artifacts.py --out-dir perf_reports/20260101 --stage R5
    python validate_artifacts.py --out-dir perf_reports/20260101 --stage all --json artifacts/validation.json

退出码: 0=通过, 1=有错误。`--strict` 会把 warning 也视为失败。
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sop_state import PHASES, validate_state  # noqa: E402

SKILLS_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PIPELINE_CHECK = os.path.join(
    SKILLS_ROOT, "npu-pipeline-analysis", "scripts", "check_pipeline_breakdown.py"
)
SLO_CHECK = os.path.join(
    SKILLS_ROOT, "npu-optimization-analysis", "scripts", "check_slo_feasibility.py"
)
OPTIMIZATION_ANALYSIS_CHECK = os.path.join(
    SKILLS_ROOT, "npu-optimization-analysis", "scripts", "check_optimization_analysis.py"
)
EXPERIMENT_REPORTS_CHECK = os.path.join(
    SKILLS_ROOT, "npu-op-optimize", "scripts", "check_experiment_reports.py"
)
VALID_SLO_STATES = {"feasible", "marginal", "best_effort", "infeasible", "undetermined"}
VALID_REVIEW_VERDICTS = {"accept", "promote_to_full", "retry", "rollback", "replan", "inconclusive", "deferred_lossy"}
NEGATED_EVIDENCE_RE = re.compile(
    r"(?:未在\s*p7|未测|未做|未验证|无成对|无净收益|无\s*e2e|没有净收益|no\s+paired|not\s+measured|no\s+e2e)",
    re.I,
)

VERIFICATION_STATUSES = {"verified", "mechanism_verified", "time_only", "failed"}
HARVEST_STATUSES = {"updated", "partial", "no_update"}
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


LITE_OPTIONAL_MD = {
    "env_intake_report.md",
    "baseline_report.md",
    "slo_feasibility.md",
    "optimization_analysis.md",
}


def execution_profile(out_dir):
    path = os.path.join(out_dir, "agent", "state.json")
    if not os.path.exists(path):
        return "full"
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        prof = data.get("execution_profile", "full") if isinstance(data, dict) else "full"
        return prof if prof in ("full", "lite") else "full"
    except (OSError, json.JSONDecodeError):
        return "full"


def require_file(out_dir, relative, errors, warnings=None):
    path = os.path.join(out_dir, relative)
    if not os.path.exists(path):
        if warnings is not None and relative in LITE_OPTIONAL_MD and execution_profile(out_dir) == "lite":
            warnings.append(f"[lite] 省略可选报告: {relative}")
        else:
            errors.append(f"缺少文件: {relative}")


def require_keys(payload, keys, label, errors):
    missing = keys - set(payload or {})
    if missing:
        errors.append(f"{label} 缺少字段: {sorted(missing)}")


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_baseline(payload, errors, warnings):
    if not isinstance(payload, dict):
        errors.append("baseline.json 顶层必须是对象")
        return
    mode = payload.get("mode", "inference")
    if mode not in BASELINE_MODES:
        errors.append(f"baseline.json mode 非法: {mode!r}")
        return
    protocol = payload.get("protocol")
    if not isinstance(protocol, dict):
        errors.append("baseline.json 缺少 protocol 对象")
        protocol = {}
    if protocol.get("probe_enabled") is not False:
        errors.append("baseline.json 必须是无打点基线：protocol.probe_enabled 必须为 false")
    baseline = payload.get("baseline")
    if not isinstance(baseline, dict):
        errors.append("baseline.json 缺少 baseline 对象")
        baseline = {}
    if baseline.get("valid") is not True:
        errors.append("baseline.json baseline.valid != true：基线抖动超阈值或数据不完整，不能作为基线")

    if mode == "inference":
        runs = payload.get("runs")
        if not isinstance(runs, list) or len(runs) != 3:
            errors.append("推理 baseline.json runs 必须恰好 3 项（warmup 1 次之外的 3 次测量）")
            runs = runs if isinstance(runs, list) else []
        if protocol.get("warmup_runs") != 1:
            errors.append("推理 baseline.json protocol.warmup_runs 必须为 1")
        if protocol.get("measured_runs") != 3:
            errors.append("推理 baseline.json protocol.measured_runs 必须为 3")
        if "denoise_steps" not in protocol:
            errors.append("推理 baseline.json protocol 缺少 denoise_steps")
        if baseline.get("metric") != "e2e_ms":
            errors.append("推理 baseline.json baseline.metric 必须为 e2e_ms")
        values = []
        for index, run in enumerate(runs, 1):
            if not isinstance(run, dict):
                errors.append(f"baseline.json runs[{index}] 不是对象")
                continue
            if not _number(run.get("e2e_ms")):
                errors.append(f"baseline.json runs[{index}] 缺少数值 e2e_ms")
            else:
                values.append(float(run["e2e_ms"]))
        mean = baseline.get("mean_ms")
        if not _number(mean):
            errors.append("推理 baseline.json baseline.mean_ms 必须是数值")
        elif len(values) == 3:
            expected = statistics.fmean(values)
            if expected and abs(mean - expected) / expected > 0.01:
                warnings.append(
                    f"baseline.mean_ms={mean} 与 3 次 e2e_ms 平均值 {expected:.3f} 差异超过 1%"
                )
            threshold = protocol.get("jitter_threshold_pct", 5)
            jitter = (max(values) - min(values)) / expected * 100.0 if expected else float("inf")
            if jitter > threshold:
                msg = f"推理 3 次 e2e_ms 抖动 {jitter:.2f}% > {threshold}%，不得标记 baseline.valid=true"
                if baseline.get("valid") is True:
                    errors.append(msg)
                else:
                    warnings.append(msg)
    else:
        steps = payload.get("step_times")
        if not isinstance(steps, list) or len(steps) != 10:
            errors.append("训练 baseline.json step_times 必须恰好 10 项（前 10 步 warmup，后 10 步测量）")
            steps = steps if isinstance(steps, list) else []
        if protocol.get("total_steps") != 20:
            errors.append("训练 baseline.json protocol.total_steps 必须为 20")
        if protocol.get("warmup_steps") != 10:
            errors.append("训练 baseline.json protocol.warmup_steps 必须为 10")
        if protocol.get("measure_steps") != 10:
            errors.append("训练 baseline.json protocol.measure_steps 必须为 10")
        if baseline.get("metric") != "s_per_step":
            errors.append("训练 baseline.json baseline.metric 必须为 s_per_step")
        values_s = []
        for index, item in enumerate(steps, 1):
            if not isinstance(item, dict):
                errors.append(f"baseline.json step_times[{index}] 不是对象")
                continue
            if not _number(item.get("time_ms")):
                errors.append(f"baseline.json step_times[{index}] 缺少数值 time_ms")
            else:
                values_s.append(float(item["time_ms"]) / 1000.0)
        mean_s = baseline.get("mean_s_per_step")
        if not _number(mean_s):
            errors.append("训练 baseline.json baseline.mean_s_per_step 必须是数值")
        elif len(values_s) == 10:
            expected = statistics.fmean(values_s)
            if expected and abs(mean_s - expected) / expected > 0.01:
                warnings.append(
                    f"baseline.mean_s_per_step={mean_s} 与 10 步平均值 {expected:.6f} 差异超过 1%"
                )
            threshold = protocol.get("jitter_threshold_pct", 5)
            jitter = (max(values_s) - min(values_s)) / expected * 100.0 if expected else float("inf")
            if jitter > threshold:
                msg = f"训练后 10 步 step time 抖动 {jitter:.2f}% > {threshold}%，不得标记 baseline.valid=true"
                if baseline.get("valid") is True:
                    errors.append(msg)
                else:
                    warnings.append(msg)

    breakdown = payload.get("stage_breakdown")
    if not isinstance(breakdown, dict):
        errors.append("baseline.json 缺少 stage_breakdown（按 pipeline_breakdown.md 打点拆解）")
        return
    if breakdown.get("probe_enabled") is not True:
        errors.append("baseline.json stage_breakdown.probe_enabled 必须为 true")
    stages = breakdown.get("stages")
    if not isinstance(stages, list) or not stages:
        errors.append("baseline.json stage_breakdown.stages 不能为空")
        return
    for index, stage in enumerate(stages, 1):
        if not isinstance(stage, dict):
            errors.append(f"baseline.json stage_breakdown.stages[{index}] 不是对象")
            continue
        if not stage.get("name"):
            errors.append(f"baseline.json stage_breakdown.stages[{index}] 缺少 name")
        if not _number(stage.get("mean_ms")):
            errors.append(f"baseline.json stage_breakdown.stages[{index}] 缺少数值 mean_ms")
    if mode == "training":
        names = [stage.get("name") for stage in stages if isinstance(stage, dict)]
        if not any(isinstance(name, str) and name.startswith("forward.") for name in names):
            warnings.append(
                "训练 baseline.json stage_breakdown 未包含 forward.* 组件子阶段"
                "（forward.text_encode / forward.vae_encode 或 forward.vae_decode / "
                "forward.dit / forward.loss），无法定位训练主要优化点"
            )
        deep = [
            name
            for name in names
            if isinstance(name, str) and name.startswith("forward.") and name.count(".") > 1
        ]
        if deep:
            warnings.append(
                "训练 baseline.json stage_breakdown 超过模型组件粒度："
                f"{', '.join(deep)}；组件内部（attention / FFN / block）请交给 profiling"
            )


def check_manifest(path, purpose, errors):
    payload = load_json(path, errors, [], os.path.basename(path))
    if not isinstance(payload, dict):
        return None
    require_keys(payload, MANIFEST_REQUIRED, os.path.basename(path), errors)
    if payload.get("purpose") != purpose:
        errors.append(f"{path} purpose 应为 {purpose!r}，实际 {payload.get('purpose')!r}")
    if "active" not in payload and "active_steps" not in payload and "denoise_steps" not in payload:
        errors.append(f"{path} 缺少 active / active_steps / denoise_steps")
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
            row_text = " ".join(cells)
            row_low = row_text.lower()
            if status == "time_only" and (
                NEGATED_EVIDENCE_RE.search(row_text)
                or not any(word in row_low for word in ("p7", "result.json", "成对", "paired"))
            ):
                errors.append("optimization_verification.md 的 time_only 项缺少有效 P7 同卡成对性能证据")
            if status == "mechanism_verified" and (
                NEGATED_EVIDENCE_RE.search(row_text)
                or not any(
                    word in row_low
                    for word in ("enabler", "前置", "配对", "enables", "compound", "p7", "stacked_gain", "成对", "paired", "净收益", "全栈")
                )
            ):
                errors.append(
                    "optimization_verification.md 的 mechanism_verified 项缺少有效前置 Enabler 依赖说明或 P7/全栈 E2E 净收益证据"
                    "（单测/机制生效但端到端无收益的补丁默认应回滚，不得借 mechanism_verified 残留）"
                )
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


def run_pipeline_check(out_dir, repo, errors, warnings):
    """P1 委托 npu-pipeline-analysis 的专用校验器；缺失时仅保留基础文件检查。"""
    report = os.path.join(out_dir, "pipeline_breakdown.md")
    if not os.path.exists(report) or not os.path.exists(PIPELINE_CHECK):
        return
    check_json = os.path.join(out_dir, "artifacts", "pipeline_breakdown_check.json")
    command = [sys.executable, PIPELINE_CHECK, "--out-dir", out_dir, "--json", check_json]
    if repo:
        command.extend(["--repo", repo])
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        errors.append(f"P1 pipeline_breakdown 子检查执行失败: {exc}")
        return
    payload = None
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        pass
    if payload is None:
        errors.append(f"P1 pipeline_breakdown 子检查无有效 JSON（exit={proc.returncode}）: {proc.stderr.strip()}")
        return
    for item in payload.get("errors", []):
        errors.append(f"P1 pipeline_breakdown 子检查: {item}")
    for item in payload.get("warnings", []):
        warnings.append(f"P1 pipeline_breakdown 子检查: {item}")


def run_dedicated_check(script, out_dir, check_name, errors):
    """Run a skill-owned JSON checker and merge its errors into this report."""
    if not os.path.exists(script):
        errors.append(f"缺少专用校验器: {script}")
        return
    check_json = os.path.join(out_dir, "artifacts", f"{check_name}_check.json")
    command = [sys.executable, script, "--out-dir", out_dir, "--json", check_json]
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        errors.append(f"{check_name} 子检查执行失败: {exc}")
        return
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        errors.append(f"{check_name} 子检查无有效 JSON（exit={proc.returncode}）: {proc.stderr.strip()}")
        return
    for item in payload.get("errors", []):
        errors.append(f"{check_name} 子检查: {item}")


def state_analysis_scope(out_dir):
    """Return (task, analysis_scope); default both when unavailable."""
    path = os.path.join(out_dir, "agent", "state.json")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            state = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return "", "both"
    inputs = state.get("input") if isinstance(state, dict) else {}
    if not isinstance(inputs, dict):
        return "", "both"
    return str(inputs.get("task") or ""), str(inputs.get("analysis_scope") or "both")


def check_frozen_files(out_dir, errors, warnings):
    """校验只读锚点文件 SHA-256，防止评测/计时/参考脚本被篡改。"""
    import hashlib

    frozen = {}
    state_file = os.path.join(out_dir, "agent", "state.json")
    if os.path.exists(state_file):
        try:
            with open(state_file, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, dict) and isinstance(data.get("frozen_files"), dict):
                frozen = data["frozen_files"]
        except (OSError, json.JSONDecodeError):
            pass
    if not frozen:
        manifest_file = os.path.join(out_dir, "artifacts", "frozen_files.json")
        if os.path.exists(manifest_file):
            try:
                with open(manifest_file, "r", encoding="utf-8") as handle:
                    data = json.load(handle)
                if isinstance(data, dict) and isinstance(data.get("files"), dict):
                    frozen = data["files"]
            except (OSError, json.JSONDecodeError) as exc:
                errors.append(f"artifacts/frozen_files.json 无法解析: {exc}")
                return
    if not frozen:
        warnings.append("未配置只读锚点 frozen_files（建议 P0 使用 sop_state.py freeze 锁定评测/参考/loss 文件）")
        return
    for fpath, meta in sorted(frozen.items()):
        expected = meta.get("sha256") if isinstance(meta, dict) else meta
        if not os.path.isfile(fpath):
            errors.append(f"只读锚点文件缺失: {fpath}")
            continue
        digest = hashlib.sha256()
        with open(fpath, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        actual = digest.hexdigest()
        if actual != expected:
            errors.append(f"只读锚点文件被篡改: {fpath} (expected={expected}, actual={actual})")


def check_invasive_decision(out_dir, errors, warnings):
    """校验侵入性优化批准文件 agent/invasive_decision.json（若存在）。"""
    path = os.path.join(out_dir, "agent", "invasive_decision.json")
    if not os.path.exists(path):
        return
    payload = load_json(path, errors, warnings, "invasive_decision.json")
    if not isinstance(payload, dict):
        return
    require_keys(payload, {"schema_version", "approved_ids", "quality_gates"},
                 "invasive_decision.json", errors)
    approved = payload.get("approved_ids")
    gates = payload.get("quality_gates")
    if not isinstance(approved, list) or not all(isinstance(x, str) and x.strip() for x in approved):
        errors.append("invasive_decision.json approved_ids 必须是非空字符串数组（或空数组）")
        return
    if not isinstance(gates, dict):
        errors.append("invasive_decision.json quality_gates 必须是对象")
        return
    for item_id in approved:
        gate = gates.get(item_id)
        if not isinstance(gate, dict):
            errors.append(f"invasive_decision.json 已批准项 {item_id!r} 缺少 quality_gates 定义")
            continue
        tier = gate.get("gate_tier")
        if tier not in ("lossless", "op_approx", "algorithmic"):
            errors.append(f"invasive_decision.json {item_id!r} gate_tier 非法: {tier!r}")
        if not isinstance(gate.get("metrics"), dict) or not gate.get("metrics"):
            errors.append(f"invasive_decision.json {item_id!r} metrics 必须为非空对象")


def check_cost_ledger(out_dir, errors, warnings):
    """校验可选的全口径实验成本账本 artifacts/cost_ledger.json。"""
    path = os.path.join(out_dir, "artifacts", "cost_ledger.json")
    if not os.path.exists(path):
        warnings.append("缺少 artifacts/cost_ledger.json（建议通过 cost_ledger.py 记录全口径 NPU 卡时与失败成本）")
        return
    payload = load_json(path, errors, warnings, "cost_ledger.json")
    if not isinstance(payload, dict):
        return
    require_keys(payload, {"schema_version", "entries"}, "cost_ledger.json", errors)
    entries = payload.get("entries")
    if not isinstance(entries, list):
        errors.append("cost_ledger.json entries 必须是数组")
        return
    valid_outcomes = {"accepted", "rejected", "failed", "inconclusive", "overhead"}
    for idx, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            errors.append(f"cost_ledger.json entries[{idx}] 必须是对象")
            continue
        if not isinstance(entry.get("phase"), str) or not entry.get("phase", "").strip():
            errors.append(f"cost_ledger.json entries[{idx}] phase 不能为空")
        if entry.get("outcome") not in valid_outcomes:
            errors.append(f"cost_ledger.json entries[{idx}] outcome 非法: {entry.get('outcome')!r}")
        for key in ("npu_seconds", "card_hours"):
            val = entry.get(key)
            if not _number(val) or val < 0:
                errors.append(f"cost_ledger.json entries[{idx}] {key} 必须是非负数值")


def check_hardware_anomaly(out_dir, stage, errors, warnings):
    """检查 Roofline 前置硬件标定异常状态；P3 告警，P5 硬阻断（需 hardware_decision.json 放行）。"""
    anomaly = False
    reasons = []
    slo_path = os.path.join(out_dir, "artifacts", "slo_feasibility.json")
    cal_path = os.path.join(out_dir, "artifacts", "hardware_calibration.json")
    if os.path.isfile(slo_path):
        try:
            slo = json.load(open(slo_path, "r", encoding="utf-8"))
            cal = (slo.get("hardware") or {}).get("calibration") if isinstance(slo, dict) else None
            if isinstance(cal, dict) and cal.get("hardware_anomaly") is True:
                anomaly = True
                reasons = list(cal.get("anomaly_reasons") or [])
        except (OSError, json.JSONDecodeError):
            pass
    if not anomaly and os.path.isfile(cal_path):
        try:
            cal = json.load(open(cal_path, "r", encoding="utf-8"))
            if isinstance(cal, dict) and cal.get("hardware_anomaly") is True:
                anomaly = True
                reasons = list(cal.get("anomaly_reasons") or [])
        except (OSError, json.JSONDecodeError):
            pass
    if not anomaly:
        return
    detail = "；".join(str(r) for r in reasons[:3]) or "实测与硬件规格偏差超阈值"
    if stage == "P3":
        warnings.append(f"硬件标定检测到异常 (hardware_anomaly=true)：{detail}；进入 P5 前必须排查或经用户确认")
    elif stage == "P5":
        decision_path = os.path.join(out_dir, "agent", "hardware_decision.json")
        approved = False
        if os.path.isfile(decision_path):
            try:
                dec = json.load(open(decision_path, "r", encoding="utf-8"))
                approved = isinstance(dec, dict) and dec.get("status") == "approved"
            except (OSError, json.JSONDecodeError):
                approved = False
        if not approved:
            errors.append(
                f"硬件标定检测到异常 (hardware_anomaly=true)：{detail}；P5 执行被阻断，"
                "请先排查 NPU 降频/功耗墙/抢卡或落盘 agent/hardware_decision.json (status=approved) 经用户显式放行"
            )


def check_p5b_stack(out_dir, stage, errors, warnings):
    """校验 P5b 状态机 artifacts/p5b_stack.json 无未结案分诊与孤儿零收益 Enabler。"""
    spath = os.path.join(out_dir, "artifacts", "p5b_stack.json")
    if not os.path.isfile(spath):
        return
    data = load_json(spath, errors, warnings, "p5b_stack.json")
    if not isinstance(data, dict):
        return
    require_keys(data, {"schema_version", "queue", "active_stack", "pending_triage"}, "p5b_stack.json", errors)
    if data.get("pending_triage") is not None:
        errors.append(f"{stage} 阻断：artifacts/p5b_stack.json 存在未结案 pending_triage，请先完成 manage_stack_p5b.py escalate/resolve")
    queue = data.get("queue") if isinstance(data.get("queue"), list) else []
    active = data.get("active_stack") if isinstance(data.get("active_stack"), list) else []
    triaging = [q.get("id") for q in queue if isinstance(q, dict) and q.get("status") == "triaging"]
    if triaging:
        errors.append(f"{stage} 阻断：artifacts/p5b_stack.json 存在 triaging 未结案项: {triaging}")
    if stage == "P7":
        pending = [q.get("id") for q in queue if isinstance(q, dict) and q.get("status") == "pending"]
        if pending:
            errors.append(f"P7 前 artifacts/p5b_stack.json 仍有未叠加处理的 pending 项: {pending}")
    active_ids = {x.get("id") for x in active if isinstance(x, dict) and x.get("id")}
    pending_ids = {q.get("id") for q in queue if isinstance(q, dict) and q.get("status") == "pending" and q.get("id")}
    live_targets = active_ids | (pending_ids if stage == "P5" else set())
    for x in active:
        if isinstance(x, dict) and x.get("retention_role") == "enabler":
            enables = [str(e) for e in (x.get("enables_item_ids") or []) if str(e).strip()]
            if enables and not any(e in live_targets for e in enables):
                warnings.append(f"p5b_stack.json 中 Enabler {x.get('id')} 的被赋能项 {enables} 均不在活跃栈内，建议复核是否应回滚")


def check_stage(out_dir, stage, errors, warnings, repo=None):
    if stage == "R5":
        for relative in ("agent/result_summary.md", "agent/experience_candidates.json",
                         "agent/experience_harvest.json"):
            require_file(out_dir, relative, errors)
        candidates = load_json(os.path.join(out_dir, "agent", "experience_candidates.json"),
                               errors, warnings, "experience_candidates.json")
        if candidates is not None and not isinstance(candidates, list):
            errors.append("experience_candidates.json 顶层必须是数组（无经验写 []）")
        harvest = load_json(os.path.join(out_dir, "agent", "experience_harvest.json"),
                            errors, warnings, "experience_harvest.json")
        if isinstance(harvest, dict):
            require_keys(harvest, {"schema_version", "status", "candidates_reviewed",
                                   "added", "updated", "skipped"},
                         "experience_harvest.json", errors)
            status = harvest.get("status")
            if status not in HARVEST_STATUSES:
                errors.append(f"experience_harvest.json status={status!r} 非法"
                              f"（允许 {sorted(HARVEST_STATUSES)}；rejected 需修正候选后重跑）")
            for key in ("added", "updated", "skipped"):
                if key in harvest and not isinstance(harvest.get(key), list):
                    errors.append(f"experience_harvest.json {key} 必须是数组")
            if status in ("updated", "partial") and not (harvest.get("added") or harvest.get("updated")):
                errors.append("experience_harvest.json 标记 updated/partial 但 added/updated 均为空")
            reviewed = harvest.get("candidates_reviewed")
            if not isinstance(reviewed, int) or isinstance(reviewed, bool):
                errors.append("experience_harvest.json candidates_reviewed 必须是整数")
            elif status == "no_update" and reviewed > 0:
                errors.append("experience_harvest.json 标记 no_update 但 candidates_reviewed > 0")
            if harvest.get("skipped"):
                warnings.append(f"experience_harvest.json 有 {len(harvest['skipped'])} 条候选被跳过，请复核")
            recall_items = []
            seen_rids = set()
            for rf_name in ("experience_recall_history.json", "experience_recall.json"):
                rf_path = os.path.join(out_dir, "agent", rf_name)
                if not os.path.isfile(rf_path):
                    continue
                try:
                    chunk = json.load(open(rf_path, "r", encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    chunk = []
                if isinstance(chunk, list):
                    for it in chunk:
                        if isinstance(it, dict) and it.get("id") and str(it["id"]) not in seen_rids:
                            seen_rids.add(str(it["id"]))
                            recall_items.append(it)
            if recall_items:
                    rf = harvest.get("recall_feedback")
                    if not isinstance(rf, dict):
                        warnings.append(
                            "R5 经验回收缺少 recall_feedback：请对 experience_recall.json 中召回的经验逐条回写 update_id"
                        )
                    elif rf.get("unaccounted_ids"):
                        warnings.append(
                            f"R5 经验回收未闭环全部召回项（unaccounted_ids={rf['unaccounted_ids']}）；"
                            "请补写 update_id（result=success/failed/inconclusive/not_applicable）"
                        )
        return
    if stage == "P0":
        for relative in ("agent/plan.md", "agent/state.json", "agent/route.json",
                         "agent/experience_recall.json", "artifacts/env_info.json",
                         "artifacts/model_info.json", "env_intake_report.md"):
            require_file(out_dir, relative, errors, warnings)
        state = load_json(os.path.join(out_dir, "agent/state.json"), errors, warnings, "state.json")
        if isinstance(state, dict):
            errors.extend(validate_state(state))
        route = load_json(os.path.join(out_dir, "agent", "route.json"), errors, warnings, "route.json")
        if isinstance(route, dict):
            require_keys(route, {"schema_version", "status", "task", "target_skill",
                                 "planned_skills", "input_check", "experience_recall"},
                         "route.json", errors)
            if route.get("status") != "ready":
                errors.append("route.json status != ready：任务路由/输入门禁未通过")
        recall = load_json(os.path.join(out_dir, "agent", "experience_recall.json"),
                           errors, warnings, "experience_recall.json")
        if recall is not None and not isinstance(recall, list):
            errors.append("experience_recall.json 顶层必须是数组（无命中写 []）")
        model = load_json(os.path.join(out_dir, "artifacts/model_info.json"), errors, warnings, "model_info.json")
        if isinstance(model, dict):
            require_keys(model, {"model_name", "model_type", "framework", "structure",
                                 "dtype", "input_spec", "parallel_strategy", "code_version"},
                         "model_info.json", errors)
    elif stage == "P1":
        require_file(out_dir, "pipeline_breakdown.md", errors)
        run_pipeline_check(out_dir, repo, errors, warnings)
    elif stage == "P2":
        for relative in ("baseline.json", "baseline_report.md", "artifacts/probes.patch",
                         "artifacts/baseline_stats.json"):
            require_file(out_dir, relative, errors, warnings)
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
        _task, scope = state_analysis_scope(out_dir)
        if scope in ("slo", "both"):
            require_file(out_dir, "slo_feasibility.md", errors, warnings)
            if os.path.exists(os.path.join(out_dir, "artifacts", "slo_feasibility.json")):
                run_dedicated_check(SLO_CHECK, out_dir, "slo_feasibility", errors)
            else:
                errors.append("缺少文件: artifacts/slo_feasibility.json")
        check_hardware_anomaly(out_dir, "P3", errors, warnings)
        # P3 is analysis-only; env.applied.sh and fusion_ops.json belong to P5 execution.
    elif stage == "P4":
        _task, scope = state_analysis_scope(out_dir)
        if scope == "experiment_review":
            require_file(out_dir, "experiment_review.md", errors)
            if not os.path.exists(os.path.join(out_dir, "artifacts", "experiment_review.json")):
                errors.append("缺少文件: artifacts/experiment_review.json")
        else:
            require_file(out_dir, "profiling_analysis.md", errors)
            if not os.path.exists(os.path.join(out_dir, "artifacts", "profile_summary.json")):
                warnings.append(
                    "缺少 artifacts/profile_summary.json（建议运行 profile_summary.py --json <out_dir>/artifacts/profile_summary.json 供 route_task.py 自动提取长尾症状）"
                )
            state_obj = None
            st_file = os.path.join(out_dir, "agent", "state.json")
            if os.path.exists(st_file):
                try:
                    with open(st_file, "r", encoding="utf-8") as sh:
                        state_obj = json.load(sh)
                except (OSError, json.JSONDecodeError):
                    state_obj = None
            it_info = state_obj.get("iteration", {}) if isinstance(state_obj, dict) else {}
            if isinstance(it_info, dict) and int(it_info.get("round", 1) or 1) >= 2 and it_info.get("required_profile_dir"):
                r_num = int(it_info["round"])
                req_manifest = os.path.join(out_dir, it_info["required_profile_dir"], "manifest.json")
                if not os.path.exists(req_manifest):
                    errors.append(f"Round {r_num} 缺少中间重采 profiling manifest: {it_info['required_profile_dir']}/manifest.json")
                else:
                    m_data = load_json(req_manifest, errors, warnings, os.path.basename(req_manifest))
                    if isinstance(m_data, dict):
                        require_keys(m_data, MANIFEST_REQUIRED, os.path.basename(req_manifest), errors)
                        allowed_purposes = {f"round_{r_num}", "intermediate", "round"}
                        if m_data.get("purpose") not in allowed_purposes:
                            errors.append(f"{req_manifest} purpose 应为 {sorted(allowed_purposes)} 之一，实际 {m_data.get('purpose')!r}")
            if scope in ("optimization_points", "both"):
                require_file(out_dir, "optimization_analysis.md", errors, warnings)
                if os.path.exists(os.path.join(out_dir, "artifacts", "optimization_analysis.json")):
                    run_dedicated_check(OPTIMIZATION_ANALYSIS_CHECK, out_dir, "optimization_analysis", errors)
                else:
                    errors.append("缺少文件: artifacts/optimization_analysis.json")
    elif stage == "P5":
        check_frozen_files(out_dir, errors, warnings)
        check_invasive_decision(out_dir, errors, warnings)
        check_hardware_anomaly(out_dir, "P5", errors, warnings)
        check_p5b_stack(out_dir, "P5", errors, warnings)
        _task, scope = state_analysis_scope(out_dir)
        if scope in ("slo", "both"):
            slo_path = os.path.join(out_dir, "artifacts", "slo_feasibility.json")
            if not os.path.exists(slo_path):
                errors.append("缺少 artifacts/slo_feasibility.json：P5 前必须完成 P3 SLO 可行性分析")
            else:
                slo = load_json(slo_path, errors, warnings, "slo_feasibility.json")
                verdict = slo.get("verdict", {}) if isinstance(slo, dict) else {}
                state = verdict.get("state") if isinstance(verdict, dict) else None
                if state not in VALID_SLO_STATES:
                    errors.append(
                        f"SLO verdict.state 非法或缺失: {state!r}（允许 {sorted(VALID_SLO_STATES)}）；P5 执行被阻断"
                    )
                elif state == "best_effort":
                    t_emp_v = ((slo.get("bounds") or {}).get("T_emp") or {}).get("value_ms") if isinstance(slo, dict) else None
                    if not _number(t_emp_v) or t_emp_v <= 0:
                        errors.append("best_effort 模式下仍必须完成 P3 Roofline 计算（缺少有效 bounds.T_emp.value_ms）")
                elif state in ("infeasible", "undetermined"):
                    errors.append(f"SLO verdict={state}：P5 执行被阻断，需先调整 SLO 或补齐证据")
                elif state == "marginal":
                    decision_path = os.path.join(out_dir, "agent", "slo_decision.json")
                    if not os.path.exists(decision_path):
                        errors.append("SLO verdict=marginal：缺少 agent/slo_decision.json，需用户显式决策")
                    else:
                        decision = load_json(decision_path, errors, warnings, "slo_decision.json")
                        if isinstance(decision, dict) and decision.get("status") != "approved":
                            errors.append(
                                f"SLO verdict=marginal：agent/slo_decision.json status={decision.get('status')!r}，"
                                "必须为 approved 才能进入 P5"
                            )
        for relative in ("optimization_ledger.md", "artifacts/optimization_candidates.json"):
            require_file(out_dir, relative, errors)
        check_candidates(os.path.join(out_dir, "artifacts/optimization_candidates.json"), errors)
        if os.path.exists(os.path.join(out_dir, "artifacts", "experiment_reports.json")):
            run_dedicated_check(EXPERIMENT_REPORTS_CHECK, out_dir, "experiment_reports", errors)
        review_path = os.path.join(out_dir, "artifacts", "experiment_review.json")
        if os.path.exists(review_path):
            rev_payload = load_json(review_path, errors, warnings, "experiment_review.json")
            if isinstance(rev_payload, dict):
                reviews = rev_payload.get("reviews")
                if not isinstance(reviews, list):
                    errors.append("experiment_review.json reviews 必须是数组")
                else:
                    for idx, rv in enumerate(reviews, 1):
                        if not isinstance(rv, dict):
                            errors.append(f"experiment_review.json reviews[{idx}] 必须是对象")
                            continue
                        if rv.get("verdict") not in VALID_REVIEW_VERDICTS:
                            errors.append(f"experiment_review.json reviews[{idx}] 非法 verdict: {rv.get('verdict')!r}")
        expert_plan_path = os.path.join(out_dir, "artifacts", "expert_plan.json")
        if os.path.exists(expert_plan_path):
            plan = load_json(expert_plan_path, errors, warnings, "expert_plan.json")
            if isinstance(plan, dict):
                require_keys(
                    plan,
                    {"schema_version", "active_experts", "waves", "stack_order", "deferred_lossy_items"},
                    "expert_plan.json",
                    errors,
                )
        if not os.path.exists(os.path.join(out_dir, "artifacts/env.applied.sh")):
            warnings.append("缺少 artifacts/env.applied.sh（P5 若有环境变量优化点应产出）")
    elif stage == "P7":
        check_frozen_files(out_dir, errors, warnings)
        check_invasive_decision(out_dir, errors, warnings)
        check_p5b_stack(out_dir, "P7", errors, warnings)
        st_file = os.path.join(out_dir, "agent", "state.json")
        if os.path.exists(st_file):
            try:
                with open(st_file, "r", encoding="utf-8") as sh:
                    st_data = json.load(sh)
            except (OSError, json.JSONDecodeError):
                st_data = None
            if isinstance(st_data, dict) and isinstance(st_data.get("iteration"), dict):
                it = st_data["iteration"]
                rn = int(it.get("round", 1) or 1)
                mr = int(it.get("max_rounds", 3) or 3)
                if rn > 3 or mr > 3:
                    errors.append(f"多轮迭代超出硬上限 3 轮: round={rn}, max_rounds={mr}")
                if it.get("converged") is False:
                    errors.append("多轮迭代尚未收敛（state.json iteration.converged=false），禁止提前进入 P7")
                elif (
                    st_data.get("input", {}).get("task") == "end_to_end"
                    and rn == 1
                    and not it.get("rounds_history")
                    and not it.get("stop_reason")
                ):
                    warnings.append(
                        "进入 P7 前未记录 sop_state.py next-round 收敛结论"
                        "（未达 SLO 且距 Roofline T_hw_achievable >=10% 时应自动进入 Round 2 增量深扫，最多 3 轮）"
                    )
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
        if not os.path.exists(os.path.join(out_dir, "precision_report.md")):
            warnings.append("缺少 precision_report.md（建议输出分级精度验收 Markdown 报告）")
    elif stage == "P7.5":
        check_frozen_files(out_dir, errors, warnings)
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
        check_frozen_files(out_dir, errors, warnings)
        check_cost_ledger(out_dir, errors, warnings)
        require_file(out_dir, "final_report.md", errors)
        check_report(os.path.join(out_dir, "final_report.md"), errors)
        for relative in ("final_summary.json", "patches/index.json", "patches/all.patch"):
            require_file(out_dir, relative, errors)
        summary = load_json(os.path.join(out_dir, "final_summary.json"), errors, warnings, "final_summary.json")
        check_final_summary(summary, errors)
        if os.path.exists(os.path.join(out_dir, "artifacts", "slo_feasibility.json")):
            if isinstance(summary, dict) and not isinstance(summary.get("roofline"), dict):
                warnings.append("final_summary.json 缺少 roofline 理论最大值摘要字段")
            report_md_path = os.path.join(out_dir, "final_report.md")
            if os.path.exists(report_md_path):
                rmd = open(report_md_path, "r", encoding="utf-8").read()
                if "Roofline" not in rmd or "T_hw" not in rmd:
                    warnings.append("final_report.md 缺少 Roofline 理论最大值 / T_hw 对比表（见 report-template.md 第 8 节）")
        index = load_json(os.path.join(out_dir, "patches/index.json"), errors, warnings, "patches/index.json")
        if isinstance(index, list):
            for item in index:
                if isinstance(item, dict):
                    require_keys(item, {"number", "commit", "subject", "patch"},
                                 "patches/index.json item", errors)
        else:
            errors.append("patches/index.json 必须是数组")
        html_report = os.path.join(out_dir, "final_report.html")
        if os.path.exists(html_report):
            try:
                with open(html_report, "r", encoding="utf-8") as handle:
                    html_text = handle.read()
                if not html_text.strip() or "<html" not in html_text.lower() or "</html>" not in html_text.lower():
                    errors.append("final_report.html 非有效完整 HTML 文档（缺少 <html>/</html> 或内容为空）")
                elif os.path.exists(os.path.join(out_dir, "artifacts", "slo_feasibility.json")):
                    if "Roofline" not in html_text or "T_hw" not in html_text:
                        errors.append("final_report.html 缺少 Roofline 理论最大值 / T_hw 展示（请使用 finalize_deliverables.py 生成）")
            except OSError as exc:
                errors.append(f"无法读取 final_report.html: {exc}")
        else:
            warnings.append("缺少 final_report.html（建议运行 scripts/finalize_deliverables.py --out-dir <out_dir> --prune 生成离线 HTML 总报告并清理临时产物）")


def main():
    parser = argparse.ArgumentParser(description="按阶段校验 SOP 产物")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--stage", choices=PHASES + ["R5", "all"], default="all")
    parser.add_argument("--json", default=None, help="结果写入 JSON")
    parser.add_argument("--strict", action="store_true", help="warning 也视为失败")
    args = parser.parse_args()

    stages = (PHASES + ["R5"]) if args.stage == "all" else [args.stage]
    errors = []
    warnings = []
    repo = None
    state_path = os.path.join(args.out_dir, "agent", "state.json")
    if os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as handle:
                repo = json.load(handle).get("repo")
        except (OSError, json.JSONDecodeError):
            pass
    for stage in stages:
        check_stage(args.out_dir, stage, errors, warnings, repo=repo)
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
