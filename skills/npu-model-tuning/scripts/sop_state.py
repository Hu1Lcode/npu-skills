#!/usr/bin/env python3
"""SOP 状态管理：初始化 plan/state、推进阶段、断点恢复。

用法:
    python sop_state.py init --out-dir perf_reports/20260101 --repo /path/to/model \
        --mode inference --metric e2e_ms --target "<= 800" --precision "cosine>=0.999"
    python sop_state.py status --out-dir perf_reports/20260101
    python sop_state.py advance --out-dir perf_reports/20260101 --to P4
    python sop_state.py resume --out-dir perf_reports/20260101 --json

state.json 是架构师独占写入的唯一状态源；子 Agent 只读。
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

PHASES = ["P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P7.5", "P8"]
TASKS = (
    "end_to_end",
    "pipeline_analysis",
    "baseline_benchmark",
    "profiling",
    "optimization_analysis",
    "op_optimize",
    "precision_compare",
)
PHASE_LABELS = {
    "P0": "接入建档、环境、口径、经验召回",
    "P1": "调用链拆解",
    "P2": "无打点基线、分段拆解与 prof/baseline 采集",
    "P3": "SLO 可行性与 Roofline v2.0 三层下界",
    "P4": "Profiling 分析与优化点分析",
    "P5": "优化执行、Warm-start 与侵入性候选",
    "P6": "安全实施红线",
    "P7": "全栈集成复测与精度验收",
    "P7.5": "最终全栈 Profiling 复核",
    "P8": "报告与 Patch（经验沉淀在 R5 统一执行）",
}
STATE_REQUIRED = {
    "schema_version", "goal", "protocol", "repo", "out_dir",
    "phase", "status", "created_at", "updated_at", "history",
}
DEFAULT_PROTOCOL = {
    "baseline_runs": 3,
    "jitter_threshold_pct": 5,
    "inference": {
        "screen": {"warmup": "1 run", "denoise_steps": 5, "probe_enabled": False},
        "baseline": {"warmup_runs": 1, "measured_runs": 3, "denoise_steps": "launch script",
                     "probe_enabled": False},
        "breakdown": {"runs": 1, "probe_enabled": True, "dit_step_warmup": 5},
        "final": {"denoise_steps": "same as baseline", "probe_enabled": False},
    },
    "training": {
        "screen": {"warmup": 10, "steps": 10, "probe_enabled": False},
        "baseline": {"total_steps": 20, "warmup_steps": 10, "measure_steps": 10,
                     "probe_enabled": False},
        "breakdown": {"warmup_steps": 10, "measure_steps": 10, "probe_enabled": True},
        "final": {"warmup": 20, "steps": "original script", "probe_enabled": False},
    },
}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def state_path(out_dir):
    return os.path.join(out_dir, "agent", "state.json")


def plan_path(out_dir):
    return os.path.join(out_dir, "agent", "plan.md")


def frozen_manifest_path(out_dir):
    return os.path.join(out_dir, "artifacts", "frozen_files.json")


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_freeze_path(repo, raw_path):
    if os.path.isabs(raw_path):
        return os.path.abspath(raw_path)
    return os.path.abspath(os.path.join(repo, raw_path))


def _build_frozen_entry(repo, raw_path, label=""):
    resolved = _resolve_freeze_path(repo, raw_path)
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f"待冻结文件不存在: {resolved}")
    return resolved, {
        "sha256": _sha256_file(resolved),
        "size_bytes": os.path.getsize(resolved),
        "frozen_at": now(),
        "label": label or "",
    }


def _write_frozen_manifest(out_dir, frozen_files):
    os.makedirs(os.path.dirname(frozen_manifest_path(out_dir)), exist_ok=True)
    payload = {
        "schema_version": 1,
        "updated_at": now(),
        "files": frozen_files,
    }
    with open(frozen_manifest_path(out_dir), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _verify_frozen_map(frozen_files):
    modified = []
    missing = []
    for path, meta in sorted(frozen_files.items()):
        expected = meta.get("sha256") if isinstance(meta, dict) else meta
        if not os.path.isfile(path):
            missing.append({"path": path, "expected_sha256": expected})
            continue
        actual = _sha256_file(path)
        if actual != expected:
            modified.append({"path": path, "expected_sha256": expected, "actual_sha256": actual})
    return {
        "ok": not modified and not missing,
        "checked": len(frozen_files),
        "modified": modified,
        "missing": missing,
    }


def load_state(out_dir):
    with open(state_path(out_dir), "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_state(out_dir, state):
    os.makedirs(os.path.dirname(state_path(out_dir)), exist_ok=True)
    state["updated_at"] = now()
    with open(state_path(out_dir), "w", encoding="utf-8") as handle:
        json.dump(state, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def validate_state(state):
    errors = []
    missing = STATE_REQUIRED - set(state)
    if missing:
        errors.append(f"state.json 缺少字段: {sorted(missing)}")
    if state.get("phase") not in PHASES:
        errors.append(f"非法 phase: {state.get('phase')!r}（允许 {PHASES}）")
    if not isinstance(state.get("goal"), dict):
        errors.append("goal 必须是对象")
    if not isinstance(state.get("protocol"), dict):
        errors.append("protocol 必须是对象")
    if not isinstance(state.get("history"), list):
        errors.append("history 必须是数组")
    if "input" in state:
        inputs = state.get("input")
        if not isinstance(inputs, dict):
            errors.append("input 必须是对象")
        elif inputs.get("task") not in TASKS:
            errors.append(f"input.task 非法: {inputs.get('task')!r}（允许 {TASKS}）")
        elif inputs.get("mode") not in ("inference", "training"):
            errors.append(f"input.mode 非法: {inputs.get('mode')!r}")
    return errors


def _plan_markdown(state):
    lines = [
        "# NPU 调优计划",
        "",
        f"- 仓库：`{state['repo']}`",
        f"- 输出目录：`{state['out_dir']}`",
        f"- 任务类型：`{state.get('input', {}).get('task', 'end_to_end')}`",
        f"- 模式：`{state['goal']['mode']}`",
        f"- 启动入口：`{state.get('input', {}).get('entry') or '未记录'}`",
        f"- 目标指标：`{state['goal']['metric']}`，目标：`{state['goal']['target']}`",
        f"- 精度红线：`{state['goal']['precision']}`",
        "",
        "## 阶段清单",
        "",
    ]
    for phase in PHASES:
        lines.append(f"- [ ] {phase} · {PHASE_LABELS[phase]}")
    lines += [
        "",
        "## 状态约定",
        "",
        "- `agent/state.json` 由架构师独占写入，是唯一状态源。",
        "- 子 Agent 只读 state，只写自己的 handoff 文件。",
        "- 阶段推进使用 `scripts/sop_state.py advance --to <阶段>`。",
        "",
    ]
    return "\n".join(lines)


def cmd_init(args):
    if os.path.exists(state_path(args.out_dir)) and not args.force:
        print(f"[sop_state] 已存在 {state_path(args.out_dir)}；使用 --force 覆盖", file=sys.stderr)
        return 1
    os.makedirs(os.path.join(args.out_dir, "agent"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "artifacts"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "patches"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "prof"), exist_ok=True)
    created = now()
    repo = os.path.abspath(args.repo)
    out_dir = os.path.abspath(args.out_dir)
    forbidden = [
        item.strip() for item in (args.forbidden_techniques or "").split(",") if item.strip()
    ]
    state = {
        "schema_version": 1,
        "goal": {
            "mode": args.mode,
            "metric": args.metric,
            "target": args.target,
            "precision": args.precision,
        },
        "input": {
            "schema_version": 1,
            "task": args.task,
            "mode": args.mode,
            "out_dir": out_dir,
            "repo": repo,
            "entry": args.entry or "",
            "devices": args.devices or "",
            "env": {},
            "profile_dir": args.profile_dir or "",
            "reference": args.reference or "",
            "candidate": args.candidate or "",
            "run_commands": list(args.run_command or []),
            "metric": args.metric,
            "target": args.target,
            "analysis_scope": args.analysis_scope,
            "precision_threshold": args.precision_threshold,
            "baseline_runs": args.baseline_runs,
            "jitter_threshold_pct": args.jitter_threshold_pct,
            "change_scope": args.change_scope or "",
            "forbidden_techniques": forbidden,
            "time_budget": args.time_budget or "",
            "allow_invasive": bool(args.allow_invasive),
            "upstream_artifacts": {},
            "experience_store": args.experience_store or "",
        },
        "protocol": {
            **DEFAULT_PROTOCOL,
            "baseline_runs": args.baseline_runs,
            "jitter_threshold_pct": args.jitter_threshold_pct,
        },
        "repo": repo,
        "repo_type": "git" if os.path.isdir(os.path.join(args.repo, ".git")) else "non_git",
        "branch": args.branch or "",
        "baseline_commit": args.baseline_commit or "",
        "out_dir": out_dir,
        "execution_profile": args.profile,
        "phase": "P0",
        "status": "in_progress",
        "created_at": created,
        "updated_at": created,
        "history": [{"phase": "P0", "at": created, "note": "SOP 初始化"}],
        "tasks": [],
        "optimizations": [],
        "cards": {"total": [], "leases": []},
        "frozen_files": {},
        "iteration": {
            "round": 1,
            "max_rounds": args.max_rounds,
            "stagnation_rounds": 0,
            "max_stagnation_rounds": args.max_stagnation_rounds,
            "rounds_history": [],
        },
    }
    if args.freeze_file:
        for raw_path in args.freeze_file:
            resolved, entry = _build_frozen_entry(repo, raw_path, label="init")
            state["frozen_files"][resolved] = entry
        _write_frozen_manifest(args.out_dir, state["frozen_files"])
    with open(plan_path(args.out_dir), "w", encoding="utf-8") as handle:
        handle.write(_plan_markdown(state) + "\n")
    write_state(args.out_dir, state)
    print(json.dumps({"ok": True, "state": state_path(args.out_dir), "plan": plan_path(args.out_dir)}, ensure_ascii=False, indent=2))
    return 0


def cmd_advance(args):
    state = load_state(args.out_dir)
    errors = validate_state(state)
    if errors:
        for error in errors:
            print(f"[sop_state] state 校验失败：{error}", file=sys.stderr)
        return 1
    if args.to not in PHASES:
        print(f"[sop_state] 非法目标阶段: {args.to}", file=sys.stderr)
        return 1
    current = state["phase"]
    if PHASES.index(args.to) < PHASES.index(current):
        print(f"[sop_state] 不允许回退阶段: {current} -> {args.to}", file=sys.stderr)
        return 1
    state["phase"] = args.to
    state["status"] = "completed" if args.to == "P8" else "in_progress"
    state["history"].append({"phase": args.to, "at": now(), "note": args.note or ""})
    write_state(args.out_dir, state)
    print(json.dumps({"ok": True, "phase": state["phase"], "status": state["status"]}, ensure_ascii=False, indent=2))
    return 0


def cmd_status(args):
    state = load_state(args.out_dir)
    errors = validate_state(state)
    index = PHASES.index(state["phase"]) if state.get("phase") in PHASES else -1
    next_phase = PHASES[index + 1] if 0 <= index < len(PHASES) - 1 else None
    payload = {
        "out_dir": os.path.abspath(args.out_dir),
        "task": state.get("input", {}).get("task", ""),
        "phase": state.get("phase"),
        "phase_label": PHASE_LABELS.get(state.get("phase"), ""),
        "status": state.get("status"),
        "next_phase": next_phase,
        "next_phase_label": PHASE_LABELS.get(next_phase, "") if next_phase else "",
        "history_count": len(state.get("history", [])),
        "valid": not errors,
        "errors": errors,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"phase: {payload['phase']} · {payload['phase_label']}")
        print(f"status: {payload['status']}")
        print(f"next: {payload['next_phase'] or '完成'}")
        for error in errors:
            print(f"ERROR: {error}")
    return 0 if not errors else 1


def cmd_resume(args):
    """断点恢复：返回当前阶段、下一阶段和阶段产物检查入口。"""
    state = load_state(args.out_dir)
    errors = validate_state(state)
    index = PHASES.index(state["phase"]) if state.get("phase") in PHASES else -1
    next_phase = PHASES[index + 1] if 0 <= index < len(PHASES) - 1 else None
    payload = {
        "out_dir": os.path.abspath(args.out_dir),
        "task": state.get("input", {}).get("task", ""),
        "phase": state.get("phase"),
        "status": state.get("status"),
        "next_phase": next_phase,
        "valid": not errors,
        "errors": errors,
        "resume_hint": (
            f"从 {state.get('phase')} 继续；先运行 validate_artifacts.py --stage {state.get('phase')} 校验已有产物"
            if state.get("phase") in PHASES else "state.json 的 phase 非法"
        ),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


def cmd_freeze(args):
    state = load_state(args.out_dir)
    errors = validate_state(state)
    if errors:
        for error in errors:
            print(f"[sop_state] state 校验失败：{error}", file=sys.stderr)
        return 1
    repo = state.get("repo") or "."
    frozen = state.setdefault("frozen_files", {})
    added = []
    try:
        for raw_path in args.file:
            resolved, entry = _build_frozen_entry(repo, raw_path, label=args.label or "")
            frozen[resolved] = entry
            added.append({"path": resolved, "sha256": entry["sha256"], "size_bytes": entry["size_bytes"]})
    except FileNotFoundError as exc:
        print(f"[sop_state] {exc}", file=sys.stderr)
        return 1
    _write_frozen_manifest(args.out_dir, frozen)
    write_state(args.out_dir, state)
    print(json.dumps({"ok": True, "frozen_count": len(frozen), "added": added,
                      "manifest": frozen_manifest_path(args.out_dir)}, ensure_ascii=False, indent=2))
    return 0


def cmd_verify_frozen(args):
    state = load_state(args.out_dir)
    frozen = state.get("frozen_files")
    if not isinstance(frozen, dict) or not frozen:
        manifest_path = frozen_manifest_path(args.out_dir)
        if os.path.exists(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as handle:
                frozen = json.load(handle).get("files", {})
        else:
            frozen = {}
    result = _verify_frozen_map(frozen)
    result["out_dir"] = os.path.abspath(args.out_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


def cmd_next_round(args):
    state = load_state(args.out_dir)
    errors = validate_state(state)
    if errors:
        for error in errors:
            print(f"[sop_state] state 校验失败：{error}", file=sys.stderr)
        return 1
    if state["phase"] not in ("P5", "P6", "P7"):
        print(f"[sop_state] 仅允许在 P5/P6/P7 触发下一轮（当前 {state['phase']}）", file=sys.stderr)
        return 1
    iteration = state.setdefault(
        "iteration",
        {
            "round": 1,
            "max_rounds": 3,
            "stagnation_rounds": 0,
            "max_stagnation_rounds": 2,
            "rounds_history": [],
        },
    )
    current_round = int(iteration.get("round", 1))
    max_rounds = int(iteration.get("max_rounds", 3))
    max_stagnation = int(iteration.get("max_stagnation_rounds", 2))
    stagnation = int(iteration.get("stagnation_rounds", 0))

    history_list = iteration.setdefault("rounds_history", [])
    history_list.append({
        "round": current_round,
        "gain_pct": args.gain_pct,
        "at": now(),
        "note": args.note or "",
    })
    stagnation = 0 if args.gain_pct >= args.min_round_gain_pct else stagnation + 1
    iteration["stagnation_rounds"] = stagnation

    if stagnation >= max_stagnation:
        write_state(args.out_dir, state)
        print(json.dumps({
            "ok": True,
            "action": "stop_stagnated",
            "round": current_round,
            "stagnation_rounds": stagnation,
            "phase": state["phase"],
        }, ensure_ascii=False, indent=2))
        return 0
    if current_round >= max_rounds:
        write_state(args.out_dir, state)
        print(json.dumps({
            "ok": True,
            "action": "stop_max_rounds",
            "round": current_round,
            "stagnation_rounds": stagnation,
            "phase": state["phase"],
        }, ensure_ascii=False, indent=2))
        return 0

    next_r = current_round + 1
    iteration["round"] = next_r
    state["phase"] = "P4"
    state["status"] = "in_progress"
    state["history"].append({
        "phase": "P4",
        "round": next_r,
        "at": now(),
        "note": f"Round {next_r}: {args.note or 'bottleneck migration re-profile'}",
    })
    write_state(args.out_dir, state)
    print(json.dumps({
        "ok": True,
        "action": "continue",
        "round": next_r,
        "stagnation_rounds": stagnation,
        "phase": "P4",
    }, ensure_ascii=False, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description="SOP state.json 生命周期管理")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init = subparsers.add_parser("init", help="初始化 plan.md 和 state.json")
    init.add_argument("--out-dir", required=True)
    init.add_argument("--repo", required=True)
    init.add_argument("--task", choices=TASKS, default="end_to_end")
    init.add_argument("--mode", choices=("inference", "training"), default="inference")
    init.add_argument("--metric", default="e2e_ms")
    init.add_argument("--target", default="")
    init.add_argument("--analysis-scope", choices=("slo", "optimization_points", "both", "experiment_review"), default="both")
    init.add_argument("--precision", default="cosine>=0.999")
    init.add_argument("--precision-threshold", type=float, default=0.999)
    init.add_argument("--baseline-runs", type=int, default=3)
    init.add_argument("--jitter-threshold-pct", type=float, default=5)
    init.add_argument("--entry", default=None)
    init.add_argument("--devices", default=None)
    init.add_argument("--profile-dir", default=None)
    init.add_argument("--reference", default=None)
    init.add_argument("--candidate", default=None)
    init.add_argument("--run-command", action="append", default=None,
                      help="可重复；precision_compare 需要恰好 2 条")
    init.add_argument("--change-scope", default=None)
    init.add_argument("--forbidden-techniques", default=None)
    init.add_argument("--time-budget", default=None)
    init.add_argument("--allow-invasive", action="store_true")
    init.add_argument("--experience-store", default=None)
    init.add_argument("--branch", default=None)
    init.add_argument("--baseline-commit", default=None)
    init.add_argument("--freeze-file", action="append", default=None,
                      help="待冻结只读锚点文件（可重复）")
    init.add_argument("--max-rounds", type=int, default=3, help="多轮瓶颈迁移最大轮数，默认 3")
    init.add_argument("--max-stagnation-rounds", type=int, default=2, help="连续停滞停止阈值，默认 2")
    init.add_argument("--profile", choices=("full", "lite"), default="full", help="执行档位：full（完整文档）或 lite（核心 JSON/门禁）")
    init.add_argument("--force", action="store_true")

    advance = subparsers.add_parser("advance", help="推进阶段")
    advance.add_argument("--out-dir", required=True)
    advance.add_argument("--to", required=True, help=f"目标阶段：{PHASES}")
    advance.add_argument("--note", default=None)

    status = subparsers.add_parser("status", help="查看当前状态")
    status.add_argument("--out-dir", required=True)
    status.add_argument("--json", action="store_true")

    resume = subparsers.add_parser("resume", help="断点恢复提示（JSON）")
    resume.add_argument("--out-dir", required=True)

    freeze = subparsers.add_parser("freeze", help="冻结只读锚点文件 SHA-256")
    freeze.add_argument("--out-dir", required=True)
    freeze.add_argument("--file", action="append", required=True, help="待冻结文件（可重复）")
    freeze.add_argument("--label", default="", help="冻结标签（如 eval/loss/reference）")

    verify_frozen = subparsers.add_parser("verify-frozen", help="校验只读锚点文件 SHA-256")
    verify_frozen.add_argument("--out-dir", required=True)

    next_round = subparsers.add_parser("next-round", help="记录本轮净收益并决定进入下一轮 P4 或停滞停止")
    next_round.add_argument("--out-dir", required=True)
    next_round.add_argument("--gain-pct", type=float, required=True, help="本轮相对上轮端到端净收益%%")
    next_round.add_argument("--min-round-gain-pct", type=float, default=1.0, help="有效改进阈值%%，默认 1.0")
    next_round.add_argument("--note", default=None)

    args = parser.parse_args()
    handlers = {
        "init": cmd_init,
        "advance": cmd_advance,
        "status": cmd_status,
        "resume": cmd_resume,
        "freeze": cmd_freeze,
        "verify-frozen": cmd_verify_frozen,
        "next-round": cmd_next_round,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
