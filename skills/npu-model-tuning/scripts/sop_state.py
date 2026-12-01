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
import json
import os
import sys
from datetime import datetime, timezone

PHASES = ["P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P7.5", "P8"]
PHASE_LABELS = {
    "P0": "接入建档、环境、口径、经验召回",
    "P1": "调用链拆解",
    "P2": "分段打点基线",
    "P3": "Warm-start 与环境变量组",
    "P4": "Profiling 诊断",
    "P5": "迭代优化与侵入性候选",
    "P6": "安全实施红线",
    "P7": "全栈集成复测与精度验收",
    "P7.5": "最终全栈 Profiling 复核",
    "P8": "报告、Patch 与经验沉淀",
}
STATE_REQUIRED = {
    "schema_version", "goal", "protocol", "repo", "out_dir",
    "phase", "status", "created_at", "updated_at", "history",
}
DEFAULT_PROTOCOL = {
    "baseline_runs": 3,
    "jitter_threshold_pct": 10,
    "inference": {
        "screen": {"warmup": "1 round", "denoise_steps": 5},
        "baseline": {"warmup": "1 round", "denoise_steps": "~10", "dit_step_warmup": 5},
        "final": {"denoise_steps": "same as baseline"},
    },
    "training": {
        "screen": {"warmup": 20, "steps": 10},
        "baseline": {"runs": 3, "log_metrics": "s/step, P50, P99, throughput", "full_run": True},
        "final": {"warmup": 20, "steps": "original script"},
    },
}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def state_path(out_dir):
    return os.path.join(out_dir, "agent", "state.json")


def plan_path(out_dir):
    return os.path.join(out_dir, "agent", "plan.md")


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
    return errors


def _plan_markdown(state):
    lines = [
        "# NPU 调优计划",
        "",
        f"- 仓库：`{state['repo']}`",
        f"- 输出目录：`{state['out_dir']}`",
        f"- 模式：`{state['goal']['mode']}`",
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
    state = {
        "schema_version": 1,
        "goal": {
            "mode": args.mode,
            "metric": args.metric,
            "target": args.target,
            "precision": args.precision,
        },
        "protocol": DEFAULT_PROTOCOL,
        "repo": os.path.abspath(args.repo),
        "repo_type": "git" if os.path.isdir(os.path.join(args.repo, ".git")) else "non_git",
        "branch": args.branch or "",
        "baseline_commit": args.baseline_commit or "",
        "out_dir": os.path.abspath(args.out_dir),
        "phase": "P0",
        "status": "in_progress",
        "created_at": created,
        "updated_at": created,
        "history": [{"phase": "P0", "at": created, "note": "SOP 初始化"}],
        "tasks": [],
        "optimizations": [],
        "cards": {"total": [], "leases": []},
    }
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


def main():
    parser = argparse.ArgumentParser(description="SOP state.json 生命周期管理")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init = subparsers.add_parser("init", help="初始化 plan.md 和 state.json")
    init.add_argument("--out-dir", required=True)
    init.add_argument("--repo", required=True)
    init.add_argument("--mode", choices=("inference", "training"), default="inference")
    init.add_argument("--metric", default="e2e_ms")
    init.add_argument("--target", default="")
    init.add_argument("--precision", default="cosine>=0.999")
    init.add_argument("--branch", default=None)
    init.add_argument("--baseline-commit", default=None)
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

    args = parser.parse_args()
    handlers = {"init": cmd_init, "advance": cmd_advance, "status": cmd_status, "resume": cmd_resume}
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
