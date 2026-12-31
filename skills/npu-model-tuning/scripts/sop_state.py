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

MAX_ALLOWED_ROUNDS = 3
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


SKILLS_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MAX_NOTE_LINES = 50
ORCHESTRATION_MODES = ("thin_orchestrator", "single_agent")
DISPATCH_STAGES = (
    "P0", "P1", "P2", "P3", "P4_prof", "P4_P5a_queue",
    "P4_scout", "P5a", "P4_review", "P5b", "P7", "P7.5", "P8",
)


def _stage_spec(stage, out_dir, round_num, required_prof_dir):
    prof_dir = required_prof_dir if (stage == "P4_prof" and round_num >= 2 and required_prof_dir) else "prof/baseline"
    specs = {
        "P0": {
            "role": "Worker-P0（环境建档）",
            "skill": "npu-model-tuning",
            "upstream": ["agent/input_check.json", "agent/route.json", "agent/experience_recall.json"],
            "outputs": ["artifacts/env_info.json", "artifacts/model_info.json", "env_intake_report.md"],
            "tasks": [
                "运行 env_check.py、check_cards.py 采集环境与空闲卡证据；",
                "建立隔离分支（或非 git 备份 backup_src/），跑通 smoke/full 基线命令并记录 model_info.json；",
                "写 env_intake_report.md 并交回 handoff（主 Agent 亲手跑 freeze + validate_artifacts --stage P0）。",
            ],
            "verify_cmd": f"validate_artifacts.py --out-dir {out_dir} --stage P0 && sop_state.py freeze --out-dir {out_dir} --file <eval/ref>",
        },
        "P1": {
            "role": "Worker-P1（静态调用链）",
            "skill": "npu-pipeline-analysis",
            "upstream": ["artifacts/env_info.json", "artifacts/model_info.json", "agent/experience_recall.json"],
            "outputs": ["pipeline_breakdown.md", "artifacts/pipeline_scan.json"],
            "tasks": [
                "运行 scan_pipeline.py 追查启动命令→Pipeline→模型组件 file:line（最小粒度至组件级）；",
                "可执行 1-step Forward Hook 时运行 probe_model_info.py 更新 model_info.json；",
                "完成 5 节纯文本 pipeline_breakdown.md（禁用 Mermaid）并自检 check_pipeline_breakdown.py。",
            ],
            "verify_cmd": f"validate_artifacts.py --out-dir {out_dir} --stage P1",
        },
        "P2": {
            "role": "Worker-P2（无打点基线与 Profiling）",
            "skill": "npu-baseline-benchmark",
            "upstream": ["pipeline_breakdown.md", "artifacts/env_info.json", "agent/experience_recall.json"],
            "outputs": ["baseline.json", "baseline_report.md", "artifacts/baseline_stats.json", "artifacts/probes.patch", "prof/baseline/manifest.json"],
            "tasks": [
                "先在 NPU_TUNE_PROBE=0 无打点下测权威基线（推理 1+3 抖动 <=5%；训练 20 step 后 10 步）；",
                "按 Tn 注入可开关打点产出 stage_breakdown 与 probes.patch，测完立即还原源码；",
                "同口径采集 prof/baseline/ 与 manifest.json（供 P3/P4/P7.5 复用）。",
            ],
            "verify_cmd": f"validate_artifacts.py --out-dir {out_dir} --stage P2",
        },
        "P3": {
            "role": "Worker-P3（硬件标定与 Roofline v2.0）",
            "skill": "npu-optimization-analysis",
            "upstream": ["baseline.json", "prof/baseline/manifest.json", "artifacts/model_info.json", "agent/experience_recall.json"],
            "outputs": ["artifacts/hardware_calibration.json", "artifacts/slo_feasibility.json", "slo_feasibility.md"],
            "tasks": [
                "运行 calibrate_hardware.py（异常 exit 3 立即落盘阻断并上报主 Agent 转问用户）；",
                "运行 compute_slo_bounds.py 计算三层下界（T_hw / T_hw_achievable / T_emp，兼容 best_effort 无 SLO）；",
                "输出 slo_feasibility.md 并跑 check_slo_feasibility.py（marginal/infeasible 交主 Agent 请用户拍板）。",
            ],
            "verify_cmd": f"validate_artifacts.py --out-dir {out_dir} --stage P3",
        },
        "P4_prof": {
            "role": "Worker-P4-Prof（Profiling 瓶颈诊断）",
            "skill": "npu-profiling",
            "upstream": [f"{prof_dir}/manifest.json", "baseline.json", "pipeline_breakdown.md"],
            "outputs": ["profiling_analysis.md", "artifacts/profile_summary.json"],
            "tasks": [
                f"运行 profile_summary.py {os.path.join(out_dir, prof_dir)} --top 20 --rank 0 --json {os.path.join(out_dir, 'artifacts', 'profile_summary.json')}；",
                "Round 2/3 额外跑 profile_compare.py 对比 prof/baseline 暴露瓶颈迁移热点；",
                "输出 profiling_analysis.md（仅诊断不排优先级）。",
            ],
            "verify_cmd": f"validate_artifacts.py --out-dir {out_dir} --stage P4",
        },
        "P4_P5a_queue": {
            "role": "Queue Coordinator Sub-Orchestrator（L1 独立队列管家）",
            "skill": "npu-op-optimize",
            "upstream": ["profiling_analysis.md", "artifacts/profile_summary.json", "artifacts/slo_feasibility.json", "artifacts/p4_scouts/scout_plan.json", "artifacts/expert_plan.json", "artifacts/opt_queue.json"],
            "outputs": ["artifacts/opt_queue.json", "artifacts/opt_queue_p5b_export.json", "artifacts/optimization_analysis.json", "artifacts/experiment_reports.json"],
            "tasks": [
                "全权托管阶段五/六/七异步 FIFO 流水线（主 Agent 期间零轮询，不接触单点实验日志）；",
                "阶段五：并发拉起 4× 只读 Scout Workers，边分析边调用 opt_queue.py enqueue（入队即拦截有损），完结后 mark-scout-done；",
                "阶段六：严格单并发按 FIFO claim 队头，每项新建 1 个一次性纯净 Executor Worker 执行实验+P6 并 complete-exec 释放槽位；",
                "独立硬门禁：每项交卷后立刻新建 1 个一次性 Hard-Gate Verifier Worker 跑 verify-frozen + opt_queue.py gate-check 落盘 hard_gate（同时可拉起下一项阶段六 Executor）；",
                "阶段七：门禁落盘后并发拉起原提出专家 Review Worker 调 opt_queue.py review-commit（accept / discard / revise）；",
                "排空合闸（opt_queue.py next-action 显示 drain_ready=true）后导出 opt_queue_p5b_export.json 并一次性回传 handoff。",
            ],
            "verify_cmd": f"opt_queue.py audit --out-dir {out_dir} && sop_state.py verify-frozen --out-dir {out_dir} && opt_queue.py export-p5b --out-dir {out_dir}",
        },
        "P4_scout": {
            "role": "Scout Worker（阶段五单专家只读侦察）",
            "skill": "npu-optimization-analysis",
            "upstream": ["profiling_analysis.md", "artifacts/profile_summary.json", "artifacts/p4_scouts/scout_plan.json", "agent/experience_recall.json"],
            "outputs": ["artifacts/p4_scouts/scout_<role>.json", "artifacts/opt_queue.json"],
            "tasks": [
                "仅只读代码与 Profile，覆盖分配的全部 >=5% 组件（无候选须写 verified_clean + file:line）；",
                "每发现 1 个无损优化点立即调用 opt_queue.py enqueue 入 FIFO 队列，无需等其他专家；",
                "全部扫完调用 opt_queue.py mark-scout-done 并交简短 handoff。",
            ],
            "verify_cmd": f"opt_queue.py status --out-dir {out_dir}",
        },
        "P5a": {
            "role": "Executor Worker（阶段六单并发一次性实测）",
            "skill": "npu-op-optimize",
            "upstream": ["artifacts/opt_queue.json", "artifacts/expert_plan.json", "baseline.json"],
            "outputs": ["experiment_reports/<item_id>.md", "artifacts/experiment_reports.json"],
            "tasks": [
                "基于已冻结 Layer 0 基线在独立 worktree + 独占空闲卡上只做当前认领的 1 个单变量改动；",
                "跑 AB/BA 配对测速（抖动 <=5%）与 P6 安全红线（精度 >=0.999、OOM、AICPU fallback、报错、回退）；",
                "调用 opt_queue.py complete-exec 释放单并发槽位并立即退出销毁上下文。",
            ],
            "verify_cmd": f"opt_queue.py status --out-dir {out_dir}",
        },
        "P4_review": {
            "role": "Review Worker（阶段七原专家复核 / 传统独立裁判）",
            "skill": "npu-optimization-analysis",
            "upstream": ["artifacts/opt_queue.json", "artifacts/experiment_reports.json", "artifacts/optimization_analysis.json"],
            "outputs": ["artifacts/opt_queue.json", "artifacts/experiment_review.json", "experiment_review.md"],
            "tasks": [
                "严格尊重独立 Hard-Gate Verifier 落盘的 hard_gate（allow_accept=false 时严禁 accept）；",
                "结合实测收益与预期差距提交 accept / discard / revise（revise 须带非空 delta_from_prev 且 <= max_revisions=2）。",
            ],
            "verify_cmd": f"opt_queue.py status --out-dir {out_dir}",
        },
        "P5b": {
            "role": "Worker-P5b（阶段八串行叠加与两级冲突分诊）",
            "skill": "npu-op-optimize",
            "upstream": ["artifacts/opt_queue_p5b_export.json", "artifacts/experiment_review.json", "artifacts/expert_plan.json", "baseline.json"],
            "outputs": ["artifacts/p5b_stack.json", "optimization_ledger.md", "invasive_candidates.md"],
            "tasks": [
                "运行 manage_stack_p5b.py init（Round 2/3 用 extend 或 init --append-round 保留前轮 active_stack）；",
                "按 Layer 0->4、同层实测降序逐 patch 串行叠加（tier=full，禁 screen）并重跑 P6；",
                "无收益/劣化/P6 失败走快速剪枝或 Tier 1->Tier 2 冲突分诊，swap/adapt 须实测净胜通过 resolve 硬门禁。",
            ],
            "verify_cmd": f"validate_artifacts.py --out-dir {out_dir} --stage P5",
        },
        "P7": {
            "role": "Worker-P7（补丁纯净回放与分级精度验收）",
            "skill": "npu-precision-compare",
            "upstream": ["artifacts/p5b_stack.json", "baseline.json", "artifacts/frozen_files.json"],
            "outputs": ["patches/all.patch", "patches/index.json", "patches/stack_verify.json", "precision_report.md", "artifacts/precision/precision_report.json", "stack_verification.md"],
            "tasks": [
                "先 verify-frozen，再运行 make_patches.py（拒绝脏工作区与打点标记，自动剔除已 revert commit）与 verify_stack.py；",
                "运行 compare_outputs.py 分级精度校验、check_training_invariants.py（训练）与 check_shape_generalization.py（静态图/动态分辨率）。",
            ],
            "verify_cmd": f"validate_artifacts.py --out-dir {out_dir} --stage P7 && sop_state.py verify-frozen --out-dir {out_dir}",
        },
        "P7.5": {
            "role": "Worker-P7.5（最终全栈 Profiling 独立审计）",
            "skill": "npu-profiling",
            "upstream": ["prof/baseline/manifest.json", "patches/stack_verify.json", "optimization_ledger.md"],
            "outputs": ["prof/final/manifest.json", "artifacts/profile_compare.json", "final_profiling_analysis.md", "optimization_verification.md"],
            "tasks": [
                "在干净集成分支确认 NPU_TUNE_PROBE=0，严格按 prof/baseline/manifest.json 同口径采集 prof/final/；",
                "运行 profile_compare.py 并填写 optimization_verification.md（verified/mechanism_verified/time_only/failed，failed 必须回查回滚）。",
            ],
            "verify_cmd": f"validate_artifacts.py --out-dir {out_dir} --stage P7.5 && sop_state.py verify-frozen --out-dir {out_dir}",
        },
        "P8": {
            "role": "Worker-P8（终局报告与 R4/R5 经验沉淀）",
            "skill": "npu-model-tuning",
            "upstream": ["baseline.json", "artifacts/slo_feasibility.json", "artifacts/profile_compare.json", "artifacts/cost_ledger.json", "agent/experience_recall_history.json"],
            "outputs": ["final_report.md", "final_summary.json", "agent/result_summary.md", "agent/experience_candidates.json", "agent/experience_harvest.json"],
            "tasks": [
                "汇总 cost_ledger.py summary，按 8 节模板生成 final_report.md 与 final_summary.json（含 Roofline 理论极限与达成率）；",
                "先完成 R4 agent/result_summary.md 与 R5 harvest_experience.py（--draft -> 回写 recall_feedback -> 写入本地库 -> promote）；",
                "注意：不要提前执行 finalize_deliverables.py --prune，交由主 Agent 在 validate P8 & R5 通过后执行。",
            ],
            "verify_cmd": f"validate_artifacts.py --out-dir {out_dir} --stage P8 && validate_artifacts.py --out-dir {out_dir} --stage R5 && finalize_deliverables.py --out-dir {out_dir} --prune",
        },
    }
    return specs[stage]


def running_notes_path(out_dir):
    return os.path.join(out_dir, "agent", "running_notes.md")


def context_packs_dir(out_dir):
    return os.path.join(out_dir, "agent", "context_packs")


def handoffs_dir(out_dir):
    return os.path.join(out_dir, "agent", "handoffs")


def _ensure_orchestrator_dirs(out_dir, force_notes=False):
    os.makedirs(context_packs_dir(out_dir), exist_ok=True)
    os.makedirs(handoffs_dir(out_dir), exist_ok=True)
    npath = running_notes_path(out_dir)
    if force_notes or not os.path.exists(npath):
        with open(npath, "w", encoding="utf-8") as handle:
            handle.write("# Running Notes（跨阶段硬坑接力，硬限 ≤ 50 行）\n\n")


def _load_running_note_items(out_dir):
    npath = running_notes_path(out_dir)
    if not os.path.isfile(npath):
        return []
    items = []
    with open(npath, "r", encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if s.startswith("- "):
                items.append(s)
    return items


def _save_running_note_items(out_dir, items):
    os.makedirs(os.path.dirname(running_notes_path(out_dir)), exist_ok=True)
    lines = ["# Running Notes（跨阶段硬坑接力，硬限 ≤ 50 行）", ""] + items
    with open(running_notes_path(out_dir), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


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
    iteration = state.get("iteration")
    if isinstance(iteration, dict):
        rn = iteration.get("round", 1)
        mr = iteration.get("max_rounds", MAX_ALLOWED_ROUNDS)
        if not isinstance(rn, int) or isinstance(rn, bool) or not (1 <= rn <= MAX_ALLOWED_ROUNDS):
            errors.append(f"iteration.round 必须在 1..{MAX_ALLOWED_ROUNDS} 之间: {rn!r}")
        if not isinstance(mr, int) or isinstance(mr, bool) or not (1 <= mr <= MAX_ALLOWED_ROUNDS):
            errors.append(f"iteration.max_rounds 必须在 1..{MAX_ALLOWED_ROUNDS} 之间: {mr!r}")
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
    if args.max_rounds < 1 or args.max_rounds > MAX_ALLOWED_ROUNDS:
        print(f"[sop_state] --max-rounds 必须在 1..{MAX_ALLOWED_ROUNDS} 之间（最多跑 3 轮），当前: {args.max_rounds}", file=sys.stderr)
        return 1
    if os.path.exists(state_path(args.out_dir)) and not args.force:
        print(f"[sop_state] 已存在 {state_path(args.out_dir)}；使用 --force 覆盖", file=sys.stderr)
        return 1
    os.makedirs(os.path.join(args.out_dir, "agent"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "artifacts"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "patches"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "prof"), exist_ok=True)
    _ensure_orchestrator_dirs(args.out_dir, force_notes=bool(args.force))
    created = now()
    repo = os.path.abspath(args.repo)
    out_dir = os.path.abspath(args.out_dir)
    forbidden = [
        item.strip() for item in (args.forbidden_techniques or "").split(",") if item.strip()
    ]
    raw_target = str(args.target or "").strip()
    is_be = bool(getattr(args, "no_slo", False)) or raw_target.lower() in ("best_effort", "no_slo", "none")
    norm_target = "best_effort" if is_be else raw_target
    slo_mode = "best_effort" if is_be else "target"
    state = {
        "schema_version": 1,
        "goal": {
            "mode": args.mode,
            "metric": args.metric,
            "target": norm_target,
            "slo_mode": slo_mode,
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
            "target": norm_target,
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
        "orchestration_mode": args.orchestration_mode,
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


def cmd_note(args):
    """追加去重跨阶段暗坑至 agent/running_notes.md（硬限 <= max_lines 行，超限按 FIFO 淘汰）。"""
    out_dir = os.path.abspath(args.out_dir)
    _ensure_orchestrator_dirs(out_dir)
    clean_text = " ".join(str(args.text or "").split())
    if not clean_text:
        print(json.dumps({"ok": False, "error": "--text 不能为空"}, ensure_ascii=False), file=sys.stderr)
        return 1
    suffix = f" ({args.file.strip()})" if getattr(args, "file", None) and args.file.strip() else ""
    entry = f"- [{args.stage}] {clean_text}{suffix}"
    items = _load_running_note_items(out_dir)
    duplicate = entry in items
    added = False
    if not duplicate:
        items.append(entry)
        added = True
    max_lines = max(1, int(args.max_lines))
    pruned_count = 0
    if len(items) > max_lines:
        pruned_count = len(items) - max_lines
        items = items[-max_lines:]
    _save_running_note_items(out_dir, items)
    print(json.dumps({
        "ok": True,
        "added": added,
        "duplicate": duplicate,
        "entry": entry,
        "total_lines": len(items),
        "max_lines": max_lines,
        "pruned_count": pruned_count,
        "path": running_notes_path(out_dir),
    }, ensure_ascii=False, indent=2))
    return 0


def cmd_dispatch_pack(args):
    """为 Thin Orchestrator 生成指定阶段一次性纯净 Worker 的最小充分 Context Pack。"""
    out_dir = os.path.abspath(args.out_dir)
    state = load_state(out_dir)
    errors = validate_state(state)
    if errors:
        for error in errors:
            print(f"[sop_state] state 校验失败：{error}", file=sys.stderr)
        return 1
    _ensure_orchestrator_dirs(out_dir)
    it = state.get("iteration") if isinstance(state.get("iteration"), dict) else {}
    round_num = int(args.round) if args.round is not None else int(it.get("round", 1) or 1)
    req_prof = it.get("required_profile_dir") or ""
    stage = args.stage
    spec = _stage_spec(stage, out_dir, round_num, req_prof)
    skill_path = os.path.join(SKILLS_ROOT, spec["skill"], "SKILL.md")
    handoff_path = os.path.join(handoffs_dir(out_dir), f"{stage}_r{round_num}_handoff.md")
    pack_path = os.path.join(context_packs_dir(out_dir), f"{stage}_r{round_num}.md")
    exp_recall = os.path.join(out_dir, "agent", "experience_recall.json")
    notes = _load_running_note_items(out_dir)

    upstream_status = []
    for rel in spec["upstream"]:
        full = os.path.join(out_dir, rel)
        upstream_status.append({"rel": rel, "path": full, "exists": os.path.exists(full)})

    lines = [
        f"# 任务：{spec['role']} · {stage} · Round {round_num}",
        "",
        "> 由 `sop_state.py dispatch-pack` 生成的一次性纯净上下文包。严禁粘贴完整历史 transcript。",
        "",
        "## 目标与目标 Skill",
        "",
        f"- 目标子 Skill：`{skill_path}`",
        f"- 仓库：`{state.get('repo', '')}`（分支：`{state.get('branch', '')}`，基线 commit：`{state.get('baseline_commit', '')}`）",
        f"- 输出目录：`{out_dir}`",
        f"- 运行模式：`{state.get('goal', {}).get('mode', '')}` | 指标：`{state.get('goal', {}).get('metric', '')}` | SLO/目标：`{state.get('goal', {}).get('target', '')}` | 精度红线：`{state.get('goal', {}).get('precision', '')}`",
        f"- 隔离经验文件：`{exp_recall}`（exists=`{os.path.exists(exp_recall)}`）",
        "",
        "## 滚动暗坑接力（`agent/running_notes.md`，≤ 50 行）",
        "",
    ]
    if notes:
        lines.extend(notes)
    else:
        lines.append("- 暂无已知暗坑")

    lines += ["", "## 上游必读文件", ""]
    for u in upstream_status:
        mark = "x" if u["exists"] else " "
        lines.append(f"- [{mark}] `{u['path']}`")

    lines += ["", "## 你的任务", ""]
    for idx, t in enumerate(spec["tasks"], 1):
        lines.append(f"{idx}. {t}")

    if stage == "P4_P5a_queue":
        lines += [
            "",
            "## L1 队列管家内部 4 类底层子派单模板（L2 一次性 Worker）",
            "",
            "- **`scout`（阶段五，4 并发只读）**：只读分配的 `>=5%` 组件与 `scout_plan.json` 专属经验卡片；每发现 1 项无损优化立即跑 `opt_queue.py enqueue`，完结跑 `opt_queue.py mark-scout-done`。",
            "- **`exec_item`（阶段六，严格单并发、每项新建即毁）**：先 `opt_queue.py claim` 认领队头 1 项 → 在冻结 Layer 0 基线 worktree + 独占空闲卡上做单变量实验 + P6 → 跑 `opt_queue.py complete-exec` 释放单并发槽位并退出。",
            "- **`hard_gate_item`（独立 Hard-Gate Verifier Worker，每项新建即毁）**：专职执行 `sop_state.py verify-frozen` + `check_experiment_reports.py` + `opt_queue.py gate-check --item-id <id> --frozen-ok <bool>` 写入不可绕过的 `hard_gate`（**绝不由 Root 主 Agent 执行，也不污染队列管家上下文**）。",
            "- **`review_item`（阶段七，原提出专家多并发）**：读取客观 `hard_gate`（`allow_accept=false` 时硬锁死禁 `accept`），跑 `opt_queue.py review-commit --item-id <id> --expert <role> --decision accept|discard|revise`。",
            "- **宿主不支持嵌套派发时优雅降级**：由主 Agent 仅调用 `opt_queue.py next-action --out-dir <out_dir>` 读取极简 5 行调度指令派发，**严禁主 Agent 读取任何单点实验长日志或代码 diff**。",
        ]

    lines += [
        "",
        "## 产出与交接要求",
        "",
        "- 必填业务产物：" + "、".join(f"`{o}`" for o in spec["outputs"]),
        f"- **必填交接文件**：`{handoff_path}`（≤ 30 行，含 `pitfalls[]` 新暗坑列表）",
        "",
        "## 硬边界（严禁越权）",
        "",
        "- **严禁**修改 `agent/state.json`、`artifacts/frozen_files.json`、验收阈值或其他阶段 handoff；",
        "- **严禁**自行宣告阶段通过（验收失败主 Agent 仅退回精简 `errors[]` 返工，**上限 2 次**，第 3 次阻断上报用户）；",
        f"- 主 Agent 收卷验收命令：`{spec['verify_cmd']}`",
        "",
    ]

    with open(pack_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

    payload = {
        "ok": True,
        "stage": stage,
        "round": round_num,
        "role": spec["role"],
        "skill": spec["skill"],
        "skill_path": skill_path,
        "context_pack_path": pack_path,
        "handoff_path": handoff_path,
        "running_notes_count": len(notes),
        "upstream": upstream_status,
        "outputs": spec["outputs"],
        "verify_cmd": spec["verify_cmd"],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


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
    max_rounds = min(int(iteration.get("max_rounds", MAX_ALLOWED_ROUNDS)), MAX_ALLOWED_ROUNDS)
    max_stagnation = int(iteration.get("max_stagnation_rounds", 2))
    stagnation = int(iteration.get("stagnation_rounds", 0))

    history_list = iteration.setdefault("rounds_history", [])
    history_list.append({
        "round": current_round,
        "gain_pct": args.gain_pct,
        "at": now(),
        "note": args.note or "",
    })
    def _finish(action, stop_reason, extra=None):
        iteration["converged"] = True
        iteration["stop_reason"] = stop_reason
        iteration["required_profile_dir"] = None
        write_state(args.out_dir, state)
        out = {
            "ok": True,
            "action": action,
            "stop_reason": stop_reason,
            "round": current_round,
            "stagnation_rounds": iteration.get("stagnation_rounds", stagnation),
            "phase": state["phase"],
        }
        if extra:
            out.update(extra)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    # Auto-detect pending compound_replan / P5b high-value conflict pairs so forgetting --has-replan won't drop Round 2/3,
    # while skipping pairs already consumed in earlier rounds or explicitly tagged for older rounds.
    consumed_replan_keys = set(str(k) for k in (iteration.get("consumed_replan_keys") or []))
    current_replan_keys = []
    rev_path = os.path.join(args.out_dir, "artifacts", "experiment_review.json")
    if os.path.isfile(rev_path):
        try:
            with open(rev_path, "r", encoding="utf-8") as rh:
                rev_data = json.load(rh)
            if isinstance(rev_data, dict) and isinstance(rev_data.get("compound_replan_candidates"), list):
                rev_round = rev_data.get("round")
                if not (isinstance(rev_round, int) and not isinstance(rev_round, bool) and rev_round < current_round):
                    for cand in rev_data["compound_replan_candidates"]:
                        key = (
                            f"rev:{cand.get('id') or cand.get('name') or json.dumps(cand, sort_keys=True, ensure_ascii=False)}"
                            if isinstance(cand, dict) else f"rev:{cand}"
                        )
                        if key not in consumed_replan_keys and key not in current_replan_keys:
                            current_replan_keys.append(key)
        except (OSError, json.JSONDecodeError):
            pass
    p5b_path = os.path.join(args.out_dir, "artifacts", "p5b_stack.json")
    if os.path.isfile(p5b_path):
        try:
            with open(p5b_path, "r", encoding="utf-8") as ph:
                p5b_data = json.load(ph)
            if isinstance(p5b_data, dict) and isinstance(p5b_data.get("stack_conflict_pairs"), list):
                for pair in p5b_data["stack_conflict_pairs"]:
                    if not isinstance(pair, dict):
                        continue
                    p_round = pair.get("round")
                    if isinstance(p_round, int) and not isinstance(p_round, bool) and p_round < current_round:
                        continue
                    key = f"p5b:{pair.get('winner_id', '')}::{pair.get('loser_id', '')}::{p_round if p_round is not None else ''}"
                    if key not in consumed_replan_keys and key not in current_replan_keys:
                        current_replan_keys.append(key)
        except (OSError, json.JSONDecodeError):
            pass
    auto_replan_seeds = len(current_replan_keys)
    effective_has_replan = bool(args.has_replan or auto_replan_seeds > 0)

    raw_goal_target = str(state.get("goal", {}).get("target") or "").strip().lower()
    slo_mode = "best_effort" if (state.get("goal", {}).get("slo_mode") == "best_effort" or raw_goal_target in ("best_effort", "no_slo", "none")) else "target"
    if args.slo_achieved:
        if slo_mode == "best_effort":
            print("[sop_state] 当前处于无 SLO (best_effort) 模式，不可使用 --slo-achieved 提前终止；请依据 Roofline T_hw_achievable / 停滞 / 轮次自然收敛", file=sys.stderr)
            return 1
        return _finish("stop_slo_met", "slo_met", {"slo_mode": slo_mode, "auto_detected_replan_seeds": auto_replan_seeds})
    if args.current_metric_ms is not None and args.current_metric_ms > 0:
        ref_ms = None
        t_ach = None
        slo_path = os.path.join(args.out_dir, "artifacts", "slo_feasibility.json")
        if os.path.isfile(slo_path):
            try:
                with open(slo_path, "r", encoding="utf-8") as sh:
                    slo_data = json.load(sh)
                raw_t = slo_data.get("bounds", {}).get("T_hw_achievable", {}).get("value_ms")
                if isinstance(raw_t, (int, float)) and not isinstance(raw_t, bool) and raw_t > 0:
                    t_ach = float(raw_t)
                    ref_ms = t_ach
            except (OSError, json.JSONDecodeError):
                pass
        base_path = os.path.join(args.out_dir, "baseline.json")
        if ref_ms is None and os.path.isfile(base_path):
            try:
                with open(base_path, "r", encoding="utf-8") as bh:
                    base_data = json.load(bh)
                raw_s = (base_data.get("baseline") or {}).get("mean_s_per_step")
                if isinstance(raw_s, (int, float)) and not isinstance(raw_s, bool) and raw_s > 0:
                    ref_ms = float(raw_s) * 1000.0
            except (OSError, json.JSONDecodeError):
                pass
        if state.get("goal", {}).get("mode") == "training" and ref_ms is not None and ref_ms > 100.0:
            if args.current_metric_ms < ref_ms * 0.05 and args.current_metric_ms < 100.0:
                print(
                    f"[sop_state] --current-metric-ms 单位必须为毫秒 (ms)，当前值 {args.current_metric_ms} "
                    f"疑似训练秒值 (s/step，参考值 {ref_ms:.1f} ms)，请乘以 1000 后重试",
                    file=sys.stderr,
                )
                return 1
        if t_ach is not None:
            headroom_pct = (args.current_metric_ms - t_ach) / args.current_metric_ms * 100.0
            if headroom_pct < 10.0:
                return _finish("stop_roofline_ceiling", "near_roofline_achievable",
                               {"headroom_pct": round(headroom_pct, 2), "t_hw_achievable_ms": t_ach,
                                "auto_detected_replan_seeds": auto_replan_seeds})
    if args.remaining_candidates is not None and args.remaining_candidates <= 0 and not effective_has_replan:
        return _finish("stop_exhausted", "candidates_exhausted", {"auto_detected_replan_seeds": auto_replan_seeds})
    has_progress = args.gain_pct >= args.min_round_gain_pct or (effective_has_replan and current_round < max_rounds)
    stagnation = 0 if has_progress else stagnation + 1
    iteration["stagnation_rounds"] = stagnation

    if stagnation >= max_stagnation:
        return _finish("stop_stagnated", "stagnated")
    if current_round >= max_rounds:
        return _finish("stop_max_rounds", "max_rounds_reached")

    next_r = current_round + 1
    req_prof = f"prof/round_{next_r}"
    iteration["round"] = next_r
    iteration["converged"] = False
    iteration["stop_reason"] = None
    iteration["required_profile_dir"] = req_prof
    iteration["consumed_replan_keys"] = sorted(consumed_replan_keys | set(current_replan_keys))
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
        "required_profile_dir": req_prof,
        "stagnation_rounds": stagnation,
        "slo_mode": slo_mode,
        "auto_detected_replan_seeds": auto_replan_seeds,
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
    init.add_argument("--no-slo", action="store_true", help="无 SLO 压榨模式（等价 --target best_effort）")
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
    init.add_argument("--orchestration-mode", choices=ORCHESTRATION_MODES, default="thin_orchestrator", help="编排模式：thin_orchestrator（默认薄总控）或 single_agent")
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

    note = subparsers.add_parser("note", help="追加去重跨阶段暗坑至 agent/running_notes.md（硬限 <=50 行）")
    note.add_argument("--out-dir", required=True)
    note.add_argument("--stage", required=True)
    note.add_argument("--text", required=True)
    note.add_argument("--file", default=None)
    note.add_argument("--max-lines", type=int, default=DEFAULT_MAX_NOTE_LINES)

    dispatch_pack = subparsers.add_parser("dispatch-pack", help="生成一次性纯净阶段 Worker 的最小充分 Context Pack")
    dispatch_pack.add_argument("--out-dir", required=True)
    dispatch_pack.add_argument("--stage", choices=DISPATCH_STAGES, required=True)
    dispatch_pack.add_argument("--round", type=int, default=None)
    dispatch_pack.add_argument("--json", action="store_true")

    next_round = subparsers.add_parser("next-round", help="记录本轮净收益并决定进入下一轮 P4 或停滞停止")
    next_round.add_argument("--out-dir", required=True)
    next_round.add_argument("--gain-pct", type=float, required=True, help="本轮相对上轮端到端净收益%%")
    next_round.add_argument("--min-round-gain-pct", type=float, default=1.0, help="有效改进阈值%%，默认 1.0")
    next_round.add_argument("--current-metric-ms", type=float, default=None, help="当前集成栈耗时 (ms)，用于对比 T_hw_achievable")
    next_round.add_argument("--slo-achieved", action="store_true", help="是否已达用户 SLO")
    next_round.add_argument("--remaining-candidates", type=int, default=None, help="剩余待测无损候选数量")
    next_round.add_argument("--has-replan", action="store_true", help="本轮是否产生高潜耦合复盘派生项")
    next_round.add_argument("--note", default=None)

    args = parser.parse_args()
    handlers = {
        "init": cmd_init,
        "advance": cmd_advance,
        "status": cmd_status,
        "resume": cmd_resume,
        "freeze": cmd_freeze,
        "verify-frozen": cmd_verify_frozen,
        "note": cmd_note,
        "dispatch-pack": cmd_dispatch_pack,
        "next-round": cmd_next_round,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
