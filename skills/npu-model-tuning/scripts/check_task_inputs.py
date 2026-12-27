#!/usr/bin/env python3
"""按统一任务输入契约检查 L1–L4 输入是否齐全。

契约见 docs/task-input-contract.md。缺失必填输入时不猜测，返回 blocked 并生成
面向用户的问题清单。默认输出：
    <out_dir>/agent/input_check.json
    <out_dir>/agent/input_request.md

用法:
    python check_task_inputs.py --task pipeline_analysis --mode inference \
        --repo /path/to/model --entry scripts/run_infer.sh --out-dir /path/to/out
    python check_task_inputs.py --input-json /tmp/task-input.json
    python check_task_inputs.py --task end_to_end --input-json /tmp/task-input.json \
        --mode-suggestion-json /path/to/artifacts/pipeline_scan.json
"""
import argparse
import json
import math
import os
import re
import sys
from datetime import datetime, timezone

TASKS = (
    "end_to_end",
    "pipeline_analysis",
    "baseline_benchmark",
    "profiling",
    "optimization_analysis",
    "op_optimize",
    "precision_compare",
)
MODES = ("inference", "training")
ANALYSIS_SCOPES = ("slo", "optimization_points", "both", "experiment_review")
BEST_EFFORT_ALIASES = {"best_effort", "no_slo", "none"}
DEFAULTS = {
    "precision_threshold": 0.999,
    "baseline_runs": 3,
    "jitter_threshold_pct": 5,
    "allow_invasive": False,
    "analysis_scope": "both",
}
STRING_FIELDS = (
    "task", "mode", "out_dir", "repo", "entry", "devices", "profile_dir",
    "reference", "candidate", "metric", "target", "change_scope",
    "time_budget", "experience_store", "analysis_scope",
)
NUMERIC_FIELDS = ("precision_threshold", "baseline_runs", "jitter_threshold_pct")
LIST_FIELDS = ("run_commands", "forbidden_techniques")
DICT_FIELDS = ("env", "upstream_artifacts")

TASK_REQUIREMENTS = {
    "end_to_end": {"L1": ["task", "mode", "out_dir"], "L2": ["repo", "entry", "devices"],
                   "L3": ["metric", "target"], "L4": []},
    "pipeline_analysis": {"L1": ["task", "mode", "out_dir"], "L2": ["repo", "entry"],
                          "L3": [], "L4": []},
    "baseline_benchmark": {"L1": ["task", "mode", "out_dir"], "L2": ["repo", "entry", "devices"],
                           "L3": ["metric"], "L4": []},
    "profiling": {"L1": ["task", "mode", "out_dir"], "L2": ["repo", "entry", "devices"],
                  "L3": [], "L4": []},
    "optimization_analysis": {"L1": ["task", "mode", "out_dir"], "L2": [],
                               "L3": ["metric", "target"], "L4": []},
    "op_optimize": {"L1": ["task", "mode", "out_dir"], "L2": ["repo", "entry", "devices"],
                    "L3": ["metric", "target"], "L4": []},
    "precision_compare": {"L1": ["task", "mode", "out_dir"], "L2": ["reference", "candidate"],
                          "L3": [], "L4": []},
}
FIELD_LABELS = {
    "task": "任务类型",
    "mode": "运行模式",
    "out_dir": "输出目录",
    "repo": "代码目录",
    "entry": "启动脚本或启动命令",
    "devices": "目标 NPU 卡号",
    "profile_dir": "已有 profiling 目录",
    "reference": "参考输出",
    "candidate": "候选输出",
    "run_commands": "两组运行命令",
    "metric": "目标指标",
    "target": "目标值",
    "analysis_scope": "分析范围",
}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_input_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("输入 JSON 顶层必须是对象")
    if isinstance(payload.get("input"), dict):
        merged = dict(payload["input"])
        merged.update({key: value for key, value in payload.items() if key != "input"})
        return merged
    return payload


def build_values(args):
    values = {}
    if args.input_json:
        values.update(load_input_json(args.input_json))
    for field in STRING_FIELDS:
        cli_value = getattr(args, field, None)
        if cli_value is not None and str(cli_value).strip() != "":
            values[field] = cli_value
    for field in NUMERIC_FIELDS:
        cli_value = getattr(args, field, None)
        if cli_value is not None:
            values[field] = cli_value
    if args.run_command:
        values["run_commands"] = list(args.run_command)
    if args.allow_invasive:
        values["allow_invasive"] = True
    if getattr(args, "no_slo", False) and is_empty(values.get("target")):
        values["target"] = "best_effort"
    if is_best_effort_target(values.get("target")):
        values["target"] = "best_effort"
    return values


def is_best_effort_target(value):
    """无 SLO 压榨模式（仍强制执行 P3 硬件标定与 Roofline v2.0 三层下界计算）。"""
    return str(value or "").strip().lower() in BEST_EFFORT_ALIASES


def is_absolute_target(value):
    """SLO 只接受 `<= <正数> [ms|s]` 的绝对时间目标；0/负数、相对加速比与其它比较符一律拒绝。"""
    m = re.fullmatch(r"\s*<=\s*(\d+(?:\.\d+)?)\s*(?:ms|s)?\s*", str(value or ""))
    if not m:
        return False
    try:
        num = float(m.group(1))
    except ValueError:
        return False
    return math.isfinite(num) and num > 0.0


def is_empty(value):
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) == 0
    return False


def default_out_dir(repo):
    base = os.path.abspath(repo) if repo and os.path.isdir(repo) else os.getcwd()
    return os.path.join(base, "perf_reports", datetime.now().strftime("%Y%m%d"))


def requirement_for(task, values):
    if task not in TASK_REQUIREMENTS:
        return {"L1": ["task", "mode", "out_dir"], "L2": [], "L3": [], "L4": []}
    requirements = {layer: list(fields) for layer, fields in TASK_REQUIREMENTS[task].items()}
    if task == "profiling" and not is_empty(values.get("profile_dir")):
        requirements["L2"] = ["profile_dir"]
    if task == "optimization_analysis":
        scope = values.get("analysis_scope") or "both"
        # 优化点分析必须逐阶段审查源码并回指 file:line；SLO-only 与实验复核不要求代码目录。
        requirements["L2"] = ["repo"] if scope in ("optimization_points", "both") else []
        if scope in ("optimization_points", "experiment_review"):
            requirements["L3"] = []
        else:
            requirements["L3"] = ["metric", "target"]
    if task == "precision_compare":
        commands = values.get("run_commands")
        command_ok = isinstance(commands, list) and len(commands) == 2 and all(
            str(item).strip() for item in commands
        )
        if command_ok:
            requirements["L2"] = []
        elif not is_empty(values.get("reference")) and not is_empty(values.get("candidate")):
            requirements["L2"] = []
    return requirements


def mode_suggestion(args):
    if not args.mode_suggestion_json:
        return None
    try:
        with open(args.mode_suggestion_json, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or not payload.get("mode_suggestion"):
        return None
    return {
        "mode": payload.get("mode_suggestion"),
        "confidence": payload.get("mode_confidence"),
        "evidence": payload.get("mode_evidence", []),
        "source": "scan_pipeline.py",
    }


def question_for(field, values, suggestion=None):
    label = FIELD_LABELS.get(field, field)
    if field == "mode":
        if suggestion and suggestion.get("mode") in MODES:
            evidence = "；".join(str(item) for item in suggestion.get("evidence", [])[:3])
            detail = f"启动脚本扫描建议 `{suggestion['mode']}`（置信度 {suggestion.get('confidence') or 'unknown'}）"
            if evidence:
                detail += f"，证据：{evidence}"
            return f"请确认运行模式：`inference` 还是 `training`？{detail}。确认后请显式传入 `mode`。"
        return "请确认运行模式：`inference` 还是 `training`？（可先运行 `scan_pipeline.py --suggest-only` 查看启动脚本建议，但不能自动采用。）"
    if field == "out_dir":
        return f"请确认输出目录；建议使用 `{default_out_dir(values.get('repo'))}`，是否使用该目录或提供其他路径？"
    if field == "task":
        return "请确认任务类型：" + "、".join(f"`{item}`" for item in TASKS) + "。"
    if field == "metric":
        return "请提供目标指标（推理用 `e2e_ms`，训练用 `s_per_step`），不要使用默认猜测值。"
    if field == "target":
        return ("请二选一：(1) 提供绝对时间目标（推理 `<= 800` ms / 训练 `<= 2.5` s，不接受 `>= 1.20x`）；"
                "(2) 若暂无 SLO，请确认 `--target best_effort`（或 `--no-slo`），仍强制计算 P3 硬件标定与 Roofline v2.0 并以 `T_hw_achievable` 收敛。")
    if field == "analysis_scope":
        return (
            "请确认分析范围：`slo`（仅 SLO 可行性）、`optimization_points`（仅优化点分析）、"
            "`both`（SLO + 优化点）还是 `experiment_review`（复核 P5 逐项实验报告）？"
        )
    if field == "devices":
        return "请提供目标 NPU 卡号（如 `0` 或 `0,1`），用于空闲校验与执行。"
    if field == "run_commands":
        return "请提供恰好两组运行命令：参考输出命令和候选输出命令；或直接提供 `reference` 与 `candidate` 输出路径。"
    if field == "profile_dir":
        return "请提供已有 profiling 目录（含 profiler trace），或改为提供 `repo` + `entry` + `devices` 进行采集。"
    if field == "repo" and values.get("task") == "optimization_analysis":
        return "请提供目标代码目录（`repo`），用于按调用链逐阶段做代码逻辑审查并回指 `file:line`。"
    return f"请提供{label}（`{field}`）的准确值。"


def _missing_item(field, layer, reason, suggestion=None):
    return {"field": field, "layer": layer, "reason": reason, "suggestion": suggestion}


def check(values, args):
    task = values.get("task")
    requirements = requirement_for(task, values)
    missing = []

    if not task:
        missing.append(_missing_item("task", "L1", "必填输入缺失"))
        task = None
    elif task not in TASKS:
        missing.append(_missing_item("task", "L1", f"非法任务类型: {task!r}", list(TASKS)))
        task = None

    if task:
        required_flat = []
        for layer in ("L1", "L2", "L3", "L4"):
            required_flat.extend(requirements.get(layer, []))
        for field in required_flat:
            if is_empty(values.get(field)):
                suggestion = None
                if field == "mode":
                    suggestion = mode_suggestion(args)
                if field == "out_dir":
                    suggestion = default_out_dir(values.get("repo"))
                layer = next((name for name in ("L1", "L2", "L3", "L4")
                              if field in requirements.get(name, [])), "L?")
                missing.append(_missing_item(field, layer, "必填输入缺失", suggestion))
        if task == "precision_compare":
            commands = values.get("run_commands")
            command_ok = isinstance(commands, list) and len(commands) == 2 and all(
                str(item).strip() for item in commands
            )
            has_reference_pair = (
                not is_empty(values.get("reference")) and not is_empty(values.get("candidate"))
            )
            if not command_ok and not has_reference_pair:
                # 两类输入是二选一；reference/candidate 已作为主路径列出，这里补充另一条路径。
                if not any(item["field"] == "run_commands" for item in missing):
                    missing.append(_missing_item(
                        "run_commands", "L2",
                        "reference/candidate 缺失；也可提供恰好 2 条 run_commands（参考命令 + 候选命令）",
                    ))
        if values.get("mode") and values["mode"] not in MODES:
            if not any(item["field"] == "mode" for item in missing):
                missing.append(_missing_item("mode", "L1", f"非法运行模式: {values['mode']!r}", list(MODES)))
        if values.get("target") and not (is_absolute_target(values["target"]) or is_best_effort_target(values["target"])):
            if not any(item["field"] == "target" for item in missing):
                missing.append(_missing_item(
                    "target", "L3",
                    f"非法目标值: {values['target']!r}",
                    "必须是绝对时间目标并使用 `<=`（如 `<= 800` ms / `<= 2.5` s），或无 SLO 模式 `best_effort`（`--no-slo`）；"
                    "`>= 1.20x` 等相对加速比不接受",
                ))
        if task == "optimization_analysis" and values.get("analysis_scope") not in (None, "", *ANALYSIS_SCOPES):
            missing.append(_missing_item(
                "analysis_scope", "L1", f"非法分析范围: {values['analysis_scope']!r}", list(ANALYSIS_SCOPES)
            ))

        if not is_empty(values.get("precision_threshold")):
            pt = values["precision_threshold"]
            if isinstance(pt, bool) or not isinstance(pt, (int, float)) or not math.isfinite(float(pt)) or not (0.0 < float(pt) <= 1.0):
                missing.append(_missing_item(
                    "precision_threshold", "L3", f"非法精度阈值: {pt!r}（必须在 (0, 1] 内）", "如 0.999"
                ))
        if not is_empty(values.get("baseline_runs")):
            br = values["baseline_runs"]
            if isinstance(br, bool) or not isinstance(br, int) or br < 1:
                missing.append(_missing_item(
                    "baseline_runs", "L3", f"非法 baseline_runs: {br!r}（必须是 >= 1 的整数）", "默认 3"
                ))
        if not is_empty(values.get("jitter_threshold_pct")):
            jt = values["jitter_threshold_pct"]
            if isinstance(jt, bool) or not isinstance(jt, (int, float)) or not math.isfinite(float(jt)) or float(jt) <= 0.0:
                missing.append(_missing_item(
                    "jitter_threshold_pct", "L3", f"非法 jitter_threshold_pct: {jt!r}（必须是正数）", "默认 5"
                ))

    # 去重：同字段保留第一条（优先更具体的必填原因）。
    seen = {}
    for item in missing:
        seen.setdefault(item["field"], item)
    missing = list(seen.values())

    defaults_applied = {}
    for field, default in DEFAULTS.items():
        if is_empty(values.get(field)):
            values[field] = default
            defaults_applied[field] = default

    questions = []
    for item in missing:
        suggestion = item.get("suggestion") if item["field"] == "mode" else None
        question = question_for(item["field"], values, suggestion)
        if question not in questions:
            questions.append(question)

    errors = [f"缺少 {len(missing)} 项必需输入"] if missing else []
    payload = {
        "schema_version": 1,
        "task": task,
        "status": "blocked" if missing else "ok",
        "requirements": requirements,
        "provided": {
            **{
                key: values.get(key) for key in (
                    "task", "mode", "out_dir", "repo", "entry", "devices", "profile_dir",
                    "reference", "candidate", "run_commands", "metric", "target",
                    "analysis_scope", "change_scope", "time_budget", "experience_store",
                ) if not is_empty(values.get(key))
            },
            **(
                {"slo_mode": "best_effort" if is_best_effort_target(values.get("target")) else "target"}
                if not is_empty(values.get("target")) else {}
            ),
        },
        "missing": missing,
        "questions": questions,
        "defaults_applied": defaults_applied,
        "errors": errors,
        "generated_at": now(),
    }
    return payload, values


def write_outputs(out_dir, payload):
    agent_dir = os.path.join(out_dir, "agent")
    os.makedirs(agent_dir, exist_ok=True)
    json_path = os.path.join(agent_dir, "input_check.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    md_path = os.path.join(agent_dir, "input_request.md")
    lines = ["# 任务输入检查", ""]
    lines.append(f"- 任务：`{payload.get('task') or 'unknown'}`")
    lines.append(f"- 状态：`{payload['status']}`")
    if payload["questions"]:
        lines += ["", "## 需要用户补充", ""]
        for index, question in enumerate(payload["questions"], 1):
            lines.append(f"{index}. {question}")
    else:
        lines += ["", "所有任务必需输入已提供，无需提问。"]
    if payload.get("defaults_applied"):
        lines += ["", "## 采用的契约默认值", ""]
        for key, value in payload["defaults_applied"].items():
            lines.append(f"- `{key}` = `{value}`")
    lines += ["", f"生成时间：{payload['generated_at']}", ""]
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    return json_path, md_path


def main():
    parser = argparse.ArgumentParser(description="NPU SOP 统一任务输入检查")
    parser.add_argument("--input-json", default=None, help="从 JSON 模板/草稿读取输入（CLI 覆盖）")
    parser.add_argument("--task", choices=TASKS, default=None)
    parser.add_argument("--mode", choices=MODES, default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--repo", default=None)
    parser.add_argument("--entry", default=None)
    parser.add_argument("--devices", default=None)
    parser.add_argument("--profile-dir", default=None)
    parser.add_argument("--reference", default=None)
    parser.add_argument("--candidate", default=None)
    parser.add_argument("--run-command", action="append", default=None,
                        help="可重复，精度对比需要恰好 2 条")
    parser.add_argument("--metric", default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument("--no-slo", action="store_true", default=False,
                        help="无 SLO 压榨模式（等价 --target best_effort），仍强制计算 P3 Roofline v2.0")
    parser.add_argument("--analysis-scope", choices=ANALYSIS_SCOPES, default=None)
    parser.add_argument("--precision-threshold", type=float, default=None)
    parser.add_argument("--baseline-runs", type=int, default=None)
    parser.add_argument("--jitter-threshold-pct", type=float, default=None)
    parser.add_argument("--change-scope", default=None)
    parser.add_argument("--time-budget", default=None)
    parser.add_argument("--experience-store", default=None)
    parser.add_argument("--allow-invasive", action="store_true", default=False)
    parser.add_argument("--mode-suggestion-json", default=None,
                        help="scan_pipeline.py 输出，用于把 mode 建议附在问题中")
    args = parser.parse_args()

    try:
        values = build_values(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"[check_task_inputs] 输入 JSON 读取失败: {exc}", file=sys.stderr)
        return 2
    payload, values = check(values, args)
    if values.get("out_dir"):
        try:
            json_path, md_path = write_outputs(os.path.abspath(values["out_dir"]), payload)
            payload["input_check_json"] = json_path
            payload["input_request_md"] = md_path
        except OSError as exc:
            print(f"[check_task_inputs] 无法写入输出目录: {exc}", file=sys.stderr)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
