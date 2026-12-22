#!/usr/bin/env python3
"""统一调用流程 R0/R2：任务路由记录 + 强制经验召回。

前置条件：先运行 check_task_inputs.py，且 `<out_dir>/agent/input_check.json`
的 status 为 `ok`、task 与本脚本一致。

本脚本负责：
1. 校验输入检查结果并记录任务路由（task -> target skill）；
2. 在调用任何 Skill 之前检索对应类别的经验，写入
   `<out_dir>/agent/experience_recall.json`（无命中写空数组 `[]`）；
3. 写入 `<out_dir>/agent/route.json`，供后续 Skill 与交付摘要引用。

用法:
    python route_task.py --task baseline_benchmark --out-dir <out_dir> \
        --query "MiniMind 训练 打点 抖动"
    python route_task.py --task end_to_end --out-dir <out_dir> --force-recall
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import experience as exp  # noqa: E402

TASKS = (
    "end_to_end",
    "pipeline_analysis",
    "baseline_benchmark",
    "profiling",
    "optimization_analysis",
    "op_optimize",
    "precision_compare",
)
TASK_SKILL = {
    "end_to_end": "npu-model-tuning",
    "pipeline_analysis": "npu-pipeline-analysis",
    "baseline_benchmark": "npu-baseline-benchmark",
    "profiling": "npu-profiling",
    "optimization_analysis": "npu-optimization-analysis",
    "op_optimize": "npu-op-optimize",
    "precision_compare": "npu-precision-compare",
}
DEFAULT_PLANNED_SKILLS = {
    "end_to_end": [
        "npu-pipeline-analysis",
        "npu-baseline-benchmark",
        "npu-profiling",
        "npu-optimization-analysis",
        "npu-op-optimize",
        "npu-precision-compare",
    ],
}
SKILL_TASK = {skill: task for task, skill in TASK_SKILL.items()}


def recall_categories(task, planned_skills):
    """按主 task 与实际计划执行的子 Skill 合并召回类别，去重保序。

    局部组合（如 task=baseline_benchmark + planned_skills=pipeline_analysis,
    baseline_benchmark）必须同时召回 code 与 device 经验，不能只看主 task。
    """
    categories = list(exp.TASK_CATEGORIES[task])
    for skill in planned_skills:
        for category in exp.TASK_CATEGORIES.get(SKILL_TASK.get(skill, ""), []):
            if category not in categories:
                categories.append(category)
    return categories


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_json(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temp_path = f"{path}.tmp"
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temp_path, path)


def default_query(task, provided):
    parts = [task]
    repo = str(provided.get("repo") or "").rstrip("/")
    if repo:
        parts.append(os.path.basename(repo))
    entry = str(provided.get("entry") or "").rstrip("/")
    if entry:
        parts.append(os.path.splitext(os.path.basename(entry))[0])
    mode = provided.get("mode")
    if mode:
        parts.append(str(mode))
    return " ".join(part for part in parts if part)


def write_route(out_dir, payload):
    path = os.path.join(out_dir, "agent", "route.json")
    atomic_write_json(path, payload)
    return path


def blocked_route(task, out_dir, reason, input_check_path="", provided=None):
    payload = {
        "schema_version": 1,
        "status": "blocked",
        "task": task,
        "mode": (provided or {}).get("mode", ""),
        "out_dir": os.path.abspath(out_dir),
        "target_skill": TASK_SKILL.get(task, ""),
        "planned_skills": DEFAULT_PLANNED_SKILLS.get(task, [TASK_SKILL.get(task, "")]),
        "input_check": {"status": "blocked", "path": input_check_path},
        "experience_recall": {"status": "blocked", "count": 0, "categories": [], "path": ""},
        "error": reason,
        "generated_at": now(),
    }
    try:
        write_route(out_dir, payload)
    except OSError as exc:
        print(f"[route_task] 无法写入 route.json: {exc}", file=sys.stderr)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return payload


def main():
    parser = argparse.ArgumentParser(description="统一调用流程 R0/R2：任务路由与经验召回")
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--query", default=None, help="经验检索关键词；缺省由 task/repo/entry/mode 自动拼接")
    parser.add_argument("--model-type", default=None)
    parser.add_argument("--framework", default=None)
    parser.add_argument("--soc-version", default=None)
    parser.add_argument("--cann-version", default=None)
    parser.add_argument("--torch-npu-version", default=None)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--store", default=None, help="经验库目录；缺省使用 NPU_TUNE_EXPERIENCE_DIR 或内置库")
    parser.add_argument("--planned-skill", action="append", default=None,
                        help="计划执行的 Skill；可重复，缺省按 task 自动生成")
    parser.add_argument("--scope", default=None,
                        help="执行范围记录，如 `end_to_end`、`subtask`、`P1+P2`")
    parser.add_argument("--force-recall", action="store_true",
                        help="忽略已有 experience_recall.json，重新检索并覆盖")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    input_check_path = os.path.join(out_dir, "agent", "input_check.json")
    if not os.path.exists(input_check_path):
        return 1 if blocked_route(
            args.task, out_dir,
            "缺少 agent/input_check.json：先运行 check_task_inputs.py 完成 R1 输入门禁",
        ) else 0
    try:
        input_check = load_json(input_check_path)
    except (OSError, json.JSONDecodeError) as exc:
        return 1 if blocked_route(args.task, out_dir, f"input_check.json 解析失败: {exc}") else 0

    provided = input_check.get("provided") if isinstance(input_check, dict) else {}
    if not isinstance(provided, dict):
        provided = {}
    if input_check.get("status") != "ok":
        return 1 if blocked_route(
            args.task, out_dir,
            "输入检查 status != ok：先按 agent/input_request.md 补齐必填输入",
            input_check_path, provided,
        ) else 0
    if input_check.get("task") != args.task:
        return 1 if blocked_route(
            args.task, out_dir,
            f"task 不一致：input_check.task={input_check.get('task')!r}，本次 --task={args.task!r}",
            input_check_path, provided,
        ) else 0

    query = args.query or default_query(args.task, provided)
    planned_skills = args.planned_skill or DEFAULT_PLANNED_SKILLS.get(
        args.task, [TASK_SKILL[args.task]]
    )
    recall_path = os.path.join(out_dir, "agent", "experience_recall.json")
    categories = recall_categories(args.task, planned_skills)
    if os.path.exists(recall_path) and not args.force_recall:
        try:
            existing = load_json(recall_path)
            if not isinstance(existing, list):
                raise ValueError("experience_recall.json 顶层必须是数组")
            recall_status = "reused"
            matched = existing
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(f"[route_task] 已有 experience_recall.json 不可用（{exc}），改为重新召回", file=sys.stderr)
            existing = None
            matched = None
    else:
        existing = None
        matched = None

    soc_version = args.soc_version
    cann_version = args.cann_version
    torch_npu_version = args.torch_npu_version
    env_info_path = os.path.join(out_dir, "artifacts", "env_info.json")
    if os.path.exists(env_info_path) and not (soc_version and cann_version and torch_npu_version):
        try:
            env_info = load_json(env_info_path)
            if isinstance(env_info, dict):
                soc_version = soc_version or env_info.get("soc_version") or env_info.get("chip") or None
                cann_version = cann_version or env_info.get("cann_version") or None
                torch_npu_version = torch_npu_version or env_info.get("torch_npu_version") or None
        except (OSError, json.JSONDecodeError):
            pass

    if matched is None:
        store = args.store or exp.DEFAULT_STORE
        matched = exp.search_entries(
            store,
            categories=categories,
            query=query,
            model_type=args.model_type,
            framework=args.framework,
            limit=args.limit,
            soc_version=soc_version,
            cann_version=cann_version,
            torch_npu_version=torch_npu_version,
            mode=provided.get("mode") or None,
        )
        recall_status = "matched" if matched else "no_match"
        atomic_write_json(recall_path, matched)

    route_payload = {
        "schema_version": 1,
        "status": "ready",
        "task": args.task,
        "mode": provided.get("mode", ""),
        "out_dir": out_dir,
        "repo": provided.get("repo", ""),
        "entry": provided.get("entry", ""),
        "execution_scope": args.scope or ("end_to_end" if args.task == "end_to_end" else "subtask"),
        "target_skill": TASK_SKILL[args.task],
        "planned_skills": planned_skills,
        "input_check": {"status": "ok", "path": input_check_path},
        "experience_recall": {
            "status": recall_status,
            "count": len(matched),
            "anti_pattern_count": sum(1 for item in matched if isinstance(item, dict) and item.get("polarity") == "anti_pattern"),
            "categories": categories,
            "query": query,
            "scope": {
                "soc_version": soc_version or "",
                "cann_version": cann_version or "",
                "torch_npu_version": torch_npu_version or "",
                "mode": provided.get("mode") or "",
            },
            "path": recall_path,
        },
        "next_action": f"dispatch:{TASK_SKILL[args.task]}",
        "generated_at": now(),
    }
    route_path = write_route(out_dir, route_payload)
    route_payload["route_path"] = route_path
    print(json.dumps(route_payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
