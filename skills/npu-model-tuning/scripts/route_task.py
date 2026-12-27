#!/usr/bin/env python3
"""统一调用流程 R0/R2：任务路由记录 + 分阶段隔离经验召回（Scheme A）。

前置条件：先运行 check_task_inputs.py，且 `<out_dir>/agent/input_check.json`
的 status 为 `ok`、task 与本脚本一致。

支持递进/隔离召回阶段：
  - R2 : 冷启动均衡召回（roofline_profiling + optimization{common,活跃专家} + 命中查询的 env_setup）
  - P0 : 环境与启动阶段（env_setup + roofline_profiling + 硬作用域过滤）
  - P3 : Roofline / Profiling 阶段（仅 roofline_profiling，零环境与优化噪音）
  - P4/P5 : 优化分析与实验阶段（仅 optimization：症状命中 + common + 活跃专家 + anti_pattern）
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
    """按主 task 与实际计划执行的子 Skill 合并召回领域，去重保序。"""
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


def _count_devices(raw):
    """解析 devices 规格（如 '0,1,2,3' / '0-3' / '0,2-3' / [0, 1]）为卡数。"""
    if raw is None:
        return 0
    if isinstance(raw, (list, tuple, set)):
        ids = []
        for item in raw:
            ids.extend(_expand_device_tokens(str(item)))
        return len(set(ids))
    return len(set(_expand_device_tokens(str(raw))))


def _expand_device_tokens(raw):
    tokens = []
    for chunk in str(raw or "").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            left, _, right = chunk.partition("-")
            if left.strip().isdigit() and right.strip().isdigit():
                lo, hi = int(left.strip()), int(right.strip())
                if lo <= hi:
                    tokens.extend(str(i) for i in range(lo, hi + 1))
                    continue
        tokens.append(chunk)
    return tokens


def _extract_env_versions(env_info):
    """兼容扁平字段与 env_check.py 嵌套结构，提取 soc_version/cann_version/torch_npu_version。"""
    if not isinstance(env_info, dict):
        return None, None, None
    soc = env_info.get("soc_version") or env_info.get("chip") or None
    if not soc and isinstance(env_info.get("devices"), list):
        for dev in env_info["devices"]:
            if isinstance(dev, dict):
                cand = dev.get("soc_version") or dev.get("name")
                if isinstance(cand, str) and cand.strip() and not cand.startswith("<"):
                    soc = cand.strip()
                    break

    cann = env_info.get("cann_version") or None
    if not cann:
        cann_raw = env_info.get("cann")
        if isinstance(cann_raw, dict):
            for key in ("version", "Version", "toolkit_running_version", "package_version"):
                val = cann_raw.get(key)
                if isinstance(val, str) and val.strip():
                    cann = val.strip()
                    break
        elif isinstance(cann_raw, str) and cann_raw.strip() and not cann_raw.startswith("<"):
            cann = cann_raw.strip()

    torch_npu = env_info.get("torch_npu_version") or None
    if not torch_npu:
        tn_raw = env_info.get("torch_npu")
        if isinstance(tn_raw, str) and tn_raw.strip() and not tn_raw.startswith("<") and tn_raw.strip().lower() != "unknown":
            torch_npu = tn_raw.strip()
        elif isinstance(env_info.get("packages"), dict):
            pkg_tn = env_info["packages"].get("torch_npu")
            if isinstance(pkg_tn, str) and pkg_tn.strip() and not pkg_tn.startswith("<"):
                torch_npu = pkg_tn.strip()

    return soc, cann, torch_npu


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


SYMPTOM_TOKENS = (
    "aclrtFreePhysical", "aclrtMallocPhysical", "aclnnNonzeroV2", "allgatherAicpuKernel",
    "AI_CPU", "AICPU", "TransData", "Transpose", "Cast", "expandable_segments",
    "HCCL", "OOM", "SwiGLU", "RMSNorm", "RoPE", "LaserAttention", "VAE", "DLO",
    "hcclGetRootInfo", "FRACTAL_NZ", "torch.compile", "ACLGraph", "nonzero", "unique",
    "Hostbound", "Free", "memory_bound", "layout_format", "dtype_cast", "host_sync",
)


def extract_profiling_symptoms(out_dir):
    """从 slo_feasibility.json / profile_summary.json / profiling_analysis.md 自动提取症状关键词。"""
    found = []

    def _push(tok):
        t = str(tok or "").strip()
        if t and t.lower() not in {x.lower() for x in found}:
            found.append(t)

    slo_p = os.path.join(out_dir, "artifacts", "slo_feasibility.json")
    if os.path.isfile(slo_p):
        try:
            slo = load_json(slo_p)
            diag = slo.get("roofline_diagnosis") if isinstance(slo.get("roofline_diagnosis"), dict) else {}
            bp = diag.get("bound_profile") if isinstance(diag.get("bound_profile"), dict) else {}
            for k, v in bp.items():
                if isinstance(v, (int, float)) and v >= 5.0:
                    _push(k.replace("_", " "))
            verdict = slo.get("verdict") if isinstance(slo.get("verdict"), dict) else {}
            if verdict.get("limiting_resource"):
                _push(verdict["limiting_resource"])
            if verdict.get("limiting_stage"):
                _push(verdict["limiting_stage"])
        except (OSError, json.JSONDecodeError):
            pass
    ps_p = os.path.join(out_dir, "artifacts", "profile_summary.json")
    if os.path.isfile(ps_p):
        try:
            ps = load_json(ps_p)
            kd = ps.get("kernel_details") if isinstance(ps.get("kernel_details"), dict) else {}
            fams = kd.get("op_families") if isinstance(kd.get("op_families"), dict) else {}
            for fam, stat in fams.items():
                if isinstance(stat, dict) and float(stat.get("share_pct", 0.0) or 0.0) >= 3.0:
                    _push(fam)
            for tk in (kd.get("top_kernels") or [])[:5]:
                if isinstance(tk, (list, tuple)) and tk:
                    _push(str(tk[0])[:40])
        except (OSError, json.JSONDecodeError):
            pass
    md_p = os.path.join(out_dir, "profiling_analysis.md")
    if os.path.isfile(md_p):
        try:
            txt = open(md_p, "r", encoding="utf-8", errors="replace").read()
            low = txt.lower()
            for sym in SYMPTOM_TOKENS:
                if sym.lower() in low:
                    _push(sym)
        except OSError:
            pass
    return found


def _merge_unique(existing, incoming):
    out = []
    seen = set()
    for item in list(existing or []) + list(incoming or []):
        if not isinstance(item, dict):
            continue
        eid = item.get("id")
        if eid is not None:
            if eid in seen:
                continue
            seen.add(eid)
        out.append(item)
    return out


def _balanced_expert_recall(store, *, query, model_type, framework, soc_version,
                            cann_version, torch_npu_version, mode, world_size,
                            per_expert_limit, lossless_only,
                            include_roofline=False, roofline_limit=5,
                            include_env=False, env_limit=3, env_include_all=False,
                            anti_limit=4):
    merged = []
    if include_roofline:
        rf_hits = exp.search_entries(
            store, categories=["roofline_profiling"], query=query, model_type=model_type,
            framework=framework, limit=roofline_limit, include_all=True,
            soc_version=soc_version, cann_version=cann_version,
            torch_npu_version=torch_npu_version, mode=mode,
        )
        merged = _merge_unique(merged, rf_hits)
    if include_env:
        env_hits = exp.search_entries(
            store, categories=["env_setup"], query=query, model_type=model_type,
            framework=framework, limit=env_limit, include_all=env_include_all,
            soc_version=soc_version, cann_version=cann_version,
            torch_npu_version=torch_npu_version, mode=mode,
        )
        merged = _merge_unique(merged, env_hits)

    # Always recall optimization/common with a generous floor so L0/patch/lossy_guardrail aren't starved
    common_hits = exp.search_entries(
        store, categories=["optimization"], query=query, model_type=model_type,
        framework=framework, limit=max(per_expert_limit, 6), include_all=True,
        soc_version=soc_version, cann_version=cann_version,
        torch_npu_version=torch_npu_version, mode=mode,
        expert_scope="common", lossless_only=lossless_only,
    )
    merged = _merge_unique(merged, common_hits)

    roles = ["cpu_host", "npu_compute", "memory_graph"]
    if world_size > 1:
        roles.append("comm_parallel")
    for role in roles:
        r_hits = exp.search_entries(
            store, categories=["optimization"], query=query, model_type=model_type,
            framework=framework, limit=per_expert_limit, include_all=True,
            soc_version=soc_version, cann_version=cann_version,
            torch_npu_version=torch_npu_version, mode=mode,
            expert_scope=role, lossless_only=lossless_only,
        )
        merged = _merge_unique(merged, r_hits)

    anti_hits = exp.search_entries(
        store, categories=["optimization"], query=query,
        model_type=model_type, framework=framework, limit=anti_limit, include_all=True,
        soc_version=soc_version, cann_version=cann_version,
        torch_npu_version=torch_npu_version, mode=mode,
        polarity="anti_pattern", lossless_only=lossless_only,
    )
    merged = _merge_unique(merged, anti_hits)
    return merged


def _update_recall_history(out_dir, items, stage_label):
    hist_path = os.path.join(out_dir, "agent", "experience_recall_history.json")
    existing = []
    if os.path.isfile(hist_path):
        try:
            loaded = load_json(hist_path)
            if isinstance(loaded, list):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = []
    by_id = {}
    ordered = []
    for rec in existing:
        if isinstance(rec, dict) and rec.get("id"):
            rid = str(rec["id"])
            by_id[rid] = rec
            ordered.append(rec)
    for item in (items or []):
        if not isinstance(item, dict) or not item.get("id"):
            continue
        rid = str(item["id"])
        if rid in by_id:
            stages = list(by_id[rid].get("recalled_stages") or [])
            if stage_label not in stages:
                stages.append(stage_label)
            by_id[rid]["recalled_stages"] = stages
        else:
            rec = dict(item)
            rec["recalled_stages"] = [stage_label]
            by_id[rid] = rec
            ordered.append(rec)
    atomic_write_json(hist_path, ordered)
    return hist_path, ordered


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
    parser = argparse.ArgumentParser(description="统一调用流程 R0/R2：任务路由与分阶段隔离经验召回")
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
    parser.add_argument("--stage", choices=("R2", "P0", "P3", "P4", "P5"), default=None,
                        help="递进/隔离召回阶段：R2 冷启动 / P0 环境硬作用域 / P3 仅 Roofline / P4-P5 仅优化(common+4专家)")
    parser.add_argument("--world-size", type=int, default=None,
                        help="多卡规模（>1 时启用 comm_parallel 配额；缺省自动从 input_check.provided.devices 推断）")
    parser.add_argument("--per-expert-limit", type=int, default=5, help="P4/P5 每位专家独立召回配额")
    parser.add_argument("--allow-lossy", action="store_true", help="允许召回 precision_impact=lossy 条目")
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
    existing = None
    if os.path.exists(recall_path):
        try:
            loaded = load_json(recall_path)
            if isinstance(loaded, list):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = None

    soc_version = args.soc_version
    cann_version = args.cann_version
    torch_npu_version = args.torch_npu_version
    model_type = args.model_type
    framework = args.framework
    env_info_path = os.path.join(out_dir, "artifacts", "env_info.json")
    if os.path.exists(env_info_path) and not (soc_version and cann_version and torch_npu_version):
        try:
            env_info = load_json(env_info_path)
            e_soc, e_cann, e_tn = _extract_env_versions(env_info)
            soc_version = soc_version or e_soc
            cann_version = cann_version or e_cann
            torch_npu_version = torch_npu_version or e_tn
        except (OSError, json.JSONDecodeError):
            pass
    inferred_world_size = _count_devices(provided.get("devices"))
    world_size = max(1, int(args.world_size)) if args.world_size is not None else max(1, inferred_world_size)
    model_info_path = os.path.join(out_dir, "artifacts", "model_info.json")
    if os.path.exists(model_info_path) and not (model_type and framework):
        try:
            mi = load_json(model_info_path)
            if isinstance(mi, dict):
                if not model_type and mi.get("model_type") not in (None, "", "unknown"):
                    model_type = mi["model_type"]
                if not framework and mi.get("framework") not in (None, "", "unknown"):
                    framework = mi["framework"]
                if not args.query and mi.get("model_name") not in (None, "", "unknown"):
                    query = f"{query} {mi['model_name']}"
        except (OSError, json.JSONDecodeError):
            pass

    mode_val = provided.get("mode") or None
    lossless_only = not args.allow_lossy
    stage = args.stage
    should_refresh = (
        args.force_recall
        or existing is None
        or stage in ("P0", "P3", "P4", "P5")
    )

    store = args.store or exp.DEFAULT_STORE
    symptom_list = []
    if not should_refresh:
        matched = existing
        recall_status = "reused"
    elif stage == "P3":
        # P3 Roofline / Profiling stage: ONLY roofline_profiling domain (zero env/opt noise)
        matched = exp.search_entries(
            store,
            categories=["roofline_profiling"],
            query=query,
            model_type=model_type,
            framework=framework,
            limit=max(args.limit, 15),
            include_all=True,
            soc_version=soc_version,
            cann_version=cann_version,
            torch_npu_version=torch_npu_version,
            mode=mode_val,
        )
        categories = ["roofline_profiling"]
        recall_status = "refreshed_p3"
        atomic_write_json(recall_path, matched)
    elif stage in ("P4", "P5"):
        # P4/P5 Optimization stage: ONLY optimization domain (common + active experts + anti_pattern)
        symptom_list = extract_profiling_symptoms(out_dir)
        sym_query = " ".join(part for part in [query, *symptom_list] if part).strip()
        sym_hits = exp.search_entries(
            store,
            categories=["optimization"],
            query=sym_query,
            model_type=model_type,
            framework=framework,
            limit=max(args.limit, 12),
            soc_version=soc_version,
            cann_version=cann_version,
            torch_npu_version=torch_npu_version,
            mode=mode_val,
            lossless_only=lossless_only,
        )
        role_hits = _balanced_expert_recall(
            store, query=sym_query, model_type=model_type, framework=framework,
            soc_version=soc_version, cann_version=cann_version,
            torch_npu_version=torch_npu_version, mode=mode_val,
            world_size=world_size, per_expert_limit=args.per_expert_limit,
            lossless_only=lossless_only,
            include_roofline=False, include_env=False, anti_limit=4,
        )
        prior_scoped = [
            item for item in (existing or [])
            if isinstance(item, dict)
            and exp.canonical_category(item.get("category", "optimization"), entry=item) == "optimization"
            and exp._passes_hard_scope(item, soc_version, cann_version, torch_npu_version, mode_val)
            and (not lossless_only or item.get("precision_impact") != "lossy")
        ]
        matched = _merge_unique(sym_hits, _merge_unique(role_hits, prior_scoped))
        categories = ["optimization"]
        recall_status = f"refreshed_{stage.lower()}"
        atomic_write_json(recall_path, matched)
    elif stage == "P0":
        if args.task == "end_to_end":
            # P0 env intake + hard scope refresh (keeps scoped optimization entries for legacy/end-to-end continuity)
            p0_comm = []
            q_low = (query or "").lower()
            if world_size > 1 or any(k in q_low for k in ("hccl", "dist", "torchrun", "多卡", "rank")):
                p0_comm = exp.search_entries(
                    store, categories=["optimization"], query=query, model_type=model_type,
                    framework=framework, limit=4, include_all=True,
                    soc_version=soc_version, cann_version=cann_version,
                    torch_npu_version=torch_npu_version, mode=mode_val,
                    expert_scope="comm_parallel", phase="P0", lossless_only=lossless_only,
                )
            base_hits = _balanced_expert_recall(
                store, query=query, model_type=model_type, framework=framework,
                soc_version=soc_version, cann_version=cann_version,
                torch_npu_version=torch_npu_version, mode=mode_val,
                world_size=world_size, per_expert_limit=min(args.per_expert_limit, 4),
                lossless_only=lossless_only,
                include_roofline=True, roofline_limit=6,
                include_env=True, env_limit=6, env_include_all=True,
                anti_limit=3,
            )
            matched = _merge_unique(p0_comm, base_hits)
        else:
            matched = exp.search_entries(
                store,
                categories=categories,
                query=query,
                model_type=model_type,
                framework=framework,
                limit=args.limit,
                soc_version=soc_version,
                cann_version=cann_version,
                torch_npu_version=torch_npu_version,
                mode=mode_val,
                lossless_only=lossless_only,
            )
        recall_status = "refreshed_p0"
        atomic_write_json(recall_path, matched)
    elif args.task == "end_to_end":
        matched = _balanced_expert_recall(
            store, query=query, model_type=model_type, framework=framework,
            soc_version=soc_version, cann_version=cann_version,
            torch_npu_version=torch_npu_version, mode=mode_val,
            world_size=world_size, per_expert_limit=3,
            lossless_only=lossless_only,
            include_roofline=True, roofline_limit=5,
            include_env=True, env_limit=3, env_include_all=False,
            anti_limit=2,
        )
        recall_status = "matched" if matched else "no_match"
        atomic_write_json(recall_path, matched)
    else:
        matched = exp.search_entries(
            store,
            categories=categories,
            query=query,
            model_type=model_type,
            framework=framework,
            limit=args.limit,
            soc_version=soc_version,
            cann_version=cann_version,
            torch_npu_version=torch_npu_version,
            mode=mode_val,
            lossless_only=lossless_only,
        )
        recall_status = "matched" if matched else "no_match"
        atomic_write_json(recall_path, matched)

    history_path, history_entries = _update_recall_history(out_dir, matched, stage or "R2")

    by_domain_counts = {}
    by_expert_counts = {}
    for item in matched:
        if not isinstance(item, dict):
            continue
        dom = item.get("category") or "unknown"
        by_domain_counts[dom] = by_domain_counts.get(dom, 0) + 1
        scope = item.get("expert_scope") or item.get("expert_role")
        if dom == "optimization" and scope:
            by_expert_counts[scope] = by_expert_counts.get(scope, 0) + 1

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
            "recall_stage": stage or "R2",
            "lossless_only": lossless_only if stage != "P3" else False,
            "by_domain_counts": by_domain_counts,
            "by_expert_counts": by_expert_counts,
            "symptoms_extracted": symptom_list,
            "anti_pattern_count": sum(1 for item in matched if isinstance(item, dict) and item.get("polarity") == "anti_pattern"),
            "categories": categories,
            "query": query,
            "scope": {
                "soc_version": soc_version or "",
                "cann_version": cann_version or "",
                "torch_npu_version": torch_npu_version or "",
                "mode": provided.get("mode") or "",
                "world_size": world_size,
            },
            "path": recall_path,
            "history_path": history_path,
            "cumulative_recalled_count": len(history_entries),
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
