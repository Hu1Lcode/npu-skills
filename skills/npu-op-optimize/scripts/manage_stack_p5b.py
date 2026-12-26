#!/usr/bin/env python3
"""P5b 串行叠加状态机：同层实测收益排序 + 两级专家冲突分诊 + 实测胜者置换。

状态落盘：<out_dir>/artifacts/p5b_stack.json

设计要点：
  1. init     : 读取 experiment_review.json (verdict=accept) 与 experiment_reports.json，
                跨层保持 Layer 0→1→2→3→4，同层改按 P5a 实测 standalone_gain_pct 降序排列。
  2. record   : 记录单步完整 E2E 叠加结果；无显著收益/劣化/P6 失败时：
                - 无劣化且 B 单点小于栈内最小项/同层最大项 → 快速剪枝 dropped_subsumed
                - 同专家/同层有前序项 → 进入 Tier 1（同专家优先诊断）
                - 否则若存在跨专家前序项 → 直接进入 Tier 2（跨专家共享资源诊断）
  3. escalate : 同专家排查排除本层冲突后，升级至 Tier 2（HBM/断图/Layout/CPU核/同文件）。
  4. resolve  : 仅接受实测证据拍板：
                - swap  : 硬要求 --evict-id、--p6-passed true、--significant true 且新栈收益 > 当前栈
                - adapt : 硬要求 --p6-passed true、--significant true 且新栈收益 > 当前栈
                - drop  : 放弃 B；若双方单点均 >= 阈值，写入 stack_conflict_pairs[] 供下轮 compound_replan
  5. status   : 打印当前 P5b 栈状态摘要。

仅使用 Python 标准库。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any

RESOURCE_HINTS = ("hbm", "graph_break", "layout", "cpu_core", "same_file")

RESOURCE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "hbm": ("oom", "out of memory", "memory", "allocator", "fragmentation", "expandable_segments", "显存", "碎片"),
    "graph_break": ("aclgraph", "compile", "graph", "dynamic", "recompile", "图断", "重编译"),
    "layout": ("transdata", "fractal_nz", "layout", "cast", "format", "transpose", "格式"),
    "cpu_core": ("cpu", "sync", "dataloader", "thread", "hccl", "affinity", "绑核", "同步"),
}

RESOURCE_TO_ROLES: dict[str, tuple[str, ...]] = {
    "hbm": ("memory_graph", "npu_compute", "warmstart"),
    "graph_break": ("npu_compute", "cpu_host"),
    "layout": ("npu_compute", "memory_graph"),
    "cpu_core": ("cpu_host", "comm_parallel"),
    "same_file": (),
}

ROLE_DEFAULT_LAYER = {
    "warmstart": 0,
    "common": 0,
    "cpu_host": 1,
    "npu_compute": 2,
    "comm_parallel": 3,
    "memory_graph": 4,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _stack_path(out_dir: str) -> str:
    return os.path.join(out_dir, "artifacts", "p5b_stack.json")


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_json_optional(path: str) -> Any:
    if not os.path.isfile(path):
        return None
    try:
        return _load_json(path)
    except (OSError, json.JSONDecodeError):
        return None


def _save_json(path: str, payload: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(tmp, path)


def _parse_bool(raw: str) -> bool:
    s = str(raw).strip().lower()
    if s in ("true", "1", "yes", "y"):
        return True
    if s in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"非法布尔值: {raw!r}（允许 true/false/1/0/yes/no）")


def _norm_file(entry: str) -> str:
    s = str(entry or "").strip()
    if ":" in s:
        s = s.rsplit(":", 1)[0].strip()
    return s


def _files_of(item: dict[str, Any]) -> set[str]:
    return {_norm_file(x) for x in (item.get("change_scope") or []) if _norm_file(x)}


def _infer_resource_hint(explicit_hint: str | None, reason: str) -> str | None:
    if explicit_hint in RESOURCE_HINTS:
        return explicit_hint
    low = (reason or "").lower()
    for kind, kws in RESOURCE_KEYWORDS.items():
        if any(k in low for k in kws):
            return kind
    return None


def _sort_key(item: dict[str, Any]) -> tuple[int, float, int, str]:
    layer = int(item.get("edit_layer", 2))
    gain = float(item.get("standalone_gain_pct", 0.0) or 0.0)
    prio = int(item.get("priority_rank", 9999))
    return (layer, -gain, prio, str(item.get("id", "")))


def _conflict_group_pairs(conflict_groups: list[dict[str, Any]], item_id: str) -> set[str]:
    peers: set[str] = set()
    for cg in conflict_groups or []:
        ids = [str(x) for x in (cg.get("item_ids") or [])]
        if item_id in ids:
            peers.update(x for x in ids if x != item_id)
    return peers


def _collect_suspects(
    state: dict[str, Any],
    candidate: dict[str, Any],
    resource_hint: str | None,
    failure_reason: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    active = list(state.get("active_stack") or [])
    c_role = candidate.get("expert_role")
    c_layer = candidate.get("edit_layer")
    c_gain = float(candidate.get("standalone_gain_pct", 0.0) or 0.0)
    c_files = _files_of(candidate)
    cg_peers = _conflict_group_pairs(state.get("conflict_groups") or [], str(candidate.get("id")))
    inferred_hint = _infer_resource_hint(resource_hint, failure_reason)

    tier1: list[dict[str, Any]] = []
    tier2_scored: list[tuple[int, float, dict[str, Any]]] = []

    for x in active:
        same_role_or_layer = (x.get("expert_role") == c_role) or (x.get("edit_layer") == c_layer)
        if same_role_or_layer:
            tier1.append({
                "id": x["id"],
                "name": x.get("name", ""),
                "expert_role": x.get("expert_role"),
                "edit_layer": x.get("edit_layer"),
                "standalone_gain_pct": x.get("standalone_gain_pct", 0.0),
                "stacked_gain_pct": x.get("stacked_gain_pct", 0.0),
                "retention_role": x.get("retention_role", "direct_gain"),
                "enables_item_ids": list(x.get("enables_item_ids") or []),
                "reason_tags": ["same_expert_or_layer"],
            })
            continue

        score = 0
        tags: list[str] = []
        x_files = _files_of(x)
        if x["id"] in cg_peers or (c_files and x_files and (c_files & x_files)):
            score += 10
            tags.append("same_file")
        if inferred_hint and inferred_hint != "same_file":
            target_roles = RESOURCE_TO_ROLES.get(inferred_hint, ())
            if x.get("expert_role") in target_roles or (inferred_hint == "hbm" and x.get("edit_layer") == 0):
                score += 8
                tags.append(f"shared_{inferred_hint}")
        if float(x.get("stacked_gain_pct", 0.0) or 0.0) < c_gain:
            score += 5
            tags.append("lower_gain_than_candidate")
        if not tags:
            tags.append("cross_expert_active")
        tier2_scored.append((
            -score,
            float(x.get("stacked_gain_pct", 0.0) or 0.0),
            {
                "id": x["id"],
                "name": x.get("name", ""),
                "expert_role": x.get("expert_role"),
                "edit_layer": x.get("edit_layer"),
                "standalone_gain_pct": x.get("standalone_gain_pct", 0.0),
                "stacked_gain_pct": x.get("stacked_gain_pct", 0.0),
                "retention_role": x.get("retention_role", "direct_gain"),
                "enables_item_ids": list(x.get("enables_item_ids") or []),
                "score": score,
                "reason_tags": tags,
            },
        ))

    tier1.sort(key=lambda item: (float(item.get("stacked_gain_pct", 0.0) or 0.0), item["id"]))
    tier2_scored.sort(key=lambda tup: (tup[0], tup[1], tup[2]["id"]))
    tier2 = [tup[2] for tup in tier2_scored]
    return tier1, tier2


def _record_conflict_pair(
    state: dict[str, Any],
    winner: dict[str, Any],
    loser: dict[str, Any],
    tier: str,
    rationale: str,
    min_pair_gain_pct: float,
) -> dict[str, Any] | None:
    w_gain = float(winner.get("standalone_gain_pct", 0.0) or 0.0)
    l_gain = float(loser.get("standalone_gain_pct", 0.0) or 0.0)
    if w_gain < min_pair_gain_pct or l_gain < min_pair_gain_pct:
        return None
    pairs = state.setdefault("stack_conflict_pairs", [])
    existing_keys = {(p.get("winner_id"), p.get("loser_id")) for p in pairs}
    if (winner["id"], loser["id"]) in existing_keys:
        return None
    pair = {
        "winner_id": winner["id"],
        "loser_id": loser["id"],
        "winner_role": winner.get("expert_role"),
        "loser_role": loser.get("expert_role"),
        "winner_standalone_gain_pct": w_gain,
        "loser_standalone_gain_pct": l_gain,
        "tier": tier,
        "rationale": rationale or "",
        "suggested_pairing": f"解耦 {loser['id']} ({loser.get('expert_role')}) 与 {winner['id']} ({winner.get('expert_role')}) 的共享资源/代码冲突后配对复测",
    }
    pairs.append(pair)
    return pair


def _load_state_or_fail(out_dir: str) -> dict[str, Any]:
    path = _stack_path(out_dir)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"缺少 {path}：请先运行 manage_stack_p5b.py init")
    return _load_json(path)


def _build_accept_queue_items(out_dir: str) -> tuple[list[dict[str, Any]], str | None, dict[str, Any]]:
    review_path = os.path.join(out_dir, "artifacts", "experiment_review.json")
    reports_path = os.path.join(out_dir, "artifacts", "experiment_reports.json")
    if not os.path.isfile(review_path) or not os.path.isfile(reports_path):
        raise FileNotFoundError("缺少 artifacts/experiment_review.json 或 artifacts/experiment_reports.json")

    review_obj = _load_json(review_path)
    reports_obj = _load_json(reports_path)
    plan_obj = _load_json_optional(os.path.join(out_dir, "artifacts", "expert_plan.json")) or {}
    analysis_obj = _load_json_optional(os.path.join(out_dir, "artifacts", "optimization_analysis.json")) or {}

    reports_by_id = {
        r["id"]: r for r in (reports_obj.get("reports") or [])
        if isinstance(r, dict) and isinstance(r.get("id"), str)
    }
    analysis_by_id = {
        it["id"]: it for it in (analysis_obj.get("items") or [])
        if isinstance(it, dict) and isinstance(it.get("id"), str)
    }
    plan_meta_by_id: dict[str, dict[str, Any]] = {}
    for entry in (plan_obj.get("stack_order") or []):
        if isinstance(entry, dict) and isinstance(entry.get("id"), str):
            plan_meta_by_id[entry["id"]] = entry

    queue: list[dict[str, Any]] = []
    metric_name = None
    for rev in (review_obj.get("reviews") or []):
        if not isinstance(rev, dict) or rev.get("verdict") != "accept":
            continue
        rid = rev.get("id")
        if not isinstance(rid, str):
            continue
        rep = reports_by_id.get(rid) or {}
        ait = analysis_by_id.get(rid) or {}
        pmeta = plan_meta_by_id.get(rid) or {}
        perf = rep.get("performance") if isinstance(rep.get("performance"), dict) else {}
        if metric_name is None and perf.get("metric"):
            metric_name = perf.get("metric")
        role = rep.get("expert_role") or pmeta.get("expert_role") or ait.get("expert_role") or "npu_compute"
        layer = rep.get("edit_layer")
        if layer is None:
            layer = pmeta.get("edit_layer")
        if layer is None:
            layer = ROLE_DEFAULT_LAYER.get(str(role), 2)
        prio = pmeta.get("priority_rank")
        if prio is None:
            prio = ait.get("priority_rank")
        if prio is None:
            prio = 9999
        gain = perf.get("gain_pct")
        if gain is None:
            gain = rev.get("actual_gain_pct", 0.0)
        item_entry: dict[str, Any] = {
            "id": rid,
            "name": ait.get("name") or rev.get("name") or rep.get("change_summary") or rid,
            "expert_role": str(role),
            "edit_layer": int(layer),
            "priority_rank": int(prio),
            "standalone_gain_pct": float(gain or 0.0),
            "change_scope": list(rep.get("change_scope") or ([ait["file_line"]] if ait.get("file_line") else [])),
            "status": "pending",
        }
        if rep.get("retention_role") == "enabler":
            item_entry["retention_role"] = "enabler"
            if isinstance(rep.get("enables_item_ids"), list):
                item_entry["enables_item_ids"] = [str(x) for x in rep["enables_item_ids"] if str(x).strip()]
            if rep.get("compound_e2e_gain_pct") is not None:
                item_entry["compound_e2e_gain_pct"] = float(rep["compound_e2e_gain_pct"])
        queue.append(item_entry)

    # Cross-layer Layer 0->4; intra-layer DESC by measured P5a standalone_gain_pct
    queue.sort(key=_sort_key)
    return queue, metric_name, plan_obj


def cmd_extend(args: argparse.Namespace) -> int:
    out_dir = os.path.abspath(args.out_dir)
    spath = _stack_path(out_dir)
    try:
        state = _load_state_or_fail(out_dir)
    except FileNotFoundError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1

    if state.get("pending_triage"):
        print(
            json.dumps(
                {"ok": False, "error": f"存在未结案冲突诊断 {state['pending_triage']['item_id']}：请先 resolve 后再 extend"},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 1

    try:
        incoming, metric_name, plan_obj = _build_accept_queue_items(out_dir)
    except FileNotFoundError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1

    active_ids = {x["id"] for x in (state.get("active_stack") or []) if isinstance(x, dict) and x.get("id")}
    pending_ids = {
        q["id"] for q in (state.get("queue") or [])
        if isinstance(q, dict) and q.get("status") == "pending"
    }
    added_items = []
    round_num = int(args.round) if getattr(args, "round", None) else int(state.get("round", 1)) + 1
    for item in incoming:
        if item["id"] in active_ids or item["id"] in pending_ids:
            continue
        item["round"] = round_num
        added_items.append(item)
        pending_ids.add(item["id"])

    resolved_q = [q for q in (state.get("queue") or []) if isinstance(q, dict) and q.get("status") != "pending"]
    pending_q = [q for q in (state.get("queue") or []) if isinstance(q, dict) and q.get("status") == "pending"]
    pending_q.extend(added_items)
    pending_q.sort(key=_sort_key)
    state["queue"] = resolved_q + pending_q

    if metric_name and not state.get("metric"):
        state["metric"] = metric_name

    # Merge conflict_groups by file without duplicates
    cg_by_file: dict[str, dict[str, Any]] = {}
    for cg in list(state.get("conflict_groups") or []) + list(plan_obj.get("conflict_groups") or []):
        if isinstance(cg, dict) and cg.get("file"):
            f = str(cg["file"])
            if f not in cg_by_file:
                cg_by_file[f] = dict(cg)
            else:
                merged_ids = list(cg_by_file[f].get("item_ids") or [])
                for x in cg.get("item_ids") or []:
                    if x not in merged_ids:
                        merged_ids.append(x)
                cg_by_file[f]["item_ids"] = merged_ids
    state["conflict_groups"] = list(cg_by_file.values())
    state["round"] = round_num
    state["updated_at"] = _now()
    state.setdefault("history", []).append({
        "at": _now(),
        "event": "extend_round",
        "round": round_num,
        "added_queue_ids": [q["id"] for q in added_items],
    })
    _save_json(spath, state)
    print(json.dumps({
        "ok": True,
        "p5b_stack_json": spath,
        "round": round_num,
        "preserved_active_stack_ids": [x["id"] for x in (state.get("active_stack") or [])],
        "added_queue_ids": [q["id"] for q in added_items],
        "pending_queue_order": [
            {
                "id": q["id"],
                "expert_role": q["expert_role"],
                "edit_layer": q["edit_layer"],
                "standalone_gain_pct": q["standalone_gain_pct"],
            }
            for q in pending_q
        ],
    }, ensure_ascii=False, indent=2))
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    out_dir = os.path.abspath(args.out_dir)
    spath = _stack_path(out_dir)
    if os.path.exists(spath) and getattr(args, "append_round", False):
        return cmd_extend(args)
    if os.path.exists(spath) and not args.force:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": f"{spath} 已存在：Round 2/3 请使用 extend（或 init --append-round）保留前轮 active_stack，勿盲用 --force 清空历史",
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 1

    try:
        queue, metric_name, plan_obj = _build_accept_queue_items(out_dir)
    except FileNotFoundError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1

    round_num = int(args.round) if getattr(args, "round", None) else 1
    state: dict[str, Any] = {
        "schema_version": "1.0",
        "round": round_num,
        "generated_at": _now(),
        "updated_at": _now(),
        "metric": metric_name or "e2e_ms",
        "cumulative_gain_pct": 0.0,
        "queue": queue,
        "active_stack": [],
        "dropped": [],
        "swaps": [],
        "pending_triage": None,
        "stack_conflict_pairs": [],
        "conflict_groups": list(plan_obj.get("conflict_groups") or []),
        "history": [
            {
                "at": _now(),
                "event": "init",
                "round": round_num,
                "queue_ids": [q["id"] for q in queue],
            }
        ],
    }
    _save_json(spath, state)
    print(json.dumps({
        "ok": True,
        "p5b_stack_json": spath,
        "queue_order": [
            {
                "id": q["id"],
                "expert_role": q["expert_role"],
                "edit_layer": q["edit_layer"],
                "standalone_gain_pct": q["standalone_gain_pct"],
            }
            for q in queue
        ],
    }, ensure_ascii=False, indent=2))
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    out_dir = os.path.abspath(args.out_dir)
    try:
        state = _load_state_or_fail(out_dir)
    except FileNotFoundError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1

    if state.get("pending_triage"):
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": f"存在未结案冲突诊断 {state['pending_triage']['item_id']}：请先 escalate 或 resolve",
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 1

    cand = next((q for q in state["queue"] if q["id"] == args.item_id), None)
    if cand is None:
        print(json.dumps({"ok": False, "error": f"queue 中找不到 {args.item_id}"}, ensure_ascii=False), file=sys.stderr)
        return 1
    if cand["status"] != "pending":
        print(
            json.dumps({"ok": False, "error": f"{args.item_id} 当前状态为 {cand['status']}，不可重复 record"}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 1

    stacked_gain = float(args.stacked_gain_pct)
    cum_gain = float(args.cumulative_gain_pct)
    sig = bool(args.significant)
    p6_ok = bool(args.p6_passed)
    enables_ids = [x.strip() for x in (args.enables or "").split(",") if x.strip()]

    # Case 1: Clean keep
    if p6_ok and sig and stacked_gain > 0:
        entry = {
            **cand,
            "status": "kept",
            "stacked_gain_pct": stacked_gain,
            "retention_role": "direct_gain",
        }
        cand["status"] = "kept"
        state["active_stack"].append(entry)
        state["active_stack"].sort(key=_sort_key)
        state["cumulative_gain_pct"] = cum_gain
        state["updated_at"] = _now()
        state["history"].append({"at": _now(), "event": "kept", "item_id": cand["id"], "stacked_gain_pct": stacked_gain, "cumulative_gain_pct": cum_gain})
        _save_json(_stack_path(out_dir), state)
        print(json.dumps({"ok": True, "decision": "kept", "item_id": cand["id"], "cumulative_gain_pct": cum_gain}, ensure_ascii=False, indent=2))
        return 0

    # Case 2: Explicit enabler with verified positive compound gain
    if p6_ok and args.retention_role == "enabler" and enables_ids and args.compound_e2e_gain_pct is not None and float(args.compound_e2e_gain_pct) > 0:
        entry = {
            **cand,
            "status": "kept_enabler",
            "stacked_gain_pct": stacked_gain,
            "retention_role": "enabler",
            "enables_item_ids": enables_ids,
            "compound_e2e_gain_pct": float(args.compound_e2e_gain_pct),
        }
        cand["status"] = "kept_enabler"
        state["active_stack"].append(entry)
        state["active_stack"].sort(key=_sort_key)
        state["cumulative_gain_pct"] = cum_gain
        state["updated_at"] = _now()
        state["history"].append({"at": _now(), "event": "kept_enabler", "item_id": cand["id"], "enables_item_ids": enables_ids, "compound_e2e_gain_pct": float(args.compound_e2e_gain_pct)})
        _save_json(_stack_path(out_dir), state)
        print(json.dumps({"ok": True, "decision": "kept_enabler", "item_id": cand["id"], "enables_item_ids": enables_ids}, ensure_ascii=False, indent=2))
        return 0

    # Case 3: No significant E2E gain / regression / P6 failure -> 2-tier expert triage
    regressed = (stacked_gain < 0) or (not p6_ok)
    failure_reason = str(args.failure_reason or "").strip()
    tier1, tier2 = _collect_suspects(state, cand, args.resource_hint, failure_reason)

    # Fast prune: no regression, no resource/failure hint, and candidate is smaller than active stack
    active = state["active_stack"]
    direct_active = [x for x in active if x.get("retention_role") != "enabler"]
    direct_tier1 = [x for x in tier1 if x.get("retention_role") != "enabler"]
    if not regressed and not args.resource_hint and not failure_reason and direct_active:
        min_stack_gain = min(float(x.get("standalone_gain_pct", 0.0) or 0.0) for x in direct_active)
        same_layer_max = max((float(x.get("standalone_gain_pct", 0.0) or 0.0) for x in direct_tier1), default=0.0)
        if cand["standalone_gain_pct"] <= min_stack_gain and cand["standalone_gain_pct"] <= state["cumulative_gain_pct"] and (not direct_tier1 or cand["standalone_gain_pct"] <= same_layer_max):
            cand["status"] = "dropped_subsumed"
            state["dropped"].append({
                "id": cand["id"],
                "expert_role": cand["expert_role"],
                "standalone_gain_pct": cand["standalone_gain_pct"],
                "observed_stacked_gain_pct": stacked_gain,
                "status": "dropped_subsumed",
                "rationale": "无劣化且单点收益已被更强已入栈项覆盖，快速剪枝省卡时",
            })
            state["updated_at"] = _now()
            state["history"].append({"at": _now(), "event": "dropped_subsumed", "item_id": cand["id"]})
            _save_json(_stack_path(out_dir), state)
            print(json.dumps({"ok": True, "decision": "dropped_subsumed", "item_id": cand["id"], "triage_tier": None}, ensure_ascii=False, indent=2))
            return 0

    if tier1:
        triage = {
            "item_id": cand["id"],
            "item_name": cand.get("name", ""),
            "tier": "tier1_intra_expert",
            "assigned_expert": cand["expert_role"],
            "candidate_standalone_gain_pct": cand["standalone_gain_pct"],
            "current_stack_gain_pct": state["cumulative_gain_pct"],
            "observed_stacked_gain_pct": stacked_gain,
            "regressed": regressed,
            "p6_passed": p6_ok,
            "resource_hint": args.resource_hint,
            "failure_reason": failure_reason,
            "suspects": tier1[:3],
            "cross_expert_candidates": tier2[:3],
            "allowed_resolutions": ["swap", "adapt", "drop", "escalate"],
            "created_at": _now(),
        }
        cand["status"] = "triaging"
        state["pending_triage"] = triage
        state["updated_at"] = _now()
        state["history"].append({"at": _now(), "event": "triage_intra_expert", "item_id": cand["id"], "assigned_expert": cand["expert_role"]})
        _save_json(_stack_path(out_dir), state)
        print(json.dumps({"ok": True, "decision": "triage_intra_expert", "triage": triage}, ensure_ascii=False, indent=2))
        return 0

    if tier2:
        assigned_experts = [cand["expert_role"]]
        for s in tier2[:3]:
            if s.get("expert_role") not in assigned_experts:
                assigned_experts.append(s["expert_role"])
        triage = {
            "item_id": cand["id"],
            "item_name": cand.get("name", ""),
            "tier": "tier2_cross_expert",
            "assigned_experts": assigned_experts,
            "candidate_standalone_gain_pct": cand["standalone_gain_pct"],
            "current_stack_gain_pct": state["cumulative_gain_pct"],
            "observed_stacked_gain_pct": stacked_gain,
            "regressed": regressed,
            "p6_passed": p6_ok,
            "resource_hint": _infer_resource_hint(args.resource_hint, failure_reason),
            "failure_reason": failure_reason,
            "suspects": tier2[:3],
            "allowed_resolutions": ["swap", "adapt", "drop"],
            "created_at": _now(),
        }
        cand["status"] = "triaging"
        state["pending_triage"] = triage
        state["updated_at"] = _now()
        state["history"].append({"at": _now(), "event": "triage_cross_expert", "item_id": cand["id"], "assigned_experts": assigned_experts})
        _save_json(_stack_path(out_dir), state)
        print(json.dumps({"ok": True, "decision": "triage_cross_expert", "triage": triage}, ensure_ascii=False, indent=2))
        return 0

    # Empty stack fallback
    final_status = "dropped_regressed" if regressed else "dropped_no_e2e_gain"
    cand["status"] = final_status
    state["dropped"].append({
        "id": cand["id"],
        "expert_role": cand["expert_role"],
        "standalone_gain_pct": cand["standalone_gain_pct"],
        "observed_stacked_gain_pct": stacked_gain,
        "status": final_status,
        "rationale": failure_reason or "无前序冲突项可置换，默认回滚",
    })
    state["updated_at"] = _now()
    state["history"].append({"at": _now(), "event": final_status, "item_id": cand["id"]})
    _save_json(_stack_path(out_dir), state)
    print(json.dumps({"ok": True, "decision": final_status, "item_id": cand["id"]}, ensure_ascii=False, indent=2))
    return 0


def cmd_escalate(args: argparse.Namespace) -> int:
    out_dir = os.path.abspath(args.out_dir)
    try:
        state = _load_state_or_fail(out_dir)
    except FileNotFoundError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1

    triage = state.get("pending_triage")
    if not triage or triage.get("item_id") != args.item_id:
        print(json.dumps({"ok": False, "error": f"当前无针对 {args.item_id} 的 pending_triage"}, ensure_ascii=False), file=sys.stderr)
        return 1
    if triage.get("tier") != "tier1_intra_expert":
        print(json.dumps({"ok": False, "error": f"{args.item_id} 已处于 {triage.get('tier')}，无法继续 escalate"}, ensure_ascii=False), file=sys.stderr)
        return 1

    cand = next((q for q in state["queue"] if q["id"] == args.item_id), None)
    assert cand is not None
    combined_reason = f"{triage.get('failure_reason', '')} {args.reason}".strip()
    _t1, tier2 = _collect_suspects(state, cand, args.resource_hint, combined_reason)
    if not tier2:
        cand["status"] = "dropped_no_conflict_target"
        state["dropped"].append({
            "id": cand["id"],
            "expert_role": cand["expert_role"],
            "standalone_gain_pct": cand["standalone_gain_pct"],
            "status": "dropped_no_conflict_target",
            "rationale": f"升级 Tier 2 但栈内无跨专家项：{args.reason}",
        })
        state["pending_triage"] = None
        state["updated_at"] = _now()
        state["history"].append({"at": _now(), "event": "dropped_no_conflict_target", "item_id": cand["id"]})
        _save_json(_stack_path(out_dir), state)
        print(json.dumps({"ok": True, "decision": "dropped_no_conflict_target", "item_id": cand["id"]}, ensure_ascii=False, indent=2))
        return 0

    assigned_experts = [cand["expert_role"]]
    for s in tier2[:3]:
        if s.get("expert_role") not in assigned_experts:
            assigned_experts.append(s["expert_role"])
    triage["tier"] = "tier2_cross_expert"
    triage["escalation_reason"] = args.reason
    triage["resource_hint"] = _infer_resource_hint(args.resource_hint, combined_reason)
    triage["assigned_experts"] = assigned_experts
    triage["suspects"] = tier2[:3]
    triage["allowed_resolutions"] = ["swap", "adapt", "drop"]
    triage["escalated_at"] = _now()
    state["updated_at"] = _now()
    state["history"].append({
        "at": _now(),
        "event": "escalated_tier2",
        "item_id": cand["id"],
        "resource_hint": triage["resource_hint"],
        "assigned_experts": assigned_experts,
    })
    _save_json(_stack_path(out_dir), state)
    print(json.dumps({"ok": True, "decision": "triage_cross_expert", "triage": triage}, ensure_ascii=False, indent=2))
    return 0


def cmd_resolve(args: argparse.Namespace) -> int:
    out_dir = os.path.abspath(args.out_dir)
    try:
        state = _load_state_or_fail(out_dir)
    except FileNotFoundError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1

    triage = state.get("pending_triage")
    if not triage or triage.get("item_id") != args.item_id:
        print(json.dumps({"ok": False, "error": f"当前无针对 {args.item_id} 的 pending_triage"}, ensure_ascii=False), file=sys.stderr)
        return 1

    cand = next((q for q in state["queue"] if q["id"] == args.item_id), None)
    assert cand is not None
    tier_label = str(triage.get("tier") or "tier1_intra_expert")
    action = args.action
    rationale = str(args.rationale or "").strip()

    if action == "drop":
        cand["status"] = "dropped_after_triage"
        state["dropped"].append({
            "id": cand["id"],
            "expert_role": cand["expert_role"],
            "standalone_gain_pct": cand["standalone_gain_pct"],
            "status": "dropped_after_triage",
            "triage_tier": tier_label,
            "rationale": rationale or "经专家诊断确认无净增收益，放弃入栈",
        })
        recorded_pair = None
        if args.evict_id:
            peer = next((x for x in state["active_stack"] if x["id"] == args.evict_id), None)
            if peer is not None:
                recorded_pair = _record_conflict_pair(
                    state, winner=peer, loser=cand, tier=tier_label,
                    rationale=rationale, min_pair_gain_pct=float(args.min_conflict_pair_gain_pct),
                )
        state["pending_triage"] = None
        state["updated_at"] = _now()
        state["history"].append({"at": _now(), "event": "dropped_after_triage", "item_id": cand["id"], "tier": tier_label})
        _save_json(_stack_path(out_dir), state)
        print(json.dumps({
            "ok": True,
            "decision": "dropped_after_triage",
            "item_id": cand["id"],
            "conflict_pair_recorded": recorded_pair,
        }, ensure_ascii=False, indent=2))
        return 0

    if action == "swap":
        if not args.evict_id:
            print(json.dumps({"ok": False, "error": "swap 必须提供 --evict-id"}, ensure_ascii=False), file=sys.stderr)
            return 2
        evict_item = next((x for x in state["active_stack"] if x["id"] == args.evict_id), None)
        if evict_item is None:
            print(json.dumps({"ok": False, "error": f"active_stack 中找不到 --evict-id={args.evict_id}"}, ensure_ascii=False), file=sys.stderr)
            return 2
        if evict_item.get("retention_role") == "enabler" and not getattr(args, "allow_evict_enabler", False):
            enables_set = set(evict_item.get("enables_item_ids") or [])
            active_deps = [x["id"] for x in state["active_stack"] if x["id"] != evict_item["id"] and x["id"] in enables_set]
            if active_deps:
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "error": (
                                f"拒绝踢出 Enabler {evict_item['id']}：活跃栈内下游项 {active_deps} 依赖它；"
                                "请连同被赋能项一起实测评估后显式传 --allow-evict-enabler"
                            ),
                            "active_dependents": active_deps,
                        },
                        ensure_ascii=False,
                    ),
                    file=sys.stderr,
                )
                return 2
        if args.p6_passed is not True or args.significant is not True or args.measured_cumulative_gain_pct is None:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": "swap 硬门禁：必须实测 S\\{X}+B 并传入 --p6-passed true --significant true --measured-cumulative-gain-pct",
                    },
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )
            return 2
        new_cum = float(args.measured_cumulative_gain_pct)
        old_cum = float(state["cumulative_gain_pct"])
        if new_cum <= old_cum:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": f"swap 实测未胜出：new_cumulative_gain_pct={new_cum}% <= current={old_cum}%，拒绝置换",
                    },
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )
            return 2

        state["active_stack"] = [x for x in state["active_stack"] if x["id"] != args.evict_id]
        evict_q = next((q for q in state["queue"] if q["id"] == args.evict_id), None)
        if evict_q is not None:
            evict_q["status"] = "evicted_by_swap"
        state["dropped"].append({
            "id": evict_item["id"],
            "expert_role": evict_item.get("expert_role"),
            "standalone_gain_pct": evict_item.get("standalone_gain_pct", 0.0),
            "status": "evicted_by_swap",
            "evicted_by": cand["id"],
            "triage_tier": tier_label,
            "rationale": rationale or f"被实测净胜的 {cand['id']} 置换",
        })
        new_entry = {
            **cand,
            "status": "kept_via_swap",
            "stacked_gain_pct": round(new_cum - old_cum, 4),
            "net_delta_vs_old_stack_pct": round(new_cum - old_cum, 4),
            "swapped_out_id": evict_item["id"],
            "retention_role": "direct_gain",
        }
        cand["status"] = "kept_via_swap"
        state["active_stack"].append(new_entry)
        state["active_stack"].sort(key=_sort_key)
        state["cumulative_gain_pct"] = new_cum
        swap_rec = {
            "winner_id": cand["id"],
            "evicted_id": evict_item["id"],
            "tier": tier_label,
            "old_cumulative_gain_pct": old_cum,
            "new_cumulative_gain_pct": new_cum,
            "net_improvement_pct": round(new_cum - old_cum, 4),
            "rationale": rationale,
            "at": _now(),
        }
        state["swaps"].append(swap_rec)
        recorded_pair = _record_conflict_pair(
            state, winner=cand, loser=evict_item, tier=tier_label,
            rationale=rationale, min_pair_gain_pct=float(args.min_conflict_pair_gain_pct),
        )
        state["pending_triage"] = None
        state["updated_at"] = _now()
        state["history"].append({"at": _now(), "event": "swapped_winner", **swap_rec})
        _save_json(_stack_path(out_dir), state)
        print(json.dumps({
            "ok": True,
            "decision": "swapped_winner",
            "swap": swap_rec,
            "conflict_pair_recorded": recorded_pair,
        }, ensure_ascii=False, indent=2))
        return 0

    # action == "adapt"
    if args.p6_passed is not True or args.significant is not True or args.measured_cumulative_gain_pct is None:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "adapt 硬门禁：必须实测适配后全栈并传入 --p6-passed true --significant true --measured-cumulative-gain-pct",
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2
    new_cum = float(args.measured_cumulative_gain_pct)
    old_cum = float(state["cumulative_gain_pct"])
    if new_cum <= old_cum:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": f"adapt 实测未提升：new_cumulative_gain_pct={new_cum}% <= current={old_cum}%，拒绝留存",
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2
    entry = {
        **cand,
        "status": "kept_adapted",
        "adapted": True,
        "stacked_gain_pct": round(new_cum - old_cum, 4),
        "retention_role": "direct_gain",
        "adaptation_note": rationale,
    }
    cand["status"] = "kept_adapted"
    state["active_stack"].append(entry)
    state["active_stack"].sort(key=_sort_key)
    state["cumulative_gain_pct"] = new_cum
    state["pending_triage"] = None
    state["updated_at"] = _now()
    state["history"].append({
        "at": _now(),
        "event": "kept_adapted",
        "item_id": cand["id"],
        "tier": tier_label,
        "old_cumulative_gain_pct": old_cum,
        "new_cumulative_gain_pct": new_cum,
    })
    _save_json(_stack_path(out_dir), state)
    print(json.dumps({
        "ok": True,
        "decision": "kept_adapted",
        "item_id": cand["id"],
        "cumulative_gain_pct": new_cum,
    }, ensure_ascii=False, indent=2))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    out_dir = os.path.abspath(args.out_dir)
    try:
        state = _load_state_or_fail(out_dir)
    except FileNotFoundError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps({
        "ok": True,
        "metric": state.get("metric"),
        "cumulative_gain_pct": state.get("cumulative_gain_pct"),
        "active_stack_ids": [x["id"] for x in state.get("active_stack") or []],
        "dropped_ids": [x["id"] for x in state.get("dropped") or []],
        "swap_count": len(state.get("swaps") or []),
        "conflict_pair_count": len(state.get("stack_conflict_pairs") or []),
        "pending_triage": state.get("pending_triage"),
    }, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="P5b 串行叠加状态机与两级专家冲突分诊")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="从 P4 复核 accept 项初始化 P5b 队列（同层按实测收益降序）")
    p_init.add_argument("--out-dir", required=True)
    p_init.add_argument("--round", type=int, default=None)
    p_init.add_argument("--append-round", action="store_true", help="若 p5b_stack.json 已存在，保留 active_stack 并追加本轮 accept 项")
    p_init.add_argument("--force", action="store_true")

    p_ext = sub.add_parser("extend", help="Round 2/3 追加新 accept 项，保留前轮 active_stack/cumulative_gain/冲突对")
    p_ext.add_argument("--out-dir", required=True)
    p_ext.add_argument("--round", type=int, default=None)

    p_rec = sub.add_parser("record", help="记录单步 P5b 完整 E2E 叠加结果并自动触发 fast-prune / Tier1 / Tier2")
    p_rec.add_argument("--out-dir", required=True)
    p_rec.add_argument("--item-id", required=True)
    p_rec.add_argument("--stacked-gain-pct", type=float, required=True)
    p_rec.add_argument("--cumulative-gain-pct", type=float, required=True)
    p_rec.add_argument("--significant", type=_parse_bool, required=True)
    p_rec.add_argument("--p6-passed", type=_parse_bool, required=True)
    p_rec.add_argument("--retention-role", choices=("direct_gain", "enabler"), default="direct_gain")
    p_rec.add_argument("--enables", default=None, help="enabler 支持的下游优化点 ID（逗号分隔）")
    p_rec.add_argument("--compound-e2e-gain-pct", type=float, default=None)
    p_rec.add_argument("--failure-reason", default=None)
    p_rec.add_argument("--resource-hint", choices=RESOURCE_HINTS, default=None)

    p_esc = sub.add_parser("escalate", help="同专家排除本层冲突后升级至 Tier 2 跨专家共享资源诊断")
    p_esc.add_argument("--out-dir", required=True)
    p_esc.add_argument("--item-id", required=True)
    p_esc.add_argument("--reason", required=True)
    p_esc.add_argument("--resource-hint", choices=RESOURCE_HINTS, default=None)

    p_res = sub.add_parser("resolve", help="根据实测证据结案冲突诊断（swap/adapt 须通过 E2E 净胜硬门禁）")
    p_res.add_argument("--out-dir", required=True)
    p_res.add_argument("--item-id", required=True)
    p_res.add_argument("--action", choices=("swap", "adapt", "drop"), required=True)
    p_res.add_argument("--evict-id", default=None)
    p_res.add_argument("--measured-cumulative-gain-pct", type=float, default=None)
    p_res.add_argument("--p6-passed", type=_parse_bool, default=None)
    p_res.add_argument("--significant", type=_parse_bool, default=None)
    p_res.add_argument("--rationale", default="")
    p_res.add_argument("--min-conflict-pair-gain-pct", type=float, default=5.0)
    p_res.add_argument("--allow-evict-enabler", action="store_true", help="显式允许置换仍被活跃项依赖的 enabler")

    p_st = sub.add_parser("status", help="查看当前 P5b 叠加状态")
    p_st.add_argument("--out-dir", required=True)

    args = parser.parse_args()
    handlers = {
        "init": cmd_init,
        "extend": cmd_extend,
        "record": cmd_record,
        "escalate": cmd_escalate,
        "resolve": cmd_resolve,
        "status": cmd_status,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
