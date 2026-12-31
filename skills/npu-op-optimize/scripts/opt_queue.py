#!/usr/bin/env python3
"""异步 FIFO 优化点队列与四权分离状态机（阶段五/六/七）。

状态落盘：<out_dir>/artifacts/opt_queue.json

四权分离模型（由 L1 独立队列管家 Queue Coordinator Sub-Orchestrator 托管，零轮询污染主 Agent）：
  - 阶段五（Scout Workers，多并发只读）：边分析边调用 `enqueue` 按 FIFO 入队；入队即拦截有损项。
  - 阶段六（Executor Worker，严格单并发、每项新建一次性）：`claim` 取队头 → 实测+P6 → `complete-exec` 释放槽位。
  - 独立硬门禁（Hard-Gate Verifier Worker，每项新建一次性）：`gate-check` 校验锚点/P6/精度/抖动/显著性/screen→full。
  - 阶段七（Original Expert Review Worker，多并发）：`review-commit` 由原提出专家基于客观 `hard_gate` 拍板
    `accept` / `discard` / `revise`（改版重入队，带 `max_revisions=2`、实质变更去重与全局预算三重熔断）。

仅使用 Python 标准库；无跨 Skill 本地 import。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from typing import Any

EXPERT_ORDER = ("cpu_host", "npu_compute", "comm_parallel", "memory_graph")
EXPERT_DEFAULT_LAYER = {
    "cpu_host": 1,
    "npu_compute": 2,
    "comm_parallel": 3,
    "memory_graph": 4,
}
MAX_ALLOWED_ROUNDS = 3
VALID_STATUSES = (
    "queued",
    "running",
    "awaiting_hard_gate",
    "in_review",
    "accepted",
    "discarded",
    "revised",
    "promoted_to_full",
)
LOSSY_REASON = "入队无损门禁拦截：默认仅执行无损/近无损优化，量化/DiT Cache/稀疏剪枝等有损项已分流至 deferred_lossy_items"

_DEFAULT_EXPERT_RULES_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "npu-model-tuning",
    "assets",
    "expert_rules.json",
)
_FALLBACK_LOSSY_CATEGORIES = {
    "quantization", "quant", "w8a8", "w8a16", "w4a8", "w4a16", "fp8", "mxfp8", "fp4", "mxfp4",
    "int8", "int4", "dit_cache", "teacache", "taylorseer", "pab", "rainfusion",
    "deepcache", "fastercache", "sparse_lossy", "sparse_attention", "pruning", "token_merge",
    "distillation", "lossy",
}
_FALLBACK_LOSSY_PATTERNS = [
    ("quantization", r"(?<![A-Za-z0-9])quantiz(?:e|ed|ation)(?![A-Za-z0-9])"),
    ("w8a8", r"(?<![A-Za-z0-9])w8a8(?![A-Za-z0-9])"),
    ("fp8", r"(?<![A-Za-z0-9])(?:mx)?fp8(?![A-Za-z0-9])"),
    ("int8", r"(?<![A-Za-z0-9])int8(?![A-Za-z0-9])"),
    ("teacache", r"(?<![A-Za-z0-9])tea[_\s-]?cache(?![A-Za-z0-9])"),
    ("rainfusion", r"(?<![A-Za-z0-9])rainfusion(?![A-Za-z0-9])"),
]


def _load_lossy_rules() -> tuple[set[str], list[tuple[str, re.Pattern[str]]]]:
    if os.path.isfile(_DEFAULT_EXPERT_RULES_PATH):
        try:
            with open(_DEFAULT_EXPERT_RULES_PATH, "r", encoding="utf-8") as handle:
                cfg = json.load(handle)
            cats = {str(x).strip().lower() for x in (cfg.get("lossy_categories") or []) if str(x).strip()}
            pats = [
                (str(p["label"]), re.compile(str(p["pattern"]), re.I))
                for p in (cfg.get("lossy_patterns") or [])
                if isinstance(p, dict) and p.get("label") and p.get("pattern")
            ]
            if cats and pats:
                return cats, pats
        except (OSError, json.JSONDecodeError, re.error):
            pass
    return set(_FALLBACK_LOSSY_CATEGORIES), [(lbl, re.compile(pat, re.I)) for lbl, pat in _FALLBACK_LOSSY_PATTERNS]


LOSSY_CATEGORIES, LOSSY_PATTERNS = _load_lossy_rules()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _queue_path(out_dir: str) -> str:
    return os.path.join(out_dir, "artifacts", "opt_queue.json")


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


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


def _match_lossy(category: str = "", title: str = "", proposal: str = "", extra_text: str = "") -> list[str]:
    hits: list[str] = []
    cat = str(category or "").strip().lower()
    if cat in LOSSY_CATEGORIES:
        hits.append(f"category:{cat}")
    text = " ".join(str(x or "") for x in (category, title, proposal, extra_text))
    for label, pat in LOSSY_PATTERNS:
        if pat.search(text) and label not in hits:
            hits.append(label)
    return hits


def _norm_delta(raw: str) -> str:
    return re.sub(r"\s+", " ", str(raw or "").strip().lower())


def _norm_scope(raw_scope: Any, file_line: str = "") -> list[str]:
    out: list[str] = []
    if isinstance(raw_scope, list):
        out = [str(x).strip() for x in raw_scope if str(x).strip()]
    elif isinstance(raw_scope, str) and raw_scope.strip():
        out = [x.strip() for x in raw_scope.split(",") if x.strip()]
    if not out and str(file_line or "").strip():
        out = [str(file_line).strip()]
    return out


def _load_queue_or_fail(out_dir: str) -> dict[str, Any]:
    path = _queue_path(out_dir)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"缺少 {path}：请先运行 opt_queue.py init")
    data = _load_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path} 顶层必须是 JSON 对象")
    return data


def _find_item(queue: dict[str, Any], item_id: str) -> dict[str, Any] | None:
    for item in queue.get("items") or []:
        if isinstance(item, dict) and item.get("item_id") == item_id:
            return item
    return None


def _unique_item_id(queue: dict[str, Any], base: str) -> str:
    existing = {str(it.get("item_id")) for it in (queue.get("items") or []) if isinstance(it, dict)}
    if base not in existing:
        return base
    idx = 2
    while f"{base}-{idx}" in existing:
        idx += 1
    return f"{base}-{idx}"


def _counts(queue: dict[str, Any]) -> dict[str, int]:
    c = {s: 0 for s in VALID_STATUSES}
    for it in queue.get("items") or []:
        if isinstance(it, dict):
            st = str(it.get("status") or "")
            if st in c:
                c[st] += 1
    c["total_items"] = len(queue.get("items") or [])
    c["deferred_lossy"] = len(queue.get("deferred_lossy_items") or [])
    return c


def _active_scouts_remaining(queue: dict[str, Any]) -> list[str]:
    scouts = queue.get("scouts_status") or {}
    return [role for role, info in scouts.items() if not (isinstance(info, dict) and info.get("done") is True)]


def _parse_expected_gain(raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    if isinstance(raw, list):
        return raw
    s = str(raw).strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        pass
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass
    return s


def _emit_error(msg: str, code: str = "error", exit_code: int = 2, extra: dict[str, Any] | None = None) -> int:
    payload: dict[str, Any] = {"ok": False, "error_code": code, "error": msg}
    if extra:
        payload.update(extra)
    print(json.dumps(payload, ensure_ascii=False, indent=2), file=sys.stderr)
    return exit_code


def _enqueue_one(queue: dict[str, Any], raw: dict[str, Any]) -> tuple[dict[str, Any], int]:
    expert = str(raw.get("expert_role") or raw.get("expert") or "").strip()
    if expert not in EXPERT_ORDER:
        return {"ok": False, "error_code": "invalid_expert", "error": f"非法 expert_role: {expert!r}（允许 {list(EXPERT_ORDER)}）"}, 2
    title = str(raw.get("title") or raw.get("name") or "").strip()
    proposal = str(raw.get("proposal") or raw.get("change") or "").strip()
    if not title:
        return {"ok": False, "error_code": "missing_title", "error": "入队项缺少 title"}, 2
    category = str(raw.get("category") or "").strip()
    file_line = str(raw.get("file_line") or "").strip()
    tier_required = str(raw.get("tier_required") or "full").strip().lower()
    if tier_required not in ("full", "screen"):
        tier_required = "full"

    lossy_hits = _match_lossy(category=category, title=title, proposal=proposal)
    if lossy_hits and not queue.get("allow_lossy", False):
        deferred_entry = {
            "item_id": str(raw.get("item_id") or raw.get("id") or f"LOSSY-{len(queue.get('deferred_lossy_items') or []) + 1:03d}"),
            "expert_role": expert,
            "title": title,
            "category": category,
            "file_line": file_line,
            "matched_keywords": lossy_hits,
            "reason": LOSSY_REASON,
            "deferred_at": _now(),
        }
        queue.setdefault("deferred_lossy_items", []).append(deferred_entry)
        return {"ok": True, "status": "deferred_lossy", "deferred": deferred_entry}, 0

    max_exp = int(queue.get("max_experiments", 24))
    items = queue.setdefault("items", [])
    if len(items) >= max_exp:
        return {
            "ok": False,
            "error_code": "budget_exhausted",
            "error": f"已达全局实验预算上限 max_experiments={max_exp}，停止接收新入队",
        }, 2

    seq = int(queue.get("next_seq", len(items) + 1))
    requested_id = str(raw.get("item_id") or raw.get("id") or f"OPT-{seq:03d}").strip()
    item_id = _unique_item_id(queue, requested_id)
    edit_layer = raw.get("edit_layer")
    if not isinstance(edit_layer, int) or isinstance(edit_layer, bool) or not (1 <= edit_layer <= 4):
        edit_layer = EXPERT_DEFAULT_LAYER[expert]

    entry: dict[str, Any] = {
        "seq": seq,
        "item_id": item_id,
        "root_id": item_id,
        "parent_id": None,
        "revision": 0,
        "delta_from_prev": "",
        "expert_role": expert,
        "title": title,
        "proposal": proposal or title,
        "category": category,
        "file_line": file_line,
        "change_scope": _norm_scope(raw.get("change_scope"), file_line),
        "expected_gain_pct": _parse_expected_gain(raw.get("expected_gain_pct")),
        "edit_layer": edit_layer,
        "tier_required": tier_required,
        "enqueued_at": _now(),
        "status": "queued",
        "lossy_override": bool(lossy_hits and queue.get("allow_lossy", False)),
        "exec_result": None,
        "hard_gate": None,
        "review_decision": None,
    }
    items.append(entry)
    queue["next_seq"] = seq + 1
    return {"ok": True, "status": "queued", "item": entry}, 0


def cmd_init(args: argparse.Namespace) -> int:
    out_dir = os.path.abspath(args.out_dir)
    qpath = _queue_path(out_dir)
    if os.path.isfile(qpath) and not args.force:
        return _emit_error(f"{qpath} 已存在；如确需重置请传 --force", code="already_exists", exit_code=1)
    if args.round < 1 or args.round > MAX_ALLOWED_ROUNDS:
        return _emit_error(f"--round 必须在 1..{MAX_ALLOWED_ROUNDS} 之间: {args.round}", code="invalid_round", exit_code=2)
    if args.max_revisions < 0:
        return _emit_error("--max-revisions 必须 >= 0", code="invalid_max_revisions", exit_code=2)
    if args.max_experiments < 1:
        return _emit_error("--max-experiments 必须 >= 1", code="invalid_max_experiments", exit_code=2)

    scouts = [s.strip() for s in str(args.active_scouts).split(",") if s.strip()]
    invalid_scouts = [s for s in scouts if s not in EXPERT_ORDER]
    if not scouts or invalid_scouts:
        return _emit_error(f"非法 --active-scouts: {invalid_scouts or scouts}", code="invalid_scouts", exit_code=2)

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "round": args.round,
        "max_revisions": args.max_revisions,
        "max_experiments": args.max_experiments,
        "allow_lossy": bool(args.allow_lossy),
        "next_seq": 1,
        "created_at": _now(),
        "updated_at": _now(),
        "scouts_status": {s: {"done": False, "at": None, "note": ""} for s in scouts},
        "deferred_lossy_items": [],
        "items": [],
    }
    _save_json(qpath, payload)
    print(json.dumps({"ok": True, "opt_queue_json": qpath, "round": args.round, "scouts": scouts}, ensure_ascii=False, indent=2))
    return 0


def cmd_enqueue(args: argparse.Namespace) -> int:
    out_dir = os.path.abspath(args.out_dir)
    try:
        queue = _load_queue_or_fail(out_dir)
    except (FileNotFoundError, ValueError) as exc:
        return _emit_error(str(exc), code="queue_missing", exit_code=1)

    if args.json_file:
        data = _load_json(args.json_file)
        batch = data if isinstance(data, list) else [data]
        results = []
        rc = 0
        for raw in batch:
            if not isinstance(raw, dict):
                return _emit_error("json-file 元素必须是对象", code="invalid_input", exit_code=2)
            res, code = _enqueue_one(queue, raw)
            results.append(res)
            if code != 0:
                rc = code
                break
        queue["updated_at"] = _now()
        _save_json(_queue_path(out_dir), queue)
        print(json.dumps({"ok": rc == 0, "results": results, "counts": _counts(queue)}, ensure_ascii=False, indent=2))
        return rc

    raw = {
        "item_id": args.item_id,
        "expert_role": args.expert,
        "title": args.title,
        "proposal": args.proposal,
        "category": args.category,
        "file_line": args.file_line,
        "change_scope": args.change_scope,
        "expected_gain_pct": args.expected_gain_pct,
        "edit_layer": args.edit_layer,
        "tier_required": args.tier_required,
    }
    res, code = _enqueue_one(queue, raw)
    if code == 0:
        queue["updated_at"] = _now()
        _save_json(_queue_path(out_dir), queue)
        res["counts"] = _counts(queue)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    return _emit_error(res["error"], code=res["error_code"], exit_code=code)


def cmd_mark_scout_done(args: argparse.Namespace) -> int:
    out_dir = os.path.abspath(args.out_dir)
    try:
        queue = _load_queue_or_fail(out_dir)
    except (FileNotFoundError, ValueError) as exc:
        return _emit_error(str(exc), code="queue_missing", exit_code=1)
    if args.expert not in EXPERT_ORDER:
        return _emit_error(f"非法专家角色: {args.expert!r}", code="invalid_expert", exit_code=2)
    scouts = queue.setdefault("scouts_status", {})
    scouts[args.expert] = {"done": True, "at": _now(), "note": args.note or ""}
    queue["updated_at"] = _now()
    _save_json(_queue_path(out_dir), queue)
    print(json.dumps({
        "ok": True,
        "expert_role": args.expert,
        "active_scouts_remaining": _active_scouts_remaining(queue),
    }, ensure_ascii=False, indent=2))
    return 0


def cmd_claim(args: argparse.Namespace) -> int:
    out_dir = os.path.abspath(args.out_dir)
    try:
        queue = _load_queue_or_fail(out_dir)
    except (FileNotFoundError, ValueError) as exc:
        return _emit_error(str(exc), code="queue_missing", exit_code=1)

    running = [it for it in (queue.get("items") or []) if isinstance(it, dict) and it.get("status") == "running"]
    if running:
        return _emit_error(
            f"阶段六严格单并发：当前已有运行中项 {running[0]['item_id']}，请先 complete-exec 释放槽位",
            code="single_concurrency_violation",
            exit_code=2,
            extra={"running_item_id": running[0]["item_id"]},
        )

    queued = [it for it in (queue.get("items") or []) if isinstance(it, dict) and it.get("status") == "queued"]
    if not queued:
        print(json.dumps({"ok": True, "status": "empty", "item": None, "counts": _counts(queue)}, ensure_ascii=False, indent=2))
        return 0

    queued.sort(key=lambda x: (int(x.get("seq", 0)), str(x.get("item_id", ""))))
    head = queued[0]
    head["status"] = "running"
    head["claimed_at"] = _now()
    queue["updated_at"] = _now()
    _save_json(_queue_path(out_dir), queue)
    print(json.dumps({"ok": True, "status": "claimed", "item": head, "counts": _counts(queue)}, ensure_ascii=False, indent=2))
    return 0


def cmd_complete_exec(args: argparse.Namespace) -> int:
    out_dir = os.path.abspath(args.out_dir)
    try:
        queue = _load_queue_or_fail(out_dir)
    except (FileNotFoundError, ValueError) as exc:
        return _emit_error(str(exc), code="queue_missing", exit_code=1)

    item = _find_item(queue, args.item_id)
    if not item:
        return _emit_error(f"队列中不存在 item_id={args.item_id!r}", code="item_not_found", exit_code=2)
    if item.get("status") != "running":
        return _emit_error(
            f"仅允许 running 状态项提交执行结果（当前 {item['item_id']} status={item.get('status')!r}）",
            code="invalid_state",
            exit_code=2,
        )

    report_meta: dict[str, Any] = {}
    if args.report_json and os.path.isfile(args.report_json):
        try:
            loaded = _load_json(args.report_json)
            if isinstance(loaded, dict):
                report_meta = loaded
        except (OSError, json.JSONDecodeError):
            pass

    perf = report_meta.get("performance") if isinstance(report_meta.get("performance"), dict) else {}
    prec = report_meta.get("precision") if isinstance(report_meta.get("precision"), dict) else {}
    p6 = report_meta.get("p6_gate") if isinstance(report_meta.get("p6_gate"), dict) else {}

    gain_pct = args.gain_pct if args.gain_pct is not None else float(perf.get("gain_pct", 0.0) or 0.0)
    tier = (args.tier or str(report_meta.get("tier") or item.get("tier_required") or "full")).strip().lower()
    if tier not in ("full", "screen"):
        tier = "full"
    p6_passed = args.p6_passed if args.p6_passed is not None else bool(p6.get("passed", False))
    significant = args.significant if args.significant is not None else bool(perf.get("significant", False))
    exec_status = args.status or str(report_meta.get("status") or "completed")
    cos = args.precision_cosine
    if cos is None and isinstance(prec.get("value"), (int, float)):
        cos = float(prec["value"])
    jitter = args.jitter_pct
    if jitter is None and isinstance(perf.get("jitter_pct"), (int, float)):
        jitter = float(perf["jitter_pct"])

    if args.change_scope:
        item["change_scope"] = _norm_scope(args.change_scope, item.get("file_line", ""))
    elif isinstance(report_meta.get("change_scope"), list) and report_meta["change_scope"]:
        item["change_scope"] = _norm_scope(report_meta["change_scope"], item.get("file_line", ""))

    item["exec_result"] = {
        "status": exec_status,
        "gain_pct": float(gain_pct),
        "metric": str(perf.get("metric") or args.metric or "e2e_ms"),
        "tier": tier,
        "p6_passed": bool(p6_passed),
        "significant": bool(significant),
        "precision_cosine": cos,
        "jitter_pct": jitter,
        "report_json": os.path.abspath(args.report_json) if args.report_json else "",
        "notes": args.notes or "",
        "completed_at": _now(),
    }
    item["status"] = "awaiting_hard_gate"
    queue["updated_at"] = _now()
    _save_json(_queue_path(out_dir), queue)
    print(json.dumps({
        "ok": True,
        "item_id": item["item_id"],
        "status": item["status"],
        "stage6_slot_released": True,
        "counts": _counts(queue),
    }, ensure_ascii=False, indent=2))
    return 0


def cmd_gate_check(args: argparse.Namespace) -> int:
    """独立一次性 Hard-Gate Verifier Worker 执行确定性硬门禁检查并写入不可绕过的 hard_gate。"""
    out_dir = os.path.abspath(args.out_dir)
    try:
        queue = _load_queue_or_fail(out_dir)
    except (FileNotFoundError, ValueError) as exc:
        return _emit_error(str(exc), code="queue_missing", exit_code=1)

    item = _find_item(queue, args.item_id)
    if not item:
        return _emit_error(f"队列中不存在 item_id={args.item_id!r}", code="item_not_found", exit_code=2)
    if item.get("status") != "awaiting_hard_gate":
        return _emit_error(
            f"仅允许 awaiting_hard_gate 状态项执行 gate-check（当前 {item['item_id']} status={item.get('status')!r}）",
            code="invalid_state",
            exit_code=2,
        )

    er = item.get("exec_result") or {}
    blocked: list[str] = []
    if not args.frozen_ok:
        blocked.append("frozen_anchor_modified")
    if er.get("status") != "completed":
        blocked.append(f"exec_not_completed:{er.get('status')}")
    if er.get("p6_passed") is not True:
        blocked.append("p6_gate_failed")

    cos = args.precision_cosine if args.precision_cosine is not None else er.get("precision_cosine")
    if cos is not None and float(cos) < float(args.precision_threshold):
        blocked.append(f"precision_below_threshold:{cos}<{args.precision_threshold}")

    jitter = args.jitter_pct if args.jitter_pct is not None else er.get("jitter_pct")
    if jitter is not None and float(jitter) > float(args.jitter_threshold):
        blocked.append(f"jitter_exceeded:{jitter}>{args.jitter_threshold}")

    enables_ids = [x.strip() for x in str(args.enables_ids or "").split(",") if x.strip()]
    valid_enabler = (
        args.retention_role == "enabler"
        and len(enables_ids) > 0
        and args.compound_gain_pct is not None
        and float(args.compound_gain_pct) > 0.0
    )
    if er.get("significant") is not True and not valid_enabler:
        blocked.append("not_statistically_significant")

    tier = str(er.get("tier") or "full").strip().lower()
    base_passed = len(blocked) == 0
    promoted_item: dict[str, Any] | None = None

    if base_passed and tier == "screen":
        item["hard_gate"] = {
            "gate_passed": True,
            "allow_accept": False,
            "force_promote_to_full": True,
            "blocked_reasons": ["screen_requires_full_e2e"],
            "retention_role": args.retention_role,
            "enables_item_ids": enables_ids,
            "compound_e2e_gain_pct": args.compound_gain_pct,
            "verifier_note": args.verifier_note or "",
            "verified_at": _now(),
        }
        items = queue.setdefault("items", [])
        if len(items) < int(queue.get("max_experiments", 24)):
            seq = int(queue.get("next_seq", len(items) + 1))
            new_id = _unique_item_id(queue, f"{item['root_id']}-full")
            promoted_item = {
                "seq": seq,
                "item_id": new_id,
                "root_id": item["root_id"],
                "parent_id": item["item_id"],
                "revision": int(item.get("revision", 0)),
                "delta_from_prev": "promote_to_full_e2e",
                "expert_role": item["expert_role"],
                "title": item["title"],
                "proposal": item["proposal"],
                "category": item.get("category", ""),
                "file_line": item.get("file_line", ""),
                "change_scope": list(item.get("change_scope") or []),
                "expected_gain_pct": item.get("expected_gain_pct"),
                "edit_layer": int(item.get("edit_layer", EXPERT_DEFAULT_LAYER[item["expert_role"]])),
                "tier_required": "full",
                "enqueued_at": _now(),
                "status": "queued",
                "lossy_override": bool(item.get("lossy_override", False)),
                "exec_result": None,
                "hard_gate": None,
                "review_decision": None,
            }
            items.append(promoted_item)
            queue["next_seq"] = seq + 1
            item["status"] = "promoted_to_full"
        else:
            item["hard_gate"]["blocked_reasons"].append("budget_exhausted_cannot_promote_to_full")
            item["status"] = "in_review"
    else:
        item["hard_gate"] = {
            "gate_passed": base_passed,
            "allow_accept": base_passed,
            "force_promote_to_full": False,
            "blocked_reasons": blocked,
            "retention_role": args.retention_role,
            "enables_item_ids": enables_ids,
            "compound_e2e_gain_pct": args.compound_gain_pct,
            "verifier_note": args.verifier_note or "",
            "verified_at": _now(),
        }
        item["status"] = "in_review"

    queue["updated_at"] = _now()
    _save_json(_queue_path(out_dir), queue)
    print(json.dumps({
        "ok": True,
        "item_id": item["item_id"],
        "status": item["status"],
        "hard_gate": item["hard_gate"],
        "promoted_item_id": promoted_item["item_id"] if promoted_item else None,
        "counts": _counts(queue),
    }, ensure_ascii=False, indent=2))
    return 0


def cmd_review_commit(args: argparse.Namespace) -> int:
    """阶段七：原提出专家 Review Worker 基于独立 hard_gate 拍板 accept / discard / revise。"""
    out_dir = os.path.abspath(args.out_dir)
    try:
        queue = _load_queue_or_fail(out_dir)
    except (FileNotFoundError, ValueError) as exc:
        return _emit_error(str(exc), code="queue_missing", exit_code=1)

    item = _find_item(queue, args.item_id)
    if not item:
        return _emit_error(f"队列中不存在 item_id={args.item_id!r}", code="item_not_found", exit_code=2)
    if item.get("status") != "in_review":
        return _emit_error(
            f"仅允许 in_review 状态项执行 review-commit（请先经独立 Hard-Gate Verifier 跑 gate-check；当前 status={item.get('status')!r}）",
            code="missing_hard_gate" if item.get("status") == "awaiting_hard_gate" else "invalid_state",
            exit_code=2,
        )
    hg = item.get("hard_gate")
    if not isinstance(hg, dict):
        return _emit_error("缺少独立 Hard-Gate Verifier 落盘的 hard_gate，拒绝跳过门禁复核", code="missing_hard_gate", exit_code=2)

    if args.expert != item.get("expert_role"):
        return _emit_error(
            f"阶段七必须由原提出专家 {item.get('expert_role')!r} 复核，当前传入 {args.expert!r}",
            code="expert_mismatch",
            exit_code=2,
        )

    decision = args.decision
    if decision == "accept":
        if hg.get("allow_accept") is not True:
            return _emit_error(
                f"硬门禁锁死禁止 accept（原因：{hg.get('blocked_reasons')}）；仅允许 discard 或 revise",
                code="hard_gate_blocks_accept",
                exit_code=2,
            )
        item["status"] = "accepted"
        item["review_decision"] = {
            "decision": "accept",
            "expert_role": args.expert,
            "rationale": args.rationale or "",
            "reviewed_at": _now(),
        }
        queue["updated_at"] = _now()
        _save_json(_queue_path(out_dir), queue)
        print(json.dumps({"ok": True, "item_id": item["item_id"], "status": "accepted", "counts": _counts(queue)}, ensure_ascii=False, indent=2))
        return 0

    if decision == "discard":
        item["status"] = "discarded"
        item["review_decision"] = {
            "decision": "discard",
            "expert_role": args.expert,
            "rationale": args.rationale or "",
            "reviewed_at": _now(),
        }
        queue["updated_at"] = _now()
        _save_json(_queue_path(out_dir), queue)
        print(json.dumps({"ok": True, "item_id": item["item_id"], "status": "discarded", "counts": _counts(queue)}, ensure_ascii=False, indent=2))
        return 0

    # decision == "revise"
    max_rev = int(queue.get("max_revisions", 2))
    cur_rev = int(item.get("revision", 0))
    if cur_rev >= max_rev:
        return _emit_error(
            f"已达单点最大改版上限 max_revisions={max_rev}（已测 v1..v{cur_rev + 1}），请改为 accept（须硬门禁通过）或 discard",
            code="max_revisions_exceeded",
            exit_code=2,
        )
    delta_norm = _norm_delta(args.delta_from_prev or "")
    if not delta_norm:
        return _emit_error("revise 重入队必须提供非空 --delta-from-prev（说明相对上一版的实质改动）", code="missing_delta_from_prev", exit_code=2)

    lineage_deltas = {
        _norm_delta(other.get("delta_from_prev", ""))
        for other in (queue.get("items") or [])
        if isinstance(other, dict) and other.get("root_id") == item.get("root_id") and other.get("delta_from_prev")
    }
    if delta_norm in lineage_deltas:
        return _emit_error(
            f"检测到重复改版 delta_from_prev={args.delta_from_prev!r}，拒绝等价方案重复排队",
            code="duplicate_revision_delta",
            exit_code=2,
        )

    new_title = str(args.revised_title or item.get("title") or "").strip()
    new_proposal = str(args.revised_proposal or item.get("proposal") or "").strip()
    lossy_hits = _match_lossy(category=item.get("category", ""), title=new_title, proposal=new_proposal)
    if lossy_hits and not queue.get("allow_lossy", False):
        deferred_entry = {
            "item_id": f"{item['root_id']}-r{cur_rev + 1}",
            "expert_role": item["expert_role"],
            "title": new_title,
            "category": item.get("category", ""),
            "file_line": item.get("file_line", ""),
            "matched_keywords": lossy_hits,
            "reason": LOSSY_REASON,
            "deferred_at": _now(),
        }
        queue.setdefault("deferred_lossy_items", []).append(deferred_entry)
        queue["updated_at"] = _now()
        _save_json(_queue_path(out_dir), queue)
        return _emit_error(
            f"改版方案命中无损红线 {lossy_hits}，已拦截至 deferred_lossy_items",
            code="lossy_revision_blocked",
            exit_code=2,
        )

    items = queue.setdefault("items", [])
    max_exp = int(queue.get("max_experiments", 24))
    if len(items) >= max_exp:
        return _emit_error(
            f"已达全局实验预算上限 max_experiments={max_exp}，拒绝改版重入队",
            code="budget_exhausted",
            exit_code=2,
        )

    seq = int(queue.get("next_seq", len(items) + 1))
    next_rev = cur_rev + 1
    new_id = _unique_item_id(queue, f"{item['root_id']}-r{next_rev + 1}")
    new_item: dict[str, Any] = {
        "seq": seq,
        "item_id": new_id,
        "root_id": item["root_id"],
        "parent_id": item["item_id"],
        "revision": next_rev,
        "delta_from_prev": args.delta_from_prev.strip(),
        "expert_role": item["expert_role"],
        "title": new_title,
        "proposal": new_proposal,
        "category": item.get("category", ""),
        "file_line": item.get("file_line", ""),
        "change_scope": list(item.get("change_scope") or []),
        "expected_gain_pct": _parse_expected_gain(args.expected_gain_pct) if args.expected_gain_pct is not None else item.get("expected_gain_pct"),
        "edit_layer": int(item.get("edit_layer", EXPERT_DEFAULT_LAYER[item["expert_role"]])),
        "tier_required": "full",
        "enqueued_at": _now(),
        "status": "queued",
        "lossy_override": bool(lossy_hits and queue.get("allow_lossy", False)),
        "exec_result": None,
        "hard_gate": None,
        "review_decision": None,
    }
    item["status"] = "revised"
    item["review_decision"] = {
        "decision": "revise",
        "expert_role": args.expert,
        "rationale": args.rationale or "",
        "delta_from_prev": args.delta_from_prev.strip(),
        "child_item_id": new_id,
        "reviewed_at": _now(),
    }
    items.append(new_item)
    queue["next_seq"] = seq + 1
    queue["updated_at"] = _now()
    _save_json(_queue_path(out_dir), queue)
    print(json.dumps({
        "ok": True,
        "item_id": item["item_id"],
        "status": "revised",
        "enqueued_revision_id": new_id,
        "revision": next_rev,
        "counts": _counts(queue),
    }, ensure_ascii=False, indent=2))
    return 0


def cmd_next_action(args: argparse.Namespace) -> int:
    out_dir = os.path.abspath(args.out_dir)
    try:
        queue = _load_queue_or_fail(out_dir)
    except (FileNotFoundError, ValueError) as exc:
        return _emit_error(str(exc), code="queue_missing", exit_code=1)

    items = [it for it in (queue.get("items") or []) if isinstance(it, dict)]
    scouts_rem = _active_scouts_remaining(queue)
    running = [it for it in items if it.get("status") == "running"]
    queued = sorted([it for it in items if it.get("status") == "queued"], key=lambda x: (int(x.get("seq", 0)), str(x.get("item_id", ""))))
    awaiting_gate = [it["item_id"] for it in items if it.get("status") == "awaiting_hard_gate"]
    in_review = [
        {
            "item_id": it["item_id"],
            "expert_role": it.get("expert_role"),
            "allow_accept": bool((it.get("hard_gate") or {}).get("allow_accept")),
        }
        for it in items
        if it.get("status") == "in_review"
    ]
    budget_rem = max(0, int(queue.get("max_experiments", 24)) - len(items))
    drain_ready = (
        len(scouts_rem) == 0
        and len(queued) == 0
        and len(running) == 0
        and len(awaiting_gate) == 0
        and len(in_review) == 0
    )
    print(json.dumps({
        "ok": True,
        "drain_ready": drain_ready,
        "budget_exhausted": budget_rem == 0,
        "budget_remaining": budget_rem,
        "can_claim_next": len(running) == 0 and len(queued) > 0,
        "next_claim_id": queued[0]["item_id"] if (len(running) == 0 and queued) else None,
        "running_item_id": running[0]["item_id"] if running else None,
        "pending_gate_check_ids": awaiting_gate,
        "pending_review_items": in_review,
        "active_scouts_remaining": scouts_rem,
        "counts": _counts(queue),
    }, ensure_ascii=False, indent=2))
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    out_dir = os.path.abspath(args.out_dir)
    try:
        queue = _load_queue_or_fail(out_dir)
    except (FileNotFoundError, ValueError) as exc:
        return _emit_error(str(exc), code="queue_missing", exit_code=1)

    errors: list[str] = []
    items = [it for it in (queue.get("items") or []) if isinstance(it, dict)]
    max_rev = int(queue.get("max_revisions", 2))
    allow_lossy = bool(queue.get("allow_lossy", False))

    running = [it["item_id"] for it in items if it.get("status") == "running"]
    if len(running) > 1:
        errors.append(f"违反单并发约束：同时存在多个 running 项 {running}")
    if running:
        errors.append(f"存在未完结 running 项: {running}")

    awaiting = [it["item_id"] for it in items if it.get("status") == "awaiting_hard_gate"]
    if awaiting:
        errors.append(f"存在未执行独立 gate-check 的项: {awaiting}")

    in_review = [it["item_id"] for it in items if it.get("status") == "in_review"]
    if in_review:
        errors.append(f"存在未完成原专家复核的项: {in_review}")

    queued = [it["item_id"] for it in items if it.get("status") == "queued"]
    if queued:
        errors.append(f"队列未排空，仍存在 queued 项: {queued}")

    scouts_rem = _active_scouts_remaining(queue)
    if scouts_rem:
        errors.append(f"存在未标记完结的侦察专家: {scouts_rem}")

    for it in items:
        iid = it.get("item_id")
        rev = int(it.get("revision", 0))
        if rev > max_rev:
            errors.append(f"项 {iid} 改版次数 revision={rev} 超过 max_revisions={max_rev}")
        if it.get("status") == "accepted":
            hg = it.get("hard_gate")
            if not isinstance(hg, dict) or hg.get("allow_accept") is not True:
                errors.append(f"已接受项 {iid} 缺少有效 hard_gate.allow_accept=true")
            er = it.get("exec_result") or {}
            if str(er.get("tier") or "").lower() == "screen":
                errors.append(f"已接受项 {iid} 仍为快筛 tier=screen，严禁直进阶段八")
            if not allow_lossy and _match_lossy(it.get("category", ""), it.get("title", ""), it.get("proposal", "")):
                errors.append(f"已接受项 {iid} 命中无损红线（疑似越权放行有损项）")

    ok = len(errors) == 0
    payload = {"ok": ok, "errors": errors, "counts": _counts(queue)}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if ok else 1


def _build_p5b_export(queue: dict[str, Any]) -> dict[str, Any]:
    accepted = []
    for it in queue.get("items") or []:
        if not isinstance(it, dict) or it.get("status") != "accepted":
            continue
        hg = it.get("hard_gate") or {}
        er = it.get("exec_result") or {}
        if hg.get("allow_accept") is not True or str(er.get("tier") or "").lower() == "screen":
            continue
        entry: dict[str, Any] = {
            "id": it["item_id"],
            "root_id": it.get("root_id", it["item_id"]),
            "name": it.get("title") or it["item_id"],
            "expert_role": it.get("expert_role") or "npu_compute",
            "edit_layer": int(it.get("edit_layer", EXPERT_DEFAULT_LAYER.get(str(it.get("expert_role")), 2))),
            "priority_rank": int(it.get("seq", 9999)),
            "standalone_gain_pct": float(er.get("gain_pct", 0.0) or 0.0),
            "metric": str(er.get("metric") or "e2e_ms"),
            "change_scope": list(it.get("change_scope") or ([it["file_line"]] if it.get("file_line") else [])),
            "status": "pending",
        }
        if hg.get("retention_role") == "enabler":
            entry["retention_role"] = "enabler"
            if hg.get("enables_item_ids"):
                entry["enables_item_ids"] = list(hg["enables_item_ids"])
            if hg.get("compound_e2e_gain_pct") is not None:
                entry["compound_e2e_gain_pct"] = float(hg["compound_e2e_gain_pct"])
        accepted.append(entry)
    accepted.sort(key=lambda x: (int(x["edit_layer"]), -float(x["standalone_gain_pct"]), int(x["priority_rank"]), str(x["id"])))
    return {
        "schema_version": "1.0",
        "source": "opt_queue.json",
        "round": int(queue.get("round", 1)),
        "generated_at": _now(),
        "accepted_count": len(accepted),
        "items": accepted,
    }


def cmd_export_p5b(args: argparse.Namespace) -> int:
    out_dir = os.path.abspath(args.out_dir)
    try:
        queue = _load_queue_or_fail(out_dir)
    except (FileNotFoundError, ValueError) as exc:
        return _emit_error(str(exc), code="queue_missing", exit_code=1)

    export = _build_p5b_export(queue)
    out_path = os.path.abspath(args.out) if args.out else os.path.join(out_dir, "artifacts", "opt_queue_p5b_export.json")
    _save_json(out_path, export)
    print(json.dumps({"ok": True, "export_path": out_path, **export}, ensure_ascii=False, indent=2))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    out_dir = os.path.abspath(args.out_dir)
    try:
        queue = _load_queue_or_fail(out_dir)
    except (FileNotFoundError, ValueError) as exc:
        return _emit_error(str(exc), code="queue_missing", exit_code=1)
    print(json.dumps({
        "ok": True,
        "round": queue.get("round", 1),
        "max_revisions": queue.get("max_revisions", 2),
        "max_experiments": queue.get("max_experiments", 24),
        "active_scouts_remaining": _active_scouts_remaining(queue),
        "counts": _counts(queue),
    }, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="异步 FIFO 优化点队列（四权分离：Scout/Executor/Hard-Gate/Reviewer）")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="初始化 artifacts/opt_queue.json")
    p_init.add_argument("--out-dir", required=True)
    p_init.add_argument("--round", type=int, default=1)
    p_init.add_argument("--max-revisions", type=int, default=2)
    p_init.add_argument("--max-experiments", type=int, default=24)
    p_init.add_argument("--active-scouts", default=",".join(EXPERT_ORDER))
    p_init.add_argument("--allow-lossy", action="store_true")
    p_init.add_argument("--force", action="store_true")

    p_enq = sub.add_parser("enqueue", help="按 FIFO 入队优化点（自动拦截有损项）")
    p_enq.add_argument("--out-dir", required=True)
    p_enq.add_argument("--expert", choices=EXPERT_ORDER, default=None)
    p_enq.add_argument("--title", default="")
    p_enq.add_argument("--proposal", default="")
    p_enq.add_argument("--category", default="")
    p_enq.add_argument("--file-line", default="")
    p_enq.add_argument("--change-scope", default="")
    p_enq.add_argument("--expected-gain-pct", default=None)
    p_enq.add_argument("--edit-layer", type=int, default=None)
    p_enq.add_argument("--tier-required", choices=("full", "screen"), default="full")
    p_enq.add_argument("--item-id", default=None)
    p_enq.add_argument("--json-file", default=None)

    p_sd = sub.add_parser("mark-scout-done", help="标记某阶段五侦察专家已完成初始入队")
    p_sd.add_argument("--out-dir", required=True)
    p_sd.add_argument("--expert", choices=EXPERT_ORDER, required=True)
    p_sd.add_argument("--note", default="")

    p_cl = sub.add_parser("claim", help="阶段六严格单并发按 FIFO 认领队头 1 项")
    p_cl.add_argument("--out-dir", required=True)

    p_ce = sub.add_parser("complete-exec", help="阶段六上报实测结果并释放单并发槽位，流转至 awaiting_hard_gate")
    p_ce.add_argument("--out-dir", required=True)
    p_ce.add_argument("--item-id", required=True)
    p_ce.add_argument("--report-json", default=None)
    p_ce.add_argument("--gain-pct", type=float, default=None)
    p_ce.add_argument("--metric", default="e2e_ms")
    p_ce.add_argument("--tier", choices=("full", "screen"), default=None)
    p_ce.add_argument("--p6-passed", type=_parse_bool, default=None)
    p_ce.add_argument("--significant", type=_parse_bool, default=None)
    p_ce.add_argument("--status", choices=("completed", "failed", "blocked"), default="completed")
    p_ce.add_argument("--precision-cosine", type=float, default=None)
    p_ce.add_argument("--jitter-pct", type=float, default=None)
    p_ce.add_argument("--change-scope", default="")
    p_ce.add_argument("--notes", default="")

    p_gc = sub.add_parser("gate-check", help="独立一次性 Hard-Gate Verifier Worker 校验并写入 hard_gate")
    p_gc.add_argument("--out-dir", required=True)
    p_gc.add_argument("--item-id", required=True)
    p_gc.add_argument("--frozen-ok", type=_parse_bool, default=True)
    p_gc.add_argument("--precision-cosine", type=float, default=None)
    p_gc.add_argument("--precision-threshold", type=float, default=0.999)
    p_gc.add_argument("--jitter-pct", type=float, default=None)
    p_gc.add_argument("--jitter-threshold", type=float, default=5.0)
    p_gc.add_argument("--retention-role", choices=("direct_gain", "enabler"), default="direct_gain")
    p_gc.add_argument("--enables-ids", default="")
    p_gc.add_argument("--compound-gain-pct", type=float, default=None)
    p_gc.add_argument("--verifier-note", default="")

    p_rc = sub.add_parser("review-commit", help="阶段七原提出专家提交 accept/discard/revise 复核裁决")
    p_rc.add_argument("--out-dir", required=True)
    p_rc.add_argument("--item-id", required=True)
    p_rc.add_argument("--expert", choices=EXPERT_ORDER, required=True)
    p_rc.add_argument("--decision", choices=("accept", "discard", "revise"), required=True)
    p_rc.add_argument("--rationale", default="")
    p_rc.add_argument("--delta-from-prev", default="")
    p_rc.add_argument("--revised-proposal", default="")
    p_rc.add_argument("--revised-title", default="")
    p_rc.add_argument("--expected-gain-pct", default=None)

    p_na = sub.add_parser("next-action", help="返回队列排空状态与极简下一步调度指令")
    p_na.add_argument("--out-dir", required=True)

    p_au = sub.add_parser("audit", help="排空后由主 Agent 执行终局审计")
    p_au.add_argument("--out-dir", required=True)

    p_ex = sub.add_parser("export-p5b", help="导出 accepted 项供阶段八 manage_stack_p5b.py 串行叠加")
    p_ex.add_argument("--out-dir", required=True)
    p_ex.add_argument("--out", default=None)

    p_st = sub.add_parser("status", help="打印队列计数摘要")
    p_st.add_argument("--out-dir", required=True)

    args = parser.parse_args()
    handlers = {
        "init": cmd_init,
        "enqueue": cmd_enqueue,
        "mark-scout-done": cmd_mark_scout_done,
        "claim": cmd_claim,
        "complete-exec": cmd_complete_exec,
        "gate-check": cmd_gate_check,
        "review-commit": cmd_review_commit,
        "next-action": cmd_next_action,
        "audit": cmd_audit,
        "export-p5b": cmd_export_p5b,
        "status": cmd_status,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
