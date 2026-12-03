#!/usr/bin/env python3
"""统一调用流程 R5：执行后经验回收（复盘 → 去重 → 沉淀经验库）。

读取 `<out_dir>/agent/experience_candidates.json`（顶层数组；本次没有可回收
经验时必须显式写 `[]`），逐条校验后写入经验库，并生成
`<out_dir>/agent/experience_harvest.json` 记录 added / updated / skipped。

候选条目字段：
  category        optimization | device | code（必填）
  title           标题（必填，add 时）
  symptom         现象/触发条件（必填，add 时）
  action          可复用做法（必填，add 时）
  confidence      verified | observed | hypothesis（默认 observed）
  tags            string[] 或逗号分隔字符串
  applies_to      {model_types, frameworks, hardware, software}
  evidence        object，实测证据（verified 必填）
  source_run      来源运行标识（verified 必填）
  caveats         string[]
  error_patterns  string[]
  update_id       已有经验 id；提供时执行 update 而非 add
  result          success | failed | inconclusive（update 时可选）
  note            更新说明（update 时可选）

规则：
- 与已有经验标题相同或正文相似度 >= 0.82 时拒绝新增，必须改用 `update_id`；
- `verified` 条目必须提供 `source_run`（或 evidence.source）与非空 `evidence`；
- 无候选时 status=no_update；全部候选被拒时 status=rejected 且退出码 3。

用法:
    python harvest_experience.py --out-dir <out_dir>
    python harvest_experience.py --out-dir <out_dir> --store /path/to/experience
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from datetime import date, datetime, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import experience as exp  # noqa: E402

PREFIXES = {"optimization": "opt", "device": "dev", "code": "code"}


class DuplicateError(ValueError):
    """候选与已有经验重复，拒绝新增。"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write_json(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temp_path = f"{path}.tmp"
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temp_path, path)


def as_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value)]


def build_entry(candidate):
    category = exp.canonical_category(candidate.get("category"))
    today = date.today().isoformat()
    applies = candidate.get("applies_to") or {}
    if not isinstance(applies, dict):
        applies = {}
    software = applies.get("software")
    entry = {
        "id": f"{PREFIXES[category]}-{today.replace('-', '')}-{uuid.uuid4().hex[:6]}",
        "category": category,
        "title": str(candidate.get("title", "")).strip(),
        "symptom": str(candidate.get("symptom", "")).strip(),
        "action": str(candidate.get("action", "")).strip(),
        "evidence": candidate.get("evidence") or {},
        "confidence": candidate.get("confidence", "observed"),
        "tags": as_list(candidate.get("tags")),
        "applies_to": {
            "model_types": as_list(applies.get("model_types")) or ["any"],
            "frameworks": as_list(applies.get("frameworks")) or ["any"],
            "hardware": as_list(applies.get("hardware")),
            "software": software if isinstance(software, dict) else {},
        },
        "caveats": as_list(candidate.get("caveats")),
        "source_run": str(candidate.get("source_run") or ""),
        "created_at": today,
        "last_verified": today,
        "usage": {"applied": 0, "success": 0, "failed": 0},
    }
    error_patterns = as_list(candidate.get("error_patterns"))
    if error_patterns:
        entry["error_patterns"] = error_patterns
    return entry


def validate_add_candidate(candidate, store):
    if not isinstance(candidate, dict):
        return "候选必须是 JSON 对象"
    for field in ("category", "title", "symptom", "action"):
        if not str(candidate.get(field, "")).strip():
            return f"缺少 {field}"
    confidence = candidate.get("confidence", "observed")
    if confidence not in exp.CONFIDENCES:
        return f"非法 confidence: {confidence!r}（允许 {list(exp.CONFIDENCES)}）"
    entry = build_entry(candidate)
    errors = exp.verified_errors(entry)
    if errors:
        return "；".join(errors)
    duplicates = exp.find_duplicates(store, entry["category"], entry)
    if duplicates:
        detail = "，".join(f"{item['id']}({item['title']})" for item in duplicates[:3])
        raise DuplicateError(f"与已有经验重复：{detail}；请改用 update_id 更新")
    return ""


def apply_update(store, candidate):
    entry_id = str(candidate.get("update_id", "")).strip()
    entries = exp.load_entries(store)
    target = next((entry for entry in entries if entry.get("id") == entry_id), None)
    if target is None:
        raise ValueError(f"update_id 不存在: {entry_id}")
    result = candidate.get("result")
    if result:
        if result not in ("success", "failed", "inconclusive"):
            raise ValueError(f"非法 result: {result!r}")
        usage = target.setdefault("usage", {"applied": 0, "success": 0, "failed": 0})
        usage["applied"] = int(usage.get("applied", 0)) + 1
        if result == "success":
            usage["success"] = int(usage.get("success", 0)) + 1
            target["last_verified"] = date.today().isoformat()
            if target.get("confidence") == "hypothesis":
                target["confidence"] = "observed"
        elif result == "failed":
            usage["failed"] = int(usage.get("failed", 0)) + 1
    note = candidate.get("note")
    if note:
        target.setdefault("notes", []).append(str(note))
    evidence = candidate.get("evidence")
    if evidence:
        target.setdefault("evidence", {})
        if isinstance(target["evidence"], dict):
            target["evidence"].setdefault("updates", []).append(evidence)
        else:
            target["evidence"] = {"detail": target["evidence"], "updates": [evidence]}
    confidence = candidate.get("confidence")
    if confidence:
        if confidence not in exp.CONFIDENCES:
            raise ValueError(f"非法 confidence: {confidence!r}")
        target["confidence"] = confidence
    errors = exp.verified_errors(target)
    if errors:
        raise ValueError("；".join(errors))
    category = target.get("category")
    exp.rewrite_category(store, category, [entry for entry in entries if entry.get("category") == category])
    return target


def main():
    parser = argparse.ArgumentParser(description="统一调用流程 R5：执行后经验回收与沉淀")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--candidates", default=None,
                        help="候选文件；缺省 <out_dir>/agent/experience_candidates.json")
    parser.add_argument("--store", default=None,
                        help="经验库目录；缺省使用 NPU_TUNE_EXPERIENCE_DIR 或内置库")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    candidates_path = os.path.abspath(
        args.candidates or os.path.join(out_dir, "agent", "experience_candidates.json")
    )
    store = os.path.abspath(args.store or exp.DEFAULT_STORE)
    report_path = os.path.join(out_dir, "agent", "experience_harvest.json")

    report = {
        "schema_version": 1,
        "status": "no_update",
        "out_dir": out_dir,
        "store": store,
        "candidates_path": candidates_path,
        "candidates_reviewed": 0,
        "added": [],
        "updated": [],
        "skipped": [],
        "generated_at": now(),
    }

    if not os.path.exists(candidates_path):
        print(
            f"[harvest] 缺少 {candidates_path}：先复盘本次执行；没有可回收经验时写 []，不得跳过 R5",
            file=sys.stderr,
        )
        return 2
    try:
        with open(candidates_path, "r", encoding="utf-8") as handle:
            candidates = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[harvest] 候选文件解析失败：{exc}", file=sys.stderr)
        return 2
    if not isinstance(candidates, list):
        print("[harvest] 候选文件顶层必须是数组", file=sys.stderr)
        return 2

    report["candidates_reviewed"] = len(candidates)
    for index, candidate in enumerate(candidates, 1):
        title = str(candidate.get("title", "")) if isinstance(candidate, dict) else ""
        try:
            if isinstance(candidate, dict) and candidate.get("update_id"):
                target = apply_update(store, candidate)
                report["updated"].append({
                    "id": target.get("id"),
                    "category": target.get("category"),
                    "title": target.get("title"),
                    "result": candidate.get("result", ""),
                })
                print(f"[harvest] updated {target.get('id')} ({target.get('title')})")
            else:
                reason = validate_add_candidate(candidate, store)
                if reason:
                    raise ValueError(reason)
                entry = build_entry(candidate)
                exp.append_entry(store, entry["category"], entry)
                report["added"].append({
                    "id": entry["id"],
                    "category": entry["category"],
                    "title": entry["title"],
                })
                print(f"[harvest] added {entry['id']} ({entry['title']})")
        except DuplicateError as exc:
            report["skipped"].append({"index": index, "title": title, "reason": str(exc)})
            print(f"[harvest] skipped #{index}: {exc}", file=sys.stderr)
        except (OSError, ValueError) as exc:
            report["skipped"].append({"index": index, "title": title, "reason": str(exc)})
            print(f"[harvest] skipped #{index}: {exc}", file=sys.stderr)

    if not candidates:
        report["status"] = "no_update"
    elif report["added"] or report["updated"]:
        report["status"] = "partial" if report["skipped"] else "updated"
    else:
        report["status"] = "rejected"

    atomic_write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] == "rejected":
        print("[harvest] 所有候选均未被采纳：修正候选或改用 update_id 后重跑", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
