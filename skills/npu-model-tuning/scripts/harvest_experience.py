#!/usr/bin/env python3
"""统一调用流程 R5：执行后经验回收（复盘 → 去重 → 沉淀 Scheme A 经验库）。

读取 `<out_dir>/agent/experience_candidates.json`（顶层数组；本次没有可回收
经验时必须显式写 `[]`），逐条校验后写入经验库，并生成
`<out_dir>/agent/experience_harvest.json` 记录 added / updated / skipped。

候选条目字段：
  category        roofline_profiling | optimization | env_setup（兼容旧别名 code | device）
  title           标题（必填，add 时）
  symptom         现象/触发条件（必填，add 时）
  action          可复用做法（必填，add 时）
  confidence      verified | observed | hypothesis（默认 observed）
  expert_scope    common | cpu_host | npu_compute | comm_parallel | memory_graph | orchestrator（optimization 必填或自动推断）
  expert_role     与 expert_scope 同义（向后兼容）
  tags            string[] 或逗号分隔字符串
  applies_to      {model_types, frameworks, hardware, software}
  evidence        object，实测证据（verified 必填）
  source_run      来源运行标识（verified 必填）
  caveats         string[]
  error_patterns  string[]
  update_id       已有经验 id；提供时执行 update 而非 add
  result          success | failed | inconclusive | not_applicable（update 时可选）
  note            更新说明（update 时可选）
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

PREFIXES = dict(exp.CATEGORY_PREFIXES)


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
    category = exp.canonical_category(candidate.get("category"), entry=candidate)
    today = date.today().isoformat()
    applies = dict(candidate.get("applies_to") or {}) if isinstance(candidate.get("applies_to"), dict) else {}
    for key in ("model_types", "frameworks", "hardware", "soc_versions", "cann_versions", "torch_npu_versions", "modes"):
        if key not in applies and candidate.get(key) is not None:
            applies[key] = candidate[key]
    if "software" not in applies and candidate.get("software") is not None:
        applies["software"] = candidate.get("software")
    software = applies.get("software")
    if isinstance(software, str) and software.strip():
        software = {"summary": software.strip()}

    polarity = candidate.get("polarity")
    if not polarity:
        polarity = "anti_pattern" if candidate.get("kind") == "anti_pattern" else "positive"

    applies_norm = {
        "model_types": as_list(applies.get("model_types")) or ["any"],
        "frameworks": as_list(applies.get("frameworks")) or ["any"],
        "hardware": as_list(applies.get("hardware")),
        "software": software if isinstance(software, dict) else {},
    }
    for opt_key in ("soc_versions", "cann_versions", "torch_npu_versions", "modes"):
        vals = as_list(applies.get(opt_key))
        if vals:
            applies_norm[opt_key] = vals

    entry = {
        "id": f"{PREFIXES[category]}-{today.replace('-', '')}-{uuid.uuid4().hex[:6]}",
        "category": category,
        "title": str(candidate.get("title", "")).strip(),
        "symptom": str(candidate.get("symptom", "")).strip(),
        "action": str(candidate.get("action", "")).strip(),
        "evidence": candidate.get("evidence") or {},
        "confidence": candidate.get("confidence", "observed"),
        "tags": as_list(candidate.get("tags")),
        "polarity": polarity,
        "applies_to": applies_norm,
        "caveats": as_list(candidate.get("caveats")),
        "source_run": exp.sanitize_source_run(candidate.get("source_run") or ""),
        "created_at": today,
        "last_verified": today,
        "usage": {"applied": 0, "success": 0, "failed": 0},
    }
    error_patterns = as_list(candidate.get("error_patterns"))
    if error_patterns:
        entry["error_patterns"] = error_patterns
    if candidate.get("failure_boundary"):
        entry["failure_boundary"] = str(candidate["failure_boundary"]).strip()
    if candidate.get("supersedes"):
        entry["supersedes"] = as_list(candidate.get("supersedes"))
    for key in ("sub_category", "expert_scope", "expert_role", "edit_layer", "precision_impact"):
        if candidate.get(key) is not None:
            entry[key] = candidate.get(key)
    if candidate.get("sop_phases") is not None:
        entry["sop_phases"] = as_list(candidate.get("sop_phases"))
    return exp.infer_taxonomy_fields(entry)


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
    if entry.get("polarity") not in ("positive", "anti_pattern"):
        return f"非法 polarity: {entry.get('polarity')!r}"
    if entry.get("polarity") == "anti_pattern" and not str(entry.get("failure_boundary") or "").strip():
        return "anti_pattern 必须填写 failure_boundary（说明失效前提与可能反转的组合条件）"
    serialized_entry = json.dumps(entry, ensure_ascii=False)
    if exp.has_secret_pattern(serialized_entry):
        return "候选包含疑似密钥/token，已拒绝入库"
    if exp.has_private_path(serialized_entry):
        return "候选包含私有绝对路径（/mnt/、/home/、/root/、C:\\Users\\），请脱敏后重试"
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
    if result == "not_applicable":
        return target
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
    if candidate.get("failure_boundary"):
        target["failure_boundary"] = str(candidate["failure_boundary"]).strip()
    if candidate.get("supersedes"):
        existing_sup = list(target.get("supersedes") or [])
        for sid in as_list(candidate.get("supersedes")):
            if sid not in existing_sup:
                existing_sup.append(sid)
        target["supersedes"] = existing_sup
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
    exp.infer_taxonomy_fields(target)
    category = target["category"]
    scope = target.get("expert_scope") if category == "optimization" else None
    bucket_entries = [
        entry for entry in entries
        if entry.get("category") == category and (scope is None or entry.get("expert_scope") == scope)
    ]
    exp.rewrite_bucket(store, category, bucket_entries, expert_scope=scope)
    return target


def _safe_load_json(path):
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def _load_recalled_entries(out_dir):
    """合并 cumulative experience_recall_history.json 与当前 experience_recall.json，避免 P3/P4 覆写丢弃早期召回。"""
    merged = []
    seen = set()
    for fname in ("experience_recall_history.json", "experience_recall.json"):
        data = _safe_load_json(os.path.join(out_dir, "agent", fname))
        if not isinstance(data, list):
            continue
        for rec in data:
            if isinstance(rec, dict) and rec.get("id"):
                rid = str(rec["id"])
                if rid not in seen:
                    seen.add(rid)
                    merged.append(rec)
    return merged


def _extract_env_versions(env_info):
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


def generate_draft(out_dir, draft_path):
    """从本次运行产物确定性生成 R5 经验候选草稿（含召回回写桩、正向与反模式草稿）。"""
    run_id = f"run:{os.path.basename(out_dir.rstrip(os.sep)) or 'session'}"
    recall = _load_recalled_entries(out_dir)
    env_info = _safe_load_json(os.path.join(out_dir, "artifacts", "env_info.json")) or {}
    model_info = _safe_load_json(os.path.join(out_dir, "artifacts", "model_info.json")) or {}
    reports_obj = _safe_load_json(os.path.join(out_dir, "artifacts", "experiment_reports.json")) or {}
    review_obj = _safe_load_json(os.path.join(out_dir, "artifacts", "experiment_review.json")) or {}
    analysis_obj = _safe_load_json(os.path.join(out_dir, "artifacts", "optimization_analysis.json")) or {}

    e_soc, e_cann, e_tn = _extract_env_versions(env_info)
    applies = {
        "model_types": [model_info["model_type"]] if model_info.get("model_type") not in (None, "", "unknown") else ["any"],
        "frameworks": [model_info["framework"]] if model_info.get("framework") not in (None, "", "unknown") else ["any"],
        "hardware": [e_soc] if e_soc else [],
        "software": {},
    }
    if e_soc:
        applies["soc_versions"] = [e_soc]
    if e_cann:
        applies["cann_versions"] = [e_cann]
    if e_tn:
        applies["torch_npu_versions"] = [e_tn]
    mode_val = review_obj.get("mode") or reports_obj.get("mode") or analysis_obj.get("mode")
    if mode_val in ("inference", "training"):
        applies["modes"] = [mode_val]

    draft = []
    recall_stubs = 0
    for rec in recall:
        if isinstance(rec, dict) and rec.get("id"):
            draft.append({
                "update_id": rec["id"],
                "category": rec.get("category", "optimization"),
                "result": "not_applicable",
                "note": f"TODO: 复核本次是否采用 {rec.get('title', '')}（改为 success/failed/inconclusive/not_applicable）",
            })
            recall_stubs += 1

    reports_by_id = {
        r.get("id"): r for r in (reports_obj.get("reports") or [])
        if isinstance(r, dict) and r.get("id")
    }
    items_by_id = {
        it.get("id"): it for it in (analysis_obj.get("items") or [])
        if isinstance(it, dict) and it.get("id")
    }
    pos_cnt = 0
    anti_cnt = 0
    skipped_no_e2e = 0
    for rev in (review_obj.get("reviews") or []):
        if not isinstance(rev, dict) or not rev.get("id"):
            continue
        rid = rev["id"]
        verdict = rev.get("verdict")
        # Current-scene no-E2E-gain or screen-only items must NEVER be hardcoded as global anti_patterns:
        # they may still yield gain on other models/shapes/stages and must be tested empirically.
        if verdict in ("inconclusive", "promote_to_full") or rev.get("next_action") == "drop_no_e2e_gain":
            if verdict == "inconclusive" or rev.get("next_action") == "drop_no_e2e_gain":
                skipped_no_e2e += 1
            continue
        rep = reports_by_id.get(rid) or {}
        item = items_by_id.get(rid) or {}
        perf = rep.get("performance") if isinstance(rep.get("performance"), dict) else {}
        role_val = rep.get("expert_role") or item.get("expert_role")
        if verdict == "accept":
            draft.append({
                "category": "optimization",
                "title": f"{item.get('name') or rev.get('name') or rid}（实测 {perf.get('gain_pct', '?')}%）",
                "symptom": f"TODO: 补充触发条件（阶段 {item.get('stage', '-')} / 组件 {item.get('component', '-')}）",
                "action": str(rep.get("change_summary") or item.get("name") or ""),
                "confidence": "verified",
                "polarity": "positive",
                "expert_scope": role_val,
                "expert_role": role_val,
                "edit_layer": rep.get("edit_layer") if rep.get("edit_layer") is not None else item.get("edit_layer"),
                "applies_to": applies,
                "evidence": {
                    "source": run_id,
                    "gain_pct": perf.get("gain_pct"),
                    "metric": perf.get("metric"),
                },
                "source_run": run_id,
            })
            pos_cnt += 1
        elif verdict in ("rollback", "replan"):
            cp = rev.get("compound_replan") if isinstance(rev.get("compound_replan"), dict) else {}
            draft.append({
                "category": "optimization",
                "title": f"[反模式] {item.get('name') or rev.get('name') or rid}",
                "symptom": str(rev.get("reason") or rep.get("failure_reason") or "单变量实验退化/阻塞"),
                "action": f"避免在未满足前置条件时单独启用；建议：{cp.get('suggested_pairing') or '先排查耦合或跳过'}",
                "confidence": "verified" if perf.get("gain_pct") is not None else "observed",
                "polarity": "anti_pattern",
                "failure_boundary": cp.get("suggested_pairing") or "TODO: 明确失效前提及可能反转结果的组合条件",
                "expert_scope": role_val,
                "expert_role": role_val,
                "edit_layer": rep.get("edit_layer") if rep.get("edit_layer") is not None else item.get("edit_layer"),
                "applies_to": applies,
                "evidence": {"source": run_id, "verdict": verdict, "gain_pct": perf.get("gain_pct")},
                "source_run": run_id,
            })
            anti_cnt += 1

    atomic_write_json(draft_path, draft)
    summary = {
        "ok": True,
        "draft_path": draft_path,
        "total_drafts": len(draft),
        "recall_stubs": recall_stubs,
        "positive_drafts": pos_cnt,
        "anti_pattern_drafts": anti_cnt,
        "skipped_no_e2e_gain": skipped_no_e2e,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description="统一调用流程 R5：执行后经验回收与沉淀")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--candidates", default=None,
                        help="候选文件；缺省 <out_dir>/agent/experience_candidates.json")
    parser.add_argument("--store", default=None,
                        help="经验库目录；缺省使用 NPU_TUNE_EXPERIENCE_DIR 或内置库")
    parser.add_argument("--draft", action="store_true",
                        help="从本次运行产物自动生成 experience_candidates.draft.json 草稿")
    args = parser.parse_args()
    if args.draft:
        out_d = os.path.abspath(args.out_dir)
        draft_p = os.path.abspath(args.candidates or os.path.join(out_d, "agent", "experience_candidates.draft.json"))
        return generate_draft(out_d, draft_p)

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
                    "expert_scope": target.get("expert_scope") or "orchestrator",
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
                    "expert_scope": entry.get("expert_scope") or "orchestrator",
                    "title": entry["title"],
                })
                print(f"[harvest] added {entry['id']} ({entry['title']})")
        except DuplicateError as exc:
            report["skipped"].append({"index": index, "title": title, "reason": str(exc)})
            print(f"[harvest] skipped #{index}: {exc}", file=sys.stderr)
        except (OSError, ValueError) as exc:
            report["skipped"].append({"index": index, "title": title, "reason": str(exc)})
            print(f"[harvest] skipped #{index}: {exc}", file=sys.stderr)

    recall_data = _load_recalled_entries(out_dir)
    if recall_data:
        recalled_ids = [str(r["id"]) for r in recall_data if isinstance(r, dict) and r.get("id")]
        seen_update_ids = {
            str(c.get("update_id")).strip()
            for c in candidates
            if isinstance(c, dict) and c.get("update_id")
        }
        not_app_ids = [
            str(c.get("update_id")).strip()
            for c in candidates
            if isinstance(c, dict) and c.get("update_id") and c.get("result") == "not_applicable"
        ]
        accounted = [rid for rid in recalled_ids if rid in seen_update_ids]
        unaccounted = [rid for rid in recalled_ids if rid not in seen_update_ids]
        report["recall_feedback"] = {
            "recalled_count": len(recalled_ids),
            "accounted_ids": accounted,
            "unaccounted_ids": unaccounted,
            "not_applicable_ids": not_app_ids,
        }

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
