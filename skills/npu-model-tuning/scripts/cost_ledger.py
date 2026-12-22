#!/usr/bin/env python3
"""全口径实验成本账本：记录 accepted/rejected/failed/inconclusive/overhead 的 NPU 卡时与 LLM Token。

用法:
    python cost_ledger.py record --out-dir <out_dir> --phase P5 --outcome failed \
        --npu-seconds 180 --num-cards 1 --llm-input-tokens 12000 --llm-output-tokens 1500 \
        --opt-id OA-01 --note "OOM on long sequence"
    python cost_ledger.py summary --out-dir <out_dir> [--json out.json]

退出码: 0=成功, 1=输入错误或账本缺失/损坏。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

OUTCOMES = ("accepted", "rejected", "failed", "inconclusive", "overhead")
WASTED_OUTCOMES = {"rejected", "failed", "inconclusive"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ledger_path(out_dir: str) -> str:
    return os.path.join(out_dir, "artifacts", "cost_ledger.json")


def load_ledger(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError("cost_ledger.json 必须是含 entries 数组的对象")
    return data


def save_ledger(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(tmp, path)


def cmd_record(args) -> int:
    if args.npu_seconds < 0:
        print("[cost_ledger] ERROR: --npu-seconds 不能为负数", file=sys.stderr)
        return 1
    if args.num_cards < 0 or args.llm_input_tokens < 0 or args.llm_output_tokens < 0:
        print("[cost_ledger] ERROR: 卡数与 token 数不能为负数", file=sys.stderr)
        return 1

    path = ledger_path(args.out_dir)
    if os.path.exists(path):
        try:
            payload = load_ledger(path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(f"[cost_ledger] ERROR: 无法读取现有账本: {exc}", file=sys.stderr)
            return 1
    else:
        payload = {"schema_version": 1, "entries": []}

    card_hours = round(float(args.npu_seconds) * int(args.num_cards) / 3600.0, 6)
    entry = {
        "at": now(),
        "phase": args.phase,
        "opt_id": args.opt_id or "",
        "outcome": args.outcome,
        "npu_seconds": float(args.npu_seconds),
        "num_cards": int(args.num_cards),
        "card_hours": card_hours,
        "llm_input_tokens": int(args.llm_input_tokens),
        "llm_output_tokens": int(args.llm_output_tokens),
        "llm_tokens": int(args.llm_input_tokens) + int(args.llm_output_tokens),
        "note": args.note or "",
    }
    payload["entries"].append(entry)
    save_ledger(path, payload)
    print(json.dumps({"ok": True, "path": os.path.abspath(path), "entry": entry}, ensure_ascii=False, indent=2))
    return 0


def summarize(entries: list[dict]) -> dict:
    total_ch = 0.0
    accepted_ch = 0.0
    wasted_ch = 0.0
    overhead_ch = 0.0
    total_in = 0
    total_out = 0
    by_outcome: dict[str, dict] = {}
    by_phase: dict[str, dict] = {}

    for e in entries:
        ch = float(e.get("card_hours", 0.0) or 0.0)
        ti = int(e.get("llm_input_tokens", 0) or 0)
        to = int(e.get("llm_output_tokens", 0) or 0)
        tok = int(e.get("llm_tokens", ti + to) or 0)
        outcome = str(e.get("outcome", "unknown"))
        phase = str(e.get("phase", "unknown"))

        total_ch += ch
        total_in += ti
        total_out += to
        if outcome == "accepted":
            accepted_ch += ch
        elif outcome in WASTED_OUTCOMES:
            wasted_ch += ch
        elif outcome == "overhead":
            overhead_ch += ch

        bo = by_outcome.setdefault(outcome, {"count": 0, "card_hours": 0.0, "llm_tokens": 0})
        bo["count"] += 1
        bo["card_hours"] += ch
        bo["llm_tokens"] += tok

        bp = by_phase.setdefault(phase, {"count": 0, "card_hours": 0.0, "llm_tokens": 0})
        bp["count"] += 1
        bp["card_hours"] += ch
        bp["llm_tokens"] += tok

    for bucket in (by_outcome, by_phase):
        for stats in bucket.values():
            stats["card_hours"] = round(stats["card_hours"], 6)

    total_ch_r = round(total_ch, 6)
    wasted_pct = round(wasted_ch / total_ch * 100.0, 2) if total_ch > 0 else 0.0
    return {
        "schema_version": 1,
        "entry_count": len(entries),
        "total_card_hours": total_ch_r,
        "accepted_card_hours": round(accepted_ch, 6),
        "wasted_card_hours": round(wasted_ch, 6),
        "overhead_card_hours": round(overhead_ch, 6),
        "wasted_card_hours_pct": wasted_pct,
        "total_llm_input_tokens": total_in,
        "total_llm_output_tokens": total_out,
        "total_llm_tokens": total_in + total_out,
        "by_outcome": by_outcome,
        "by_phase": by_phase,
    }


def cmd_summary(args) -> int:
    path = ledger_path(args.out_dir)
    if not os.path.exists(path):
        print(f"[cost_ledger] ERROR: 缺少账本文件: {path}", file=sys.stderr)
        return 1
    try:
        payload = load_ledger(path)
        result = summarize(payload["entries"])
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"[cost_ledger] ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="全口径实验成本账本（NPU 卡时与 LLM Token）")
    sub = parser.add_subparsers(dest="command", required=True)

    rec = sub.add_parser("record", help="追加一条实验/阶段成本记录")
    rec.add_argument("--out-dir", required=True)
    rec.add_argument("--phase", required=True)
    rec.add_argument("--outcome", choices=OUTCOMES, required=True)
    rec.add_argument("--npu-seconds", type=float, required=True)
    rec.add_argument("--num-cards", type=int, default=1)
    rec.add_argument("--llm-input-tokens", type=int, default=0)
    rec.add_argument("--llm-output-tokens", type=int, default=0)
    rec.add_argument("--opt-id", default="")
    rec.add_argument("--note", default="")

    summ = sub.add_parser("summary", help="汇总全口径成本")
    summ.add_argument("--out-dir", required=True)
    summ.add_argument("--json", default=None)

    args = parser.parse_args()
    return cmd_record(args) if args.command == "record" else cmd_summary(args)


if __name__ == "__main__":
    sys.exit(main())
