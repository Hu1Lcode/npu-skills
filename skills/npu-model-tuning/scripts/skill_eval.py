#!/usr/bin/env python3
"""轻量 Skill Eval：对比 Knowledge On vs. Knowledge Off 配对战役净收益。

用法:
    python skill_eval.py --on on_runs.json --off off_runs.json \
        [--min-gain-delta-pct 1.0] [--max-cost-overhead-pct 25.0] \
        [--json report.json] [--markdown report.md]

输入 JSON: 数组或 {"runs": [...]}，每项包含:
    task_id (str), gain_pct (float), passed (bool),
    card_hours (float, 可选), llm_tokens (int, 可选), rounds (int, 可选)

退出码: 0=评估完成, 1=输入错误。
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from datetime import datetime, timezone


def load_runs(path: str) -> dict[str, dict]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict) and isinstance(data.get("runs"), list):
        items = data["runs"]
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError(f"{path} 必须是数组或含 runs 数组的对象")

    by_id: dict[str, dict] = {}
    for idx, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise ValueError(f"{path}[{idx}] 必须是对象")
        tid = item.get("task_id")
        if not isinstance(tid, str) or not tid.strip():
            raise ValueError(f"{path}[{idx}] 缺少有效 task_id")
        if tid in by_id:
            raise ValueError(f"{path} 存在重复 task_id: {tid}")
        if not isinstance(item.get("gain_pct"), (int, float)) or isinstance(item.get("gain_pct"), bool):
            raise ValueError(f"{path}[{idx}] gain_pct 必须是数值")
        if not isinstance(item.get("passed"), bool):
            raise ValueError(f"{path}[{idx}] passed 必须是布尔值")
        by_id[tid] = item
    return by_id


def pct_delta(new_val: float, old_val: float) -> float:
    if old_val == 0:
        return 0.0 if new_val == 0 else 100.0
    return round((new_val - old_val) / old_val * 100.0, 2)


def evaluate(on_runs: dict[str, dict], off_runs: dict[str, dict],
             min_gain_delta_pct: float = 1.0, max_cost_overhead_pct: float = 25.0) -> dict:
    common_ids = sorted(set(on_runs) & set(off_runs))
    unmatched_on = sorted(set(on_runs) - set(off_runs))
    unmatched_off = sorted(set(off_runs) - set(on_runs))

    pairs = []
    delta_gains = []
    ch_on_total = 0.0
    ch_off_total = 0.0
    tok_on_total = 0
    tok_off_total = 0
    pass_on_cnt = 0
    pass_off_cnt = 0

    for tid in common_ids:
        a = on_runs[tid]
        b = off_runs[tid]
        dg = float(a["gain_pct"]) - float(b["gain_pct"])
        ch_a = float(a.get("card_hours", 0.0) or 0.0)
        ch_b = float(b.get("card_hours", 0.0) or 0.0)
        tk_a = int(a.get("llm_tokens", 0) or 0)
        tk_b = int(b.get("llm_tokens", 0) or 0)
        pa = bool(a["passed"])
        pb = bool(b["passed"])

        delta_gains.append(dg)
        ch_on_total += ch_a
        ch_off_total += ch_b
        tok_on_total += tk_a
        tok_off_total += tk_b
        pass_on_cnt += int(pa)
        pass_off_cnt += int(pb)

        if pa and pb:
            pass_change = "kept_pass"
        elif pa and not pb:
            pass_change = "improved"
        elif not pa and pb:
            pass_change = "regressed"
        else:
            pass_change = "both_fail"

        pairs.append({
            "task_id": tid,
            "gain_on_pct": round(float(a["gain_pct"]), 3),
            "gain_off_pct": round(float(b["gain_pct"]), 3),
            "delta_gain_pct": round(dg, 3),
            "delta_card_hours": round(ch_a - ch_b, 6),
            "delta_llm_tokens": tk_a - tk_b,
            "pass_change": pass_change,
        })

    n = len(common_ids)
    mean_dg = round(statistics.fmean(delta_gains), 3) if n else 0.0
    median_dg = round(statistics.median(delta_gains), 3) if n else 0.0
    pass_rate_on = round(pass_on_cnt / n, 4) if n else 0.0
    pass_rate_off = round(pass_off_cnt / n, 4) if n else 0.0
    ch_delta_pct = pct_delta(ch_on_total, ch_off_total) if n else 0.0
    tok_delta_pct = pct_delta(float(tok_on_total), float(tok_off_total)) if n else 0.0

    pareto_improved = (
        n >= 2
        and pass_rate_on >= pass_rate_off
        and mean_dg >= 0.0
        and (ch_on_total <= ch_off_total or mean_dg >= min_gain_delta_pct)
    )

    if n < 2:
        verdict = "insufficient_data"
        reason = f"配对任务数不足（{n} < 2），无法判定经验库净收益"
    elif (
        pass_rate_on < pass_rate_off
        or mean_dg <= -min_gain_delta_pct
        or (mean_dg < min_gain_delta_pct and ch_delta_pct > max_cost_overhead_pct)
    ):
        verdict = "harmful"
        reason = (
            f"知识开启后出现退化（pass_rate {pass_rate_off}->{pass_rate_on}, "
            f"mean_delta_gain={mean_dg}%, card_hours_delta={ch_delta_pct}%）"
        )
    elif pass_rate_on >= pass_rate_off and (mean_dg >= min_gain_delta_pct or (mean_dg >= 0.0 and ch_delta_pct <= -10.0)):
        verdict = "beneficial"
        reason = (
            f"知识开启带来可验证净收益（mean_delta_gain={mean_dg}%, "
            f"card_hours_delta={ch_delta_pct}%, pareto={pareto_improved}）"
        )
    else:
        verdict = "neutral"
        reason = f"知识开启净收益不显著（mean_delta_gain={mean_dg}%, card_hours_delta={ch_delta_pct}%）"

    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "paired_count": n,
        "unmatched_on": unmatched_on,
        "unmatched_off": unmatched_off,
        "mean_delta_gain_pct": mean_dg,
        "median_delta_gain_pct": median_dg,
        "pass_rate_on": pass_rate_on,
        "pass_rate_off": pass_rate_off,
        "total_card_hours_on": round(ch_on_total, 6),
        "total_card_hours_off": round(ch_off_total, 6),
        "card_hours_delta_pct": ch_delta_pct,
        "total_llm_tokens_on": tok_on_total,
        "total_llm_tokens_off": tok_off_total,
        "llm_tokens_delta_pct": tok_delta_pct,
        "pareto_improved": pareto_improved,
        "verdict": verdict,
        "reason": reason,
        "pairs": pairs,
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# Skill Eval 配对对照报告（Knowledge On vs. Off）",
        "",
        f"- 判定结论：`{report['verdict']}`（`pareto_improved={report['pareto_improved']}`）",
        f"- 说明：{report['reason']}",
        f"- 配对任务数：`{report['paired_count']}`",
        f"- 平均/中位收益差：`{report['mean_delta_gain_pct']}%` / `{report['median_delta_gain_pct']}%`",
        f"- 质量门禁通过率：`{report['pass_rate_off']}` → `{report['pass_rate_on']}`",
        f"- 总 NPU 卡时：`{report['total_card_hours_off']}` → `{report['total_card_hours_on']}`（`{report['card_hours_delta_pct']}%`）",
        f"- 总 LLM Tokens：`{report['total_llm_tokens_off']}` → `{report['total_llm_tokens_on']}`（`{report['llm_tokens_delta_pct']}%`）",
        "",
        "| task_id | gain_off (%) | gain_on (%) | delta (%) | delta_card_h | pass_change |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for p in report["pairs"]:
        lines.append(
            f"| `{p['task_id']}` | {p['gain_off_pct']} | {p['gain_on_pct']} | "
            f"{p['delta_gain_pct']} | {p['delta_card_hours']} | {p['pass_change']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Knowledge On vs. Off 配对对照评估器")
    parser.add_argument("--on", dest="on_file", required=True, help="Knowledge On 运行结果 JSON")
    parser.add_argument("--off", dest="off_file", required=True, help="Knowledge Off 运行结果 JSON")
    parser.add_argument("--min-gain-delta-pct", type=float, default=1.0)
    parser.add_argument("--max-cost-overhead-pct", type=float, default=25.0)
    parser.add_argument("--json", default=None)
    parser.add_argument("--markdown", default=None)
    args = parser.parse_args()

    try:
        on_runs = load_runs(args.on_file)
        off_runs = load_runs(args.off_file)
        report = evaluate(on_runs, off_runs, args.min_gain_delta_pct, args.max_cost_overhead_pct)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    if args.markdown:
        os.makedirs(os.path.dirname(os.path.abspath(args.markdown)), exist_ok=True)
        with open(args.markdown, "w", encoding="utf-8") as handle:
            handle.write(render_markdown(report))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
