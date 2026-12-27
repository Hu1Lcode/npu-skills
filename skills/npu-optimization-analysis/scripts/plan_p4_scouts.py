#!/usr/bin/env python3
"""P4 4-Expert 并发只读侦察规划器与组件覆盖矩阵合并器。

将 4 个无损领域专家（cpu_host / npu_compute / comm_parallel / memory_graph）
前移至 P4 阶段作为只读侦察员，按“组件 × 4-Expert”矩阵并行深扫：
  - `plan`  : 生成 `<out_dir>/artifacts/p4_scouts/scout_plan.{json,md}`
  - `merge` : 校验组件覆盖矩阵、无损门禁、双轨立项阈值、跨轮去重与高潜耦合派生，
              合并生成 `<out_dir>/artifacts/optimization_analysis.json`（可选 `--write-md`）

硬上限：每轮调用 `round` 严格限制在 `1..3`（最多跑 3 轮）。
仅使用 Python 标准库。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from typing import Any

MAX_ALLOWED_ROUNDS = 3
_DEFAULT_EXPERT_RULES_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "npu-model-tuning",
    "assets",
    "expert_rules.json",
)
EXPERT_ORDER = ("cpu_host", "npu_compute", "comm_parallel", "memory_graph")

EXPERT_SCOUT_SPECS: dict[str, dict[str, Any]] = {
    "cpu_host": {
        "display_name": "CPU/Host 调度侦察专家",
        "edit_layer": 1,
        "precision_gate": "lossless",
        "focus": "冗余计算、串行改并行、无损静态缓存、隐式 Host-Device 同步 (.item/.cpu/nonzero/unique)、DataLoader/前后处理、Free 气泡",
    },
    "npu_compute": {
        "display_name": "NPU 计算侦察专家",
        "edit_layer": 2,
        "precision_gate": "op_approx",
        "focus": "逐组件扫描未融合算子 (RMSNorm/RoPE/SwiGLU/Attention)、FP16 FRACTAL_NZ 预转、16/32 对齐、TransData/Cast/Transpose/AICPU 长尾族、HBM 往返与 npu_prefetch",
    },
    "comm_parallel": {
        "display_name": "通信与并行侦察专家",
        "edit_layer": 3,
        "precision_gate": "lossless",
        "focus": "多卡 TP/FSDP/SP 通信计算重叠、HCCL/HCCS 拓扑参数、冗余 AllGather/AllReduce、不改变启动拓扑的无损通信消除",
    },
    "memory_graph": {
        "display_name": "显存与静态图侦察专家",
        "edit_layer": 4,
        "precision_gate": "lossless",
        "focus": "组件常驻与跨请求 Hook、冗余 offload/staging、PYTORCH_NPU_ALLOC_CONF 策略、ACLGraph/torch.compile(npugraph_ex) 静态图捕获、选择性重计算与 VAE Tiling/Slicing",
    },
}

_FALLBACK_LOSSY_CATEGORIES = {
    "quantization", "quant", "w8a8", "w8a16", "w4a8", "w4a16", "fp8", "mxfp8", "fp4", "mxfp4",
    "int8", "int4", "dit_cache", "teacache", "taylorseer", "pab", "rainfusion",
    "deepcache", "fastercache", "sparse_lossy", "sparse_attention", "pruning", "token_merge",
    "distillation", "lossy",
}
_FALLBACK_LOSSY_PATTERNS = [
    ("quantization", r"(?<![A-Za-z0-9])quantiz(?:e|ed|ation)(?![A-Za-z0-9])"),
    ("quant", r"(?<![A-Za-z0-9])quant(?![A-Za-z0-9])"),
    ("w8a8", r"(?<![A-Za-z0-9])w8a8(?![A-Za-z0-9])"),
    ("fp8", r"(?<![A-Za-z0-9])(?:mx)?fp8(?![A-Za-z0-9])"),
    ("int8", r"(?<![A-Za-z0-9])int8(?![A-Za-z0-9])"),
    ("teacache", r"(?<![A-Za-z0-9])tea[_\s-]?cache(?![A-Za-z0-9])"),
    ("rainfusion", r"(?<![A-Za-z0-9])rainfusion(?![A-Za-z0-9])"),
]


def _load_shared_lossy_rules() -> tuple[set[str], list[tuple[str, re.Pattern[str]]]]:
    if os.path.isfile(_DEFAULT_EXPERT_RULES_PATH):
        try:
            with open(_DEFAULT_EXPERT_RULES_PATH, "r", encoding="utf-8") as h:
                cfg = json.load(h)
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


LOSSY_CATEGORIES, LOSSY_PATTERNS = _load_shared_lossy_rules()

CONF_RANK = {"high": 3, "medium": 2, "low": 1}
INTRUSION_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3}
EFFORT_RANK = {"low": 0, "medium": 1, "high": 2}
ALLOWED_CATEGORIES = {
    "env", "fusion", "attention_backend", "parallel", "graph",
    "quantization", "memory", "dataloader", "io", "other",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_json(path: str | None) -> Any:
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def _number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _match_lossy(item: dict[str, Any]) -> list[str]:
    hits: list[str] = []
    if str(item.get("precision_impact") or "").strip().lower() == "lossy":
        hits.append("precision_impact=lossy")
    if str(item.get("gate_tier") or "").strip().lower() == "algorithmic":
        hits.append("gate_tier=algorithmic")
    category = str(item.get("category") or "").strip().lower()
    if category in LOSSY_CATEGORIES:
        hits.append(category)
    parts = [
        str(item.get("id") or ""),
        str(item.get("name") or ""),
        str(item.get("category") or ""),
        str(item.get("stage") or ""),
        str(item.get("component") or ""),
        str(item.get("description") or ""),
        str(item.get("notes") or ""),
    ]
    for ev in item.get("evidence") or []:
        if isinstance(ev, dict):
            parts.append(str(ev.get("detail") or ""))
    text = " ".join(parts)
    for label, pat in LOSSY_PATTERNS:
        if pat.search(text) and label not in hits:
            hits.append(label)
    return hits


def _extract_noise_floor(baseline: dict[str, Any] | None, stats: dict[str, Any] | None) -> float:
    if isinstance(stats, dict) and _number(stats.get("noise_floor_pct")):
        return round(float(stats["noise_floor_pct"]), 2)
    if isinstance(stats, dict) and isinstance(stats.get("baseline"), dict):
        nf = stats["baseline"].get("noise_floor_pct")
        if _number(nf):
            return round(float(nf), 2)
    if isinstance(baseline, dict) and isinstance(baseline.get("baseline"), dict):
        b = baseline["baseline"]
        if _number(b.get("noise_floor_pct")):
            return round(float(b["noise_floor_pct"]), 2)
        if _number(b.get("jitter_pct")):
            return round(float(b["jitter_pct"]), 2)
    return 2.0


def _extract_required_components(
    baseline: dict[str, Any] | None,
    slo: dict[str, Any] | None,
    min_share_pct: float,
) -> list[dict[str, Any]]:
    raw_entries: list[tuple[str, str, float]] = []

    stages = (
        baseline.get("stage_breakdown", {}).get("stages")
        if isinstance(baseline, dict) and isinstance(baseline.get("stage_breakdown"), dict)
        else None
    )
    if isinstance(stages, list) and stages:
        child_parents = {
            str(s.get("name")).split(".", 1)[0]
            for s in stages
            if isinstance(s, dict) and isinstance(s.get("name"), str) and "." in s.get("name")
        }
        filtered_stages = [
            s for s in stages
            if isinstance(s, dict) and str(s.get("name") or "").strip() not in child_parents
        ] or [s for s in stages if isinstance(s, dict)]
        total_ms = sum(float(s["mean_ms"]) for s in filtered_stages if _number(s.get("mean_ms")) and float(s["mean_ms"]) > 0)
        for s in filtered_stages:
            stage_name = str(s.get("name") or s.get("stage") or "").strip()
            comp_name = str(s.get("component") or stage_name).strip()
            if not stage_name:
                continue
            if _number(s.get("share_pct")):
                share = float(s["share_pct"])
            elif total_ms > 0 and _number(s.get("mean_ms")):
                share = float(s["mean_ms"]) / total_ms * 100.0
            else:
                share = 0.0
            raw_entries.append((comp_name, stage_name, round(share, 2)))
    elif isinstance(slo, dict) and isinstance(slo.get("stage_bounds"), list) and slo["stage_bounds"]:
        sbounds = slo["stage_bounds"]
        total_ms = sum(
            float(s.get("actual_ms") or s.get("mean_ms") or 0.0)
            for s in sbounds
            if isinstance(s, dict) and _number(s.get("actual_ms") or s.get("mean_ms"))
        )
        for s in sbounds:
            if not isinstance(s, dict):
                continue
            stage_name = str(s.get("stage") or s.get("name") or "").strip()
            comp_name = str(s.get("component") or stage_name).strip()
            if not stage_name:
                continue
            if _number(s.get("share_pct")):
                share = float(s["share_pct"])
            elif total_ms > 0 and _number(s.get("actual_ms") or s.get("mean_ms")):
                share = float(s.get("actual_ms") or s.get("mean_ms")) / total_ms * 100.0
            else:
                share = 0.0
            raw_entries.append((comp_name, stage_name, round(share, 2)))

    if not raw_entries:
        return [
            {"component": "dit_backbone", "stage": "dit_denoise", "share_pct": 0.0, "mandatory": True, "source": "default"},
            {"component": "vae", "stage": "vae_decode", "share_pct": 0.0, "mandatory": True, "source": "default"},
            {"component": "text_encoder", "stage": "prompt_encode", "share_pct": 0.0, "mandatory": True, "source": "default"},
            {"component": "host_runtime", "stage": "host_runtime", "share_pct": 0.0, "mandatory": True, "source": "default"},
        ]

    required: list[dict[str, Any]] = []
    has_host = False
    for comp, stage, share in raw_entries:
        if share >= min_share_pct:
            required.append({
                "component": comp,
                "stage": stage,
                "share_pct": share,
                "mandatory": True,
                "source": "stage_breakdown",
            })
            if "host" in comp.lower() or "dataloader" in stage.lower():
                has_host = True

    free_pct = 0.0
    if isinstance(slo, dict):
        comp_obj = slo.get("components") if isinstance(slo.get("components"), dict) else {}
        diag = slo.get("roofline_diagnosis") if isinstance(slo.get("roofline_diagnosis"), dict) else {}
        bp = diag.get("bound_profile") if isinstance(diag.get("bound_profile"), dict) else {}
        free_ms = float(comp_obj["free_ms"]) if _number(comp_obj.get("free_ms")) else 0.0
        tot_ms = (
            (float(comp_obj["computing_ms"]) if _number(comp_obj.get("computing_ms")) else 0.0)
            + (float(comp_obj["communication_ms"]) if _number(comp_obj.get("communication_ms")) else 0.0)
            + free_ms
        )
        if tot_ms > 0 and free_ms > 0:
            free_pct = round(free_ms / tot_ms * 100.0, 2)
        elif _number(bp.get("launch_or_latency_bound")):
            free_pct = round(float(bp["launch_or_latency_bound"]), 2)

    if not has_host:
        required.append({
            "component": "host_runtime",
            "stage": "host_runtime",
            "share_pct": free_pct,
            "mandatory": free_pct >= min_share_pct,
            "source": "host_audit",
        })
    return required


def _render_plan_md(plan: dict[str, Any]) -> str:
    th = plan["thresholds"]
    lines = [
        f"# P4 · 4-Expert 并发只读侦察计划（Round {plan['round']} / {MAX_ALLOWED_ROUNDS}）",
        "",
        f"- **模式**: `{plan['mode']}` | **world_size**: `{plan['world_size']}` | **lossless_only**: `{plan['lossless_only']}`",
        f"- **Active Profile**: `{plan['active_profile_dir']}`",
        f"- **双轨立项阈值**: 全局上限 `>= {th['global_min_gain_pct']}%` (`max(2.0%, noise_floor={th['noise_floor_pct']}%)`) **或** 阶段内收益 `>= {th['stage_min_gain_pct']}%`（组件占比 `>= {th['min_component_share_pct']}%`）",
        "",
        "## 1. 激活侦察专家（4-Expert P4 Scouts）",
        "",
        "| 专家 | Layer | 状态 | 精度门禁 | 经验召回 ID | 侦察重点 |",
        "|---|---:|---|---|---|---|",
    ]
    for role in EXPERT_ORDER:
        ex = plan["scouts"][role]
        status = "ACTIVE" if ex["active"] else f"PRUNED ({ex.get('prune_reason', '')})"
        recs = ", ".join(ex.get("recalled_experience_ids") or []) or "-"
        lines.append(f"| `{role}` | {ex['edit_layer']} | {status} | `{ex['precision_gate']}` | {recs} | {ex['focus']} |")

    common_cards = plan.get("common_experience_cards") or []
    lines.extend(["", "## 1.5 内联经验卡片（Common + 专家专属）", ""])
    if common_cards:
        lines.append("### 通用经验 (`common_experience_cards`)")
        for c in common_cards:
            tag = " [ANTI-PATTERN]" if c.get("polarity") == "anti_pattern" else ""
            fb = f"（边界：{c['failure_boundary']}）" if c.get("failure_boundary") else ""
            lines.append(f"- `{c['id']}`{tag} {c['title']}{fb}")
    else:
        lines.append("- 通用经验：无")
    for role in EXPERT_ORDER:
        rcards = plan["scouts"][role].get("recalled_experience_cards") or []
        if not rcards:
            continue
        lines.append(f"### `{role}` 专属经验 (`recalled_experience_cards`)")
        for c in rcards:
            tag = " [ANTI-PATTERN]" if c.get("polarity") == "anti_pattern" else ""
            fb = f"（边界：{c['failure_boundary']}）" if c.get("failure_boundary") else ""
            lines.append(f"- `{c['id']}`{tag} {c['title']}{fb}")

    lines.extend([
        "",
        "## 2. 必扫组件覆盖矩阵（Required Components）",
        "",
        "| 组件 | 阶段 | 占比 (%) | 强制覆盖 | 来源 |",
        "|---|---|---:|---|---|",
    ])
    for rc in plan["required_components"]:
        lines.append(
            f"| `{rc['component']}` | `{rc['stage']}` | {rc['share_pct']:.2f}% | `{rc['mandatory']}` | `{rc['source']}` |"
        )

    if plan["round"] >= 2:
        lines.extend([
            "",
            f"## 3. Round {plan['round']} 增量上下文",
            "",
            f"- 已排除旧项 ID（已采纳/无结论/非耦合回滚）: `{plan['excluded_item_ids'] or '无'}`",
            f"- 高潜耦合复盘种子 (`compound_replan_seeds`): `{len(plan['compound_replan_seeds'])}` 条",
            f"- 迁移新热点 (`migrated_hotspots`): `{len(plan['migrated_hotspots'])}` 条",
        ])
    lines.append("")
    return "\n".join(lines)


def _render_analysis_md(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    lines = [
        "# P4 · 优化点分析报告（`optimization_analysis.md`）",
        "",
        "## 1. 分析口径与输入",
        "",
        f"- 运行模式：`{payload['mode']}`（Round `{payload.get('round', 1)}` / `{MAX_ALLOWED_ROUNDS}`）",
        f"- 基线：`{payload['baseline_ref']}`",
        f"- Profiling 证据：`{payload['profile_ref']}`",
        f"- 调用链：`{payload['pipeline_ref']}`",
        f"- 候选总数：`{s['candidate_count']}`（`do_not_pursue`: `{s['do_not_pursue_count']}`）",
        f"- 双轨阈值：全局 `>= {payload.get('thresholds', {}).get('global_min_gain_pct', 2.0)}%` 或 阶段 `>= {payload.get('thresholds', {}).get('stage_min_gain_pct', 10.0)}%`",
        "",
        "## 2. 优化点总表",
        "",
        "| 优先级 | ID | 专家 | 分析轨道 | 来源 | 类别 | 阶段/组件 | 预期收益 | 收益依据 | 置信度 | 侵入程度 | 工作量 |",
        "|---:|---|---|---|---|---|---|---:|---|---|---|---|",
    ]
    for it in payload["items"]:
        eg = it.get("expected_gain_pct")
        gain_str = f"{eg[0]}% ~ {eg[1]}%" if isinstance(eg, list) and len(eg) == 2 else "待测量"
        lines.append(
            f"| {it['priority_rank']} | `{it['id']}` | `{it.get('expert_role', '-')}` | `{it['analysis_track']}` | "
            f"`{it.get('file_line', '-')}` | `{it['category']}` | `{it['stage']}` / `{it['component']}` | {gain_str} | `{it['gain_basis']}` | "
            f"`{it['confidence']}` | `{it['intrusion']}` | `{it['effort']}` |"
        )
    if not payload["items"]:
        lines.append("| - | - | - | - | - | - | - | - | - | - | - | - |")

    lines.extend([
        "",
        "## 3. 组件覆盖矩阵与逐项依据",
        "",
        "| 组件 | 阶段 | 占比 (%) | 覆盖状态 | 候选 ID / 证据 |",
        "|---|---|---:|---|---|",
    ])
    for cc in payload.get("component_coverage", []):
        detail = ", ".join(cc.get("item_ids") or []) if cc["status"] == "has_candidates" else (cc.get("evidence_ref") or "-")
        lines.append(f"| `{cc['component']}` | `{cc['stage']}` | {cc['share_pct']:.2f}% | `{cc['status']}` | `{detail}` |")

    for it in payload["items"]:
        eg = it.get("expected_gain_pct")
        gain_str = f"{eg[0]}% ~ {eg[1]}%" if isinstance(eg, list) and len(eg) == 2 else "null（待测量）"
        lines.extend([
            "",
            f"### {it['id']} · {it['name']}",
            f"- **来源 / 分析轨道**：`{it['analysis_track']}`（专家 `{it.get('expert_role', '-')}`）",
            f"- **改动位置**：`{it['file_line']}`",
            f"- **预期收益**：{gain_str}（`{it['gain_basis']}`）",
            f"- **回退方式**：{it['rollback']}",
        ])

    lines.extend([
        "",
        "## 4. 暂不推进项（`do_not_pursue`）",
        "",
        "| 优化点 | 不推进原因 | 证据 |",
        "|---|---|---|",
    ])
    for d in payload["do_not_pursue"]:
        ev_s = ", ".join(str(x) for x in (d.get("evidence") or []))
        lines.append(f"| {d.get('name', '-')} | {str(d.get('reason', '')).replace('|', '/')} | {ev_s} |")
    if not payload["do_not_pursue"]:
        lines.append("| - | 无 | - |")

    total_eg = s.get("expected_total_gain_pct")
    total_str = f"{total_eg[0]}% ~ {total_eg[1]}%" if isinstance(total_eg, list) and len(total_eg) == 2 else "待测量"
    lines.extend([
        "",
        "## 5. 汇总与执行建议",
        "",
        f"- 最高优先级：`{s.get('top_priority') or '-'}`",
        f"- 预期总收益区间：{total_str}",
        "- 所有无损/近无损且带环境变量开关的候选交由 P5a 4-Expert 隔离单点实验；`do_not_pursue` 不得执行。",
        "",
    ])
    return "\n".join(lines)


def cmd_plan(args: argparse.Namespace) -> int:
    state = _load_json(os.path.join(args.out_dir, "agent", "state.json"))
    round_num = args.round
    if round_num is None:
        if isinstance(state, dict) and isinstance(state.get("iteration"), dict):
            round_num = int(state["iteration"].get("round", 1))
        else:
            round_num = 1
    if round_num < 1 or round_num > MAX_ALLOWED_ROUNDS:
        print(
            json.dumps(
                {"ok": False, "error": f"--round 必须在 1..{MAX_ALLOWED_ROUNDS} 之间（最多跑 3 轮），当前: {round_num}"},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2

    baseline = _load_json(os.path.join(args.out_dir, "baseline.json"))
    stats = _load_json(os.path.join(args.out_dir, "artifacts", "baseline_stats.json"))
    slo = _load_json(os.path.join(args.out_dir, "artifacts", "slo_feasibility.json"))
    recall = _load_json(os.path.join(args.out_dir, "agent", "experience_recall.json"))

    mode = "inference"
    if isinstance(baseline, dict) and baseline.get("mode") in ("inference", "training"):
        mode = baseline["mode"]
    elif isinstance(slo, dict) and slo.get("mode") in ("inference", "training"):
        mode = slo["mode"]
    elif isinstance(state, dict) and isinstance(state.get("goal"), dict) and state["goal"].get("mode") in ("inference", "training"):
        mode = state["goal"]["mode"]

    noise_floor_pct = _extract_noise_floor(baseline, stats)
    thresholds = {
        "noise_floor_pct": noise_floor_pct,
        "global_min_gain_pct": round(max(2.0, noise_floor_pct), 2),
        "stage_min_gain_pct": 10.0,
        "min_component_share_pct": float(args.min_component_share_pct),
    }

    required_components = _extract_required_components(baseline, slo, float(args.min_component_share_pct))

    def _to_experience_card(entry: dict[str, Any]) -> dict[str, Any]:
        card: dict[str, Any] = {
            "id": str(entry.get("id") or ""),
            "category": str(entry.get("category") or "optimization"),
            "expert_scope": str(entry.get("expert_scope") or entry.get("expert_role") or "common"),
            "polarity": str(entry.get("polarity") or "positive"),
            "title": str(entry.get("title") or ""),
            "action": str(entry.get("action") or ""),
        }
        if entry.get("failure_boundary"):
            card["failure_boundary"] = str(entry["failure_boundary"])
        return card

    def _dedup_cards(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for c in cards:
            cid = str(c.get("id") or "")
            if cid and cid in seen:
                continue
            if cid:
                seen.add(cid)
            out.append(c)
        return out

    common_ids: list[str] = []
    common_cards: list[dict[str, Any]] = []
    recalled_by_role: dict[str, list[str]] = {r: [] for r in EXPERT_ORDER}
    recalled_cards_by_role: dict[str, list[dict[str, Any]]] = {r: [] for r in EXPERT_ORDER}
    if isinstance(recall, list):
        for entry in recall:
            if not isinstance(entry, dict):
                continue
            if not args.allow_lossy and entry.get("precision_impact") == "lossy":
                continue
            if entry.get("category") in ("roofline_profiling", "env_setup"):
                continue
            eid = entry.get("id")
            if not isinstance(eid, str) or not eid:
                continue
            scope = entry.get("expert_scope") or entry.get("expert_role") or "common"
            if scope in ("common", "warmstart"):
                if eid not in common_ids:
                    common_ids.append(eid)
                    common_cards.append(_to_experience_card(entry))
            elif isinstance(scope, str) and scope in recalled_by_role:
                if eid not in recalled_by_role[scope]:
                    recalled_by_role[scope].append(eid)
                    recalled_cards_by_role[scope].append(_to_experience_card(entry))

    scouts: dict[str, dict[str, Any]] = {}
    active_scouts: list[str] = []
    for role in EXPERT_ORDER:
        spec = EXPERT_SCOUT_SPECS[role]
        active = True
        prune_reason = None
        if role == "comm_parallel" and args.world_size <= 1:
            active = False
            prune_reason = f"单卡场景 (world_size={args.world_size} <= 1)"
        scouts[role] = {
            "display_name": spec["display_name"],
            "edit_layer": spec["edit_layer"],
            "precision_gate": spec["precision_gate"],
            "active": active,
            "prune_reason": prune_reason,
            "focus": spec["focus"],
            "recalled_experience_ids": recalled_by_role[role],
            "recalled_experience_cards": recalled_cards_by_role[role],
            "common_experience_ids": list(common_ids),
            "effective_experience_cards": _dedup_cards(recalled_cards_by_role[role] + common_cards),
            "output_file": f"artifacts/p4_scouts/scout_{role}.json",
        }
        if active:
            active_scouts.append(role)

    active_profile_dir = "prof/baseline" if round_num == 1 else f"prof/round_{round_num}"
    excluded_item_ids: list[str] = []
    excluded_file_lines: list[dict[str, str]] = []
    compound_replan_seeds: list[dict[str, Any]] = []
    migrated_hotspots: list[dict[str, Any]] = []
    p5b_active_stack_ids: list[str] = []
    p5b_dropped_ids: list[str] = []

    if round_num >= 2:
        # 合并当前轮与已归档历史轮次 (artifacts/rounds/round_<k>/) 的去重集合，防止 Round 3 重试 Round 1 已评估项
        prior_sources = []
        rounds_root = os.path.join(args.out_dir, "artifacts", "rounds")
        if os.path.isdir(rounds_root):
            for rdir in sorted(os.listdir(rounds_root)):
                full_r = os.path.join(rounds_root, rdir)
                if os.path.isdir(full_r):
                    prior_sources.append((
                        _load_json(os.path.join(full_r, "optimization_analysis.json")),
                        _load_json(os.path.join(full_r, "experiment_review.json")),
                    ))
        prior_sources.append((
            _load_json(os.path.join(args.out_dir, "artifacts", "optimization_analysis.json")),
            _load_json(os.path.join(args.out_dir, "artifacts", "experiment_review.json")),
        ))

        prev_items_by_id: dict[str, dict[str, Any]] = {}
        for p_ana, _p_rev in prior_sources:
            if isinstance(p_ana, dict) and isinstance(p_ana.get("items"), list):
                for it in p_ana["items"]:
                    if isinstance(it, dict) and isinstance(it.get("id"), str):
                        prev_items_by_id[it["id"]] = it

        latest_review = prior_sources[-1][1]
        if isinstance(latest_review, dict):
            if isinstance(latest_review.get("compound_replan_candidates"), list):
                compound_replan_seeds.extend(
                    c for c in latest_review["compound_replan_candidates"] if isinstance(c, dict)
                )
            seed_source_ids = {
                str(c.get("source_item_id"))
                for c in compound_replan_seeds
                if c.get("source_item_id")
            }
            for rev in latest_review.get("reviews") or []:
                if not isinstance(rev, dict):
                    continue
                rid = rev.get("id")
                verdict = rev.get("verdict")
                if verdict == "replan" and isinstance(rid, str) and rid not in seed_source_ids:
                    if isinstance(rev.get("compound_replan"), dict):
                        compound_replan_seeds.append(rev["compound_replan"])
                        seed_source_ids.add(rid)
                    else:
                        compound_replan_seeds.append({
                            "source_item_id": rid,
                            "trigger": "replan",
                            "suggested_pairing": rev.get("reason") or "",
                        })
                        seed_source_ids.add(rid)

        seen_fl_cat: set[tuple[str, str]] = set()
        for _p_ana, p_rev in prior_sources:
            if not isinstance(p_rev, dict):
                continue
            for rev in p_rev.get("reviews") or []:
                if not isinstance(rev, dict):
                    continue
                rid = rev.get("id")
                verdict = rev.get("verdict")
                if verdict in ("accept", "inconclusive", "rollback") and isinstance(rid, str):
                    if rid not in excluded_item_ids:
                        excluded_item_ids.append(rid)
                    prev_it = prev_items_by_id.get(rid)
                    if prev_it and prev_it.get("file_line") and prev_it.get("category"):
                        key_pair = (str(prev_it["file_line"]), str(prev_it["category"]))
                        if key_pair not in seen_fl_cat:
                            seen_fl_cat.add(key_pair)
                            excluded_file_lines.append({
                                "file_line": key_pair[0],
                                "category": key_pair[1],
                                "source_id": rid,
                            })

        p5b_stack = _load_json(os.path.join(args.out_dir, "artifacts", "p5b_stack.json"))
        if isinstance(p5b_stack, dict):
            p5b_active_stack_ids = [str(x["id"]) for x in (p5b_stack.get("active_stack") or []) if isinstance(x, dict) and x.get("id")]
            p5b_dropped_ids = [str(x["id"]) for x in (p5b_stack.get("dropped") or []) if isinstance(x, dict) and x.get("id")]
        if isinstance(p5b_stack, dict) and isinstance(p5b_stack.get("stack_conflict_pairs"), list):
            existing_seed_ids = {
                str(c.get("source_item_id"))
                for c in compound_replan_seeds
                if isinstance(c, dict) and c.get("source_item_id")
            }
            for pair in p5b_stack["stack_conflict_pairs"]:
                if not isinstance(pair, dict):
                    continue
                loser_id = pair.get("loser_id")
                winner_id = pair.get("winner_id")
                if isinstance(loser_id, str) and loser_id not in existing_seed_ids:
                    compound_replan_seeds.append({
                        "source_item_id": loser_id,
                        "conflicting_with_id": winner_id,
                        "trigger": "p5b_stack_conflict",
                        "tier": pair.get("tier"),
                        "suggested_pairing": pair.get("suggested_pairing") or f"解耦 {loser_id} 与 {winner_id} 的叠加冲突后配对复测",
                    })
                    existing_seed_ids.add(loser_id)

        cmp_path = os.path.join(args.out_dir, "artifacts", f"profile_compare_round_{round_num}.json")
        cmp_data = _load_json(cmp_path)
        if isinstance(cmp_data, dict):
            for key in ("new_top_kernels", "new_top_ops"):
                vals = cmp_data.get(key)
                if isinstance(vals, list):
                    for v in vals:
                        if isinstance(v, dict):
                            migrated_hotspots.append({"kind": key, **v})
                        elif isinstance(v, str):
                            migrated_hotspots.append({"kind": key, "name": v})

    plan = {
        "schema_version": "1.0",
        "generated_at": _now(),
        "round": round_num,
        "max_rounds": MAX_ALLOWED_ROUNDS,
        "mode": mode,
        "world_size": args.world_size,
        "lossless_only": not args.allow_lossy,
        "active_profile_dir": active_profile_dir,
        "thresholds": thresholds,
        "required_components": required_components,
        "common_experience_ids": common_ids,
        "common_experience_cards": common_cards,
        "active_scouts": active_scouts,
        "scouts": scouts,
        "excluded_item_ids": excluded_item_ids,
        "excluded_file_lines": excluded_file_lines,
        "compound_replan_seeds": compound_replan_seeds,
        "migrated_hotspots": migrated_hotspots,
        "p5b_active_stack_ids": p5b_active_stack_ids,
        "p5b_dropped_ids": p5b_dropped_ids,
    }

    scout_dir = os.path.join(args.out_dir, "artifacts", "p4_scouts")
    os.makedirs(scout_dir, exist_ok=True)
    # Round >= 2 规划时归档并清空上一轮 scout_*.json，防止旧轮侦察报告被误并入新轮
    if round_num >= 2:
        import shutil
        stale_scouts = [
            f for f in os.listdir(scout_dir)
            if f.startswith("scout_") and f.endswith(".json") and f != "scout_plan.json"
        ]
        if stale_scouts:
            arch_scouts = os.path.join(args.out_dir, "artifacts", "rounds", f"round_{round_num - 1}", "p4_scouts")
            os.makedirs(arch_scouts, exist_ok=True)
            for fname in stale_scouts:
                src_s = os.path.join(scout_dir, fname)
                dst_s = os.path.join(arch_scouts, fname)
                if not os.path.exists(dst_s):
                    shutil.copy2(src_s, dst_s)
                os.unlink(src_s)
    json_path = os.path.join(scout_dir, "scout_plan.json")
    md_path = os.path.join(scout_dir, "scout_plan.md")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(plan, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write(_render_plan_md(plan))

    print(json.dumps({
        "ok": True,
        "round": round_num,
        "active_profile_dir": active_profile_dir,
        "active_scouts": active_scouts,
        "required_components": [rc["component"] for rc in required_components if rc["mandatory"]],
        "thresholds": thresholds,
        "scout_plan_json": json_path,
        "scout_plan_md": md_path,
    }, ensure_ascii=False, indent=2))
    return 0


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _token_set(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if t}


def _matches_component(target_comp: str, target_stage: str, cand_comp: str, cand_stage: str) -> bool:
    """精确优先 + 避免泛指前缀误覆盖（如 forward 不匹配全部 forward.*，video_vae 与 audio_vae 互斥）。"""
    tc = _norm_key(target_comp)
    ts = _norm_key(target_stage)
    cc = _norm_key(cand_comp)
    cs = _norm_key(cand_stage)
    if tc and cc and tc == cc:
        return True
    if ts and cs and ts == cs:
        return True
    if (target_stage.strip().lower() == "forward" and "." in cand_stage) or (
        cand_stage.strip().lower() == "forward" and "." in target_stage
    ):
        return False
    t_comp_toks = _token_set(target_comp)
    c_comp_toks = _token_set(cand_comp)
    if t_comp_toks and c_comp_toks:
        for pair in ({"video", "audio"}, {"text", "image"}, {"encoder", "decoder"}):
            if len((t_comp_toks | c_comp_toks) & pair) == 2 and (t_comp_toks & pair) != (c_comp_toks & pair):
                return False
        if t_comp_toks <= c_comp_toks or c_comp_toks <= t_comp_toks:
            return True
    if tc and cc and (tc in cc or cc in tc):
        return True
    if ts and cs and (ts in cs or cs in ts):
        return True
    return False


def cmd_merge(args: argparse.Namespace) -> int:
    scout_dir = os.path.join(args.out_dir, "artifacts", "p4_scouts")
    plan_path = os.path.join(scout_dir, "scout_plan.json")
    plan = _load_json(plan_path)
    if not isinstance(plan, dict):
        print(json.dumps({"ok": False, "error": f"缺少或无法解析 {plan_path}"}, ensure_ascii=False), file=sys.stderr)
        return 1

    allow_lossy = bool(args.allow_lossy or not plan.get("lossless_only", True))
    th = plan.get("thresholds") or {}
    global_min = float(th.get("global_min_gain_pct", 2.0))
    stage_min = float(th.get("stage_min_gain_pct", 10.0))
    min_comp_share = float(th.get("min_component_share_pct", 5.0))
    required_components = plan.get("required_components") or []
    excluded_ids = set(plan.get("excluded_item_ids") or [])
    excluded_fl_cat = {
        (str(x.get("file_line")), str(x.get("category")))
        for x in (plan.get("excluded_file_lines") or [])
        if isinstance(x, dict)
    }
    seed_ids = {
        str(c.get("source_item_id"))
        for c in (plan.get("compound_replan_seeds") or [])
        if isinstance(c, dict) and c.get("source_item_id")
    }

    comp_share_lookup: list[tuple[str, str, float]] = [
        (str(rc["component"]), str(rc["stage"]), float(rc.get("share_pct", 0.0)))
        for rc in required_components
        if isinstance(rc, dict)
    ]

    def _find_share(comp: str, stage: str) -> float:
        for rc_c, rc_s, share in comp_share_lookup:
            if _matches_component(rc_c, rc_s, comp, stage):
                return share
        return 0.0

    admitted_items: list[dict[str, Any]] = []
    do_not_pursue: list[dict[str, Any]] = []
    audited_records: list[dict[str, Any]] = []
    missing_scout_files: list[str] = []
    id_collisions: list[dict[str, str]] = []
    seen_ids: dict[str, str] = {}
    plan_round = int(plan.get("round", 1))

    for role in plan.get("active_scouts") or []:
        s_path = os.path.join(scout_dir, f"scout_{role}.json")
        data = _load_json(s_path)
        if not isinstance(data, dict):
            missing_scout_files.append(f"artifacts/p4_scouts/scout_{role}.json")
            continue
        if isinstance(data.get("round"), int) and not isinstance(data.get("round"), bool) and data["round"] != plan_round:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": f"scout_{role}.json 的 round={data['round']} 与 scout_plan.json round={plan_round} 不一致，疑似残留旧轮产物",
                    },
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )
            return 1
        for ac in data.get("audited_components") or []:
            if isinstance(ac, dict):
                audited_records.append({"expert_role": role, **ac})
        for d in data.get("do_not_pursue") or []:
            if isinstance(d, dict):
                do_not_pursue.append({
                    "name": d.get("name") or "unnamed",
                    "reason": d.get("reason") or "scout rejected",
                    "evidence": d.get("evidence") if isinstance(d.get("evidence"), list) else [],
                })
        for raw in data.get("items") or []:
            if not isinstance(raw, dict):
                continue
            item = dict(raw)
            item.setdefault("expert_role", role)
            item.setdefault("round", int(plan.get("round", 1)))
            item_id = str(item.get("id") or "").strip()
            if not item_id:
                continue

            # 1. Lossless filter
            lossy_hits = _match_lossy(item)
            if lossy_hits and not allow_lossy:
                do_not_pursue.append({
                    "name": f"{item_id}: {item.get('name', '')}",
                    "reason": f"默认无损门禁拦截有损方案（命中 {lossy_hits}），仅 --allow-lossy 显式批准时放行",
                    "evidence": [str(item.get("file_line") or ""), *lossy_hits],
                })
                continue

            # 2. Prior-round dedup (allow compound_of seed items!)
            compound_of = item.get("compound_of") if isinstance(item.get("compound_of"), list) else []
            is_compound_retry = any(str(cid) in seed_ids for cid in compound_of)
            fl_cat = (str(item.get("file_line") or ""), str(item.get("category") or ""))
            if not is_compound_retry and (item_id in excluded_ids or fl_cat in excluded_fl_cat):
                do_not_pursue.append({
                    "name": f"{item_id}: {item.get('name', '')}",
                    "reason": "上一轮已评估（accept/inconclusive/rollback），非高潜耦合派生项跳过重复立项",
                    "evidence": [str(item.get("file_line") or "")],
                })
                continue

            if item_id in seen_ids:
                orig_id = item_id
                item_id = f"{orig_id}__{role}"
                item["id"] = item_id
                id_collisions.append({"original_id": orig_id, "first_role": seen_ids[orig_id], "renamed_id": item_id, "role": role})
                if item_id in seen_ids:
                    continue

            # 3. Validate concrete file:line
            fl = str(item.get("file_line") or "").strip()
            if not fl or fl.lower() == "unknown" or not re.search(r":\d+", fl):
                do_not_pursue.append({
                    "name": f"{item_id}: {item.get('name', '')}",
                    "reason": "无法定位具体 file:line，不允许进入 items[]",
                    "evidence": [fl or "missing file_line"],
                })
                continue

            # 4. Compute expected_gain_pct from stage_gain_pct if missing
            stage_gain = item.get("stage_gain_pct")
            comp_share = _find_share(str(item.get("component") or ""), str(item.get("stage") or ""))
            eg = item.get("expected_gain_pct")
            if eg is None and isinstance(stage_gain, list) and len(stage_gain) == 2 and all(_number(x) for x in stage_gain) and comp_share > 0:
                eg = [round(float(stage_gain[0]) * comp_share / 100.0, 2), round(float(stage_gain[1]) * comp_share / 100.0, 2)]
                item["expected_gain_pct"] = eg
                if not item.get("gain_basis") or item.get("gain_basis") == "pending_measurement":
                    item["gain_basis"] = "profiling_share_x_elimination"

            # 5. Dual-track admission threshold
            gain_basis = item.get("gain_basis") or "pending_measurement"
            warmstart = item.get("warmstart") is True
            if isinstance(eg, list) and len(eg) == 2 and all(_number(x) for x in eg):
                g_upper = float(eg[1])
                stage_qualifies = (
                    isinstance(stage_gain, list)
                    and len(stage_gain) == 2
                    and all(_number(x) for x in stage_gain)
                    and float(stage_gain[1]) >= stage_min
                    and comp_share >= min_comp_share
                )
                if not (warmstart or g_upper >= global_min or stage_qualifies):
                    do_not_pursue.append({
                        "name": f"{item_id}: {item.get('name', '')}",
                        "reason": (
                            f"低于双轨立项门槛：全局上限 {g_upper}% < {global_min}% "
                            f"且阶段内收益未达 {stage_min}%（组件占比 {comp_share:.1f}%）"
                        ),
                        "evidence": [fl],
                    })
                    continue
            elif gain_basis == "pending_measurement":
                plan_txt = item.get("measurement_plan")
                conf = item.get("confidence", "medium")
                if not isinstance(plan_txt, str) or not plan_txt.strip() or conf == "low":
                    do_not_pursue.append({
                        "name": f"{item_id}: {item.get('name', '')}",
                        "reason": "pending_measurement 项缺少 measurement_plan 或置信度为 low",
                        "evidence": [fl],
                    })
                    continue
            else:
                do_not_pursue.append({
                    "name": f"{item_id}: {item.get('name', '')}",
                    "reason": "缺少有效的 expected_gain_pct 区间或 pending_measurement 测量计划",
                    "evidence": [fl],
                })
                continue

            # Ensure required defaults
            item.setdefault("analysis_track", "code_logic")
            cat = str(item.get("category") or "other")
            item["category"] = cat if cat in ALLOWED_CATEGORIES else "other"
            item.setdefault("confidence", "medium")
            item.setdefault("intrusion", "low")
            item.setdefault("effort", "low")
            item.setdefault("risk", "低；带环境变量开关可一键回退")
            item.setdefault("dependencies", [])
            item.setdefault("rollback", "关闭对应环境变量开关或 git revert")
            if item.get("expert_role") not in EXPERT_ORDER:
                item["expert_role"] = role
            if not isinstance(item.get("evidence"), list) or not item["evidence"]:
                item["evidence"] = [{"type": "code", "ref": fl, "detail": item.get("name", item_id)}]
            if is_compound_retry:
                item["high_potential"] = True

            seen_ids[item_id] = role
            admitted_items.append(item)

    if getattr(args, "require_all_scouts", False) and missing_scout_files:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "缺少以下活跃侦察专家产出，merge 失败（如确需跳过请去掉 --require-all-scouts）",
                    "missing_scout_files": missing_scout_files,
                },
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1

    # 6. Component Coverage Matrix check
    component_coverage: list[dict[str, Any]] = []
    missing_components: list[str] = []
    for rc in required_components:
        comp = str(rc["component"])
        stage = str(rc["stage"])
        share = float(rc.get("share_pct", 0.0))
        mandatory = bool(rc.get("mandatory", True))

        matched_ids = [
            it["id"]
            for it in admitted_items
            if _matches_component(comp, stage, str(it.get("component") or ""), str(it.get("stage") or ""))
        ]
        if matched_ids:
            component_coverage.append({
                "component": comp,
                "stage": stage,
                "share_pct": share,
                "status": "has_candidates",
                "item_ids": matched_ids,
            })
            continue

        clean_rec = None
        for ac in audited_records:
            if _matches_component(comp, stage, str(ac.get("component") or ""), str(ac.get("stage") or "")):
                ev_ref = str(ac.get("evidence_ref") or "").strip()
                if ac.get("status") == "verified_clean" and (re.search(r":\d+", ev_ref) or ev_ref.startswith("external:")):
                    clean_rec = ac
                    break
        if clean_rec is not None:
            component_coverage.append({
                "component": comp,
                "stage": stage,
                "share_pct": share,
                "status": "verified_clean",
                "evidence_ref": str(clean_rec["evidence_ref"]),
                "expert_role": clean_rec.get("expert_role"),
                "notes": str(clean_rec.get("notes") or ""),
            })
        elif mandatory:
            missing_components.append(f"{comp} ({stage}, {share:.1f}%)")

    if missing_components:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "组件覆盖矩阵未达标：以下必扫组件 (>=5% 或默认关键组件) 既无立项候选也无 verified_clean(file:line) 核验证据",
                    "missing_components": missing_components,
                    "missing_scout_files": missing_scout_files,
                },
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1

    # 7. Deterministic ranking: quantified first, then pending_measurement
    quantified = [it for it in admitted_items if isinstance(it.get("expected_gain_pct"), list)]
    pending = [it for it in admitted_items if not isinstance(it.get("expected_gain_pct"), list)]

    quantified.sort(
        key=lambda x: (
            -float(x["expected_gain_pct"][1]),
            -CONF_RANK.get(x.get("confidence", "low"), 1),
            INTRUSION_RANK.get(x.get("intrusion", "medium"), 2),
            EFFORT_RANK.get(x.get("effort", "medium"), 1),
            str(x["id"]),
        )
    )
    pending.sort(
        key=lambda x: (
            -CONF_RANK.get(x.get("confidence", "low"), 1),
            INTRUSION_RANK.get(x.get("intrusion", "medium"), 2),
            EFFORT_RANK.get(x.get("effort", "medium"), 1),
            str(x["id"]),
        )
    )
    ordered = quantified + pending
    for rank, it in enumerate(ordered, 1):
        it["priority_rank"] = rank

    if quantified:
        low_sum = round(min(100.0, max(float(it["expected_gain_pct"][0]) for it in quantified)), 2)
        rem = 1.0
        for it in quantified:
            rem *= max(0.0, 1.0 - float(it["expected_gain_pct"][1]) / 100.0)
        high_sum = round(min(100.0, (1.0 - rem) * 100.0), 2)
        total_gain: list[float] | None = [low_sum, high_sum]
    else:
        total_gain = None

    top_conf = ordered[0]["confidence"] if ordered else "medium"
    payload = {
        "schema_version": "2.0",
        "round": int(plan.get("round", 1)),
        "mode": plan["mode"],
        "baseline_ref": "baseline.json",
        "profile_ref": plan.get("active_profile_dir", "prof/baseline"),
        "pipeline_ref": "pipeline_breakdown.md",
        "profiling_analysis_ref": "profiling_analysis.md",
        "thresholds": plan["thresholds"],
        "component_coverage": component_coverage,
        "summary": {
            "candidate_count": len(ordered),
            "do_not_pursue_count": len(do_not_pursue),
            "top_priority": ordered[0]["id"] if ordered else None,
            "expected_total_gain_pct": total_gain,
            "confidence": top_conf,
        },
        "items": ordered,
        "do_not_pursue": do_not_pursue,
        "assumptions": [
            "默认开启 lossless_only 无损门禁；所有有损项已拦截至 do_not_pursue",
            "双轨立项阈值同时覆盖全局长尾与次级组件 (>=5%) 内部高潜优化",
            "summary.expected_total_gain_pct 上限采用复利合成 1 - prod(1 - u_i/100)",
        ],
        "unresolved": (
            [f"缺少部分活跃侦察报告: {missing_scout_files}"] if missing_scout_files else []
        ) + (
            [f"检测到跨专家 ID 撞车已自动加角色后缀: {id_collisions}"] if id_collisions else []
        ),
    }

    out_json = os.path.join(args.out_dir, "artifacts", "optimization_analysis.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    if payload["round"] >= 2 and os.path.isfile(out_json):
        prev_doc = _load_json(out_json)
        prev_round = int(prev_doc.get("round", payload["round"] - 1) or 1) if isinstance(prev_doc, dict) else (payload["round"] - 1)
        if prev_round < payload["round"]:
            import shutil
            arch_dir = os.path.join(args.out_dir, "artifacts", "rounds", f"round_{prev_round}")
            os.makedirs(arch_dir, exist_ok=True)
            for fname in ("optimization_analysis.json", "experiment_reports.json", "experiment_review.json"):
                src_f = os.path.join(args.out_dir, "artifacts", fname)
                dst_f = os.path.join(arch_dir, fname)
                if os.path.isfile(src_f) and not os.path.exists(dst_f):
                    shutil.copy2(src_f, dst_f)
    with open(out_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    if args.write_md:
        out_md = os.path.join(args.out_dir, "optimization_analysis.md")
        with open(out_md, "w", encoding="utf-8") as handle:
            handle.write(_render_analysis_md(payload))

    print(json.dumps({
        "ok": True,
        "round": payload["round"],
        "candidate_count": len(ordered),
        "do_not_pursue_count": len(do_not_pursue),
        "component_coverage_count": len(component_coverage),
        "missing_scout_files": missing_scout_files,
        "output": out_json,
    }, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="P4 4-Expert 并发只读侦察规划与合并器")
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="生成 P4 4-Expert 侦察计划与组件覆盖矩阵")
    p_plan.add_argument("--out-dir", required=True)
    p_plan.add_argument("--world-size", type=int, default=1)
    p_plan.add_argument("--round", type=int, default=None, help="轮次 1..3（默认读 state.json）")
    p_plan.add_argument("--min-component-share-pct", type=float, default=5.0)
    p_plan.add_argument("--allow-lossy", action="store_true")

    p_merge = sub.add_parser("merge", help="合并 4-Expert 侦察报告并校验覆盖矩阵与双轨阈值")
    p_merge.add_argument("--out-dir", required=True)
    p_merge.add_argument("--allow-lossy", action="store_true")
    p_merge.add_argument("--write-md", action="store_true", help="同步生成 optimization_analysis.md")
    p_merge.add_argument("--require-all-scouts", action="store_true", help="强制要求全部 active_scouts 产出对应 scout_<role>.json")

    args = parser.parse_args()
    if args.command == "plan":
        return cmd_plan(args)
    return cmd_merge(args)


if __name__ == "__main__":
    sys.exit(main())
