#!/usr/bin/env python3
"""4-Expert 无损多 Agent 优化规划与异构卡租约调度器。

消费 Roofline v2.0 产物 (`slo_feasibility.json`) 与 P4 优化分析 (`optimization_analysis.json`)，
输出：
  - <out_dir>/artifacts/expert_plan.json  (schema_version: "2.0")
  - <out_dir>/expert_plan.md

默认开启无损门禁 (`lossless_only=True`)：自动拦截量化/DiT Cache/稀疏剪枝等有损项，
写入 `deferred_lossy_items[]`；仅在显式传入 `--allow-lossy` 时才放行。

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

EXPERT_SPECS: dict[str, dict[str, Any]] = {
    "cpu_host": {
        "display_name": "CPU/Host 调度专家",
        "edit_layer": 1,
        "precision_gate": "lossless",
        "allowed_gate_tiers": ["lossless"],
        "base_lease_mode": "single_card",
        "scope": "冗余计算消除、串行改并行、静态缓存、消除隐式 Host-Device 同步点、异步 dataloader/前后处理、压缩 Free 气泡",
    },
    "npu_compute": {
        "display_name": "NPU 计算专家",
        "edit_layer": 2,
        "precision_gate": "op_approx",
        "allowed_gate_tiers": ["lossless", "op_approx"],
        "base_lease_mode": "single_card",
        "scope": "融合算子替换、attention backend、16/32 shape 对齐、消除 AICPU/TransData/Cast/Transpose、降低 HBM 往返次数、npu_prefetch/片上双缓冲、拉满 Cube 利用率",
    },
    "comm_parallel": {
        "display_name": "通信与并行专家",
        "edit_layer": 3,
        "precision_gate": "lossless",
        "allowed_gate_tiers": ["lossless", "op_approx"],
        "base_lease_mode": "multi_card_exclusive",
        "scope": "TP/FSDP/SP 通信计算掩盖、无损 HCCS/RoCE 拓扑调优、ReduceScatter/AllGather 流水重叠",
    },
    "memory_graph": {
        "display_name": "显存与静态图专家",
        "edit_layer": 4,
        "precision_gate": "lossless",
        "allowed_gate_tiers": ["lossless", "op_approx"],
        "base_lease_mode": "dynamic",
        "scope": "ACLGraph/torch.compile(npugraph_ex) 静态图捕获、选择性重计算、VAE Tiling/Slicing、expandable_segments、OOM 配对组合",
    },
}

EXPERT_ORDER = ("cpu_host", "npu_compute", "comm_parallel", "memory_graph")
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

LOSSY_REASON = "当前策略仅执行无损/近无损精度优化，暂不启用量化/Cache 等有损方案"

COMM_PATTERNS = re.compile(
    r"(?<![A-Za-z0-9])(?:hccl(?:_\w+)?|hccs|roce|all[_\s-]?reduce|all[_\s-]?gather|"
    r"reduce[_\s-]?scatter|all[_\s-]?to[_\s-]?all|all2all|"
    r"ulysses|ring[_\s-]?attn|sequence[_\s-]?parallel|fsdp|"
    r"comm[_\s-]?overlap|communication|tp|sp|cp|dp)(?![A-Za-z0-9])|通信|通算重叠|序列并行",
    re.I,
)

MEMORY_GRAPH_PATTERNS = re.compile(
    r"\bacl[_\s-]?graph\b|\bnpugraph(?:_ex)?\b|\btorch\.compile\b|\bgraph[_\s-]?mode\b|"
    r"\bstatic[_\s-]?graph\b|\bcompile\b|\brecomput(?:e|ation)\b|\bactivation[_\s-]?checkpoint\b|"
    r"\bvae[_\s-]?(?:tiling|slicing)\b|\bexpandable[_\s-]?segments\b|\boom\b|\boffload\b|"
    r"图模式|静态图|重计算|显存",
    re.I,
)

CPU_HOST_PATTERNS = re.compile(
    r"\bdataloader\b|\bnum_workers\b|\bpin_memory\b|\bhost[_\s-]?device\b|\b\.item\s*\(|"
    r"\b\.cpu\s*\(|\bnonzero\b|\bdispatch\b|\bredundant\b|\bserial\b|\bstatic[_\s-]?cache\b|"
    r"\bprompt[_\s-]?cache\b|\bpreprocess\b|\bpostprocess\b|\bfree[_\s-]?bubble\b|\bio\b|"
    r"\bcpu[_\s-]?bound\b|\bcpu[_\s-]?overhead\b|调度|冗余|同步点|串行改并行|静态缓存|异步加载",
    re.I,
)

NPU_COMPUTE_PATTERNS = re.compile(
    r"\bfusion\b|\bfused\b|\brms[_\s-]?norm\b|\brope\b|\bswiglu\b|\badaln\b|"
    r"\battention\b|\bflash[_\s-]?attn\b|\btransdata\b|\bcast\b|\btranspose\b|"
    r"\bcontiguous\b|\baicpu\b|\bai_cpu\b|\bnpu_prefetch\b|\bprefetch\b|"
    r"\bdouble[_\s-]?buffer\b|\balign(?:ment)?\b|\bcube\b|\bvector\b|\bhbm\b|"
    r"\bnpu_\w+|融合|对齐|预取|搬运",
    re.I,
)


def _load_json(path: str | None) -> dict[str, Any] | None:
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _parse_devices(raw: str) -> list[int]:
    devices: list[int] = []
    for token in raw.split(","):
        s = token.strip()
        if not s:
            continue
        if "-" in s:
            left_s, right_s = s.split("-", 1)
            try:
                lo, hi = int(left_s.strip()), int(right_s.strip())
            except ValueError as exc:
                raise ValueError(f"--devices 包含非法卡号范围: {s!r}") from exc
            if lo < 0 or hi < lo:
                raise ValueError(f"--devices 卡号范围非法: {s!r}")
            for val in range(lo, hi + 1):
                if val not in devices:
                    devices.append(val)
            continue
        try:
            val = int(s)
        except ValueError as exc:
            raise ValueError(f"--devices 包含非法卡号: {s!r}") from exc
        if val < 0:
            raise ValueError(f"--devices 卡号必须 >= 0: {val}")
        if val not in devices:
            devices.append(val)
    if not devices:
        raise ValueError("--devices 至少需要指定一张 NPU 卡")
    return devices


def _to_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    return default


def _item_text(item: dict[str, Any]) -> str:
    parts = [
        str(item.get("id") or ""),
        str(item.get("name") or ""),
        str(item.get("category") or ""),
        str(item.get("stage") or ""),
        str(item.get("component") or ""),
        str(item.get("description") or ""),
        str(item.get("notes") or ""),
    ]
    evidence = item.get("evidence")
    if isinstance(evidence, list):
        for ev in evidence:
            if isinstance(ev, dict):
                parts.append(str(ev.get("detail") or ""))
    return " ".join(parts)


def match_lossy(item: dict[str, Any]) -> list[str]:
    hits: list[str] = []
    if str(item.get("precision_impact") or "").strip().lower() == "lossy":
        hits.append("precision_impact=lossy")
    if str(item.get("gate_tier") or "").strip().lower() == "algorithmic":
        hits.append("gate_tier=algorithmic")
    category = str(item.get("category") or "").strip().lower()
    if category in LOSSY_CATEGORIES:
        hits.append(category)
    text = _item_text(item)
    for label, pattern in LOSSY_PATTERNS:
        if pattern.search(text) and label not in hits:
            hits.append(label)
    return hits


def is_warmstart_item(item: dict[str, Any]) -> bool:
    if item.get("warmstart") is True:
        return True
    cat = str(item.get("category") or "").strip().lower()
    text = f"{item.get('id', '')} {item.get('name', '')}".lower()
    return cat == "env" and bool(re.search(r"warm[\s_-]?start", text))


def classify_expert(item: dict[str, Any]) -> str:
    explicit = item.get("expert_role")
    if isinstance(explicit, str) and explicit in EXPERT_SPECS:
        return explicit

    category = str(item.get("category") or "").strip().lower()
    text = _item_text(item)

    if category == "parallel":
        return "comm_parallel"
    if category in ("graph", "memory"):
        return "memory_graph"
    if category in ("dataloader", "io"):
        return "cpu_host"
    if category in ("fusion", "attention_backend"):
        return "npu_compute"

    # category == "env" / "other" / missing: inspect keywords carefully.
    if COMM_PATTERNS.search(text):
        return "comm_parallel"
    if MEMORY_GRAPH_PATTERNS.search(text):
        return "memory_graph"
    # DataLoader / Host prefetch must route to cpu_host before generic 'prefetch' matches npu_compute
    if CPU_HOST_PATTERNS.search(text) and not re.search(r"\bnpu_prefetch\b|\bfusion\b|\bfused\b|\brms[_\s-]?norm\b|\bswiglu\b", text, re.I):
        return "cpu_host"
    if NPU_COMPUTE_PATTERNS.search(text):
        return "npu_compute"
    if CPU_HOST_PATTERNS.search(text):
        return "cpu_host"
    return "npu_compute"


def _extract_roofline_signals(slo: dict[str, Any] | None) -> dict[str, Any]:
    if not slo:
        return {
            "bound_profile": {},
            "computing_ms": 0.0,
            "communication_ms": 0.0,
            "free_ms": 0.0,
            "limiting_resource": None,
            "limiting_stage": None,
        }
    diag = slo.get("roofline_diagnosis") if isinstance(slo.get("roofline_diagnosis"), dict) else {}
    bp_raw = diag.get("bound_profile") if isinstance(diag.get("bound_profile"), dict) else {}
    bound_profile = {str(k): round(_to_float(v), 4) for k, v in bp_raw.items()}
    comp = slo.get("components") if isinstance(slo.get("components"), dict) else {}
    verdict = slo.get("verdict") if isinstance(slo.get("verdict"), dict) else {}
    return {
        "bound_profile": bound_profile,
        "computing_ms": round(_to_float(comp.get("computing_ms")), 6),
        "communication_ms": round(_to_float(comp.get("communication_ms")), 6),
        "free_ms": round(_to_float(comp.get("free_ms")), 6),
        "limiting_resource": verdict.get("limiting_resource"),
        "limiting_stage": verdict.get("limiting_stage"),
    }


def _evaluate_activation(
    role: str,
    *,
    has_slo: bool,
    signals: dict[str, Any],
    mode: str,
    world_size: int,
    hbm_peak_pct: float,
    oom_detected: bool,
    mapped_items: list[dict[str, Any]],
) -> tuple[bool, str | None, str | None]:
    bp = signals["bound_profile"]
    free_ms = signals["free_ms"]
    comm_ms = signals["communication_ms"]
    item_count = len(mapped_items)

    if role == "cpu_host":
        reasons = []
        if free_ms > 0:
            reasons.append(f"free_ms={free_ms:.2f}ms > 0")
        if bp.get("launch_or_latency_bound", 0.0) >= 5.0:
            reasons.append(f"launch_or_latency_bound={bp['launch_or_latency_bound']:.2f}% >= 5%")
        if item_count > 0:
            reasons.append(f"mapped_items={item_count}")
        if not has_slo:
            reasons.append("无 slo_feasibility.json，默认启用")
        if reasons:
            return True, "；".join(reasons), None
        return False, None, "Free 气泡为 0、下发受限占比 <5% 且无 Host/IO 映射项"

    if role == "npu_compute":
        reasons = []
        if bp.get("eliminable_overhead", 0.0) >= 3.0:
            reasons.append(f"eliminable_overhead={bp['eliminable_overhead']:.2f}% >= 3%")
        if bp.get("memory_bound", 0.0) >= 10.0:
            reasons.append(f"memory_bound={bp['memory_bound']:.2f}% >= 10%")
        if bp.get("vector_compute", 0.0) >= 10.0:
            reasons.append(f"vector_compute={bp['vector_compute']:.2f}% >= 10%")
        if bp.get("cube_compute", 0.0) > 0.0:
            reasons.append(f"cube_compute={bp['cube_compute']:.2f}% > 0")
        if item_count > 0:
            reasons.append(f"mapped_items={item_count}")
        if not has_slo:
            reasons.append("无 slo_feasibility.json，默认启用")
        if reasons:
            return True, "；".join(reasons), None
        return False, None, "计算/访存/可消除开销占比均低于激活阈值且无映射项"

    if role == "comm_parallel":
        if world_size <= 1:
            return False, None, f"单卡场景 (world_size={world_size} <= 1)，裁剪多卡通信专家"
        reasons = []
        if bp.get("comm", 0.0) >= 3.0:
            reasons.append(f"comm={bp['comm']:.2f}% >= 3%")
        if comm_ms > 0:
            reasons.append(f"communication_ms={comm_ms:.2f}ms > 0")
        if item_count > 0:
            reasons.append(f"mapped_items={item_count}")
        if reasons:
            return True, "；".join(reasons), None
        return False, None, "多卡通信占比 <3%、communication_ms=0 且无并行映射项"

    if role == "memory_graph":
        reasons = []
        if oom_detected:
            reasons.append("oom_detected=true")
        if hbm_peak_pct >= 80.0:
            reasons.append(f"hbm_peak_pct={hbm_peak_pct:.1f}% >= 80%")
        if bp.get("launch_or_latency_bound", 0.0) >= 10.0:
            reasons.append(f"launch_or_latency_bound={bp['launch_or_latency_bound']:.2f}% >= 10%")
        if mode == "training":
            reasons.append("mode=training（默认检查显存/重计算/静态图）")
        if item_count > 0:
            reasons.append(f"mapped_items={item_count}")
        if reasons:
            return True, "；".join(reasons), None
        return False, None, "无 OOM、显存峰值 <80%、下发受限 <10%、非训练模式且无图/显存映射项"

    raise ValueError(f"未知专家角色: {role}")


def _build_waves(
    active_experts: list[str],
    experts_payload: dict[str, dict[str, Any]],
    devices: list[int],
    world_size: int,
) -> list[dict[str, Any]]:
    waves: list[dict[str, Any]] = []
    single_roles = [r for r in active_experts if experts_payload[r]["lease_mode"] == "single_card"]
    multi_roles = [r for r in active_experts if experts_payload[r]["lease_mode"] == "multi_card_exclusive"]

    if single_roles:
        sub_waves: list[dict[str, Any]] = []
        all_leases: list[dict[str, Any]] = []
        chunk = len(devices)
        for idx in range(0, len(single_roles), chunk):
            sub_idx = (idx // chunk) + 1
            batch = single_roles[idx : idx + chunk]
            leases = []
            for offset, role in enumerate(batch):
                dev = devices[offset]
                lease = {
                    "expert_role": role,
                    "edit_layer": experts_payload[role]["edit_layer"],
                    "devices": [dev],
                    "ascend_rt_visible_devices": str(dev),
                    "exclusive": True,
                    "sub_wave": sub_idx,
                    "item_ids": experts_payload[role]["item_ids"],
                }
                leases.append(lease)
                all_leases.append(lease)
            sub_waves.append({
                "sub_wave": sub_idx,
                "mode": "parallel_single_card",
                "leases": leases,
            })
        waves.append({
            "wave": 1,
            "name": "wave_1_single_card_parallel",
            "mode": "parallel_single_card",
            "description": "单卡无损/近无损专家并行筛选，每个专家独占 1 张空闲卡",
            "sub_waves": sub_waves,
            "leases": all_leases,
        })

    if multi_roles:
        lease_devices = devices[:world_size] if world_size > 0 else list(devices)
        warning = None
        if len(devices) < world_size:
            warning = (
                f"可用卡数 ({len(devices)}) 少于 world_size ({world_size})，"
                f"仅分配已有卡 {lease_devices}，执行前请补齐空闲卡"
            )
        multi_leases = []
        sub_waves = []
        for sub_idx, role in enumerate(multi_roles, 1):
            lease = {
                "expert_role": role,
                "edit_layer": experts_payload[role]["edit_layer"],
                "devices": list(lease_devices),
                "ascend_rt_visible_devices": ",".join(str(d) for d in lease_devices),
                "exclusive": True,
                "sub_wave": sub_idx,
                "item_ids": experts_payload[role]["item_ids"],
            }
            if warning:
                lease["warning"] = warning
            multi_leases.append(lease)
            sub_waves.append({
                "sub_wave": sub_idx,
                "mode": "exclusive_multi_card",
                "leases": [lease],
            })
        wave_entry: dict[str, Any] = {
            "wave": 2,
            "name": "wave_2_multi_card_exclusive",
            "mode": "exclusive_multi_card",
            "description": "多卡独占租约串行子波次（通信掩盖 / 多卡静态图与显存）",
            "sub_waves": sub_waves,
            "leases": multi_leases,
        }
        if warning:
            wave_entry["warning"] = warning
        waves.append(wave_entry)

    return waves


def build_plan(
    *,
    out_dir: str,
    devices: list[int],
    world_size: int = 1,
    slo_json: str | None = None,
    analysis_json: str | None = None,
    hbm_peak_pct: float = 0.0,
    oom_detected: bool = False,
    allow_lossy: bool = False,
) -> dict[str, Any]:
    slo_path = slo_json or os.path.join(out_dir, "artifacts", "slo_feasibility.json")
    analysis_path = analysis_json or os.path.join(out_dir, "artifacts", "optimization_analysis.json")

    slo = _load_json(slo_path)
    analysis = _load_json(analysis_path)
    has_slo = slo is not None
    has_analysis = analysis is not None

    mode = "inference"
    if slo and slo.get("mode") in ("inference", "training"):
        mode = slo["mode"]
    elif analysis and analysis.get("mode") in ("inference", "training"):
        mode = analysis["mode"]
    else:
        for fallback_rel in (os.path.join("agent", "input_check.json"), os.path.join("agent", "state.json"), "baseline.json"):
            fb = _load_json(os.path.join(out_dir, fallback_rel))
            if not isinstance(fb, dict):
                continue
            cand_m = fb.get("mode") or (fb.get("provided") or {}).get("mode") or (fb.get("goal") or {}).get("mode")
            if cand_m in ("inference", "training"):
                mode = cand_m
                break

    signals = _extract_roofline_signals(slo)
    raw_items = analysis.get("items", []) if analysis and isinstance(analysis.get("items"), list) else []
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

    recall_path = os.path.join(out_dir, "agent", "experience_recall.json")
    common_ids: list[str] = []
    common_cards: list[dict[str, Any]] = []
    recalled_by_role: dict[str, list[str]] = {r: [] for r in EXPERT_ORDER}
    recalled_cards_by_role: dict[str, list[dict[str, Any]]] = {r: [] for r in EXPERT_ORDER}
    if os.path.isfile(recall_path):
        try:
            with open(recall_path, "r", encoding="utf-8") as handle:
                recalled_entries = json.load(handle)
            if isinstance(recalled_entries, list):
                for entry in recalled_entries:
                    if not isinstance(entry, dict):
                        continue
                    if not allow_lossy and entry.get("precision_impact") == "lossy":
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
        except (OSError, json.JSONDecodeError):
            pass

    deferred_lossy: list[dict[str, Any]] = []
    routed_items: dict[str, list[dict[str, Any]]] = {role: [] for role in EXPERT_ORDER}

    for idx, item in enumerate(raw_items, 1):
        if not isinstance(item, dict):
            continue
        lossy_hits = match_lossy(item)
        if lossy_hits and not allow_lossy:
            deferred_lossy.append({
                "id": item.get("id") or f"item_{idx}",
                "name": item.get("name") or "",
                "category": item.get("category") or "",
                "matched_keywords": lossy_hits,
                "reason": LOSSY_REASON,
            })
            continue
        role = classify_expert(item)
        warmstart = is_warmstart_item(item)
        edit_layer = 0 if warmstart else EXPERT_SPECS[role]["edit_layer"]
        prio = item.get("priority_rank")
        priority_rank = prio if isinstance(prio, int) and not isinstance(prio, bool) else 9999 + idx
        routed_items[role].append({
            "id": item.get("id") or f"item_{idx}",
            "name": item.get("name") or "",
            "category": item.get("category") or "",
            "stage": item.get("stage") or "",
            "file_line": item.get("file_line") or "",
            "priority_rank": priority_rank,
            "warmstart": warmstart,
            "edit_layer": edit_layer,
            "expert_role": role,
            "precision_gate": EXPERT_SPECS[role]["precision_gate"],
            "lossy_override": bool(lossy_hits and allow_lossy),
        })

    experts_payload: dict[str, dict[str, Any]] = {}
    active_experts: list[str] = []
    pruned_experts: list[dict[str, Any]] = []
    unassigned_items: list[dict[str, Any]] = []
    stack_candidates: list[dict[str, Any]] = []

    for role in EXPERT_ORDER:
        spec = EXPERT_SPECS[role]
        items_for_role = sorted(routed_items[role], key=lambda x: (x["edit_layer"], x["priority_rank"], str(x["id"])))
        active, act_reason, prune_reason = _evaluate_activation(
            role,
            has_slo=has_slo,
            signals=signals,
            mode=mode,
            world_size=world_size,
            hbm_peak_pct=hbm_peak_pct,
            oom_detected=oom_detected,
            mapped_items=items_for_role,
        )
        if spec["base_lease_mode"] == "dynamic":
            lease_mode = "multi_card_exclusive" if world_size > 1 else "single_card"
        else:
            lease_mode = spec["base_lease_mode"]

        experts_payload[role] = {
            "display_name": spec["display_name"],
            "active": active,
            "edit_layer": spec["edit_layer"],
            "lease_mode": lease_mode,
            "precision_gate": spec["precision_gate"],
            "allowed_gate_tiers": list(spec["allowed_gate_tiers"]),
            "scope": spec["scope"],
            "activation_reason": act_reason,
            "prune_reason": prune_reason,
            "item_ids": [it["id"] for it in items_for_role] if active else [],
            "recalled_experience_ids": recalled_by_role.get(role, []),
            "recalled_experience_cards": recalled_cards_by_role.get(role, []),
            "common_experience_ids": list(common_ids),
            "effective_experience_cards": _dedup_cards(recalled_cards_by_role.get(role, []) + common_cards),
            "items": items_for_role if active else [],
        }

        if active:
            active_experts.append(role)
            stack_candidates.extend(items_for_role)
        else:
            pruned_experts.append({
                "expert_role": role,
                "edit_layer": spec["edit_layer"],
                "reason": prune_reason or "未满足激活条件",
                "skipped_item_ids": [it["id"] for it in items_for_role],
            })
            for it in items_for_role:
                unassigned_items.append({
                    **it,
                    "reason": f"所属专家 {role} 已裁剪: {prune_reason}",
                })

    stack_candidates.sort(key=lambda x: (x["edit_layer"], x["priority_rank"], str(x["id"])))
    layer0_warmstart = [
        {
            "id": it["id"],
            "name": it["name"],
            "expert_role": it["expert_role"],
            "edit_layer": 0,
            "priority_rank": it["priority_rank"],
            "file_line": it.get("file_line") or "",
            "note": "P5a/FIFO 队列启动前先冻结为统一起点基线",
        }
        for it in stack_candidates
        if it.get("warmstart")
    ]
    stack_order = [
        {
            "order": idx,
            "id": it["id"],
            "name": it["name"],
            "expert_role": it["expert_role"],
            "edit_layer": it["edit_layer"],
            "priority_rank": it["priority_rank"],
            "warmstart": it["warmstart"],
            "precision_gate": it["precision_gate"],
        }
        for idx, it in enumerate(stack_candidates, 1)
    ]

    waves = _build_waves(active_experts, experts_payload, devices, world_size)

    # P5b 冲突组预检：同一文件（归一化路径、剥离 :line 后缀，忽略 external:）出现 >=2 个待叠加项则标记
    file_buckets: dict[str, list[dict[str, Any]]] = {}
    for it in stack_candidates:
        raw_fl = str(it.get("file_line") or "").strip()
        if not raw_fl or raw_fl.lower() == "unknown" or raw_fl.startswith("external:"):
            continue
        norm_file = raw_fl.rsplit(":", 1)[0].strip() if ":" in raw_fl else raw_fl
        if norm_file:
            norm_file = os.path.normpath(norm_file).replace("\\", "/")
            file_buckets.setdefault(norm_file, []).append(it)
    conflict_groups = [
        {
            "file": fpath,
            "item_ids": [x["id"] for x in entries],
            "expert_roles": sorted({x["expert_role"] for x in entries}),
            "edit_layers": sorted({x["edit_layer"] for x in entries}),
            "note": "同文件多补丁，P5b 叠加前必须先执行 git apply --check 预检",
        }
        for fpath, entries in sorted(file_buckets.items())
        if len(entries) >= 2
    ]

    return {
        "schema_version": "2.0",
        "execution_mode": "single_concurrency_fifo_queue",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": mode,
        "world_size": world_size,
        "devices": devices,
        "lossless_only": not allow_lossy,
        "allow_lossy": allow_lossy,
        "inputs": {
            "slo_json": slo_path,
            "analysis_json": analysis_path,
            "has_slo": has_slo,
            "has_analysis": has_analysis,
            "hbm_peak_pct": hbm_peak_pct,
            "oom_detected": oom_detected,
        },
        "roofline_signals": signals,
        "common_experience_ids": common_ids,
        "common_experience_cards": common_cards,
        "experts": experts_payload,
        "active_experts": active_experts,
        "pruned_experts": pruned_experts,
        "layer0_warmstart": layer0_warmstart,
        "waves": waves,
        "stack_order": stack_order,
        "conflict_groups": conflict_groups,
        "deferred_lossy_items": deferred_lossy,
        "unassigned_items": unassigned_items,
        "summary": {
            "active_expert_count": len(active_experts),
            "pruned_expert_count": len(pruned_experts),
            "total_input_items": len(raw_items),
            "layer0_warmstart_count": len(layer0_warmstart),
            "scheduled_item_count": len(stack_order),
            "deferred_lossy_count": len(deferred_lossy),
            "unassigned_item_count": len(unassigned_items),
            "wave_count": len(waves),
            "conflict_group_count": len(conflict_groups),
        },
    }


def build_optimization_candidates(
    plan: dict[str, Any],
    analysis: dict[str, Any] | None,
    mode: str,
) -> dict[str, Any]:
    """从 expert_plan 与 optimization_analysis 自动派生符合 validate_artifacts::check_candidates 的候选清单。"""
    raw_by_id: dict[str, dict[str, Any]] = {}
    if isinstance(analysis, dict) and isinstance(analysis.get("items"), list):
        for raw in analysis["items"]:
            if isinstance(raw, dict) and raw.get("id"):
                raw_by_id[str(raw["id"])] = raw

    valid_intrusion = {"none", "low", "medium", "high"}
    candidates: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    rank = 1

    def _norm_gain(val: Any) -> str:
        if isinstance(val, list) and len(val) == 2:
            return f"{val[0]}%-{val[1]}%"
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return f"{val}%"
        return str(val) if val else "pending_measurement"

    for entry in plan.get("stack_order") or []:
        cid = str(entry.get("id") or "")
        if not cid or cid in used_ids:
            continue
        used_ids.add(cid)
        raw = raw_by_id.get(cid) or {}
        intr = str(raw.get("intrusion") or "low").strip().lower()
        if intr not in valid_intrusion:
            intr = "low"
        scope = str(raw.get("file_line") or raw.get("stage") or entry.get("expert_role") or "unknown")
        candidates.append({
            "id": cid,
            "category": "non_invasive",
            "priority_rank": rank,
            "name": str(raw.get("name") or entry.get("name") or cid),
            "why": str((raw.get("evidence") or {}).get("detail") if isinstance(raw.get("evidence"), dict) else raw.get("why") or f"{entry.get('expert_role')} 无损优化项"),
            "change": str(raw.get("change") or raw.get("name") or entry.get("name") or cid),
            "expected_gain": _norm_gain(raw.get("expected_gain_pct")),
            "expected_gain_basis": str(raw.get("gain_basis") or "profiling_share_x_elimination"),
            "change_scope": scope,
            "rollback": str(raw.get("rollback") or "关闭对应开关或 git revert"),
            "intrusion": intr,
            "expert_role": entry.get("expert_role"),
            "edit_layer": entry.get("edit_layer"),
            "warmstart": bool(entry.get("warmstart", False)),
            "experiment_spec": {
                "patch": f"patches/{cid}.patch",
                "command": "manage_worktree_lease.py run",
                "protocol": "p2_baseline_pair",
                "repeats": 3,
                "jitter_threshold_pct": 5,
                "precision_threshold": 0.999,
            },
        })
        rank += 1

    for lossy in plan.get("deferred_lossy_items") or []:
        cid = str(lossy.get("id") or "")
        if not cid or cid in used_ids:
            continue
        used_ids.add(cid)
        raw = raw_by_id.get(cid) or {}
        candidates.append({
            "id": cid,
            "category": "invasive_pending_decision",
            "priority_rank": rank,
            "name": str(lossy.get("name") or raw.get("name") or cid),
            "why": str(lossy.get("reason") or LOSSY_REASON),
            "change": str(raw.get("change") or lossy.get("name") or cid),
            "expected_gain": _norm_gain(raw.get("expected_gain_pct")),
            "expected_gain_basis": str(raw.get("gain_basis") or "theoretical"),
            "change_scope": str(raw.get("file_line") or lossy.get("category") or "invasive"),
            "rollback": str(raw.get("rollback") or "回退并保持无损配置"),
            "intrusion": "high",
        })
        rank += 1

    return {
        "schema_version": "1.0",
        "mode": mode if mode in ("inference", "training") else "inference",
        "generated_by": "plan_experts.py",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "items": candidates,
    }


def render_markdown(plan: dict[str, Any]) -> str:
    lines = [
        "# 4-Expert 无损多 Agent 优化执行计划",
        "",
        f"- **Schema**: `{plan['schema_version']}`",
        f"- **Mode**: `{plan['mode']}` | **world_size**: `{plan['world_size']}` | **devices**: `{plan['devices']}`",
        f"- **无损门禁 (`lossless_only`)**: `{plan['lossless_only']}`",
        f"- **活跃专家**: `{', '.join(plan['active_experts']) or '无'}`",
        f"- **调度项数**: `{plan['summary']['scheduled_item_count']}` / `{plan['summary']['total_input_items']}`（拦截有损项: `{plan['summary']['deferred_lossy_count']}`）",
        "",
        "## 1. Roofline 信号输入",
        "",
        f"- `computing_ms`: `{plan['roofline_signals']['computing_ms']}` | `communication_ms`: `{plan['roofline_signals']['communication_ms']}` | `free_ms`: `{plan['roofline_signals']['free_ms']}`",
        f"- `bound_profile`: `{json.dumps(plan['roofline_signals']['bound_profile'], ensure_ascii=False)}`",
        f"- `hbm_peak_pct`: `{plan['inputs']['hbm_peak_pct']}%` | `oom_detected`: `{plan['inputs']['oom_detected']}`",
        "",
        "## 2. 专家动态路由（+Add / -Prune）",
        "",
        "| 专家 | Layer | 状态 | 租约模式 | 精度门禁 | 路由项 | 激活/裁剪依据 |",
        "|---|---:|---|---|---|---|---|",
    ]
    for role in EXPERT_ORDER:
        ex = plan["experts"][role]
        status = "ACTIVE" if ex["active"] else "PRUNED"
        reason = ex["activation_reason"] if ex["active"] else ex["prune_reason"]
        ids = ", ".join(ex["item_ids"]) or "-"
        lines.append(
            f"| `{role}` | {ex['edit_layer']} | {status} | `{ex['lease_mode']}` | `{ex['precision_gate']}` | {ids} | {reason} |"
        )

    lines.extend(["", "## 2.5 Layer 0 前置 Warm-start 冻结基线", ""])
    if plan.get("layer0_warmstart"):
        for w0 in plan["layer0_warmstart"]:
            lines.append(f"- `{w0['id']}` · {w0['name']}（{w0['note']}）")
    else:
        lines.append("- 无额外 Layer 0 Warm-start 项。")

    lines.extend(["", "## 3. 异构卡租约波次（Wave Schedule）", ""])
    if not plan["waves"]:
        lines.append("- 无活跃波次。")
    for wave in plan["waves"]:
        lines.append(f"### Wave {wave['wave']}: `{wave['name']}` (`{wave['mode']}`)")
        lines.append("")
        if wave.get("warning"):
            lines.append(f"> WARNING: {wave['warning']}")
            lines.append("")
        for lease in wave["leases"]:
            lines.append(
                f"- Sub-wave `{lease['sub_wave']}` · `{lease['expert_role']}` (Layer {lease['edit_layer']}) → "
                f"`ASCEND_RT_VISIBLE_DEVICES={lease['ascend_rt_visible_devices']}` (exclusive=`{lease['exclusive']}`, items={lease['item_ids']})"
            )
        lines.append("")

    lines.extend([
        "## 4. P5b 确定性串行叠加顺序（Layer 0 → 4）",
        "",
        "| 顺序 | Item ID | 名称 | 专家 | Layer | Priority | Warmstart | 精度门禁 |",
        "|---:|---|---|---|---:|---:|---|---|",
    ])
    if plan["stack_order"]:
        for entry in plan["stack_order"]:
            lines.append(
                f"| {entry['order']} | `{entry['id']}` | {entry['name']} | `{entry['expert_role']}` | "
                f"{entry['edit_layer']} | {entry['priority_rank']} | `{entry['warmstart']}` | `{entry['precision_gate']}` |"
            )
    else:
        lines.append("| - | - | 无待叠加项 | - | - | - | - | - |")

    lines.extend(["", "## 5. 已拦截有损项（Deferred Lossy Items）", ""])
    if plan["deferred_lossy_items"]:
        lines.append("| Item ID | 名称 | Category | 命中关键词 | 原因 |")
        lines.append("|---|---|---|---|---|")
        for it in plan["deferred_lossy_items"]:
            lines.append(
                f"| `{it['id']}` | {it['name']} | `{it['category']}` | `{', '.join(it['matched_keywords'])}` | {it['reason']} |"
            )
    else:
        lines.append("- 无被拦截的有损项。")

    if plan.get("unassigned_items"):
        lines.extend(["", "## 5.2 已裁剪专家未分配项（Unassigned Items）", ""])
        lines.append("| Item ID | 名称 | 原路由专家 | 原因 |")
        lines.append("|---|---|---|---|")
        for u in plan["unassigned_items"]:
            lines.append(f"| `{u['id']}` | {u['name']} | `{u['expert_role']}` | {u.get('reason', '')} |")

    common_cards = plan.get("common_experience_cards") or []
    lines.extend(["", "## 5.5 内联经验卡片（Common + 专家专属）", ""])
    if common_cards:
        lines.append("### 通用经验 (`common_experience_cards`)")
        for c in common_cards:
            tag = " [ANTI-PATTERN]" if c.get("polarity") == "anti_pattern" else ""
            fb = f"（边界：{c['failure_boundary']}）" if c.get("failure_boundary") else ""
            lines.append(f"- `{c['id']}`{tag} {c['title']}{fb}")
    else:
        lines.append("- 通用经验：无")
    for role in EXPERT_ORDER:
        rcards = plan["experts"][role].get("recalled_experience_cards") or []
        if not rcards:
            continue
        lines.append(f"### `{role}` 专属经验 (`recalled_experience_cards`)")
        for c in rcards:
            tag = " [ANTI-PATTERN]" if c.get("polarity") == "anti_pattern" else ""
            fb = f"（边界：{c['failure_boundary']}）" if c.get("failure_boundary") else ""
            lines.append(f"- `{c['id']}`{tag} {c['title']}{fb}")

    lines.extend(["", "## 6. 潜在补丁冲突组（Conflict Groups）", ""])
    if plan.get("conflict_groups"):
        lines.append("| 文件 | 涉及 Items | 专家 | Layers | 说明 |")
        lines.append("|---|---|---|---|---|")
        for cg in plan["conflict_groups"]:
            ids_s = ", ".join(cg["item_ids"])
            roles_s = ", ".join(cg["expert_roles"])
            lines.append(
                f"| `{cg['file']}` | `{ids_s}` | `{roles_s}` | `{cg['edit_layers']}` | {cg['note']} |"
            )
    else:
        lines.append("- 无同文件多补丁冲突组。")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 4-Expert 无损多 Agent 优化计划与卡租约调度")
    parser.add_argument("--out-dir", required=True, help="输出目录")
    parser.add_argument("--devices", required=True, help="可用 NPU 卡列表，如 0,1,2,3")
    parser.add_argument("--world-size", type=int, default=1, help="训练/推理多卡并行规模（默认 1）")
    parser.add_argument("--slo-json", default=None, help="slo_feasibility.json 路径")
    parser.add_argument("--analysis-json", default=None, help="optimization_analysis.json 路径")
    parser.add_argument("--hbm-peak-pct", type=float, default=0.0, help="峰值显存占比 %%")
    parser.add_argument("--oom-detected", action="store_true", help="是否检测到 OOM")
    parser.add_argument("--allow-lossy", action="store_true", help="显式放行量化/Cache 等有损优化项")
    args = parser.parse_args()

    try:
        devices = _parse_devices(args.devices)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    if args.world_size < 1:
        print(json.dumps({"ok": False, "error": "--world-size 必须 >= 1"}, ensure_ascii=False), file=sys.stderr)
        return 2

    plan = build_plan(
        out_dir=args.out_dir,
        devices=devices,
        world_size=args.world_size,
        slo_json=args.slo_json,
        analysis_json=args.analysis_json,
        hbm_peak_pct=args.hbm_peak_pct,
        oom_detected=args.oom_detected,
        allow_lossy=args.allow_lossy,
    )

    artifacts_dir = os.path.join(args.out_dir, "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)
    json_path = os.path.join(artifacts_dir, "expert_plan.json")
    md_path = os.path.join(args.out_dir, "expert_plan.md")
    candidates_path = os.path.join(artifacts_dir, "optimization_candidates.json")

    analysis_obj = _load_json(args.analysis_json or os.path.join(args.out_dir, "artifacts", "optimization_analysis.json"))
    candidates_payload = build_optimization_candidates(plan, analysis_obj, plan["mode"])

    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(plan, handle, ensure_ascii=False, indent=2)
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write(render_markdown(plan))
    with open(candidates_path, "w", encoding="utf-8") as handle:
        json.dump(candidates_payload, handle, ensure_ascii=False, indent=2)

    print(json.dumps({
        "ok": True,
        "expert_plan_json": json_path,
        "expert_plan_md": md_path,
        "optimization_candidates_json": candidates_path,
        "execution_mode": plan["execution_mode"],
        "layer0_warmstart_count": len(plan["layer0_warmstart"]),
        "active_experts": plan["active_experts"],
        "pruned_experts": [p["expert_role"] for p in plan["pruned_experts"]],
        "deferred_lossy_count": plan["summary"]["deferred_lossy_count"],
        "wave_count": plan["summary"]["wave_count"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
