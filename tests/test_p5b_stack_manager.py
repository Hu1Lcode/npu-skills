"""Tests for P5b 2-tier expert conflict triage, verified winner-swap, and P4 Round 2 seed export."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STACK_MGR = ROOT / "skills" / "npu-op-optimize" / "scripts" / "manage_stack_p5b.py"
PLAN_SCOUTS = ROOT / "skills" / "npu-optimization-analysis" / "scripts" / "plan_p4_scouts.py"


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _run(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
    )


def _setup_run(tmp_path: Path, items: list[dict]) -> Path:
    out_dir = tmp_path / "run"
    _write_json(out_dir / "artifacts" / "experiment_review.json", {
        "schema_version": "1.0",
        "mode": "inference",
        "reviews": [
            {"id": it["id"], "name": it["name"], "verdict": "accept", "actual_gain_pct": it["gain"]}
            for it in items
        ],
    })
    _write_json(out_dir / "artifacts" / "experiment_reports.json", {
        "schema_version": "1.0",
        "mode": "inference",
        "optimization_analysis_ref": "artifacts/optimization_analysis.json",
        "reports": [
            {
                "id": it["id"],
                "status": "completed",
                "expert_role": it["role"],
                "edit_layer": it["layer"],
                "change_scope": it.get("scope", [f"src/{it['id']}.py:10"]),
                "performance": {"metric": "e2e_ms", "gain_pct": it["gain"]},
            }
            for it in items
        ],
    })
    _write_json(out_dir / "artifacts" / "expert_plan.json", {
        "schema_version": "2.0",
        "conflict_groups": [],
        "stack_order": [
            {"id": it["id"], "expert_role": it["role"], "edit_layer": it["layer"], "priority_rank": idx + 1}
            for idx, it in enumerate(items)
        ],
    })
    return out_dir


def test_p5b_init_sorts_by_layer_then_standalone_gain_desc(tmp_path: Path):
    out_dir = _setup_run(tmp_path, [
        {"id": "M1", "name": "mem small", "role": "memory_graph", "layer": 4, "gain": 5.0},
        {"id": "N_small", "name": "npu small", "role": "npu_compute", "layer": 2, "gain": 2.5},
        {"id": "N_big", "name": "npu big", "role": "npu_compute", "layer": 2, "gain": 11.2},
        {"id": "H1", "name": "host sync", "role": "cpu_host", "layer": 1, "gain": 4.0},
    ])
    res = _run(STACK_MGR, "init", "--out-dir", str(out_dir))
    assert res.returncode == 0, res.stderr
    order = [x["id"] for x in json.loads(res.stdout)["queue_order"]]
    assert order == ["H1", "N_big", "N_small", "M1"]


def test_p5b_fast_prune_small_subsumed_item(tmp_path: Path):
    out_dir = _setup_run(tmp_path, [
        {"id": "H_big", "name": "big sync", "role": "cpu_host", "layer": 1, "gain": 6.0},
        {"id": "H_tiny", "name": "tiny sync", "role": "cpu_host", "layer": 1, "gain": 2.0},
    ])
    assert _run(STACK_MGR, "init", "--out-dir", str(out_dir)).returncode == 0
    r1 = _run(
        STACK_MGR, "record", "--out-dir", str(out_dir), "--item-id", "H_big",
        "--stacked-gain-pct", "6.0", "--cumulative-gain-pct", "6.0",
        "--significant", "true", "--p6-passed", "true",
    )
    assert r1.returncode == 0 and json.loads(r1.stdout)["decision"] == "kept"

    r2 = _run(
        STACK_MGR, "record", "--out-dir", str(out_dir), "--item-id", "H_tiny",
        "--stacked-gain-pct", "0.2", "--cumulative-gain-pct", "6.2",
        "--significant", "false", "--p6-passed", "true",
    )
    assert r2.returncode == 0, r2.stderr
    assert json.loads(r2.stdout)["decision"] == "dropped_subsumed"


def test_p5b_tier1_intra_expert_conflict_and_verified_swap(tmp_path: Path):
    out_dir = _setup_run(tmp_path, [
        {"id": "M_first", "name": "unset expandable", "role": "memory_graph", "layer": 4, "gain": 5.1},
        {"id": "M_second", "name": "resident layers", "role": "memory_graph", "layer": 4, "gain": 16.8},
    ])
    assert _run(STACK_MGR, "init", "--out-dir", str(out_dir)).returncode == 0
    # M_second sorted first in layer 4? Make M_first higher priority via explicit reverse order test:
    # Actually both are layer 4; let's force M_first first by recording M_second first? No, init sorts M_second first!
    # So use M_second kept, wait — test the realistic case where M_first is already in stack:
    out_dir2 = _setup_run(tmp_path / "case2", [
        {"id": "M_small", "name": "small mem opt", "role": "memory_graph", "layer": 4, "gain": 5.1},
        {"id": "M_big", "name": "big mem opt", "role": "memory_graph", "layer": 4, "gain": 16.8},
    ])
    # Swap standalone values post-init to simulate M_small having been kept before M_big
    assert _run(STACK_MGR, "init", "--out-dir", str(out_dir2)).returncode == 0
    sp = out_dir2 / "artifacts" / "p5b_stack.json"
    st = json.loads(sp.read_text(encoding="utf-8"))
    st["active_stack"] = [dict(q, status="kept", stacked_gain_pct=5.1) for q in st["queue"] if q["id"] == "M_small"]
    for q in st["queue"]:
        if q["id"] == "M_small":
            q["status"] = "kept"
    st["cumulative_gain_pct"] = 5.1
    sp.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")

    rec = _run(
        STACK_MGR, "record", "--out-dir", str(out_dir2), "--item-id", "M_big",
        "--stacked-gain-pct", "-12.0", "--cumulative-gain-pct", "-6.9",
        "--significant", "true", "--p6-passed", "false",
        "--failure-reason", "OOM due to allocator conflict",
    )
    assert rec.returncode == 0, rec.stderr
    d_rec = json.loads(rec.stdout)
    assert d_rec["decision"] == "triage_intra_expert"
    assert d_rec["triage"]["assigned_expert"] == "memory_graph"
    assert [s["id"] for s in d_rec["triage"]["suspects"]] == ["M_small"]

    # Reject non-improving swap (exit 2)
    bad_swap = _run(
        STACK_MGR, "resolve", "--out-dir", str(out_dir2), "--item-id", "M_big",
        "--action", "swap", "--evict-id", "M_small",
        "--measured-cumulative-gain-pct", "4.0", "--significant", "true", "--p6-passed", "true",
    )
    assert bad_swap.returncode == 2

    # Accept empirically winning swap
    ok_swap = _run(
        STACK_MGR, "resolve", "--out-dir", str(out_dir2), "--item-id", "M_big",
        "--action", "swap", "--evict-id", "M_small",
        "--measured-cumulative-gain-pct", "16.8", "--significant", "true", "--p6-passed", "true",
        "--rationale", "M_big beats M_small on full E2E",
    )
    assert ok_swap.returncode == 0, ok_swap.stderr
    d_ok = json.loads(ok_swap.stdout)
    assert d_ok["decision"] == "swapped_winner"
    assert d_ok["conflict_pair_recorded"]["winner_id"] == "M_big"
    assert d_ok["conflict_pair_recorded"]["loser_id"] == "M_small"


def test_p5b_tier1_escalate_to_tier2_cross_expert_swap_and_p4_round2_ingestion(tmp_path: Path):
    out_dir = _setup_run(tmp_path, [
        {"id": "N_nz", "name": "cache NZ", "role": "npu_compute", "layer": 2, "gain": 5.5, "scope": ["src/vae.py:10"]},
        {"id": "N_sw", "name": "swiglu", "role": "npu_compute", "layer": 2, "gain": 3.0, "scope": ["src/ffn.py:20"]},
        {"id": "M_graph", "name": "ACLGraph", "role": "memory_graph", "layer": 4, "gain": 14.0, "scope": ["src/runner.py:5"]},
    ])
    assert _run(STACK_MGR, "init", "--out-dir", str(out_dir)).returncode == 0
    assert _run(
        STACK_MGR, "record", "--out-dir", str(out_dir), "--item-id", "N_nz",
        "--stacked-gain-pct", "5.5", "--cumulative-gain-pct", "5.5",
        "--significant", "true", "--p6-passed", "true",
    ).returncode == 0
    assert _run(
        STACK_MGR, "record", "--out-dir", str(out_dir), "--item-id", "N_sw",
        "--stacked-gain-pct", "3.0", "--cumulative-gain-pct", "8.5",
        "--significant", "true", "--p6-passed", "true",
    ).returncode == 0

    # Add a memory_graph item? No, M_graph has no same-expert item in stack so goes straight to Tier 2!
    rec = _run(
        STACK_MGR, "record", "--out-dir", str(out_dir), "--item-id", "M_graph",
        "--stacked-gain-pct", "-5.0", "--cumulative-gain-pct", "3.5",
        "--significant", "true", "--p6-passed", "false",
        "--failure-reason", "OOM during capture",
        "--resource-hint", "hbm",
    )
    assert rec.returncode == 0, rec.stderr
    d_rec = json.loads(rec.stdout)
    assert d_rec["decision"] == "triage_cross_expert"
    assert d_rec["triage"]["suspects"][0]["expert_role"] == "npu_compute"

    # Evict N_nz (5.5%) in favor of M_graph (net stack 3.0 + 14.0 = 17.0 > 8.5)
    ok_swap = _run(
        STACK_MGR, "resolve", "--out-dir", str(out_dir), "--item-id", "M_graph",
        "--action", "swap", "--evict-id", "N_nz",
        "--measured-cumulative-gain-pct", "17.0", "--significant", "true", "--p6-passed", "true",
        "--rationale", "N_nz extra HBM blocked ACLGraph capture",
    )
    assert ok_swap.returncode == 0, ok_swap.stderr
    assert json.loads(ok_swap.stdout)["decision"] == "swapped_winner"

    # Verify Round 2 plan_p4_scouts.py ingests stack_conflict_pairs into compound_replan_seeds
    _write_json(out_dir / "baseline.json", {"mode": "inference", "baseline": {"mean_ms": 1000.0}, "stage_breakdown": {"stages": [{"name": "dit", "mean_ms": 800.0}]}})
    p4_r2 = _run(PLAN_SCOUTS, "plan", "--out-dir", str(out_dir), "--round", "2", "--world-size", "1")
    assert p4_r2.returncode == 0, p4_r2.stderr
    scout_plan = json.loads((out_dir / "artifacts" / "p4_scouts" / "scout_plan.json").read_text(encoding="utf-8"))
    triggers = [s.get("trigger") for s in scout_plan["compound_replan_seeds"]]
    assert "p5b_stack_conflict" in triggers


def test_p5b_escalate_from_tier1_to_tier2_and_adapt_and_enabler(tmp_path: Path):
    out_dir = _setup_run(tmp_path, [
        {"id": "N_base", "name": "fusion", "role": "npu_compute", "layer": 2, "gain": 6.0},
        {"id": "M_prev", "name": "tiling", "role": "memory_graph", "layer": 4, "gain": 2.0},
        {"id": "M_new", "name": "graph", "role": "memory_graph", "layer": 4, "gain": 10.0},
        {"id": "M_en", "name": "enabler opt", "role": "memory_graph", "layer": 4, "gain": 0.0},
    ])
    assert _run(STACK_MGR, "init", "--out-dir", str(out_dir)).returncode == 0
    assert _run(
        STACK_MGR, "record", "--out-dir", str(out_dir), "--item-id", "N_base",
        "--stacked-gain-pct", "6.0", "--cumulative-gain-pct", "6.0",
        "--significant", "true", "--p6-passed", "true",
    ).returncode == 0
    assert _run(
        STACK_MGR, "record", "--out-dir", str(out_dir), "--item-id", "M_en",
        "--stacked-gain-pct", "0.0", "--cumulative-gain-pct", "6.0",
        "--significant", "false", "--p6-passed", "true",
        "--retention-role", "enabler", "--enables", "M_new", "--compound-e2e-gain-pct", "10.0",
    ).returncode == 0
    # M_new fails with graph_break -> Tier 1 (M_en in memory_graph)
    rec = _run(
        STACK_MGR, "record", "--out-dir", str(out_dir), "--item-id", "M_new",
        "--stacked-gain-pct", "-2.0", "--cumulative-gain-pct", "4.0",
        "--significant", "true", "--p6-passed", "true",
        "--failure-reason", "graph break",
    )
    assert rec.returncode == 0 and json.loads(rec.stdout)["decision"] == "triage_intra_expert"

    # Escalate to Tier 2 (N_base in npu_compute)
    esc = _run(
        STACK_MGR, "escalate", "--out-dir", str(out_dir), "--item-id", "M_new",
        "--reason", "not caused by M_en; N_base dynamic branch broke graph",
        "--resource-hint", "graph_break",
    )
    assert esc.returncode == 0, esc.stderr
    d_esc = json.loads(esc.stdout)
    assert d_esc["decision"] == "triage_cross_expert"
    assert d_esc["triage"]["suspects"][0]["id"] == "N_base"

    # Adapt M_new to pass with positive net gain
    ad = _run(
        STACK_MGR, "resolve", "--out-dir", str(out_dir), "--item-id", "M_new",
        "--action", "adapt", "--measured-cumulative-gain-pct", "13.5",
        "--significant", "true", "--p6-passed", "true",
        "--rationale", "isolated graph capture around N_base dynamic branch",
    )
    assert ad.returncode == 0 and json.loads(ad.stdout)["decision"] == "kept_adapted"
