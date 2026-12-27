"""Tests for Scheme A (3-domain / 7-file) experience store taxonomy, stage recall, and inline expert cards."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "skills" / "npu-model-tuning" / "assets" / "experience"
EXPERIENCE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "experience.py"
PLAN_EXPERTS = ROOT / "skills" / "npu-op-optimize" / "scripts" / "plan_experts.py"
PLAN_SCOUTS = ROOT / "skills" / "npu-optimization-analysis" / "scripts" / "plan_p4_scouts.py"

VALID_SUB_CATEGORIES = {
    "roofline_profiling": {"pipeline_structure", "card_and_baseline", "profiler_and_roofline"},
    "env_setup": {"env_dependency", "migration_audit"},
    "optimization": {
        "layer0_warmstart",
        "patch_mechanism",
        "lossy_guardrail",
        "layer1_cpu_host",
        "layer2_npu_compute",
        "layer3_comm_parallel",
        "layer4_memory_graph",
        "distributed_runtime",
        "compiler_and_dtype",
        "lossy_deferred",
    },
}
SCOPE_LAYER_MAP = {
    "common": 0,
    "cpu_host": 1,
    "npu_compute": 2,
    "comm_parallel": 3,
    "memory_graph": 4,
}
EXPECTED_FILES = {
    "roofline-profiling.json": ("roofline_profiling", "orchestrator", 13),
    "env-setup.json": ("env_setup", "orchestrator", 18),
    "optimization/common.json": ("optimization", "common", 4),
    "optimization/cpu_host.json": ("optimization", "cpu_host", 11),
    "optimization/npu_compute.json": ("optimization", "npu_compute", 16),
    "optimization/comm_parallel.json": ("optimization", "comm_parallel", 9),
    "optimization/memory_graph.json": ("optimization", "memory_graph", 7),
}
VALID_PHASES = {"P0", "P1", "P2", "P3", "P4", "P5a", "P5b", "P7", "P7.5", "P8"}
VALID_PREC = {"lossless", "op_approx", "lossy", "n/a"}


def test_all_experience_entries_follow_scheme_a_layout_and_no_private_paths():
    # Old 3 files must be deleted
    for old_name in ("code-reading.json", "device-issues.json", "optimization-methods.json"):
        assert not (STORE / old_name).exists(), f"obsolete file still present: {old_name}"

    total = 0
    seen_ids = set()
    id_to_file = {}
    for rel, (cat, exp_scope, exp_count) in EXPECTED_FILES.items():
        fpath = STORE / rel
        assert fpath.is_file(), f"missing shard: {rel}"
        raw = fpath.read_text(encoding="utf-8")
        assert not re.search(r"(?:/mnt/|/home/|/root/|[A-Za-z]:\\Users\\|[A-Za-z]:/Users/)", raw, re.I), f"private path leaked in {rel}"
        assert "pkill -9" not in raw, f"unsafe blanket pkill leaked in {rel}"
        entries = json.loads(raw)
        assert isinstance(entries, list) and len(entries) == exp_count, f"{rel}: expected {exp_count}, got {len(entries)}"
        for e in entries:
            total += 1
            eid = e["id"]
            assert eid not in seen_ids, f"duplicate id {eid}"
            seen_ids.add(eid)
            id_to_file[eid] = (rel, e)
            assert e["category"] == cat, f"{eid}: category={e.get('category')} != {cat}"
            assert e["expert_scope"] == exp_scope, f"{eid}: expert_scope={e.get('expert_scope')} != {exp_scope}"
            assert e["sub_category"] in VALID_SUB_CATEGORIES[cat], f"bad sub_category on {eid}: {e.get('sub_category')}"
            assert e["polarity"] in {"positive", "anti_pattern"}
            assert e["precision_impact"] in VALID_PREC
            phases = e.get("sop_phases")
            assert isinstance(phases, list) and phases and set(phases) <= VALID_PHASES, f"bad sop_phases on {eid}"
            if cat == "optimization":
                assert e["expert_role"] == exp_scope, f"role mismatch on {eid}"
                assert e["edit_layer"] == SCOPE_LAYER_MAP[exp_scope], f"layer mismatch on {eid}"
            else:
                assert e["expert_role"] is None
                assert e["edit_layer"] is None
                assert e["precision_impact"] == "n/a"

    assert total == 78
    # Verify exact key placements
    assert id_to_file["opt-20261224-lossyguard"][0] == "optimization/common.json"
    assert id_to_file["opt-20261224-lossyguard"][1]["precision_impact"] == "lossless"
    assert id_to_file["dev-20261223-ecd2b6"][0] == "optimization/comm_parallel.json"
    assert id_to_file["dev-20261125-000012"][0] == "optimization/memory_graph.json"
    assert id_to_file["dev-20261125-000003"][0] == "optimization/npu_compute.json"
    assert id_to_file["dev-20261224-vecfma"][0] == "roofline-profiling.json"
    assert id_to_file["code-20260101-000004"][0] == "roofline-profiling.json"
    assert id_to_file["dev-20261125-000001"][0] == "env-setup.json"
    assert id_to_file["code-20261125-000001"][0] == "env-setup.json"
    assert "opt-20260101-000003" not in seen_ids


def test_experience_search_filters_by_role_include_common_phase_and_lossless(tmp_path: Path):
    r_host = subprocess.run(
        [sys.executable, str(EXPERIENCE), "search", "--expert-role", "cpu_host", "--lossless-only", "--all", "--limit", "50", "--json", str(tmp_path / "host.json")],
        capture_output=True, text=True, check=True,
    )
    assert r_host.returncode == 0
    host_entries = json.loads((tmp_path / "host.json").read_text(encoding="utf-8"))
    assert len(host_entries) == 11
    assert all(e["expert_scope"] == "cpu_host" and e["precision_impact"] != "lossy" for e in host_entries)

    r_comm = subprocess.run(
        [sys.executable, str(EXPERIENCE), "search", "--expert-role", "comm_parallel", "--include-common", "--all", "--limit", "50", "--json", str(tmp_path / "comm.json")],
        capture_output=True, text=True, check=True,
    )
    assert r_comm.returncode == 0
    comm_entries = json.loads((tmp_path / "comm.json").read_text(encoding="utf-8"))
    assert len(comm_entries) == 13  # 9 comm_parallel + 4 common
    assert all(e["category"] == "optimization" and e["expert_scope"] in {"comm_parallel", "common"} for e in comm_entries)
    assert "opt-20261224-lossyguard" in {e["id"] for e in comm_entries}
    assert "dev-20261223-ecd2b6" in {e["id"] for e in comm_entries}

    r_p3 = subprocess.run(
        [sys.executable, str(EXPERIENCE), "search", "--category", "roofline_profiling", "--phase", "P3", "--all", "--json", str(tmp_path / "p3.json")],
        capture_output=True, text=True, check=True,
    )
    assert r_p3.returncode == 0
    p3_entries = json.loads((tmp_path / "p3.json").read_text(encoding="utf-8"))
    assert {e["id"] for e in p3_entries} >= {"dev-20261224-vecfma", "dev-20261204-42d33f"}

    # lossy_guardrail must NOT be filtered out under --lossless-only
    r_common = subprocess.run(
        [sys.executable, str(EXPERIENCE), "search", "--expert-scope", "common", "--lossless-only", "--all", "--limit", "50", "--json", str(tmp_path / "common.json")],
        capture_output=True, text=True, check=True,
    )
    assert r_common.returncode == 0
    common_entries = json.loads((tmp_path / "common.json").read_text(encoding="utf-8"))
    assert "opt-20261224-lossyguard" in {e["id"] for e in common_entries}

    stats = subprocess.run([sys.executable, str(EXPERIENCE), "stats"], capture_output=True, text=True, check=True)
    assert "by category:" in stats.stdout
    assert "by expert_scope:" in stats.stdout
    assert "by sub_category:" in stats.stdout
    assert "by expert_role:" in stats.stdout
    assert "by precision_impact:" in stats.stdout


def test_plan_experts_and_scouts_inline_common_and_per_expert_cards(tmp_path: Path):
    (tmp_path / "agent").mkdir(parents=True, exist_ok=True)
    (tmp_path / "agent" / "experience_recall.json").write_text(
        json.dumps([
            {"id": "opt-common-1", "category": "optimization", "expert_scope": "common", "expert_role": "common", "precision_impact": "lossless", "polarity": "anti_pattern", "title": "No lossy", "action": "defer lossy", "failure_boundary": "without --allow-lossy"},
            {"id": "opt-warm-legacy", "category": "optimization", "expert_role": "warmstart", "precision_impact": "lossless", "polarity": "positive", "title": "Warmstart env", "action": "TASK_QUEUE_ENABLE=2"},
            {"id": "opt-20261224-h3sync", "category": "optimization", "expert_scope": "cpu_host", "expert_role": "cpu_host", "precision_impact": "lossless", "polarity": "positive", "title": "Eliminate nonzero", "action": "cache static indices"},
            {"id": "opt-20261222-dit003", "category": "optimization", "expert_scope": "npu_compute", "expert_role": "npu_compute", "precision_impact": "lossless", "polarity": "positive", "title": "Prefetch weights", "action": "use npu_prefetch"},
            {"id": "opt-lossy-synth", "category": "optimization", "expert_scope": "npu_compute", "expert_role": "npu_compute", "precision_impact": "lossy", "polarity": "positive", "title": "W8A8", "action": "quantize"},
            {"id": "rf-noise", "category": "roofline_profiling", "expert_scope": "orchestrator", "precision_impact": "n/a", "title": "Noise entry", "action": "ignore in experts"},
        ], ensure_ascii=False),
        encoding="utf-8",
    )
    res_e = subprocess.run(
        [sys.executable, str(PLAN_EXPERTS), "--out-dir", str(tmp_path), "--devices", "0,1"],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(res_e.stdout)["ok"] is True
    plan = json.loads((tmp_path / "artifacts" / "expert_plan.json").read_text(encoding="utf-8"))
    assert plan["common_experience_ids"] == ["opt-common-1", "opt-warm-legacy"]
    assert plan["experts"]["cpu_host"]["recalled_experience_ids"] == ["opt-20261224-h3sync"]
    assert plan["experts"]["npu_compute"]["recalled_experience_ids"] == ["opt-20261222-dit003"]
    assert [c["id"] for c in plan["experts"]["cpu_host"]["effective_experience_cards"]] == [
        "opt-20261224-h3sync", "opt-common-1", "opt-warm-legacy",
    ]
    assert plan["experts"]["cpu_host"]["effective_experience_cards"][1]["failure_boundary"] == "without --allow-lossy"
    assert "rf-noise" not in json.dumps(plan["experts"])
    assert "opt-lossy-synth" not in json.dumps(plan["experts"])
    assert "## 5.5 内联经验卡片" in (tmp_path / "expert_plan.md").read_text(encoding="utf-8")

    # Verify plan_p4_scouts.py also inlines common + per-expert cards
    res_s = subprocess.run(
        [sys.executable, str(PLAN_SCOUTS), "plan", "--out-dir", str(tmp_path), "--world-size", "2"],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(res_s.stdout)["ok"] is True
    scout_plan = json.loads((tmp_path / "artifacts" / "p4_scouts" / "scout_plan.json").read_text(encoding="utf-8"))
    assert scout_plan["common_experience_ids"] == ["opt-common-1", "opt-warm-legacy"]
    assert scout_plan["scouts"]["cpu_host"]["recalled_experience_ids"] == ["opt-20261224-h3sync"]
    assert [c["id"] for c in scout_plan["scouts"]["npu_compute"]["effective_experience_cards"]] == [
        "opt-20261222-dit003", "opt-common-1", "opt-warm-legacy",
    ]
    assert "## 1.5 内联经验卡片" in (tmp_path / "artifacts" / "p4_scouts" / "scout_plan.md").read_text(encoding="utf-8")
