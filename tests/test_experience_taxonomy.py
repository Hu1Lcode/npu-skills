"""Tests for reorganized 3x14 experience store taxonomy and 4-Expert recall integration."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "skills" / "npu-model-tuning" / "assets" / "experience"
EXPERIENCE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "experience.py"
PLAN_EXPERTS = ROOT / "skills" / "npu-op-optimize" / "scripts" / "plan_experts.py"

VALID_SUB_CATEGORIES = {
    "code": {"pipeline_structure", "patch_mechanism", "migration_audit"},
    "device": {"env_dependency", "card_and_baseline", "profiler_and_roofline", "distributed_runtime", "compiler_and_dtype"},
    "optimization": {"layer0_warmstart", "layer1_cpu_host", "layer2_npu_compute", "layer3_comm_parallel", "layer4_memory_graph", "lossy_deferred"},
}
SUB_LAYER_MAP = {
    "layer0_warmstart": ("warmstart", 0),
    "layer1_cpu_host": ("cpu_host", 1),
    "layer2_npu_compute": ("npu_compute", 2),
    "layer3_comm_parallel": ("comm_parallel", 3),
    "layer4_memory_graph": ("memory_graph", 4),
    "lossy_deferred": ("npu_compute", 2),
}
VALID_PHASES = {"P0", "P1", "P2", "P3", "P4", "P5a", "P5b", "P7", "P7.5", "P8"}
VALID_PREC = {"lossless", "op_approx", "lossy", "n/a"}


def test_all_experience_entries_follow_3x14_taxonomy_and_no_private_paths():
    files = {
        "code": "code-reading.json",
        "device": "device-issues.json",
        "optimization": "optimization-methods.json",
    }
    total = 0
    seen_ids = set()
    for cat, fname in files.items():
        raw = (STORE / fname).read_text(encoding="utf-8")
        assert "/mnt/sfs_turbo/wjh/" not in raw, f"private path leaked in {fname}"
        entries = json.loads(raw)
        assert isinstance(entries, list) and entries
        for e in entries:
            total += 1
            eid = e["id"]
            assert eid not in seen_ids, f"duplicate id {eid}"
            seen_ids.add(eid)
            assert e["category"] == cat
            assert e["sub_category"] in VALID_SUB_CATEGORIES[cat], f"bad sub_category on {eid}: {e.get('sub_category')}"
            assert e["polarity"] in {"positive", "anti_pattern"}
            assert e["precision_impact"] in VALID_PREC
            phases = e.get("sop_phases")
            assert isinstance(phases, list) and phases and set(phases) <= VALID_PHASES, f"bad sop_phases on {eid}"
            if cat == "optimization":
                exp_role, exp_layer = SUB_LAYER_MAP[e["sub_category"]]
                assert e["expert_role"] == exp_role, f"role mismatch on {eid}"
                assert e["edit_layer"] == exp_layer, f"layer mismatch on {eid}"
            else:
                assert e["expert_role"] is None
                assert e["edit_layer"] is None
                assert e["precision_impact"] == "n/a"

    assert total >= 68
    # Verify deduplication and cross-category moves
    assert "opt-20260101-000003" not in seen_ids
    assert {"opt-20261222-dit001", "opt-20261222-dit002", "opt-20261222-dit003"} <= seen_ids
    assert {"dev-20261224-vecfma", "opt-20261224-h3sync", "opt-20261224-lossyguard"} <= seen_ids
    assert "dev-20261204-42d33f" in seen_ids
    assert "code-20260101-000004" in seen_ids


def test_experience_search_filters_by_role_subcategory_phase_and_lossless(tmp_path: Path):
    r_host = subprocess.run(
        [sys.executable, str(EXPERIENCE), "search", "--expert-role", "cpu_host", "--lossless-only", "--all", "--limit", "50", "--json", str(tmp_path / "host.json")],
        capture_output=True, text=True, check=True,
    )
    assert r_host.returncode == 0
    host_entries = json.loads((tmp_path / "host.json").read_text(encoding="utf-8"))
    assert host_entries
    assert all(e["expert_role"] == "cpu_host" and e["precision_impact"] != "lossy" for e in host_entries)

    r_npu = subprocess.run(
        [sys.executable, str(EXPERIENCE), "search", "--expert-role", "npu_compute", "--lossless-only", "--all", "--limit", "50", "--json", str(tmp_path / "npu.json")],
        capture_output=True, text=True, check=True,
    )
    assert r_npu.returncode == 0
    npu_entries = json.loads((tmp_path / "npu.json").read_text(encoding="utf-8"))
    assert all(e["id"] != "opt-20261224-lossyguard" for e in npu_entries)

    r_p3 = subprocess.run(
        [sys.executable, str(EXPERIENCE), "search", "--sub-category", "profiler_and_roofline", "--phase", "P3", "--all", "--json", str(tmp_path / "p3.json")],
        capture_output=True, text=True, check=True,
    )
    assert r_p3.returncode == 0
    p3_entries = json.loads((tmp_path / "p3.json").read_text(encoding="utf-8"))
    assert {e["id"] for e in p3_entries} >= {"dev-20261224-vecfma", "dev-20261204-42d33f"}

    stats = subprocess.run([sys.executable, str(EXPERIENCE), "stats"], capture_output=True, text=True, check=True)
    assert "by sub_category:" in stats.stdout
    assert "by expert_role:" in stats.stdout
    assert "by precision_impact:" in stats.stdout


def test_plan_experts_attaches_recalled_experience_ids_per_role(tmp_path: Path):
    (tmp_path / "agent").mkdir(parents=True, exist_ok=True)
    (tmp_path / "agent" / "experience_recall.json").write_text(
        json.dumps([
            {"id": "opt-20261224-h3sync", "expert_role": "cpu_host", "precision_impact": "lossless"},
            {"id": "opt-20261222-dit003", "expert_role": "npu_compute", "precision_impact": "lossless"},
            {"id": "opt-20261224-lossyguard", "expert_role": "npu_compute", "precision_impact": "lossy"},
        ], ensure_ascii=False),
        encoding="utf-8",
    )
    res = subprocess.run(
        [sys.executable, str(PLAN_EXPERTS), "--out-dir", str(tmp_path), "--devices", "0,1"],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(res.stdout)["ok"] is True
    plan = json.loads((tmp_path / "artifacts" / "expert_plan.json").read_text(encoding="utf-8"))
    assert plan["experts"]["cpu_host"]["recalled_experience_ids"] == ["opt-20261224-h3sync"]
    assert plan["experts"]["npu_compute"]["recalled_experience_ids"] == ["opt-20261222-dit003"]
