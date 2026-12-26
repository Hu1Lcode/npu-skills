"""Regression tests for the 10 end-to-end workflow logic fixes."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CALIBRATE = ROOT / "skills" / "npu-optimization-analysis" / "scripts" / "calibrate_hardware.py"
REVIEW = ROOT / "skills" / "npu-optimization-analysis" / "scripts" / "review_experiment_reports.py"
P4_SCOUTS = ROOT / "skills" / "npu-optimization-analysis" / "scripts" / "plan_p4_scouts.py"
P5B = ROOT / "skills" / "npu-op-optimize" / "scripts" / "manage_stack_p5b.py"
CHECK_REP = ROOT / "skills" / "npu-op-optimize" / "scripts" / "check_experiment_reports.py"
ROUTE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "route_task.py"
HARVEST = ROOT / "skills" / "npu-model-tuning" / "scripts" / "harvest_experience.py"
FINALIZE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "finalize_deliverables.py"
VALIDATE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "validate_artifacts.py"
SOP_STATE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "sop_state.py"
BASELINE_STATS = ROOT / "skills" / "npu-baseline-benchmark" / "scripts" / "baseline_stats.py"


def _write_json(path: Path, data: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _run(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True)


def _completed_report(item_id: str, gain: float, *, sig: bool = True, role: str = "npu_compute", layer: int = 2, tier: str = "full", **extra) -> dict:
    rep = {
        "id": item_id,
        "status": "completed",
        "experiment_type": "code_logic",
        "analysis_track": "both",
        "change_summary": item_id,
        "change_scope": [f"model/{item_id}.py:10"],
        "rollback": "revert",
        "expert_role": role,
        "edit_layer": layer,
        "tier": tier,
        "execution": {
            "phase": "screening",
            "device": {"npu_id": 0, "ascend_rt_visible_devices": "0", "exclusive": True},
            "worktree": "/tmp/wt",
            "cards_before": "before.json",
            "cards_after": "after.json",
        },
        "performance": {
            "metric": "e2e_ms",
            "baseline_value": 100.0,
            "candidate_value": 100.0 - gain,
            "gain_pct": gain,
            "jitter_pct": 0.5,
            "jitter_threshold_pct": 5.0,
            "repeat_count": 3,
            "significant": sig,
        },
        "precision": {"checked": True, "metric": "cosine", "threshold": 0.999, "passed": True},
        "p6_gate": {
            "passed": True,
            "precision_passed": True,
            "other_impacts": [{"name": "memory", "detail": "ok", "passed": True}],
            "notes": "ok",
        },
        "expectation": {"expected_gain_pct": [1.0, 10.0], "met": "yes", "reason": "ok"},
    }
    rep.update(extra)
    return rep


# Fix 1: eager Vector microbench does not falsely trigger hardware_anomaly
def test_fix1_calibrate_eager_vector_advisory_not_anomaly(tmp_path: Path):
    m = _write_json(tmp_path / "m.json", {
        "cube_tflops": 320.0,
        "hbm_bandwidth_gbps": 1440.0,
        "vector_tflops": 1.2,
        "vector_bench_mode": "eager_chained_fma",
    })
    out = tmp_path / "cal.json"
    res = _run(CALIBRATE, "--chip", "Ascend910B1", "--dtype", "bf16", "--measured-json", str(m), "--out", str(out))
    assert res.returncode == 0, res.stderr
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["hardware_anomaly"] is False
    assert data["advisory_notes"]
    # Achievable peak falls back to spec*factor instead of poisoned 1.2 TFLOPS
    assert data["achievable_peaks"]["vector_tflops"] > 10.0
    # Source aligns vx dtype with dt
    src = CALIBRATE.read_text(encoding="utf-8")
    assert "vx = torch.randn(vnumel, dtype=dt, device=dev)" in src


# Fix 2: review_experiment_reports passes verified P5a enabler through to P5b
def test_fix2_review_enabler_passthrough_and_screen_gate(tmp_path: Path):
    _write_json(tmp_path / "artifacts" / "optimization_analysis.json", {
        "mode": "inference",
        "items": [
            {"id": "EN1", "name": "mem enabler", "expected_gain_pct": [0.0, 5.0]},
            {"id": "EN_SCR", "name": "screen enabler", "expected_gain_pct": [0.0, 5.0]},
            {"id": "EN_BAD", "name": "unproven enabler", "expected_gain_pct": [0.0, 5.0]},
        ],
    })
    _write_json(tmp_path / "artifacts" / "experiment_reports.json", {
        "schema_version": "1.0",
        "mode": "inference",
        "optimization_analysis_ref": "artifacts/optimization_analysis.json",
        "reports": [
            _completed_report("EN1", 0.0, sig=False, retention_role="enabler", enables_item_ids=["BIG1"], compound_e2e_gain_pct=12.0),
            _completed_report("EN_SCR", 0.0, sig=False, tier="screen", retention_role="enabler", enables_item_ids=["BIG2"], compound_e2e_gain_pct=8.0),
            _completed_report("EN_BAD", 0.0, sig=False, retention_role="enabler", enables_item_ids=["BIG3"]),
        ],
    })
    res = _run(REVIEW, "--out-dir", str(tmp_path))
    assert res.returncode == 0, res.stderr
    rv = json.loads((tmp_path / "artifacts" / "experiment_review.json").read_text(encoding="utf-8"))
    by_id = {x["id"]: x for x in rv["reviews"]}
    assert by_id["EN1"]["verdict"] == "accept" and by_id["EN1"]["enabler_accept"] is True
    assert by_id["EN_SCR"]["verdict"] == "promote_to_full"
    assert by_id["EN_BAD"]["verdict"] == "retry"
    assert rv["summary"]["enabler_accept"] == 1


# Fix 3: Multi-round P5b extend preserves Round 1 active_stack & P4 merge archives prev round
def test_fix3_multi_round_p5b_extend_and_p4_archive(tmp_path: Path):
    out = tmp_path / "run"
    _write_json(out / "artifacts" / "optimization_analysis.json", {
        "schema_version": "2.0", "round": 1, "mode": "inference",
        "items": [{"id": "N1", "priority_rank": 1, "name": "norm", "category": "fusion", "stage": "dit_denoise", "component": "dit", "file_line": "model/a.py:1"}],
    })
    _write_json(out / "artifacts" / "experiment_reports.json", {
        "schema_version": "1.0", "mode": "inference", "optimization_analysis_ref": "artifacts/optimization_analysis.json",
        "reports": [_completed_report("N1", 10.0, role="npu_compute", layer=2)],
    })
    _write_json(out / "artifacts" / "experiment_review.json", {
        "mode": "inference", "reviews": [{"id": "N1", "verdict": "accept", "actual_gain_pct": 10.0}],
    })
    assert _run(P5B, "init", "--out-dir", str(out)).returncode == 0
    assert _run(P5B, "record", "--out-dir", str(out), "--item-id", "N1", "--stacked-gain-pct", "10.0", "--cumulative-gain-pct", "10.0", "--significant", "true", "--p6-passed", "true").returncode == 0

    # Round 2 plan & merge archives Round 1 artifacts
    _write_json(out / "baseline.json", {
        "mode": "inference", "baseline": {"mean_ms": 100.0, "valid": True},
        "stage_breakdown": {"probe_enabled": True, "stages": [{"name": "dit_denoise", "mean_ms": 80.0, "share_pct": 80.0}]},
    })
    assert _run(P4_SCOUTS, "plan", "--out-dir", str(out), "--round", "2").returncode == 0
    plan2 = json.loads((out / "artifacts" / "p4_scouts" / "scout_plan.json").read_text(encoding="utf-8"))
    assert "N1" in plan2["p5b_active_stack_ids"]

    for role in ("cpu_host", "npu_compute", "memory_graph"):
        items = []
        if role == "npu_compute":
            items = [{
                "id": "N2", "name": "rope v2", "category": "fusion", "stage": "dit_denoise",
                "component": "dit", "file_line": "model/b.py:2", "expected_gain_pct": [4.0, 8.0],
                "gain_basis": "profiling_share_x_elimination",
            }]
        _write_json(out / "artifacts" / "p4_scouts" / f"scout_{role}.json", {
            "expert_role": role,
            "audited_components": [{"component": "dit", "stage": "dit_denoise", "status": "verified_clean", "evidence_ref": "model/a.py:1"}],
            "items": items,
            "do_not_pursue": [],
        })
    assert _run(P4_SCOUTS, "merge", "--out-dir", str(out)).returncode == 0
    assert (out / "artifacts" / "rounds" / "round_1" / "optimization_analysis.json").is_file()
    assert (out / "artifacts" / "rounds" / "round_1" / "experiment_reports.json").is_file()

    # Extend P5b keeps N1 in active_stack and appends N2
    _write_json(out / "artifacts" / "experiment_reports.json", {
        "schema_version": "1.0", "mode": "inference", "optimization_analysis_ref": "artifacts/optimization_analysis.json",
        "reports": [_completed_report("N2", 6.0, role="npu_compute", layer=2)],
    })
    _write_json(out / "artifacts" / "experiment_review.json", {
        "mode": "inference", "reviews": [{"id": "N2", "verdict": "accept", "actual_gain_pct": 6.0}],
    })
    ext = _run(P5B, "extend", "--out-dir", str(out), "--round", "2")
    assert ext.returncode == 0, ext.stderr
    ext_data = json.loads(ext.stdout)
    assert ext_data["preserved_active_stack_ids"] == ["N1"]
    assert ext_data["added_queue_ids"] == ["N2"]

    # Check duplicate/unknown hint in check_experiment_reports
    bad = _run(CHECK_REP, "--out-dir", str(out))
    assert bad.returncode == 1


# Fix 4: Cumulative experience_recall_history.json survives P3 -> P4 overwrite
def test_fix4_cumulative_recall_history_feeds_r5(tmp_path: Path):
    out = tmp_path / "run"
    _write_json(out / "agent" / "input_check.json", {
        "status": "ok", "task": "end_to_end",
        "provided": {"mode": "inference", "repo": str(tmp_path), "entry": "run.sh"},
    })
    r_p3 = _run(ROUTE, "--task", "end_to_end", "--stage", "P3", "--out-dir", str(out), "--query", "roofline")
    assert r_p3.returncode == 0, r_p3.stderr
    p3_ids = {x["id"] for x in json.loads((out / "agent" / "experience_recall.json").read_text(encoding="utf-8"))}
    assert p3_ids

    r_p4 = _run(ROUTE, "--task", "end_to_end", "--stage", "P4", "--out-dir", str(out), "--query", "RMSNorm")
    assert r_p4.returncode == 0, r_p4.stderr
    p4_ids = {x["id"] for x in json.loads((out / "agent" / "experience_recall.json").read_text(encoding="utf-8"))}
    assert p4_ids and not (p3_ids & p4_ids)

    hist = json.loads((out / "agent" / "experience_recall_history.json").read_text(encoding="utf-8"))
    hist_ids = {x["id"] for x in hist}
    assert p3_ids <= hist_ids and p4_ids <= hist_ids

    dr = _run(HARVEST, "--out-dir", str(out), "--draft")
    assert dr.returncode == 0, dr.stderr
    drafts = json.loads((out / "agent" / "experience_candidates.draft.json").read_text(encoding="utf-8"))
    stub_ids = {d["update_id"] for d in drafts if "update_id" in d}
    assert p3_ids <= stub_ids and p4_ids <= stub_ids


# Fix 5: Enabler swap dependency guard & fast-prune excludes enablers
def test_fix5_p5b_enabler_swap_guard_and_fast_prune_filter(tmp_path: Path):
    out = tmp_path / "run"
    _write_json(out / "artifacts" / "optimization_analysis.json", {
        "mode": "inference",
        "items": [
            {"id": "EN", "name": "enabler", "priority_rank": 1, "file_line": "m/a.py:1"},
            {"id": "BIG", "name": "big", "priority_rank": 2, "file_line": "m/b.py:1"},
            {"id": "ALT", "name": "alt", "priority_rank": 3, "file_line": "m/c.py:1"},
            {"id": "TINY", "name": "tiny", "priority_rank": 4, "file_line": "m/d.py:1"},
        ],
    })
    _write_json(out / "artifacts" / "experiment_reports.json", {
        "schema_version": "1.0", "mode": "inference", "optimization_analysis_ref": "artifacts/optimization_analysis.json",
        "reports": [
            _completed_report("EN", 0.0, sig=False, role="memory_graph", layer=4, retention_role="enabler", enables_item_ids=["BIG"], compound_e2e_gain_pct=15.0),
            _completed_report("BIG", 15.0, role="memory_graph", layer=4),
            _completed_report("ALT", 8.0, role="memory_graph", layer=4),
            _completed_report("TINY", 1.0, role="memory_graph", layer=4),
        ],
    })
    _write_json(out / "artifacts" / "experiment_review.json", {
        "mode": "inference",
        "reviews": [
            {"id": "EN", "verdict": "accept", "actual_gain_pct": 0.0},
            {"id": "BIG", "verdict": "accept", "actual_gain_pct": 15.0},
            {"id": "ALT", "verdict": "accept", "actual_gain_pct": 8.0},
            {"id": "TINY", "verdict": "accept", "actual_gain_pct": 1.0},
        ],
    })
    assert _run(P5B, "init", "--out-dir", str(out)).returncode == 0
    assert _run(P5B, "record", "--out-dir", str(out), "--item-id", "BIG", "--stacked-gain-pct", "15.0", "--cumulative-gain-pct", "15.0", "--significant", "true", "--p6-passed", "true").returncode == 0
    assert _run(P5B, "record", "--out-dir", str(out), "--item-id", "EN", "--stacked-gain-pct", "0.0", "--cumulative-gain-pct", "15.0", "--significant", "false", "--p6-passed", "true", "--retention-role", "enabler", "--enables", "BIG", "--compound-e2e-gain-pct", "15.0").returncode == 0

    # TINY (1%) must still fast-prune despite 0% EN in stack
    t_res = _run(P5B, "record", "--out-dir", str(out), "--item-id", "TINY", "--stacked-gain-pct", "0.0", "--cumulative-gain-pct", "15.0", "--significant", "false", "--p6-passed", "true")
    assert t_res.returncode == 0
    assert json.loads(t_res.stdout)["decision"] == "dropped_subsumed"

    # ALT hits regression -> Tier 1 triage -> cannot swap out EN while BIG depends on it
    a_res = _run(P5B, "record", "--out-dir", str(out), "--item-id", "ALT", "--stacked-gain-pct", "-2.0", "--cumulative-gain-pct", "13.0", "--significant", "true", "--p6-passed", "true", "--failure-reason", "conflict")
    assert a_res.returncode == 0
    blocked_swap = _run(P5B, "resolve", "--out-dir", str(out), "--item-id", "ALT", "--action", "swap", "--evict-id", "EN", "--measured-cumulative-gain-pct", "20.0", "--significant", "true", "--p6-passed", "true")
    assert blocked_swap.returncode == 2
    assert "BIG" in blocked_swap.stderr


# Fix 6: finalize_deliverables --prune blocks before R5 / unresolved P5b triage
def test_fix6_finalize_prune_safety_gate(tmp_path: Path):
    out = tmp_path / "run"
    out.mkdir(parents=True, exist_ok=True)
    (out / "final_report.md").write_text("# Final\n", encoding="utf-8")
    _write_json(out / "agent" / "experience_recall_history.json", [{"id": "opt-1"}])
    res_r5 = _run(FINALIZE, "--out-dir", str(out), "--prune")
    assert res_r5.returncode == 1
    assert "R5" in res_r5.stderr
    assert (out / "agent" / "experience_recall_history.json").is_file()

    # Complete R5 but leave P5b pending_triage -> still blocked
    _write_json(out / "agent" / "experience_harvest.json", {"status": "no_update"})
    _write_json(out / "artifacts" / "p5b_stack.json", {"schema_version": "1.0", "queue": [], "active_stack": [], "pending_triage": {"item_id": "X"}})
    res_p5b = _run(FINALIZE, "--out-dir", str(out), "--prune")
    assert res_p5b.returncode == 1
    assert "pending_triage" in res_p5b.stderr

    # Explicit --force-prune overrides
    res_force = _run(FINALIZE, "--out-dir", str(out), "--prune", "--force-prune")
    assert res_force.returncode == 0, res_force.stderr
    assert not (out / "agent").exists()


# Fix 7: validate_artifacts warns in P3 and blocks P5 on hardware_anomaly
def test_fix7_validate_blocks_p5_on_hardware_anomaly_unless_approved(tmp_path: Path):
    out = tmp_path / "run"
    _write_json(out / "artifacts" / "slo_feasibility.json", {
        "schema_version": "2.0",
        "hardware": {"calibration": {"hardware_anomaly": True, "anomaly_reasons": ["Cube 降频"]}},
        "verdict": {"state": "feasible"},
    })
    (out / "optimization_ledger.md").write_text("# ledger\n", encoding="utf-8")
    _write_json(out / "artifacts" / "optimization_candidates.json", {"mode": "inference", "items": []})
    p3 = json.loads(_run(VALIDATE, "--out-dir", str(out), "--stage", "P3").stdout)
    assert any("hardware_anomaly" in w for w in p3["warnings"])

    p5_blocked = json.loads(_run(VALIDATE, "--out-dir", str(out), "--stage", "P5").stdout)
    assert any("hardware_anomaly" in e for e in p5_blocked["errors"])

    _write_json(out / "agent" / "hardware_decision.json", {"status": "approved"})
    p5_ok = json.loads(_run(VALIDATE, "--out-dir", str(out), "--stage", "P5").stdout)
    assert not any("hardware_anomaly" in e for e in p5_ok["errors"])


# Fix 8: validate_artifacts checks p5b_stack.json unresolved triage / pending in P5 & P7
def test_fix8_validate_p5b_stack_blocks_open_triage_and_pending(tmp_path: Path):
    out = tmp_path / "run"
    _write_json(out / "artifacts" / "p5b_stack.json", {
        "schema_version": "1.0",
        "queue": [{"id": "X1", "status": "triaging"}, {"id": "X2", "status": "pending"}],
        "active_stack": [{"id": "EN", "retention_role": "enabler", "enables_item_ids": ["GONE"]}],
        "pending_triage": {"item_id": "X1"},
    })
    p7 = json.loads(_run(VALIDATE, "--out-dir", str(out), "--stage", "P7").stdout)
    assert any("pending_triage" in e for e in p7["errors"])
    assert any("triaging" in e for e in p7["errors"])
    assert any("pending" in e for e in p7["errors"])
    assert any("Enabler EN" in w for w in p7["warnings"])


# Fix 9: sop_state next-round guards training seconds vs ms and auto-detects replan seeds
def test_fix9_sop_state_next_round_unit_guard_and_auto_replan(tmp_path: Path):
    out = tmp_path / "train"
    assert _run(SOP_STATE, "init", "--out-dir", str(out), "--repo", str(tmp_path), "--mode", "training", "--metric", "s_per_step", "--target", "<= 2.0").returncode == 0
    assert _run(SOP_STATE, "advance", "--out-dir", str(out), "--to", "P5").returncode == 0
    _write_json(out / "artifacts" / "slo_feasibility.json", {"bounds": {"T_hw_achievable": {"value_ms": 1800.0}}})

    # Mistaken seconds (2.5 instead of 2500) rejected
    bad_unit = _run(SOP_STATE, "next-round", "--out-dir", str(out), "--gain-pct", "5.0", "--current-metric-ms", "2.5")
    assert bad_unit.returncode == 1
    assert "毫秒" in bad_unit.stderr

    # Auto-detects p5b_stack conflict pairs even when --has-replan omitted and --remaining-candidates 0
    _write_json(out / "artifacts" / "p5b_stack.json", {"stack_conflict_pairs": [{"winner_id": "A", "loser_id": "B"}]})
    ok_nr = _run(SOP_STATE, "next-round", "--out-dir", str(out), "--gain-pct", "0.2", "--current-metric-ms", "2500.0", "--remaining-candidates", "0")
    assert ok_nr.returncode == 0, ok_nr.stderr
    data = json.loads(ok_nr.stdout)
    assert data["action"] == "continue"
    assert data["auto_detected_replan_seeds"] == 1


# Fix 10: baseline_stats clarifies paired_significant vs exceeds_unpaired_noise_floor
def test_fix10_baseline_stats_clarifies_paired_vs_unpaired_floor():
    res = _run(
        BASELINE_STATS,
        "--control", "100.0", "104.0", "98.0",
        "--candidate", "98.5", "102.5", "96.5",
        "--order", "AB,BA,AB",
    )
    assert res.returncode == 1 or res.returncode == 0
    data = json.loads(res.stdout)
    assert "paired_significant" in data
    assert data["paired_significant"] == data["significant"]
    assert data["exceeds_unpaired_noise_floor"] is False
    assert data["significance_basis"] == "paired_student_t_95ci"
