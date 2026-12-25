"""Regression tests for 4-expert P4 scouting, dual-track threshold, compound replan,
long-tail op_families, and hard-capped 3-round re-profiling loop."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLAN_SCOUTS = ROOT / "skills" / "npu-optimization-analysis" / "scripts" / "plan_p4_scouts.py"
CHECK_OA = ROOT / "skills" / "npu-optimization-analysis" / "scripts" / "check_optimization_analysis.py"
REVIEW = ROOT / "skills" / "npu-optimization-analysis" / "scripts" / "review_experiment_reports.py"
PROF_SUM = ROOT / "skills" / "npu-profiling" / "scripts" / "profile_summary.py"
SOP_STATE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "sop_state.py"
VALIDATE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "validate_artifacts.py"


def _run(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
    )


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _seed_baseline(out_dir: Path, jitter_pct: float = 1.0) -> None:
    _write_json(
        out_dir / "baseline.json",
        {
            "mode": "inference",
            "baseline": {"valid": True, "metric": "e2e_ms", "mean_ms": 35000.0, "jitter_pct": jitter_pct},
            "stage_breakdown": {
                "probe_enabled": True,
                "stages": [
                    {"name": "dit_denoise", "component": "dit_backbone", "mean_ms": 24500.0, "share_pct": 70.0},
                    {"name": "vae_decode", "component": "video_vae", "mean_ms": 7700.0, "share_pct": 22.0},
                    {"name": "prompt_encode", "component": "text_encoder", "mean_ms": 2800.0, "share_pct": 8.0},
                ],
            },
        },
    )


def _manifest(purpose: str) -> dict:
    return {
        "purpose": purpose,
        "command": "python run.py",
        "env": {},
        "warmup": 1,
        "active": 5,
        "denoise_steps": 5,
        "profiler_config": {"level": "Level1"},
        "versions": {"torch_npu": "2.10"},
        "model": "MiniMax-H3",
        "rank": 0,
        "input_spec": {"h": 768, "w": 1344},
        "timestamp": "2026-12-25T00:00:00Z",
    }


def test_p4_scouts_plan_prunes_comm_on_single_card_and_rejects_round_4(tmp_path: Path):
    out_dir = tmp_path / "run"
    _seed_baseline(out_dir)

    bad = _run(PLAN_SCOUTS, "plan", "--out-dir", str(out_dir), "--round", "4")
    assert bad.returncode == 2

    res1 = _run(PLAN_SCOUTS, "plan", "--out-dir", str(out_dir), "--world-size", "1")
    assert res1.returncode == 0, res1.stderr
    d1 = json.loads(res1.stdout)
    assert "comm_parallel" not in d1["active_scouts"]
    assert set(d1["active_scouts"]) == {"cpu_host", "npu_compute", "memory_graph"}
    assert set(d1["required_components"]) == {"dit_backbone", "video_vae", "text_encoder"}

    res8 = _run(PLAN_SCOUTS, "plan", "--out-dir", str(out_dir), "--world-size", "8")
    assert res8.returncode == 0, res8.stderr
    d8 = json.loads(res8.stdout)
    assert "comm_parallel" in d8["active_scouts"]


def test_p4_scouts_merge_enforces_coverage_dual_track_and_lossless(tmp_path: Path):
    out_dir = tmp_path / "run"
    _seed_baseline(out_dir, jitter_pct=1.0)
    assert _run(PLAN_SCOUTS, "plan", "--out-dir", str(out_dir), "--world-size", "8").returncode == 0

    scout_dir = out_dir / "artifacts" / "p4_scouts"
    # Missing video_vae coverage must fail merge!
    _write_json(
        scout_dir / "scout_npu_compute.json",
        {
            "expert_role": "npu_compute",
            "audited_components": [
                {"component": "dit_backbone", "stage": "dit_denoise", "status": "verified_clean", "evidence_ref": "dit.py:12"},
                {"component": "text_encoder", "stage": "prompt_encode", "status": "verified_clean", "evidence_ref": "te.py:8"},
            ],
            "items": [],
            "do_not_pursue": [],
        },
    )
    fail = _run(PLAN_SCOUTS, "merge", "--out-dir", str(out_dir))
    assert fail.returncode == 1
    assert "video_vae" in fail.stderr

    # Now cover video_vae with a stage-track lossless item (15% of 22% = 3.3% global),
    # plus a micro-noise item (<2% global & <10% stage) and a lossy TeaCache item.
    _write_json(
        scout_dir / "scout_npu_compute.json",
        {
            "expert_role": "npu_compute",
            "audited_components": [
                {"component": "dit_backbone", "stage": "dit_denoise", "status": "verified_clean", "evidence_ref": "dit.py:12"},
                {"component": "text_encoder", "stage": "prompt_encode", "status": "verified_clean", "evidence_ref": "te.py:8"},
                {"component": "video_vae", "stage": "vae_decode", "status": "has_candidates", "evidence_ref": "vae.py:55"},
            ],
            "items": [
                {
                    "id": "OA-VAE-01",
                    "name": "VideoVAE SwiGLU + FP16 FRACTAL_NZ pre-cast",
                    "analysis_track": "code_logic",
                    "category": "fusion",
                    "stage": "vae_decode",
                    "component": "video_vae",
                    "file_line": "video_vae/decoder.py:120",
                    "stage_gain_pct": [10.0, 15.0],
                    "confidence": "high",
                    "intrusion": "low",
                    "effort": "low",
                    "auto_execute": True,
                },
                {
                    "id": "OA-MICRO-01",
                    "name": "Tiny micro tweak",
                    "analysis_track": "code_logic",
                    "category": "other",
                    "stage": "vae_decode",
                    "component": "video_vae",
                    "file_line": "video_vae/decoder.py:200",
                    "expected_gain_pct": [0.1, 0.5],
                    "stage_gain_pct": [1.0, 2.0],
                    "gain_basis": "theoretical",
                    "confidence": "medium",
                },
                {
                    "id": "OA-LOSSY-01",
                    "name": "Enable TeaCache skip steps",
                    "analysis_track": "code_logic",
                    "category": "other",
                    "stage": "dit_denoise",
                    "component": "dit_backbone",
                    "file_line": "dit/blocks.py:88",
                    "expected_gain_pct": [15.0, 25.0],
                    "gain_basis": "theoretical",
                    "confidence": "high",
                },
            ],
            "do_not_pursue": [],
        },
    )
    ok = _run(PLAN_SCOUTS, "merge", "--out-dir", str(out_dir), "--write-md")
    assert ok.returncode == 0, ok.stderr
    summary = json.loads(ok.stdout)
    assert summary["candidate_count"] == 1
    assert summary["do_not_pursue_count"] == 2

    oa = json.loads((out_dir / "artifacts" / "optimization_analysis.json").read_text(encoding="utf-8"))
    assert oa["items"][0]["id"] == "OA-VAE-01"
    assert oa["items"][0]["expected_gain_pct"] == [2.2, 3.3]

    chk = _run(CHECK_OA, "--out-dir", str(out_dir), "--require-component-coverage")
    assert chk.returncode == 0, chk.stdout


def test_review_experiment_reports_compound_replan(tmp_path: Path):
    out_dir = tmp_path / "run"
    _write_json(
        out_dir / "artifacts" / "optimization_analysis.json",
        {
            "mode": "inference",
            "items": [
                {"id": "OA-HP-OOM", "name": "DLO 50-layer resident", "expected_gain_pct": [15.0, 32.0]},
                {"id": "OA-HP-HOOK", "name": "Disable offload hook", "expected_gain_pct": [12.0, 25.0]},
                {"id": "OA-LOW-NEG", "name": "Small tweak", "expected_gain_pct": [2.0, 5.0]},
            ],
        },
    )
    _write_json(
        out_dir / "artifacts" / "experiment_reports.json",
        {
            "schema_version": "1.0",
            "mode": "inference",
            "optimization_analysis_ref": "artifacts/optimization_analysis.json",
            "reports": [
                {
                    "id": "OA-HP-OOM",
                    "status": "failed",
                    "failure_reason": "warmup decode OOM due to allocator fragmentation",
                    "retry_count": 0,
                },
                {
                    "id": "OA-HP-HOOK",
                    "status": "completed",
                    "performance": {"gain_pct": -31.9, "jitter_pct": 1.0, "jitter_threshold_pct": 5.0, "significant": True},
                    "precision": {"checked": True, "passed": True},
                    "p6_gate": {"passed": True, "notes": "request boundary offload staging spike"},
                },
                {
                    "id": "OA-LOW-NEG",
                    "status": "completed",
                    "performance": {"gain_pct": -2.5, "jitter_pct": 1.0, "jitter_threshold_pct": 5.0, "significant": True},
                    "precision": {"checked": True, "passed": True},
                    "p6_gate": {"passed": True, "notes": "ok"},
                },
            ],
        },
    )
    res = _run(REVIEW, "--out-dir", str(out_dir))
    assert res.returncode == 0, res.stderr
    rev = json.loads((out_dir / "artifacts" / "experiment_review.json").read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in rev["reviews"]}
    assert by_id["OA-HP-OOM"]["verdict"] == "replan"
    assert by_id["OA-HP-OOM"]["next_action"] == "compound_replan"
    assert by_id["OA-HP-HOOK"]["verdict"] == "replan"
    assert by_id["OA-HP-HOOK"]["next_action"] == "compound_replan"
    assert by_id["OA-LOW-NEG"]["verdict"] == "rollback"
    assert rev["summary"]["compound_replan"] == 2
    assert len(rev["compound_replan_candidates"]) == 2
    assert "Compound Replan" in (out_dir / "experiment_review.md").read_text(encoding="utf-8")


def test_p4_round2_delta_mode_ingests_compound_seed_and_excludes_old(tmp_path: Path):
    out_dir = tmp_path / "run"
    _seed_baseline(out_dir)
    _write_json(
        out_dir / "artifacts" / "optimization_analysis.json",
        {
            "mode": "inference",
            "items": [
                {"id": "OA-01", "name": "DLO resident", "file_line": "dit.py:10", "category": "memory"},
                {"id": "OA-02", "name": "Env tuning", "file_line": "env.sh:1", "category": "env"},
            ],
        },
    )
    _write_json(
        out_dir / "artifacts" / "experiment_review.json",
        {
            "reviews": [
                {"id": "OA-02", "verdict": "accept"},
                {"id": "OA-01", "verdict": "replan", "compound_replan": {"source_item_id": "OA-01", "trigger": "oom_or_allocator_coupling", "suggested_pairing": "pair with expandable_segments:True"}},
            ],
            "compound_replan_candidates": [
                {"source_item_id": "OA-01", "trigger": "oom_or_allocator_coupling", "suggested_pairing": "pair with expandable_segments:True"}
            ],
        },
    )
    _write_json(
        out_dir / "artifacts" / "profile_compare_round_2.json",
        {"new_top_kernels": [{"name": "aclnnSwiGLU"}]},
    )

    p2 = _run(PLAN_SCOUTS, "plan", "--out-dir", str(out_dir), "--round", "2")
    assert p2.returncode == 0, p2.stderr
    plan_data = json.loads((out_dir / "artifacts" / "p4_scouts" / "scout_plan.json").read_text(encoding="utf-8"))
    assert plan_data["active_profile_dir"] == "prof/round_2"
    assert "OA-02" in plan_data["excluded_item_ids"]
    assert len(plan_data["compound_replan_seeds"]) == 1
    assert len(plan_data["migrated_hotspots"]) == 1

    _write_json(
        out_dir / "artifacts" / "p4_scouts" / "scout_memory_graph.json",
        {
            "expert_role": "memory_graph",
            "audited_components": [
                {"component": "dit_backbone", "stage": "dit_denoise", "status": "has_candidates", "evidence_ref": "dit.py:10"},
                {"component": "video_vae", "stage": "vae_decode", "status": "verified_clean", "evidence_ref": "vae.py:5"},
                {"component": "text_encoder", "stage": "prompt_encode", "status": "verified_clean", "evidence_ref": "te.py:5"},
            ],
            "items": [
                {
                    "id": "OA-02",
                    "name": "Duplicate env tuning",
                    "file_line": "env.sh:1",
                    "category": "env",
                    "stage": "dit_denoise",
                    "component": "dit_backbone",
                    "expected_gain_pct": [2.0, 4.0],
                    "gain_basis": "experience",
                },
                {
                    "id": "OA-01-COMPOUND",
                    "name": "DLO 50-layer resident + expandable_segments:True",
                    "file_line": "dit.py:10",
                    "category": "memory",
                    "stage": "dit_denoise",
                    "component": "dit_backbone",
                    "compound_of": ["OA-01"],
                    "expected_gain_pct": [10.0, 18.0],
                    "gain_basis": "experience",
                },
            ],
        },
    )
    m2 = _run(PLAN_SCOUTS, "merge", "--out-dir", str(out_dir))
    assert m2.returncode == 0, m2.stderr
    oa = json.loads((out_dir / "artifacts" / "optimization_analysis.json").read_text(encoding="utf-8"))
    assert [it["id"] for it in oa["items"]] == ["OA-01-COMPOUND"]


def test_sop_state_max_3_rounds_and_validate_round_manifest(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    out_dir = tmp_path / "out"

    # Hard cap rejects > 3
    bad_init = _run(SOP_STATE, "init", "--out-dir", str(out_dir), "--repo", str(repo), "--max-rounds", "4")
    assert bad_init.returncode == 1

    assert _run(SOP_STATE, "init", "--out-dir", str(out_dir), "--repo", str(repo), "--max-rounds", "3").returncode == 0
    _write_json(out_dir / "artifacts" / "slo_feasibility.json", {"bounds": {"T_hw_achievable": {"value_ms": 20000.0}}})

    # Round 1 -> Round 2 requires prof/round_2/manifest.json in P4!
    assert _run(SOP_STATE, "advance", "--out-dir", str(out_dir), "--to", "P5").returncode == 0
    nr1 = _run(SOP_STATE, "next-round", "--out-dir", str(out_dir), "--gain-pct", "6.0", "--current-metric-ms", "30000.0")
    assert nr1.returncode == 0, nr1.stderr
    d1 = json.loads(nr1.stdout)
    assert d1["action"] == "continue" and d1["round"] == 2 and d1["required_profile_dir"] == "prof/round_2"

    (out_dir / "profiling_analysis.md").write_text("# prof\n", encoding="utf-8")
    (out_dir / "optimization_analysis.md").write_text("## 1.\n## 2.\n## 3.\n## 4.\n## 5.\n分析轨道 来源 预期收益 do_not_pursue\n", encoding="utf-8")
    val_miss = _run(VALIDATE, "--out-dir", str(out_dir), "--stage", "P4")
    assert val_miss.returncode == 1
    assert "prof/round_2/manifest.json" in val_miss.stdout

    _write_json(out_dir / "prof" / "round_2" / "manifest.json", _manifest("round_2"))
    val_ok = _run(VALIDATE, "--out-dir", str(out_dir), "--stage", "P4")
    assert "prof/round_2/manifest.json" not in val_ok.stdout

    # P7 blocks while converged=False
    val_p7 = _run(VALIDATE, "--out-dir", str(out_dir), "--stage", "P7")
    assert "converged=false" in val_p7.stdout

    # Headroom < 10% triggers stop_roofline_ceiling
    assert _run(SOP_STATE, "advance", "--out-dir", str(out_dir), "--to", "P5").returncode == 0
    nr2 = _run(SOP_STATE, "next-round", "--out-dir", str(out_dir), "--gain-pct", "12.0", "--current-metric-ms", "21000.0")
    d2 = json.loads(nr2.stdout)
    assert d2["action"] == "stop_roofline_ceiling" and d2["stop_reason"] == "near_roofline_achievable"

    # Also test SLO achieved early stop
    out_slo = tmp_path / "out_slo"
    assert _run(SOP_STATE, "init", "--out-dir", str(out_slo), "--repo", str(repo), "--max-rounds", "3").returncode == 0
    assert _run(SOP_STATE, "advance", "--out-dir", str(out_slo), "--to", "P5").returncode == 0
    nrs = _run(SOP_STATE, "next-round", "--out-dir", str(out_slo), "--gain-pct", "20.0", "--slo-achieved")
    assert json.loads(nrs.stdout)["action"] == "stop_slo_met"


def test_profile_summary_aggregates_op_families(tmp_path: Path):
    prof_dir = tmp_path / "prof"
    prof_dir.mkdir()
    (prof_dir / "kernel_details.csv").write_text(
        "Kernel Name,Accelerator Core,Duration(us)\n"
        "TransData_0,AI_VECTOR_CORE,300\n"
        "TransposeD_1,AI_VECTOR_CORE,200\n"
        "aclnnCast_2,AI_VECTOR_CORE,100\n"
        "aclnnNonzeroV2_3,AI_CPU,150\n"
        "MatMulV3_4,AI_CORE,250\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "sum.json"
    res = _run(PROF_SUM, str(prof_dir), "--json", str(out_json))
    assert res.returncode == 0, res.stderr
    data = json.loads(out_json.read_text(encoding="utf-8"))
    fams = data["kernel_details"]["op_families"]
    assert fams["layout_format"]["share_pct"] == 50.0
    assert fams["dtype_cast"]["share_pct"] == 10.0
    assert fams["host_sync"]["share_pct"] == 15.0
    assert fams["aicpu"]["share_pct"] == 15.0
