"""Tests for 4-Expert lossless multi-agent planner and experiment_reports validator extensions."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN_SCRIPT = ROOT / "skills" / "npu-op-optimize" / "scripts" / "plan_experts.py"
CHECK_SCRIPT = ROOT / "skills" / "npu-op-optimize" / "scripts" / "check_experiment_reports.py"


def _write_json(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _run_plan(out_dir: Path, extra_args: list[str]) -> dict:
    proc = subprocess.run(
        [sys.executable, str(PLAN_SCRIPT), "--out-dir", str(out_dir), *extra_args],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout)["ok"] is True
    plan_path = out_dir / "artifacts" / "expert_plan.json"
    md_path = out_dir / "expert_plan.md"
    assert plan_path.exists()
    assert md_path.exists()
    return json.loads(plan_path.read_text(encoding="utf-8"))


def test_single_card_inference_prunes_comm_and_leases_wave1(tmp_path: Path):
    _write_json(
        tmp_path / "artifacts" / "slo_feasibility.json",
        {
            "schema_version": "2.0",
            "mode": "inference",
            "components": {"computing_ms": 80.0, "communication_ms": 0.0, "free_ms": 12.0},
            "roofline_diagnosis": {
                "bound_profile": {
                    "cube_compute": 45.0,
                    "vector_compute": 15.0,
                    "memory_bound": 20.0,
                    "launch_or_latency_bound": 6.0,
                    "comm": 0.0,
                    "eliminable_overhead": 8.0,
                }
            },
            "verdict": {"limiting_resource": "hbm", "limiting_stage": "dit"},
        },
    )
    _write_json(
        tmp_path / "artifacts" / "optimization_analysis.json",
        {
            "mode": "inference",
            "items": [
                {"id": "O1", "priority_rank": 1, "name": "RMSNorm fusion", "category": "fusion"},
                {"id": "O2", "priority_rank": 2, "name": "Async preprocess", "category": "io"},
            ],
        },
    )

    plan = _run_plan(tmp_path, ["--devices", "0,1", "--world-size", "1"])

    assert plan["schema_version"] == "2.0"
    assert plan["lossless_only"] is True
    assert "cpu_host" in plan["active_experts"]
    assert "npu_compute" in plan["active_experts"]
    assert "comm_parallel" not in plan["active_experts"]
    assert "memory_graph" not in plan["active_experts"]
    assert any(p["expert_role"] == "comm_parallel" for p in plan["pruned_experts"])

    assert len(plan["waves"]) == 1
    wave1 = plan["waves"][0]
    assert wave1["wave"] == 1
    assert wave1["mode"] == "parallel_single_card"
    assigned_cards = [lease["devices"][0] for lease in wave1["leases"]]
    assert assigned_cards == [0, 1]
    assert all(lease["exclusive"] is True for lease in wave1["leases"])


def test_single_card_sub_waves_when_fewer_cards_than_experts(tmp_path: Path):
    _write_json(
        tmp_path / "artifacts" / "slo_feasibility.json",
        {
            "schema_version": "2.0",
            "mode": "inference",
            "components": {"computing_ms": 50.0, "communication_ms": 0.0, "free_ms": 5.0},
            "roofline_diagnosis": {
                "bound_profile": {
                    "cube_compute": 30.0,
                    "launch_or_latency_bound": 12.0,
                    "eliminable_overhead": 5.0,
                }
            },
        },
    )
    plan = _run_plan(tmp_path, ["--devices", "2", "--world-size", "1"])
    assert plan["active_experts"] == ["cpu_host", "npu_compute", "memory_graph"]
    wave1 = plan["waves"][0]
    assert len(wave1["sub_waves"]) == 3
    assert all(lease["devices"] == [2] for lease in wave1["leases"])


def test_multi_card_training_activates_comm_wave2_and_memory_graph(tmp_path: Path):
    _write_json(
        tmp_path / "artifacts" / "slo_feasibility.json",
        {
            "schema_version": "2.0",
            "mode": "training",
            "components": {"computing_ms": 120.0, "communication_ms": 25.0, "free_ms": 10.0},
            "roofline_diagnosis": {
                "bound_profile": {
                    "cube_compute": 50.0,
                    "memory_bound": 18.0,
                    "comm": 15.0,
                    "launch_or_latency_bound": 4.0,
                    "eliminable_overhead": 6.0,
                }
            },
        },
    )
    _write_json(
        tmp_path / "artifacts" / "optimization_analysis.json",
        {
            "mode": "training",
            "items": [
                {"id": "W0", "priority_rank": 1, "name": "warmstart env group", "category": "env", "warmstart": True},
                {"id": "C1", "priority_rank": 2, "name": "HCCL overlap FSDP", "category": "parallel"},
                {"id": "M1", "priority_rank": 3, "name": "Selective recompute", "category": "memory"},
                {"id": "N1", "priority_rank": 4, "name": "npu_prefetch weights", "category": "fusion"},
                {"id": "H1", "priority_rank": 5, "name": "Async dataloader pin_memory", "category": "dataloader"},
            ],
        },
    )

    plan = _run_plan(
        tmp_path,
        ["--devices", "0,1,2,3", "--world-size", "4", "--oom-detected", "--hbm-peak-pct", "96.5"],
    )

    assert plan["active_experts"] == ["cpu_host", "npu_compute", "comm_parallel", "memory_graph"]
    assert plan["experts"]["memory_graph"]["lease_mode"] == "multi_card_exclusive"

    assert len(plan["waves"]) == 2
    w1, w2 = plan["waves"]
    assert w1["mode"] == "parallel_single_card"
    assert w2["mode"] == "exclusive_multi_card"
    assert {l["expert_role"] for l in w1["leases"]} == {"cpu_host", "npu_compute"}
    assert [l["expert_role"] for l in w2["leases"]] == ["comm_parallel", "memory_graph"]
    assert all(l["devices"] == [0, 1, 2, 3] and l["exclusive"] is True for l in w2["leases"])

    # Deterministic Layer 0 -> 1 -> 2 -> 3 -> 4 stack_order
    layers = [(s["edit_layer"], s["id"]) for s in plan["stack_order"]]
    assert layers == [(0, "W0"), (1, "H1"), (2, "N1"), (3, "C1"), (4, "M1")]


def test_default_lossless_filter_blocks_quant_and_dit_cache(tmp_path: Path):
    _write_json(
        tmp_path / "artifacts" / "optimization_analysis.json",
        {
            "mode": "inference",
            "items": [
                {"id": "Q1", "priority_rank": 1, "name": "Enable W8A8 quantization", "category": "quantization"},
                {"id": "TC1", "priority_rank": 2, "name": "Apply TeaCache skip steps", "category": "other"},
                {"id": "P1", "priority_rank": 3, "name": "Token merge pruning", "category": "other"},
                {"id": "S1", "priority_rank": 4, "name": "Static cache RoPE table on CPU", "category": "other"},
                {"id": "F1", "priority_rank": 5, "name": "SwiGLU fusion", "category": "fusion"},
            ],
        },
    )

    plan = _run_plan(tmp_path, ["--devices", "0,1", "--world-size", "1"])

    deferred_ids = {d["id"] for d in plan["deferred_lossy_items"]}
    assert deferred_ids == {"Q1", "TC1", "P1"}
    for item in plan["deferred_lossy_items"]:
        assert "无损" in item["reason"]

    scheduled_ids = {s["id"] for s in plan["stack_order"]}
    assert scheduled_ids == {"S1", "F1"}
    assert "Q1" not in scheduled_ids and "TC1" not in scheduled_ids

    # Explicit --allow-lossy lets them through
    plan_lossy = _run_plan(tmp_path / "lossy", ["--devices", "0,1", "--world-size", "1", "--analysis-json", str(tmp_path / "artifacts" / "optimization_analysis.json"), "--allow-lossy"])
    assert plan_lossy["lossless_only"] is False
    assert plan_lossy["deferred_lossy_items"] == []
    assert {s["id"] for s in plan_lossy["stack_order"]} == {"Q1", "TC1", "P1", "S1", "F1"}


def _base_report(report_id: str = "O1", **extra) -> dict:
    rep = {
        "id": report_id,
        "status": "completed",
        "experiment_type": "fusion_op",
        "analysis_track": "profiling",
        "change_summary": "replace rms_norm",
        "change_scope": ["model/norm.py"],
        "rollback": "disable switch",
        "execution": {
            "phase": "screening",
            "device": {"npu_id": 0, "ascend_rt_visible_devices": "0", "exclusive": True},
            "worktree": "/tmp/wt",
            "cards_before": "cards_before.json",
            "cards_after": "cards_after.json",
        },
        "performance": {
            "metric": "e2e_ms",
            "baseline_value": 100.0,
            "candidate_value": 92.0,
            "gain_pct": 8.0,
            "jitter_pct": 1.0,
            "jitter_threshold_pct": 10.0,
            "repeat_count": 3,
            "significant": True,
        },
        "precision": {
            "checked": True,
            "metric": "cosine",
            "threshold": 0.999,
            "passed": True,
        },
        "p6_gate": {
            "passed": True,
            "precision_passed": True,
            "other_impacts": [{"name": "memory", "detail": "ok", "passed": True}],
            "notes": "all good",
        },
        "expectation": {"expected_gain_pct": [3, 10], "met": "yes", "reason": "within range"},
    }
    rep.update(extra)
    return rep


def _write_report_md(out_dir: Path, report_id: str = "O1") -> None:
    md_dir = out_dir / "experiment_reports"
    md_dir.mkdir(parents=True, exist_ok=True)
    (md_dir / f"{report_id}.md").write_text(
        "## 1. 概述\n## 4. 性能结果\n## 5. 精度结果\n## 6. P6 安全实施红线\n## 8. 结论与建议\n## 9. 回退\n",
        encoding="utf-8",
    )


def test_check_experiment_reports_expert_role_and_edit_layer(tmp_path: Path):
    valid_dir = tmp_path / "valid"
    _write_json(
        valid_dir / "artifacts" / "experiment_reports.json",
        {
            "schema_version": "1.0",
            "mode": "inference",
            "optimization_analysis_ref": "artifacts/optimization_analysis.json",
            "reports": [_base_report(expert_role="npu_compute", edit_layer=2)],
        },
    )
    _write_report_md(valid_dir)
    ok_proc = subprocess.run(
        [sys.executable, str(CHECK_SCRIPT), "--out-dir", str(valid_dir)],
        capture_output=True,
        text=True,
    )
    assert ok_proc.returncode == 0, ok_proc.stdout

    bad_dir = tmp_path / "bad"
    _write_json(
        bad_dir / "artifacts" / "experiment_reports.json",
        {
            "schema_version": "1.0",
            "mode": "inference",
            "optimization_analysis_ref": "artifacts/optimization_analysis.json",
            "reports": [_base_report(expert_role="invalid_expert", edit_layer=9)],
        },
    )
    _write_report_md(bad_dir)
    bad_proc = subprocess.run(
        [sys.executable, str(CHECK_SCRIPT), "--out-dir", str(bad_dir)],
        capture_output=True,
        text=True,
    )
    assert bad_proc.returncode == 1
    out = json.loads(bad_proc.stdout)
    assert any("expert_role" in e for e in out["errors"])
    assert any("edit_layer" in e for e in out["errors"])
