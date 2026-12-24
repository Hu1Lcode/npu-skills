"""Tests for P8 standalone HTML master report generation and temp artifact pruning."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINALIZE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "finalize_deliverables.py"
VALIDATE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "validate_artifacts.py"

STAGE_MDS = [
    "env_intake_report.md",
    "pipeline_breakdown.md",
    "baseline_report.md",
    "slo_feasibility.md",
    "profiling_analysis.md",
    "optimization_analysis.md",
    "experiment_review.md",
    "expert_plan.md",
    "optimization_ledger.md",
    "invasive_candidates.md",
    "precision_report.md",
    "stack_verification.md",
    "final_profiling_analysis.md",
    "optimization_verification.md",
]


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_full_out_dir(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for md in STAGE_MDS:
        (out / md).write_text(f"# {md}\n\ncontent\n", encoding="utf-8")

    # Root files to be pruned after HTML build
    (out / "final_report.md").write_text("# Final Report\n\nSummary body.\n", encoding="utf-8")
    _write_json(out / "baseline.json", {"mode": "inference", "baseline": {"mean_ms": 1000.0, "valid": True}})
    _write_json(
        out / "final_summary.json",
        {
            "schema_version": "1.0",
            "model": "Wan2.1-14B",
            "mode": "inference",
            "baseline": {"value_ms": 1000.0},
            "final": {"value_ms": 620.0, "speedup": 1.6129},
            "precision": {"pass": True, "cosine": 0.9998},
            "p7_5": {"status": "passed"},
            "patches": {"count": 3},
            "conclusion": "达标并保留全部无损优化。",
            "generated_at": "2026-12-23T09:30:00Z",
        },
    )

    # Intermediate dirs
    _write_json(
        out / "artifacts" / "slo_feasibility.json",
        {
            "schema_version": "2.0",
            "mode": "inference",
            "bounds": {
                "T_emp": {"value_ms": 780.0},
                "T_hw_achievable": {"value_ms": 510.0},
                "T_hw": {"value_ms": 380.0},
            },
            "verdict": {"state": "feasible"},
            "roofline_diagnosis": {
                "bound_profile": {"cube_compute": 50.0, "memory_bound": 25.0, "eliminable_overhead": 10.0}
            },
        },
    )
    _write_json(
        out / "artifacts" / "expert_plan.json",
        {
            "schema_version": "2.0",
            "lossless_only": True,
            "active_experts": ["cpu_host", "npu_compute"],
            "pruned_experts": [{"expert_role": "comm_parallel", "reason": "single card"}],
            "stack_order": [
                {"order": 1, "edit_layer": 1, "id": "H1", "name": "Async loader", "expert_role": "cpu_host", "precision_gate": "lossless"},
                {"order": 2, "edit_layer": 2, "id": "N1", "name": "RMSNorm fusion", "expert_role": "npu_compute", "precision_gate": "op_approx"},
            ],
            "deferred_lossy_items": [
                {"id": "Q1", "name": "W8A8 quant", "reason": "仅执行无损方案"}
            ],
        },
    )
    _write_json(
        out / "artifacts" / "profile_compare.json",
        {
            "baseline": {"computing_ms": 800.0, "free_ms": 200.0},
            "final": {"computing_ms": 560.0, "free_ms": 60.0},
            "delta": {"computing_ms": -240.0, "free_ms": -140.0},
        },
    )
    _write_json(out / "artifacts" / "cost_ledger.json", {"totals": {"gpu_hours": 1.25, "tokens": 42000}})
    (out / "artifacts" / "worktrees" / "wt1").mkdir(parents=True, exist_ok=True)
    (out / "artifacts" / "worktrees" / "wt1" / "tmp.txt").write_text("temp", encoding="utf-8")
    (out / "agent").mkdir(parents=True, exist_ok=True)
    (out / "agent" / "state.json").write_text("{}", encoding="utf-8")
    (out / "experiment_reports").mkdir(parents=True, exist_ok=True)
    (out / "experiment_reports" / "N1.md").write_text("temp exp", encoding="utf-8")
    (out / "backup_src").mkdir(parents=True, exist_ok=True)
    (out / "backup_src" / "a.py").write_text("print(1)\n", encoding="utf-8")

    # Profiling dirs
    _write_json(out / "prof" / "final" / "manifest.json", {"purpose": "final", "rank": 0, "warmup": 1})
    (out / "prof" / "final" / "kernel_details.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (out / "prof" / "baseline").mkdir(parents=True, exist_ok=True)
    (out / "prof" / "baseline" / "old.csv").write_text("x,y\n", encoding="utf-8")
    (out / "prof" / "warmstart").mkdir(parents=True, exist_ok=True)
    (out / "prof" / "warmstart" / "w.csv").write_text("x,y\n", encoding="utf-8")

    # Patches dir
    (out / "patches").mkdir(parents=True, exist_ok=True)
    (out / "patches" / "001-norm.patch").write_text("diff\n", encoding="utf-8")
    (out / "patches" / "all.patch").write_text("diff\n", encoding="utf-8")
    _write_json(out / "patches" / "index.json", [{"number": 1, "commit": "abc", "subject": "norm", "patch": "001-norm.patch"}])


def test_finalize_generates_self_contained_html_and_dry_run_preserves_files(tmp_path: Path):
    out = tmp_path / "perf_run"
    _build_full_out_dir(out)

    dry = subprocess.run(
        [sys.executable, str(FINALIZE), "--out-dir", str(out), "--prune", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(dry.stdout)
    assert info["ok"] is True
    assert info["dry_run"] is True
    assert info["pruned"] is False
    # Nothing deleted or created during dry-run
    assert not (out / "final_report.html").exists()
    assert (out / "artifacts").exists()
    assert (out / "prof" / "baseline").exists()
    assert "artifacts/" in info["removed"]
    assert "prof/baseline/" in info["removed"]
    assert "prof/final/" in info["kept"]

    gen = subprocess.run(
        [sys.executable, str(FINALIZE), "--out-dir", str(out)],
        capture_output=True,
        text=True,
        check=True,
    )
    gen_info = json.loads(gen.stdout)
    assert gen_info["pruned"] is False
    html_text = (out / "final_report.html").read_text(encoding="utf-8")
    assert "<html" in html_text and "</html>" in html_text
    # Zero external CDN script/link tags
    assert not re.search(r'<(?:script|link)\b[^>]+(?:src|href)=["\']https?://', html_text, re.I)
    assert "Wan2.1-14B" in html_text
    assert "1.61x" in html_text
    assert "T_hw_achievable" in html_text
    assert "lossless_only=True" in html_text
    assert "Q1" in html_text
    assert "prof/final/" in html_text
    for md in STAGE_MDS:
        assert f'href="{md}"' in html_text


def test_finalize_prune_keeps_only_reports_html_prof_final_and_patches(tmp_path: Path):
    out = tmp_path / "prune_keep_patches"
    _build_full_out_dir(out)

    res = subprocess.run(
        [sys.executable, str(FINALIZE), "--out-dir", str(out), "--prune"],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(res.stdout)
    assert info["pruned"] is True
    assert (out / "final_report.html").is_file()
    for md in STAGE_MDS:
        assert (out / md).is_file(), f"stage md missing: {md}"
    assert (out / "prof" / "final" / "manifest.json").is_file()
    assert (out / "prof" / "final" / "kernel_details.csv").is_file()
    assert (out / "patches" / "all.patch").is_file()

    # Everything temporary/intermediate removed
    for gone in (
        "artifacts",
        "agent",
        "experiment_reports",
        "backup_src",
        "baseline.json",
        "final_summary.json",
        "final_report.md",
        "prof/baseline",
        "prof/warmstart",
    ):
        assert not (out / gone).exists(), f"should be pruned: {gone}"


def test_finalize_prune_no_keep_patches(tmp_path: Path):
    out = tmp_path / "prune_strict"
    _build_full_out_dir(out)

    res = subprocess.run(
        [sys.executable, str(FINALIZE), "--out-dir", str(out), "--prune", "--no-keep-patches"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(res.stdout)["pruned"] is True
    assert not (out / "patches").exists()
    assert (out / "final_report.html").is_file()
    assert (out / "prof" / "final").is_dir()
    for md in STAGE_MDS:
        assert (out / md).is_file()


def test_validate_p8_checks_final_report_html(tmp_path: Path):
    out = tmp_path / "p8_val"
    _build_full_out_dir(out)
    # Build minimal valid final_report.md (8 sections)
    (out / "final_report.md").write_text(
        "\n".join(f"## {i}. 标题" for i in range(1, 9)) + "\n",
        encoding="utf-8",
    )
    # Without final_report.html -> warning recommending finalize_deliverables.py
    v1 = subprocess.run([sys.executable, str(VALIDATE), "--out-dir", str(out), "--stage", "P8"], capture_output=True, text=True)
    d1 = json.loads(v1.stdout)
    assert any("final_report.html" in w for w in d1["warnings"]), d1

    # Broken final_report.html -> error
    (out / "final_report.html").write_text("broken not html", encoding="utf-8")
    v2 = subprocess.run([sys.executable, str(VALIDATE), "--out-dir", str(out), "--stage", "P8"], capture_output=True, text=True)
    d2 = json.loads(v2.stdout)
    assert any("final_report.html" in e for e in d2["errors"]), d2

    # Valid final_report.html -> no final_report.html error/warning
    subprocess.run([sys.executable, str(FINALIZE), "--out-dir", str(out)], check=True, capture_output=True)
    v3 = subprocess.run([sys.executable, str(VALIDATE), "--out-dir", str(out), "--stage", "P8"], capture_output=True, text=True)
    d3 = json.loads(v3.stdout)
    assert not any("final_report.html" in e for e in d3["errors"]), d3
    assert not any("final_report.html" in w for w in d3["warnings"]), d3


def test_finalize_renders_roofline_theoretical_max_and_stage_bounds(tmp_path: Path):
    out = tmp_path / "rf_full"
    _build_full_out_dir(out)
    # Enrich slo_feasibility.json with hardware spec/calibration & stage_bounds
    _write_json(
        out / "artifacts" / "slo_feasibility.json",
        {
            "schema_version": "2.0",
            "mode": "inference",
            "hardware": {
                "chip": "Ascend910C",
                "dtype": "bf16",
                "spec": {"cube_peak_tflops": 376.0, "vector_peak_tflops": 24.0, "peak_hbm_bandwidth_gbps": 1600.0},
                "achievable": {"cube_tflops": 244.74, "vector_tflops": 18.2, "hbm_bandwidth_gbps": 1222.2},
                "calibration": {"status": "ok", "ratios": {"cube": 0.6509, "vector": 0.7583, "hbm": 0.7639}},
            },
            "bounds": {
                "T_emp": {"value_ms": 780.0},
                "T_hw_achievable": {"value_ms": 500.0},
                "T_hw": {"value_ms": 400.0, "method": "roofline", "status": "estimated"},
            },
            "verdict": {"state": "feasible", "limiting_resource": "compute", "limiting_stage": "dit"},
            "stage_bounds": [
                {
                    "stage": "dit", "t_cube_ms": 300.0, "t_vec_ms": 40.0, "t_hbm_ms": 200.0,
                    "t_comm_ms": 50.0, "t_spec_ms": 350.0, "t_achievable_ms": 420.0,
                    "actual_ms": 600.0, "headroom_ms": 180.0, "limiting_resource": "compute",
                }
            ],
            "roofline_diagnosis": {
                "bound_profile": {"cube_compute": 50.0, "memory_bound": 25.0},
                "recommended_directions": ["优化融合算子"],
            },
        },
    )
    # Also verify alternate final_summary schema (e2e_ms_mean + precision.value)
    _write_json(
        out / "final_summary.json",
        {
            "schema_version": "2.0",
            "model": "MiniMax-H3",
            "mode": "inference",
            "baseline": {"e2e_ms_mean": 1000.0},
            "final": {"e2e_ms_mean": 800.0, "best_ms": 760.0},
            "precision": {"passed": True, "value": 0.9999},
            "p7_5": {"status": "ok"},
            "patches": [],
            "conclusion": "done",
            "generated_at": "2026-12-24T00:00:00Z",
        },
    )
    subprocess.run([sys.executable, str(FINALIZE), "--out-dir", str(out)], check=True, capture_output=True)
    html_text = (out / "final_report.html").read_text(encoding="utf-8")
    assert "Roofline 理论极限 (T_hw)" in html_text
    assert "400.00 ms" in html_text
    assert "2.50x" in html_text  # theoretical max speedup = 1000 / 400
    assert "50.0%" in html_text  # attainment = 400 / 800
    assert "Ascend910C" in html_text
    assert "分段 Roofline 理论上限" in html_text
    assert "优化融合算子" in html_text
    assert "cos=0.9999" in html_text

    # Hand-crafted HTML omitting Roofline/T_hw fails P8 validation when slo_feasibility.json exists
    (out / "final_report.md").write_text(
        "\n".join(f"## {i}. 标题" for i in range(1, 9)) + "\nP7.5 优化后 vs 基线 Roofline T_hw\n",
        encoding="utf-8",
    )
    (out / "final_report.html").write_text("<html><body>no metrics</body></html>", encoding="utf-8")
    v = subprocess.run([sys.executable, str(VALIDATE), "--out-dir", str(out), "--stage", "P8"], capture_output=True, text=True)
    res = json.loads(v.stdout)
    assert any("Roofline" in e for e in res["errors"]), res


def test_finalize_roofline_fallback_to_final_summary_and_md(tmp_path: Path):
    out = tmp_path / "rf_fallback"
    _build_full_out_dir(out)
    # Remove slo_feasibility.json to test fallback to slo_feasibility.md
    (out / "artifacts" / "slo_feasibility.json").unlink()
    (out / "slo_feasibility.md").write_text(
        "| `T_emp` | `800 ms` |\n| `T_hw_achievable` | `550 ms` |\n| `T_hw` | `450 ms` |\n",
        encoding="utf-8",
    )
    subprocess.run([sys.executable, str(FINALIZE), "--out-dir", str(out)], check=True, capture_output=True)
    html_text = (out / "final_report.html").read_text(encoding="utf-8")
    assert "450.00 ms" in html_text
    assert "550.00 ms" in html_text
