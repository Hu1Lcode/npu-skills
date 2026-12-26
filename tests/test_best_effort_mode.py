"""Tests for first-class no-SLO (best_effort) mode with mandatory P3 Roofline v2.0."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK_INPUTS = ROOT / "skills" / "npu-model-tuning" / "scripts" / "check_task_inputs.py"
COMPUTE_SLO = ROOT / "skills" / "npu-optimization-analysis" / "scripts" / "compute_slo_bounds.py"
CHECK_SLO = ROOT / "skills" / "npu-optimization-analysis" / "scripts" / "check_slo_feasibility.py"
VALIDATE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "validate_artifacts.py"
SOP_STATE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "sop_state.py"
FINALIZE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "finalize_deliverables.py"


def _write_json(path: Path, data: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(header)
        w.writerows(rows)


def _run(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True)


def _seed_baseline_and_profile(out: Path) -> None:
    _write_json(out / "baseline.json", {
        "schema_version": 1,
        "mode": "inference",
        "protocol": {"warmup_runs": 1, "measured_runs": 3, "denoise_steps": 10, "jitter_threshold_pct": 5, "probe_enabled": False},
        "runs": [{"run": 1, "e2e_ms": 1000.0}, {"run": 2, "e2e_ms": 1010.0}, {"run": 3, "e2e_ms": 990.0}],
        "baseline": {"metric": "e2e_ms", "mean_ms": 1000.0, "valid": True},
        "stage_breakdown": {"probe_enabled": True, "stages": [{"name": "dit_denoise", "mean_ms": 800.0, "share_pct": 80.0}]},
    })
    _write_csv(
        out / "prof" / "baseline" / "step_trace_time.csv",
        ["Step", "Computing", "Communication(Not Overlapped)", "Free"],
        [[1, 750000, 0, 250000]],
    )
    _write_csv(
        out / "prof" / "baseline" / "kernel_details.csv",
        ["Name", "Task Type", "Duration(us)", "aic_mac_ratio", "aiv_vec_ratio"],
        [["MatMulV2", "AI_CORE", 600000, 0.7, 0.0], ["TransData", "AI_CORE", 150000, 0.0, 0.1]],
    )
    _write_json(out / "artifacts" / "model_info.json", {
        "model_name": "DiT-Test",
        "dtype": "bf16",
        "theoretical_flops_per_step": 1.6e14,
        "theoretical_bytes_per_step": 1.6e11,
    })


def test_check_task_inputs_best_effort_and_no_slo_flag(tmp_path: Path):
    out = tmp_path / "run"
    # Missing target AND missing --no-slo still blocks and suggests best_effort option
    blk = _run(CHECK_INPUTS, "--task", "end_to_end", "--mode", "inference", "--repo", str(tmp_path), "--entry", "run.sh", "--devices", "0", "--metric", "e2e_ms", "--out-dir", str(out))
    assert blk.returncode == 1
    blk_json = json.loads(blk.stdout)
    assert any(m["field"] == "target" for m in blk_json["missing"])
    assert any("best_effort" in q for q in blk_json["questions"])

    # --no-slo normalizes target to best_effort
    ok1 = _run(CHECK_INPUTS, "--task", "end_to_end", "--mode", "inference", "--repo", str(tmp_path), "--entry", "run.sh", "--devices", "0", "--metric", "e2e_ms", "--no-slo", "--out-dir", str(out))
    assert ok1.returncode == 0, ok1.stdout
    d1 = json.loads(ok1.stdout)
    assert d1["status"] == "ok"
    assert d1["provided"]["target"] == "best_effort"
    assert d1["provided"]["slo_mode"] == "best_effort"

    # --target no_slo alias normalizes to best_effort
    ok2 = _run(CHECK_INPUTS, "--task", "op_optimize", "--mode", "inference", "--repo", str(tmp_path), "--entry", "run.sh", "--devices", "0", "--metric", "e2e_ms", "--target", "no_slo", "--out-dir", str(out))
    assert ok2.returncode == 0, ok2.stdout
    assert json.loads(ok2.stdout)["provided"]["target"] == "best_effort"

    # Relative speedup remains strictly rejected
    bad = _run(CHECK_INPUTS, "--task", "end_to_end", "--mode", "inference", "--repo", str(tmp_path), "--entry", "run.sh", "--devices", "0", "--metric", "e2e_ms", "--target", ">= 1.20x", "--out-dir", str(out))
    assert bad.returncode == 1


def test_compute_and_check_slo_bounds_best_effort_mandatory_roofline(tmp_path: Path):
    out = tmp_path / "run"
    _seed_baseline_and_profile(out)
    slo_json = out / "artifacts" / "slo_feasibility.json"
    res = _run(
        COMPUTE_SLO,
        "--baseline", str(out / "baseline.json"),
        "--profile-dir", str(out / "prof" / "baseline"),
        "--model-info", str(out / "artifacts" / "model_info.json"),
        "--chip", "Ascend910B1",
        "--metric", "e2e_ms",
        "--no-slo",
        "--out", str(slo_json),
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(slo_json.read_text(encoding="utf-8"))
    assert payload["slo"]["mode"] == "best_effort"
    assert payload["slo"]["target_value"] is None
    assert payload["slo"]["comparison"] is None
    assert payload["verdict"]["state"] == "best_effort"
    assert payload["verdict"]["required_speedup"] is None
    assert payload["verdict"]["speedup_ceiling"] > 1.0
    assert payload["bounds"]["T_emp"]["value_ms"] > 0
    assert payload["bounds"]["T_hw"]["value_ms"] > 0
    assert payload["bounds"]["T_hw_achievable"]["value_ms"] >= payload["bounds"]["T_hw"]["value_ms"]

    (out / "slo_feasibility.md").write_text(
        "# Best-Effort Roofline\n## 1. 口径\n## 2. 三层下界\nT_emp / T_hw\n## 3. Best-Effort\n## 4. 后续\n",
        encoding="utf-8",
    )
    chk = _run(CHECK_SLO, "--out-dir", str(out))
    assert chk.returncode == 0, chk.stdout


def test_validate_p5_allows_best_effort_but_blocks_missing_roofline_or_hw_anomaly(tmp_path: Path):
    out = tmp_path / "run"
    out.mkdir(parents=True, exist_ok=True)
    (out / "optimization_ledger.md").write_text("# ledger\n", encoding="utf-8")
    _write_json(out / "artifacts" / "optimization_candidates.json", {"mode": "inference", "items": []})

    # Empty stub without T_emp must be blocked
    _write_json(out / "artifacts" / "slo_feasibility.json", {
        "schema_version": "2.0",
        "slo": {"mode": "best_effort", "target_value": None},
        "bounds": {"T_emp": {"value_ms": None}},
        "verdict": {"state": "best_effort"},
    })
    bad_stub = json.loads(_run(VALIDATE, "--out-dir", str(out), "--stage", "P5").stdout)
    assert any("T_emp" in e for e in bad_stub["errors"])

    # Valid best_effort with healthy hardware passes P5 (no slo_decision.json needed)
    _write_json(out / "artifacts" / "slo_feasibility.json", {
        "schema_version": "2.0",
        "hardware": {"calibration": {"hardware_anomaly": False}},
        "slo": {"mode": "best_effort", "target_value": None},
        "bounds": {"T_emp": {"value_ms": 750.0}, "T_hw": {"value_ms": 400.0}, "T_hw_achievable": {"value_ms": 500.0}},
        "verdict": {"state": "best_effort"},
    })
    ok_p5 = json.loads(_run(VALIDATE, "--out-dir", str(out), "--stage", "P5").stdout)
    assert ok_p5["errors"] == [], ok_p5["errors"]

    # Hardware anomaly still blocks P5 even in best_effort mode
    _write_json(out / "artifacts" / "slo_feasibility.json", {
        "schema_version": "2.0",
        "hardware": {"calibration": {"hardware_anomaly": True, "anomaly_reasons": ["Cube 降频"]}},
        "slo": {"mode": "best_effort", "target_value": None},
        "bounds": {"T_emp": {"value_ms": 750.0}, "T_hw": {"value_ms": 400.0}, "T_hw_achievable": {"value_ms": 500.0}},
        "verdict": {"state": "best_effort"},
    })
    bad_hw = json.loads(_run(VALIDATE, "--out-dir", str(out), "--stage", "P5").stdout)
    assert any("hardware_anomaly" in e for e in bad_hw["errors"])


def test_sop_state_best_effort_rejects_slo_achieved_and_converges_on_roofline(tmp_path: Path):
    out = tmp_path / "run"
    assert _run(SOP_STATE, "init", "--out-dir", str(out), "--repo", str(tmp_path), "--mode", "inference", "--metric", "e2e_ms", "--no-slo").returncode == 0
    st = json.loads((out / "agent" / "state.json").read_text(encoding="utf-8"))
    assert st["goal"]["target"] == "best_effort"
    assert st["goal"]["slo_mode"] == "best_effort"
    assert _run(SOP_STATE, "advance", "--out-dir", str(out), "--to", "P5").returncode == 0

    _write_json(out / "artifacts" / "slo_feasibility.json", {"bounds": {"T_hw_achievable": {"value_ms": 500.0}}})
    rej = _run(SOP_STATE, "next-round", "--out-dir", str(out), "--gain-pct", "10.0", "--slo-achieved")
    assert rej.returncode == 1
    assert "best_effort" in rej.stderr

    # Converges naturally when within 10% of T_hw_achievable
    conv = _run(SOP_STATE, "next-round", "--out-dir", str(out), "--gain-pct", "12.0", "--current-metric-ms", "540.0")
    assert conv.returncode == 0, conv.stderr
    assert json.loads(conv.stdout)["action"] == "stop_roofline_ceiling"


def test_finalize_deliverables_renders_best_effort_badge(tmp_path: Path):
    out = tmp_path / "run"
    _write_json(out / "artifacts" / "slo_feasibility.json", {
        "schema_version": "2.0",
        "mode": "inference",
        "bounds": {"T_emp": {"value_ms": 750.0}, "T_hw_achievable": {"value_ms": 500.0}, "T_hw": {"value_ms": 400.0}},
        "verdict": {"state": "best_effort"},
    })
    _write_json(out / "final_summary.json", {
        "model": "DiT-BE", "mode": "inference",
        "baseline": {"value_ms": 1000.0}, "final": {"value_ms": 600.0},
    })
    res = _run(FINALIZE, "--out-dir", str(out))
    assert res.returncode == 0, res.stderr
    html_text = (out / "final_report.html").read_text(encoding="utf-8")
    assert "Best-Effort" in html_text
    assert "T_hw_achievable" in html_text
