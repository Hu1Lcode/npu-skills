"""Batch 2 (P1) DiT & Experience Store upgrade tests:
- Tiered precision gate in compare_outputs.py (lossless / op_approx / algorithmic)
- Training semantic invariants in check_training_invariants.py
- Tiered precision metric/gate_tier in check_experiment_reports.py
- Hard scope filtering & anti_pattern polarity in experience.py and route_task.py
- Approved invasive decision validation in validate_artifacts.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COMPARE = ROOT / "skills" / "npu-precision-compare" / "scripts" / "compare_outputs.py"
TRAIN_INV = ROOT / "skills" / "npu-precision-compare" / "scripts" / "check_training_invariants.py"
CHECK_REPORTS = ROOT / "skills" / "npu-op-optimize" / "scripts" / "check_experiment_reports.py"
EXPERIENCE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "experience.py"
ROUTE_TASK = ROOT / "skills" / "npu-model-tuning" / "scripts" / "route_task.py"
VALIDATE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "validate_artifacts.py"


def run_script(script: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def test_compare_outputs_tiered_gates(tmp_path: Path):
    ref = tmp_path / "ref.npy"
    same = tmp_path / "same.npy"
    small_diff = tmp_path / "small_diff.npy"
    large_diff = tmp_path / "large_diff.npy"

    rng = np.random.default_rng(42)
    base = rng.standard_normal((16, 16), dtype=np.float32)
    np.save(ref, base)
    np.save(same, base.copy())
    np.save(small_diff, base + np.float32(1e-3))
    np.save(large_diff, base + np.float32(0.15))

    # lossless: identical passes, 1e-3 diff fails
    r1 = run_script(COMPARE, str(ref), str(same), "--gate-tier", "lossless", "--json", str(tmp_path / "g1.json"))
    assert r1.returncode == 0, r1.stdout + r1.stderr
    assert json.loads((tmp_path / "g1.json").read_text(encoding="utf-8"))["pass"] is True

    r2 = run_script(COMPARE, str(ref), str(small_diff), "--gate-tier", "lossless", "--json", str(tmp_path / "g2.json"))
    assert r2.returncode == 1
    assert json.loads((tmp_path / "g2.json").read_text(encoding="utf-8"))["pass"] is False

    # op_approx: 1e-3 passes, 0.15 fails rel_l2
    r3 = run_script(COMPARE, str(ref), str(small_diff), "--gate-tier", "op_approx")
    assert r3.returncode == 0, r3.stdout + r3.stderr

    r4 = run_script(COMPARE, str(ref), str(large_diff), "--gate-tier", "op_approx")
    assert r4.returncode == 1

    # algorithmic: relaxed cosine threshold passes on 0.15 noise
    r5 = run_script(COMPARE, str(ref), str(large_diff), "--gate-tier", "algorithmic")
    assert r5.returncode == 0, r5.stdout + r5.stderr


def test_check_training_invariants(tmp_path: Path):
    base = tmp_path / "base.json"
    ok = tmp_path / "ok.json"
    bad_gbs = tmp_path / "bad_gbs.json"
    bad_amp = tmp_path / "bad_amp.json"
    bad_steps = tmp_path / "bad_steps.json"
    bad_nan = tmp_path / "bad_nan.json"

    write_json(base, {
        "micro_batch_size": 2, "grad_accum_steps": 4, "dp_world_size": 8,
        "optimizer_steps": 10, "dtype": "bf16", "amp_enabled": True,
        "loss": 1.25, "grad_norm": 0.8,
    })
    # Rebalanced micro_batch/accum with identical global batch size=64 passes
    write_json(ok, {
        "micro_batch_size": 4, "grad_accum_steps": 2, "dp_world_size": 8,
        "optimizer_steps": 10, "dtype": "bf16", "amp_enabled": True,
        "loss": 1.27, "grad_norm": 0.82,
    })
    assert run_script(TRAIN_INV, "--baseline", str(base), "--candidate", str(ok)).returncode == 0

    write_json(bad_gbs, {"global_batch_size": 32, "optimizer_steps": 10, "loss": 1.25})
    assert run_script(TRAIN_INV, "--baseline", str(base), "--candidate", str(bad_gbs)).returncode == 1

    write_json(bad_amp, {"global_batch_size": 64, "amp_enabled": False, "loss": 1.25})
    assert run_script(TRAIN_INV, "--baseline", str(base), "--candidate", str(bad_amp)).returncode == 1

    write_json(bad_steps, {"global_batch_size": 64, "optimizer_steps": 8, "loss": 1.25})
    assert run_script(TRAIN_INV, "--baseline", str(base), "--candidate", str(bad_steps)).returncode == 1

    write_json(bad_nan, {"global_batch_size": 64, "loss": float("nan")})
    assert run_script(TRAIN_INV, "--baseline", str(base), "--candidate", str(bad_nan)).returncode == 1


def test_check_experiment_reports_tiered_precision(tmp_path: Path):
    out_dir = tmp_path / "run"
    md = out_dir / "experiment_reports" / "OA-01.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("# OA-01\n## 1.\n## 4. 性能结果\n## 5. 精度结果\n## 6. P6 安全实施红线\n## 8. 结论与建议\n## 9. 回退\n", encoding="utf-8")

    write_json(out_dir / "artifacts" / "optimization_analysis.json", {
        "schema_version": "1.0", "mode": "inference",
        "items": [{"id": "OA-01", "name": "teacache", "expected_gain_pct": [15, 30]}],
    })
    report = {
        "id": "OA-01", "status": "completed", "experiment_type": "invasive",
        "analysis_track": "both", "change_summary": "enable teacache",
        "change_scope": ["pipe.py:10"], "rollback": "disable flag",
        "execution": {
            "phase": "screening",
            "device": {"npu_id": 0, "ascend_rt_visible_devices": "0", "exclusive": True},
            "worktree": "/tmp/wt", "cards_before": "cb.json", "cards_after": "ca.json",
        },
        "performance": {
            "metric": "e2e_ms", "baseline_value": 100.0, "candidate_value": 80.0,
            "gain_pct": 20.0, "jitter_pct": 1.0, "jitter_threshold_pct": 10.0,
            "repeat_count": 4, "significant": True,
        },
        "precision": {"checked": True, "metric": "tiered", "gate_tier": "algorithmic", "threshold": 28.0, "passed": True},
        "p6_gate": {
            "passed": True, "precision_passed": True,
            "other_impacts": [{"name": "mem", "detail": "ok", "passed": True}],
            "notes": "ok",
        },
        "expectation": {"expected_gain_pct": [15, 30], "met": "yes", "reason": "ok"},
    }
    write_json(out_dir / "artifacts" / "experiment_reports.json", {
        "schema_version": "1.0", "mode": "inference",
        "optimization_analysis_ref": "artifacts/optimization_analysis.json",
        "reports": [report],
    })
    assert run_script(CHECK_REPORTS, "--out-dir", str(out_dir)).returncode == 0

    report["precision"]["gate_tier"] = "bogus"
    write_json(out_dir / "artifacts" / "experiment_reports.json", {
        "schema_version": "1.0", "mode": "inference",
        "optimization_analysis_ref": "artifacts/optimization_analysis.json",
        "reports": [report],
    })
    assert run_script(CHECK_REPORTS, "--out-dir", str(out_dir)).returncode == 1


def test_experience_hard_scoping_and_anti_patterns(tmp_path: Path):
    store = tmp_path / "exp"
    store.mkdir()

    # Add 910B inference anti-pattern
    r1 = run_script(
        EXPERIENCE, "--store", str(store), "add",
        "--category", "optimization",
        "--title", "enforce_eager=0 regresses on 910B",
        "--symptom", "slower e2e latency",
        "--action", "avoid disabling eager on Qwen-Image",
        "--tags", "aclgraph,dit",
        "--soc-versions", "Ascend910B",
        "--cann-versions", "9.2",
        "--modes", "inference",
        "--polarity", "anti_pattern",
        "--failure-boundary", "fails on dynamic shapes",
    )
    assert r1.returncode == 0, r1.stderr

    # Add training-only positive entry
    r2 = run_script(
        EXPERIENCE, "--store", str(store), "add",
        "--category", "optimization",
        "--title", "recompute checkpointing saves HBM",
        "--symptom", "OOM on long video",
        "--action", "enable selective recompute",
        "--tags", "recompute,dit",
        "--modes", "training",
    )
    assert r2.returncode == 0, r2.stderr

    # Add unscoped legacy entry
    r3 = run_script(
        EXPERIENCE, "--store", str(store), "add",
        "--category", "optimization",
        "--title", "rms norm fusion general tip",
        "--symptom", "high aicpu",
        "--action", "use npu_rms_norm",
        "--tags", "dit",
    )
    assert r3.returncode == 0, r3.stderr

    # Search Ascend910C + inference: should exclude 910B anti-pattern and training-only, keep unscoped
    out_json = tmp_path / "res_910c.json"
    s1 = run_script(
        EXPERIENCE, "--store", str(store), "search",
        "--query", "dit", "--soc-version", "Ascend910C", "--mode", "inference",
        "--json", str(out_json),
    )
    assert s1.returncode == 0, s1.stderr
    titles_910c = [e["title"] for e in json.loads(out_json.read_text(encoding="utf-8"))]
    assert "rms norm fusion general tip" in titles_910c
    assert "enforce_eager=0 regresses on 910B" not in titles_910c
    assert "recompute checkpointing saves HBM" not in titles_910c

    # Route task on Ascend910B + inference should recall anti-pattern and count it
    out_dir = tmp_path / "run"
    write_json(out_dir / "agent" / "input_check.json", {
        "status": "ok", "task": "op_optimize",
        "provided": {"mode": "inference", "repo": "/tmp/repo", "entry": "run.sh"},
    })
    write_json(out_dir / "artifacts" / "env_info.json", {
        "soc_version": "Ascend910B", "cann_version": "9.2.0",
    })
    rt = run_script(
        ROUTE_TASK, "--task", "op_optimize", "--out-dir", str(out_dir),
        "--store", str(store), "--query", "dit",
    )
    assert rt.returncode == 0, rt.stdout + rt.stderr
    route = json.loads((out_dir / "agent" / "route.json").read_text(encoding="utf-8"))
    assert route["experience_recall"]["anti_pattern_count"] == 1
    assert route["experience_recall"]["scope"]["soc_version"] == "Ascend910B"


def test_validate_artifacts_invasive_decision(tmp_path: Path):
    out_dir = tmp_path / "run"
    # Invalid: approved ID missing quality_gates entry
    write_json(out_dir / "agent" / "invasive_decision.json", {
        "schema_version": 1,
        "approved_ids": ["INV-01"],
        "quality_gates": {},
    })
    bad = run_script(VALIDATE, "--out-dir", str(out_dir), "--stage", "P5")
    assert bad.returncode != 0
    assert "INV-01" in bad.stdout and "quality_gates" in bad.stdout

    # Valid quality gate definition clears the invasive_decision error
    write_json(out_dir / "agent" / "invasive_decision.json", {
        "schema_version": 1,
        "approved_ids": ["INV-01"],
        "quality_gates": {
            "INV-01": {"gate_tier": "algorithmic", "metrics": {"psnr_min": 28.0, "ssim_min": 0.92}}
        },
    })
    good = run_script(VALIDATE, "--out-dir", str(out_dir), "--stage", "P5")
    assert "invasive_decision.json" not in good.stdout

