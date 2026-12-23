"""Batch 1 (P0) Infra RSI upgrade tests:
- Paired AB/BA statistics in baseline_stats.py
- INCONCLUSIVE, partial_accept, and retry cap in review_experiment_reports.py
- status='inconclusive' and optional fields in check_experiment_reports.py
- Read-only anchor freeze/verify and multi-round loop in sop_state.py
- Frozen anchor tampering check in validate_artifacts.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE_STATS = ROOT / "skills" / "npu-baseline-benchmark" / "scripts" / "baseline_stats.py"
REVIEW_SCRIPT = ROOT / "skills" / "npu-optimization-analysis" / "scripts" / "review_experiment_reports.py"
CHECK_REPORTS = ROOT / "skills" / "npu-op-optimize" / "scripts" / "check_experiment_reports.py"
SOP_STATE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "sop_state.py"
VALIDATE_ARTIFACTS = ROOT / "skills" / "npu-model-tuning" / "scripts" / "validate_artifacts.py"


def run_script(script: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def base_completed_report(item_id="OA-01", **overrides):
    report = {
        "id": item_id,
        "status": "completed",
        "experiment_type": "fusion_op",
        "analysis_track": "both",
        "change_summary": "replace rmsnorm with npu_rms_norm",
        "change_scope": ["model/norm.py:42"],
        "rollback": "revert patch",
        "execution": {
            "phase": "screening",
            "device": {"npu_id": 0, "ascend_rt_visible_devices": "0", "exclusive": True},
            "worktree": "/tmp/wt-oa01",
            "cards_before": "artifacts/tests/OA-01/cards_before.json",
            "cards_after": "artifacts/tests/OA-01/cards_after.json",
        },
        "performance": {
            "metric": "e2e_ms",
            "baseline_value": 100.0,
            "candidate_value": 97.0,
            "gain_pct": 3.0,
            "jitter_pct": 0.5,
            "jitter_threshold_pct": 10.0,
            "repeat_count": 4,
            "significant": True,
        },
        "precision": {"checked": True, "metric": "cosine", "threshold": 0.999, "passed": True},
        "p6_gate": {
            "passed": True,
            "precision_passed": True,
            "other_impacts": [{"name": "memory", "detail": "no OOM", "passed": True}],
            "notes": "ok",
        },
        "expectation": {"expected_gain_pct": [5.0, 10.0], "met": "partial", "reason": "smaller than est"},
    }
    report.update(overrides)
    return report


def write_review_fixtures(out_dir: Path, expected_gain, report: dict):
    write_json(
        out_dir / "artifacts" / "optimization_analysis.json",
        {
            "schema_version": "1.0",
            "mode": "inference",
            "items": [{"id": "OA-01", "name": "rmsnorm fusion", "expected_gain_pct": expected_gain}],
        },
    )
    write_json(
        out_dir / "artifacts" / "experiment_reports.json",
        {
            "schema_version": "1.0",
            "mode": "inference",
            "optimization_analysis_ref": "artifacts/optimization_analysis.json",
            "reports": [report],
        },
    )


def write_report_md(out_dir: Path, report_id="OA-01"):
    md_path = out_dir / "experiment_reports" / f"{report_id}.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(
        "\n".join([
            f"# {report_id}",
            "## 1. 概述",
            "## 4. 性能结果",
            "## 5. 精度结果",
            "## 6. P6 安全实施红线",
            "## 8. 结论与建议",
            "## 9. 回退",
        ]),
        encoding="utf-8",
    )


def test_baseline_stats_paired_significant_gain():
    res = run_script(
        BASELINE_STATS,
        "--control", "100.0", "100.5", "99.8", "100.2",
        "--candidate", "95.0", "95.4", "94.9", "95.1",
        "--order", "AB,BA,AB,BA",
        "--label", "e2e_ms",
    )
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["mode"] == "paired"
    assert data["alternating_balanced"] is True
    assert data["significant"] is True
    assert data["verdict_hint"] == "pass"
    assert data["ci_95_pct"][0] > 0


def test_baseline_stats_paired_noisy_inconclusive():
    res = run_script(
        BASELINE_STATS,
        "--control", "100.0", "101.5", "99.0", "100.8",
        "--candidate", "99.2", "102.0", "98.5", "101.2",
        "--order", "AB,AB,AB,AB",
    )
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["alternating_balanced"] is False
    assert data["significant"] is False
    assert data["verdict_hint"] == "inconclusive"


def test_baseline_stats_paired_regression():
    res = run_script(
        BASELINE_STATS,
        "--control", "100.0", "100.2", "99.9", "100.1",
        "--candidate", "105.0", "105.3", "104.8", "105.1",
    )
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["significant"] is True
    assert data["verdict_hint"] == "regression"
    assert data["gain_pct"] < 0


def test_review_partial_accept_when_below_lower_bound(tmp_path: Path):
    out_dir = tmp_path / "run"
    write_review_fixtures(out_dir, [5.0, 10.0], base_completed_report())
    res = run_script(REVIEW_SCRIPT, "--out-dir", str(out_dir))
    assert res.returncode == 0, res.stderr
    payload = json.loads((out_dir / "artifacts" / "experiment_review.json").read_text(encoding="utf-8"))
    assert payload["reviews"][0]["verdict"] == "accept"
    assert payload["reviews"][0]["partial_accept"] is True
    assert payload["summary"]["partial_accept"] == 1


def test_review_inconclusive_on_insignificant_at_retry_cap(tmp_path: Path):
    out_dir = tmp_path / "run"
    report = base_completed_report(retry_count=2)
    report["performance"]["significant"] = False
    write_review_fixtures(out_dir, [5.0, 10.0], report)
    res = run_script(REVIEW_SCRIPT, "--out-dir", str(out_dir), "--max-retries", "2")
    assert res.returncode == 0, res.stderr
    payload = json.loads((out_dir / "artifacts" / "experiment_review.json").read_text(encoding="utf-8"))
    assert payload["reviews"][0]["verdict"] == "inconclusive"
    assert payload["summary"]["inconclusive"] == 1


def test_review_failed_escalates_to_replan_at_retry_cap(tmp_path: Path):
    out_dir = tmp_path / "run"
    report = {
        "id": "OA-01",
        "status": "failed",
        "retry_count": 2,
        "failure_reason": "OOM twice",
        "experiment_type": "fusion_op",
        "analysis_track": "both",
        "change_summary": "test",
        "change_scope": ["a.py:1"],
        "rollback": "revert",
    }
    write_review_fixtures(out_dir, [5.0, 10.0], report)
    res = run_script(REVIEW_SCRIPT, "--out-dir", str(out_dir), "--max-retries", "2")
    assert res.returncode == 0, res.stderr
    payload = json.loads((out_dir / "artifacts" / "experiment_review.json").read_text(encoding="utf-8"))
    assert payload["reviews"][0]["verdict"] == "replan"


def test_review_inconclusive_status_passthrough(tmp_path: Path):
    out_dir = tmp_path / "run"
    report = {
        "id": "OA-01",
        "status": "inconclusive",
        "failure_reason": "gain within thermal noise",
        "experiment_type": "fusion_op",
        "analysis_track": "both",
        "change_summary": "test",
        "change_scope": ["a.py:1"],
        "rollback": "revert",
    }
    write_review_fixtures(out_dir, [5.0, 10.0], report)
    res = run_script(REVIEW_SCRIPT, "--out-dir", str(out_dir))
    assert res.returncode == 0, res.stderr
    payload = json.loads((out_dir / "artifacts" / "experiment_review.json").read_text(encoding="utf-8"))
    assert payload["reviews"][0]["verdict"] == "inconclusive"


def test_check_experiment_reports_supports_inconclusive_and_optional_fields(tmp_path: Path):
    out_dir = tmp_path / "run"
    report = base_completed_report(retry_count=1, tier="screen", paired_stats={"significant": True})
    write_review_fixtures(out_dir, [5.0, 10.0], report)
    write_report_md(out_dir, "OA-01")
    res = run_script(CHECK_REPORTS, "--out-dir", str(out_dir))
    assert res.returncode == 0, res.stdout + res.stderr

    inc = {
        "id": "OA-01",
        "status": "inconclusive",
        "notes": "noisy cluster run",
        "experiment_type": "fusion_op",
        "analysis_track": "both",
        "change_summary": "test",
        "change_scope": ["a.py:1"],
        "rollback": "revert",
    }
    write_review_fixtures(out_dir, [5.0, 10.0], inc)
    res2 = run_script(CHECK_REPORTS, "--out-dir", str(out_dir))
    assert res2.returncode == 0, res2.stdout + res2.stderr


def test_sop_state_freeze_verify_and_validate_blocks_tamper(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    eval_file = repo / "eval.py"
    eval_file.write_text("print('golden')\n", encoding="utf-8")
    out_dir = tmp_path / "out"

    res = run_script(
        SOP_STATE, "init",
        "--out-dir", str(out_dir),
        "--repo", str(repo),
        "--mode", "inference",
        "--metric", "e2e_ms",
        "--target", "<= 800",
        "--freeze-file", "eval.py",
    )
    assert res.returncode == 0, res.stderr
    assert (out_dir / "artifacts" / "frozen_files.json").exists()

    ok = run_script(SOP_STATE, "verify-frozen", "--out-dir", str(out_dir))
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert json.loads(ok.stdout)["ok"] is True

    # Tamper anchor file
    eval_file.write_text("print('hacked')\n", encoding="utf-8")
    bad = run_script(SOP_STATE, "verify-frozen", "--out-dir", str(out_dir))
    assert bad.returncode == 1
    assert json.loads(bad.stdout)["modified"]

    # validate_artifacts must block P5 when frozen file is tampered
    val = run_script(VALIDATE_ARTIFACTS, "--out-dir", str(out_dir), "--stage", "P5")
    assert val.returncode != 0
    assert "只读锚点文件被篡改" in val.stdout


def test_sop_state_next_round_lifecycle(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    out_dir = tmp_path / "out"

    res = run_script(
        SOP_STATE, "init",
        "--out-dir", str(out_dir),
        "--repo", str(repo),
        "--max-rounds", "3",
        "--max-stagnation-rounds", "2",
    )
    assert res.returncode == 0, res.stderr
    assert run_script(SOP_STATE, "advance", "--out-dir", str(out_dir), "--to", "P5").returncode == 0

    r1 = run_script(SOP_STATE, "next-round", "--out-dir", str(out_dir), "--gain-pct", "8.5")
    assert r1.returncode == 0, r1.stderr
    d1 = json.loads(r1.stdout)
    assert d1["action"] == "continue" and d1["round"] == 2 and d1["phase"] == "P4"

    assert run_script(SOP_STATE, "advance", "--out-dir", str(out_dir), "--to", "P5").returncode == 0
    r2 = run_script(SOP_STATE, "next-round", "--out-dir", str(out_dir), "--gain-pct", "0.2")
    assert json.loads(r2.stdout)["action"] == "continue"
    assert json.loads(r2.stdout)["stagnation_rounds"] == 1

    assert run_script(SOP_STATE, "advance", "--out-dir", str(out_dir), "--to", "P5").returncode == 0
    r3 = run_script(SOP_STATE, "next-round", "--out-dir", str(out_dir), "--gain-pct", "0.1")
    d3 = json.loads(r3.stdout)
    assert d3["action"] == "stop_stagnated" and d3["stagnation_rounds"] == 2


def test_baseline_stats_default_5pct_and_noise_metrics():
    # 6% jitter should fail under new default 5% threshold
    bad = run_script(BASELINE_STATS, "--values", "97.0", "100.0", "103.0", "--label", "e2e_ms")
    assert bad.returncode == 1
    bad_data = json.loads(bad.stdout)
    assert bad_data["threshold_pct"] == 5.0
    assert bad_data["valid"] is False
    assert bad_data["jitter_pct"] == 6.0
    assert bad_data["cv_pct"] == 3.0
    assert bad_data["noise_floor_pct"] == 6.0

    # 2% jitter should pass and expose cv_pct / noise_floor_pct
    ok = run_script(BASELINE_STATS, "--values", "99.0", "100.0", "101.0", "--label", "e2e_ms")
    assert ok.returncode == 0
    ok_data = json.loads(ok.stdout)
    assert ok_data["threshold_pct"] == 5.0
    assert ok_data["valid"] is True
    assert ok_data["cv_pct"] == 1.0
    assert ok_data["noise_floor_pct"] == 2.0

    # Paired mode exposes baseline_noise_floor_pct and effective_min_gain_pct
    paired = run_script(
        BASELINE_STATS,
        "--control", "100.0", "101.0", "99.0", "100.0",
        "--candidate", "92.0", "93.0", "91.0", "92.0",
        "--order", "AB,BA,AB,BA",
    )
    assert paired.returncode == 0
    p_data = json.loads(paired.stdout)
    assert "baseline_noise_floor_pct" in p_data
    assert "effective_min_gain_pct" in p_data
    assert p_data["effective_min_gain_pct"] >= p_data["min_gain_pct"]
