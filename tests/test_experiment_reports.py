"""P5 逐项实验报告与 P4 实验复核的回归测试。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills"
TUNING_SCRIPTS = SKILLS / "npu-model-tuning" / "scripts"
OP_SCRIPTS = SKILLS / "npu-op-optimize" / "scripts"
ANALYSIS_SCRIPTS = SKILLS / "npu-optimization-analysis" / "scripts"


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_script(script: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


def make_analysis(out_dir: Path, expected=(5.0, 9.0)) -> Path:
    path = out_dir / "artifacts" / "optimization_analysis.json"
    write_json(path, {
        "schema_version": "1.0",
        "mode": "inference",
        "items": [{
            "id": "OA-01",
            "name": "rmsnorm fusion",
            "expected_gain_pct": list(expected) if expected is not None else None,
        }],
        "do_not_pursue": [],
    })
    return path


def make_report(status="completed", gain=7.0, precision_passed=True, significant=True) -> dict:
    report = {
        "id": "OA-01",
        "status": status,
        "experiment_type": "fusion_op",
        "analysis_track": "both",
        "change_summary": "replace RMSNorm with npu_rms_norm",
        "change_scope": ["model/norm.py:42"],
        "rollback": "switch off the replacement",
        "performance": {
            "metric": "e2e_ms",
            "baseline_value": 1000.0,
            "candidate_value": 930.0,
            "gain_pct": gain,
            "jitter_pct": 1.5,
            "jitter_threshold_pct": 10.0,
            "repeat_count": 3,
            "significant": significant,
        },
        "precision": {
            "checked": True,
            "metric": "cosine",
            "threshold": 0.999,
            "passed": precision_passed,
        },
        "expectation": {
            "expected_gain_pct": [5.0, 9.0],
            "met": "yes" if gain >= 5.0 else "no",
            "reason": f"actual gain {gain}%",
        },
    }
    if status != "completed":
        report["failure_reason"] = "npu_rms_norm unavailable on this CANN version"
    return report


def make_markdown(out_dir: Path, report_id="OA-01") -> None:
    path = out_dir / "experiment_reports" / f"{report_id}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join([
            f"# 实验报告 · {report_id}",
            "## 1. 基本信息",
            "## 4. 性能结果",
            "## 5. 精度结果",
            "## 7. 结论与建议",
            "## 8. 回退",
            "",
        ]),
        encoding="utf-8",
    )


def make_experiment_dir(tmp_path: Path, report=None) -> Path:
    out_dir = tmp_path / "out"
    make_analysis(out_dir)
    reports = [report or make_report()]
    write_json(out_dir / "artifacts" / "experiment_reports.json", {
        "schema_version": "1.0",
        "mode": "inference",
        "optimization_analysis_ref": "artifacts/optimization_analysis.json",
        "reports": reports,
    })
    make_markdown(out_dir)
    return out_dir


def test_check_task_inputs_experiment_review_needs_no_repo_or_target(tmp_path: Path):
    out_dir = tmp_path / "out"
    result = run_script(
        TUNING_SCRIPTS / "check_task_inputs.py",
        "--task", "optimization_analysis", "--mode", "inference",
        "--out-dir", str(out_dir), "--analysis-scope", "experiment_review",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok"
    assert payload["requirements"]["L2"] == []
    assert payload["requirements"]["L3"] == []


def test_check_experiment_reports_accepts_complete_report(tmp_path: Path):
    out_dir = make_experiment_dir(tmp_path)
    result = run_script(OP_SCRIPTS / "check_experiment_reports.py", "--out-dir", str(out_dir))
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["ok"] is True


def test_check_experiment_reports_requires_markdown(tmp_path: Path):
    out_dir = make_experiment_dir(tmp_path)
    (out_dir / "experiment_reports" / "OA-01.md").unlink()
    result = run_script(OP_SCRIPTS / "check_experiment_reports.py", "--out-dir", str(out_dir))
    assert result.returncode == 1
    assert any("缺少文件" in item for item in json.loads(result.stdout)["errors"])


def test_check_experiment_reports_rejects_failed_precision(tmp_path: Path):
    out_dir = make_experiment_dir(tmp_path, make_report(precision_passed=False))
    result = run_script(OP_SCRIPTS / "check_experiment_reports.py", "--out-dir", str(out_dir))
    assert result.returncode == 1
    assert any("精度未通过" in item for item in json.loads(result.stdout)["errors"])


def test_review_experiment_reports_accept(tmp_path: Path):
    out_dir = make_experiment_dir(tmp_path)
    result = run_script(ANALYSIS_SCRIPTS / "review_experiment_reports.py", "--out-dir", str(out_dir))
    assert result.returncode == 0, result.stdout + result.stderr
    payload = read_json(out_dir / "artifacts" / "experiment_review.json")
    assert payload["summary"]["accept"] == 1
    assert payload["reviews"][0]["verdict"] == "accept"
    assert (out_dir / "experiment_review.md").exists()


def test_review_experiment_reports_rollback_on_precision_failure(tmp_path: Path):
    out_dir = make_experiment_dir(tmp_path, make_report(precision_passed=False))
    result = run_script(ANALYSIS_SCRIPTS / "review_experiment_reports.py", "--out-dir", str(out_dir))
    assert result.returncode == 0, result.stdout + result.stderr
    payload = read_json(out_dir / "artifacts" / "experiment_review.json")
    assert payload["reviews"][0]["verdict"] == "rollback"


def test_review_experiment_reports_replan_on_blocked(tmp_path: Path):
    out_dir = make_experiment_dir(tmp_path, make_report(status="blocked"))
    result = run_script(ANALYSIS_SCRIPTS / "review_experiment_reports.py", "--out-dir", str(out_dir))
    assert result.returncode == 0, result.stdout + result.stderr
    payload = read_json(out_dir / "artifacts" / "experiment_review.json")
    assert payload["reviews"][0]["verdict"] == "replan"


def test_review_experiment_reports_retry_when_report_missing(tmp_path: Path):
    out_dir = tmp_path / "out"
    make_analysis(out_dir)
    write_json(out_dir / "artifacts" / "experiment_reports.json", {
        "schema_version": "1.0",
        "mode": "inference",
        "optimization_analysis_ref": "artifacts/optimization_analysis.json",
        "reports": [],
    })
    result = run_script(ANALYSIS_SCRIPTS / "review_experiment_reports.py", "--out-dir", str(out_dir))
    assert result.returncode == 0, result.stdout + result.stderr
    payload = read_json(out_dir / "artifacts" / "experiment_review.json")
    assert payload["reviews"][0]["verdict"] == "retry"
    assert payload["summary"]["non_completed"] == 1
