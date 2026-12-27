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


def make_report(
    status="completed",
    gain=7.0,
    precision_passed=True,
    significant=True,
    include_execution=True,
    include_p6=True,
    other_impacts_passed=True,
) -> dict:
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
    if status == "completed" and include_execution:
        report["execution"] = {
            "phase": "screening",
            "device": {
                "npu_id": 3,
                "ascend_rt_visible_devices": "3",
                "exclusive": True,
            },
            "worktree": "/tmp/worktrees/OA-01",
            "cards_before": "artifacts/tests/OA-01/cards_before.json",
            "cards_after": "artifacts/tests/OA-01/cards_after.json",
        }
    if status == "completed" and include_p6:
        other_impacts = [
            {"name": "显存峰值/OOM", "detail": "无 OOM", "passed": True},
            {"name": "AICPU fallback/编译", "detail": "无新增 fallback", "passed": other_impacts_passed},
            {"name": "运行时错误/日志", "detail": "无异常", "passed": True},
            {"name": "依赖/回退可用性", "detail": "开关可回退", "passed": True},
        ]
        report["p6_gate"] = {
            "passed": precision_passed and other_impacts_passed,
            "precision_passed": precision_passed,
            "other_impacts": other_impacts,
            "notes": "P6 通过" if precision_passed and other_impacts_passed else "P6 未通过",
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
            "## 6. P6 安全实施红线",
            "## 8. 结论与建议",
            "## 9. 回退",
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
    # P5a screening: precision.passed=False with consistent p6_gate passes schema check
    # (with warning) so it flows to P4 review_experiment_reports.py -> rollback.
    scr_dir = make_experiment_dir(tmp_path / "screening", make_report(precision_passed=False))
    scr_res = run_script(OP_SCRIPTS / "check_experiment_reports.py", "--out-dir", str(scr_dir))
    assert scr_res.returncode == 0, scr_res.stdout + scr_res.stderr
    scr_payload = json.loads(scr_res.stdout)
    assert any("精度未通过" in w for w in scr_payload["warnings"])
    rev_res = run_script(ANALYSIS_SCRIPTS / "review_experiment_reports.py", "--out-dir", str(scr_dir))
    assert rev_res.returncode == 0, rev_res.stdout + rev_res.stderr
    assert read_json(scr_dir / "artifacts" / "experiment_review.json")["reviews"][0]["verdict"] == "rollback"

    # P5b stacking: precision.passed=False is strictly rejected.
    stack_rep = make_report(precision_passed=False)
    stack_rep["execution"]["phase"] = "stacking"
    stk_dir = make_experiment_dir(tmp_path / "stacking", stack_rep)
    stk_res = run_script(OP_SCRIPTS / "check_experiment_reports.py", "--out-dir", str(stk_dir))
    assert stk_res.returncode == 1
    assert any("精度未通过" in item for item in json.loads(stk_res.stdout)["errors"])


def test_check_experiment_reports_requires_execution(tmp_path: Path):
    out_dir = make_experiment_dir(tmp_path, make_report(include_execution=False))
    result = run_script(OP_SCRIPTS / "check_experiment_reports.py", "--out-dir", str(out_dir))
    assert result.returncode == 1
    assert any("execution" in item for item in json.loads(result.stdout)["errors"])


def test_check_experiment_reports_requires_p6_gate(tmp_path: Path):
    out_dir = make_experiment_dir(tmp_path, make_report(include_p6=False))
    result = run_script(OP_SCRIPTS / "check_experiment_reports.py", "--out-dir", str(out_dir))
    assert result.returncode == 1
    assert any("p6_gate" in item for item in json.loads(result.stdout)["errors"])


def test_check_experiment_reports_rejects_inconsistent_p6_gate(tmp_path: Path):
    report = make_report()
    report["p6_gate"]["passed"] = True
    report["p6_gate"]["other_impacts"][0]["passed"] = False
    out_dir = make_experiment_dir(tmp_path, report)
    result = run_script(OP_SCRIPTS / "check_experiment_reports.py", "--out-dir", str(out_dir))
    assert result.returncode == 1
    assert any("P6" in item or "p6_gate" in item for item in json.loads(result.stdout)["errors"])


def test_review_experiment_reports_accept(tmp_path: Path):
    out_dir = make_experiment_dir(tmp_path)
    result = run_script(ANALYSIS_SCRIPTS / "review_experiment_reports.py", "--out-dir", str(out_dir))
    assert result.returncode == 0, result.stdout + result.stderr
    payload = read_json(out_dir / "artifacts" / "experiment_review.json")
    assert payload["summary"]["accept"] == 1
    assert payload["summary"]["p6_failed"] == 0
    assert payload["reviews"][0]["verdict"] == "accept"
    assert payload["reviews"][0]["p6_passed"] is True
    assert (out_dir / "experiment_review.md").exists()


def test_review_experiment_reports_retry_on_p6_failure(tmp_path: Path):
    out_dir = make_experiment_dir(tmp_path, make_report(other_impacts_passed=False))
    result = run_script(ANALYSIS_SCRIPTS / "review_experiment_reports.py", "--out-dir", str(out_dir))
    assert result.returncode == 0, result.stdout + result.stderr
    payload = read_json(out_dir / "artifacts" / "experiment_review.json")
    assert payload["reviews"][0]["verdict"] == "retry"
    assert payload["reviews"][0]["p6_passed"] is False
    assert payload["summary"]["p6_failed"] == 1


def test_review_experiment_reports_retry_when_p6_missing(tmp_path: Path):
    out_dir = make_experiment_dir(tmp_path, make_report(include_p6=False))
    result = run_script(ANALYSIS_SCRIPTS / "review_experiment_reports.py", "--out-dir", str(out_dir))
    assert result.returncode == 0, result.stdout + result.stderr
    payload = read_json(out_dir / "artifacts" / "experiment_review.json")
    assert payload["reviews"][0]["verdict"] == "retry"
    assert "P6" in payload["reviews"][0]["reason"]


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

def test_review_screen_tier_promotes_to_full_not_accept(tmp_path: Path):
    report = make_report(gain=7.5)
    report["tier"] = "screen"
    out_dir = make_experiment_dir(tmp_path, report)
    result = run_script(ANALYSIS_SCRIPTS / "review_experiment_reports.py", "--out-dir", str(out_dir))
    assert result.returncode == 0, result.stdout + result.stderr
    payload = read_json(out_dir / "artifacts" / "experiment_review.json")
    rev = payload["reviews"][0]
    assert rev["verdict"] == "promote_to_full"
    assert rev["tier"] == "screen"
    assert rev["requires_full_e2e"] is True
    assert rev["next_action"] == "verify_full_e2e"
    assert payload["summary"]["promote_to_full"] == 1
    assert payload["summary"]["accept"] == 0


def test_review_e2e_insignificant_side_effect_coupling_triggers_compound_replan(tmp_path: Path):
    report = make_report(gain=0.4, significant=False)
    report["unit_gain_pct"] = 18.0
    report["coupling_detected"] = True
    report["notes"] = "kernel faster 18% but extra TransData cast offset E2E gain"
    out_dir = make_experiment_dir(tmp_path, report)
    result = run_script(ANALYSIS_SCRIPTS / "review_experiment_reports.py", "--out-dir", str(out_dir))
    assert result.returncode == 0, result.stdout + result.stderr
    payload = read_json(out_dir / "artifacts" / "experiment_review.json")
    rev = payload["reviews"][0]
    assert rev["verdict"] == "replan"
    assert rev["next_action"] == "compound_replan"
    assert rev["compound_replan"]["trigger"] in {"explicit_coupling", "side_effect_offset_coupling"}


def test_review_e2e_no_gain_drops_without_drafting_anti_pattern(tmp_path: Path):
    report = make_report(gain=0.2, significant=False)
    report["retry_count"] = 2
    report["unit_gain_pct"] = 12.0
    out_dir = make_experiment_dir(tmp_path, report)
    r_rev = run_script(ANALYSIS_SCRIPTS / "review_experiment_reports.py", "--out-dir", str(out_dir))
    assert r_rev.returncode == 0, r_rev.stdout + r_rev.stderr
    payload = read_json(out_dir / "artifacts" / "experiment_review.json")
    rev = payload["reviews"][0]
    assert rev["verdict"] == "inconclusive"
    assert rev["next_action"] == "drop_no_e2e_gain"
    assert payload["summary"]["drop_no_e2e_gain"] == 1
    assert "不写死为全局反模式" in rev["reason"]

    # harvest_experience.py --draft must NOT turn drop_no_e2e_gain into global anti_pattern
    r_draft = run_script(TUNING_SCRIPTS / "harvest_experience.py", "--out-dir", str(out_dir), "--draft")
    assert r_draft.returncode == 0, r_draft.stdout + r_draft.stderr
    d_sum = json.loads(r_draft.stdout)
    assert d_sum["anti_pattern_drafts"] == 0
    assert d_sum["skipped_no_e2e_gain"] == 1


def test_check_experiment_reports_stacking_forbids_screen_and_zero_gain_unless_enabler(tmp_path: Path):
    # Case 1: tier=screen forbidden in P5b stacking
    rep_screen = make_report(gain=6.0)
    rep_screen["execution"]["phase"] = "stacking"
    rep_screen["tier"] = "screen"
    d1 = make_experiment_dir(tmp_path / "c1", rep_screen)
    r1 = run_script(OP_SCRIPTS / "check_experiment_reports.py", "--out-dir", str(d1))
    assert r1.returncode == 1
    assert any("tier='screen'" in e for e in json.loads(r1.stdout)["errors"])

    # Case 2: zero/insignificant E2E gain in P5b stacking without enabler fails
    rep_zero = make_report(gain=0.0, significant=False)
    rep_zero["execution"]["phase"] = "stacking"
    d2 = make_experiment_dir(tmp_path / "c2", rep_zero)
    r2 = run_script(OP_SCRIPTS / "check_experiment_reports.py", "--out-dir", str(d2))
    assert r2.returncode == 1
    assert any("enabler" in e for e in json.loads(r2.stdout)["errors"])

    # Case 3: enabler without compound_e2e_gain_pct fails
    rep_en_bad = make_report(gain=0.0, significant=False)
    rep_en_bad["execution"]["phase"] = "stacking"
    rep_en_bad["retention_role"] = "enabler"
    rep_en_bad["enables_item_ids"] = ["OA-02"]
    d3 = make_experiment_dir(tmp_path / "c3", rep_en_bad)
    r3 = run_script(OP_SCRIPTS / "check_experiment_reports.py", "--out-dir", str(d3))
    assert r3.returncode == 1
    assert any("compound_e2e_gain_pct" in e for e in json.loads(r3.stdout)["errors"])

    # Case 4: enabler WITH enables_item_ids + positive compound_e2e_gain_pct passes
    rep_en_ok = make_report(gain=0.0, significant=False)
    rep_en_ok["execution"]["phase"] = "stacking"
    rep_en_ok["retention_role"] = "enabler"
    rep_en_ok["enables_item_ids"] = ["OA-02"]
    rep_en_ok["compound_e2e_gain_pct"] = 11.4
    d4 = make_experiment_dir(tmp_path / "c4", rep_en_ok)
    r4 = run_script(OP_SCRIPTS / "check_experiment_reports.py", "--out-dir", str(d4))
    assert r4.returncode == 0, r4.stdout + r4.stderr
