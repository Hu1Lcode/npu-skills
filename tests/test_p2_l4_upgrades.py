"""Batch 3 (P2) L4 outer-loop infrastructure tests:
- Full-scope cost ledger in cost_ledger.py
- Knowledge On vs. Off paired Skill Eval in skill_eval.py
- Cost ledger validation in validate_artifacts.py (P8)
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COST_LEDGER = ROOT / "skills" / "npu-model-tuning" / "scripts" / "cost_ledger.py"
SKILL_EVAL = ROOT / "skills" / "npu-model-tuning" / "scripts" / "skill_eval.py"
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


def test_cost_ledger_record_summary_and_validation(tmp_path: Path):
    out_dir = tmp_path / "run"

    # Negative seconds rejected
    bad = run_script(
        COST_LEDGER, "record",
        "--out-dir", str(out_dir), "--phase", "P5", "--outcome", "failed",
        "--npu-seconds", "-10",
    )
    assert bad.returncode == 1

    # Accepted 1800s on 2 cards = 1.0 card_hour
    assert run_script(
        COST_LEDGER, "record",
        "--out-dir", str(out_dir), "--phase", "P5", "--outcome", "accepted",
        "--npu-seconds", "1800", "--num-cards", "2",
        "--llm-input-tokens", "1000", "--llm-output-tokens", "200", "--opt-id", "OA-01",
    ).returncode == 0

    # Failed 900s on 2 cards = 0.5 card_hour
    assert run_script(
        COST_LEDGER, "record",
        "--out-dir", str(out_dir), "--phase", "P5", "--outcome", "failed",
        "--npu-seconds", "900", "--num-cards", "2",
        "--llm-input-tokens", "500", "--llm-output-tokens", "100", "--opt-id", "OA-02",
    ).returncode == 0

    # Overhead 1800s on 1 card = 0.5 card_hour
    assert run_script(
        COST_LEDGER, "record",
        "--out-dir", str(out_dir), "--phase", "P2", "--outcome", "overhead",
        "--npu-seconds", "1800", "--num-cards", "1",
    ).returncode == 0

    summ_out = tmp_path / "summary.json"
    res = run_script(COST_LEDGER, "summary", "--out-dir", str(out_dir), "--json", str(summ_out))
    assert res.returncode == 0, res.stderr
    data = json.loads(summ_out.read_text(encoding="utf-8"))
    assert data["entry_count"] == 3
    assert data["total_card_hours"] == 2.0
    assert data["accepted_card_hours"] == 1.0
    assert data["wasted_card_hours"] == 0.5
    assert data["overhead_card_hours"] == 0.5
    assert data["wasted_card_hours_pct"] == 25.0
    assert data["total_llm_tokens"] == 1800
    assert data["by_phase"]["P5"]["count"] == 2
    assert data["by_outcome"]["failed"]["card_hours"] == 0.5


def test_skill_eval_verdicts(tmp_path: Path):
    # Beneficial: higher gain + lower card hours
    on_b = tmp_path / "on_b.json"
    off_b = tmp_path / "off_b.json"
    write_json(on_b, [
        {"task_id": "t1", "gain_pct": 18.0, "passed": True, "card_hours": 1.0, "llm_tokens": 2000},
        {"task_id": "t2", "gain_pct": 12.0, "passed": True, "card_hours": 1.2, "llm_tokens": 2500},
    ])
    write_json(off_b, [
        {"task_id": "t1", "gain_pct": 10.0, "passed": True, "card_hours": 1.5, "llm_tokens": 3000},
        {"task_id": "t2", "gain_pct": 8.0, "passed": True, "card_hours": 1.5, "llm_tokens": 3000},
    ])
    out_md = tmp_path / "eval.md"
    out_json = tmp_path / "eval.json"
    rb = run_script(SKILL_EVAL, "--on", str(on_b), "--off", str(off_b), "--json", str(out_json), "--markdown", str(out_md))
    assert rb.returncode == 0, rb.stderr
    db = json.loads(out_json.read_text(encoding="utf-8"))
    assert db["verdict"] == "beneficial"
    assert db["pareto_improved"] is True
    assert db["mean_delta_gain_pct"] == 6.0
    assert out_md.exists() and "beneficial" in out_md.read_text(encoding="utf-8")

    # Harmful: pass rate regression
    on_h = tmp_path / "on_h.json"
    write_json(on_h, [
        {"task_id": "t1", "gain_pct": 20.0, "passed": False, "card_hours": 1.0},
        {"task_id": "t2", "gain_pct": 9.0, "passed": True, "card_hours": 1.0},
    ])
    rh = run_script(SKILL_EVAL, "--on", str(on_h), "--off", str(off_b))
    assert json.loads(rh.stdout)["verdict"] == "harmful"

    # Neutral: tiny gain delta and unchanged cost
    on_n = tmp_path / "on_n.json"
    write_json(on_n, [
        {"task_id": "t1", "gain_pct": 10.2, "passed": True, "card_hours": 1.5},
        {"task_id": "t2", "gain_pct": 8.1, "passed": True, "card_hours": 1.5},
    ])
    rn = run_script(SKILL_EVAL, "--on", str(on_n), "--off", str(off_b))
    assert json.loads(rn.stdout)["verdict"] == "neutral"

    # Insufficient data: only 1 pair
    on_i = tmp_path / "on_i.json"
    write_json(on_i, [{"task_id": "t1", "gain_pct": 15.0, "passed": True}])
    ri = run_script(SKILL_EVAL, "--on", str(on_i), "--off", str(off_b))
    assert json.loads(ri.stdout)["verdict"] == "insufficient_data"


def test_validate_artifacts_cost_ledger_p8(tmp_path: Path):
    out_dir = tmp_path / "run"
    # Invalid outcome should raise error at P8
    write_json(out_dir / "artifacts" / "cost_ledger.json", {
        "schema_version": 1,
        "entries": [{"phase": "P5", "outcome": "bogus", "npu_seconds": 10, "card_hours": 0.002}],
    })
    bad = run_script(VALIDATE, "--out-dir", str(out_dir), "--stage", "P8")
    assert bad.returncode != 0
    assert "cost_ledger.json" in bad.stdout and "outcome" in bad.stdout

    # Valid entry removes cost_ledger errors
    write_json(out_dir / "artifacts" / "cost_ledger.json", {
        "schema_version": 1,
        "entries": [{"phase": "P5", "outcome": "accepted", "npu_seconds": 60, "card_hours": 0.016667}],
    })
    good = run_script(VALIDATE, "--out-dir", str(out_dir), "--stage", "P8")
    assert "cost_ledger.json" not in good.stdout

