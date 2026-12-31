"""Tests for Thin Orchestrator helpers (`dispatch-pack`, `note`) and A2/A3/A4 fixes."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOP_STATE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "sop_state.py"
VALIDATE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "validate_artifacts.py"
PLAN_EXPERTS = ROOT / "skills" / "npu-op-optimize" / "scripts" / "plan_experts.py"


def _run(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def test_init_creates_orchestrator_dirs_and_mode(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    out = tmp_path / "out"
    res = _run(
        SOP_STATE, "init",
        "--out-dir", str(out),
        "--repo", str(repo),
        "--mode", "inference",
        "--target", "best_effort",
    )
    assert res.returncode == 0, res.stderr
    assert (out / "agent" / "context_packs").is_dir()
    assert (out / "agent" / "handoffs").is_dir()
    assert (out / "agent" / "running_notes.md").is_file()
    state = json.loads((out / "agent" / "state.json").read_text(encoding="utf-8"))
    assert state["orchestration_mode"] == "thin_orchestrator"


def test_note_dedup_and_50_line_fifo_cap(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    out = tmp_path / "out"
    assert _run(SOP_STATE, "init", "--out-dir", str(out), "--repo", str(repo)).returncode == 0

    r1 = _run(SOP_STATE, "note", "--out-dir", str(out), "--stage", "P1", "--text", "run.sh hardcodes devices", "--file", "run.sh")
    assert r1.returncode == 0, r1.stderr
    p1 = json.loads(r1.stdout)
    assert p1["added"] is True and p1["duplicate"] is False and p1["total_lines"] == 1

    r2 = _run(SOP_STATE, "note", "--out-dir", str(out), "--stage", "P1", "--text", "run.sh hardcodes devices", "--file", "run.sh")
    assert r2.returncode == 0
    p2 = json.loads(r2.stdout)
    assert p2["added"] is False and p2["duplicate"] is True and p2["total_lines"] == 1

    for i in range(55):
        r = _run(SOP_STATE, "note", "--out-dir", str(out), "--stage", "P2", "--text", f"pitfall-{i}")
        assert r.returncode == 0, r.stderr
    notes_text = (out / "agent" / "running_notes.md").read_text(encoding="utf-8")
    bullet_lines = [ln for ln in notes_text.splitlines() if ln.strip().startswith("- ")]
    assert len(bullet_lines) == 50
    assert "run.sh hardcodes devices" not in notes_text
    assert "pitfall-54" in notes_text


def test_dispatch_pack_covers_stages_and_queue_subtemplates(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    out = tmp_path / "out"
    assert _run(SOP_STATE, "init", "--out-dir", str(out), "--repo", str(repo)).returncode == 0
    _run(SOP_STATE, "note", "--out-dir", str(out), "--stage", "P0", "--text", "NPU env quirk")
    (out / "baseline.json").write_text("{}", encoding="utf-8")

    for stage in ("P0", "P1", "P3", "P4_P5a_queue", "P5b", "P8"):
        res = _run(SOP_STATE, "dispatch-pack", "--out-dir", str(out), "--stage", stage, "--json")
        assert res.returncode == 0, f"{stage}: {res.stderr}"
        payload = json.loads(res.stdout)
        pack_path = Path(payload["context_pack_path"])
        assert pack_path.is_file()
        text = pack_path.read_text(encoding="utf-8")
        assert "NPU env quirk" in text
        assert "严禁" in text and "state.json" in text
        assert payload["handoff_path"] in text
        if stage == "P3":
            base_entry = [u for u in payload["upstream"] if u["rel"] == "baseline.json"][0]
            assert base_entry["exists"] is True
        if stage == "P4_P5a_queue":
            for tpl in ("`scout`", "`exec_item`", "`hard_gate_item`", "`review_item`", "next-action"):
                assert tpl in text


def test_plan_experts_separates_layer0_and_generates_candidates(tmp_path: Path):
    out = tmp_path / "out"
    _write_json(out / "artifacts" / "optimization_analysis.json", {
        "mode": "inference",
        "items": [
            {"id": "W0", "priority_rank": 1, "name": "warmstart env group", "category": "env", "warmstart": True, "file_line": "run.sh:10", "intrusion": "none"},
            {"id": "N1", "priority_rank": 2, "name": "RMSNorm fusion", "category": "fusion", "file_line": "model/norm.py:42", "expected_gain_pct": [3.0, 6.0], "gain_basis": "profiling_share_x_elimination", "intrusion": "low"},
            {"id": "Q1", "priority_rank": 3, "name": "W8A8 quant", "category": "quantization", "file_line": "model/linear.py:12", "intrusion": "high"},
        ],
    })
    res = _run(PLAN_EXPERTS, "--out-dir", str(out), "--devices", "0,1", "--world-size", "1")
    assert res.returncode == 0, res.stderr
    info = json.loads(res.stdout)
    assert info["execution_mode"] == "single_concurrency_fifo_queue"
    assert info["layer0_warmstart_count"] == 1

    plan = json.loads((out / "artifacts" / "expert_plan.json").read_text(encoding="utf-8"))
    assert [x["id"] for x in plan["layer0_warmstart"]] == ["W0"]
    assert (out / "artifacts" / "optimization_candidates.json").is_file()

    cand = json.loads((out / "artifacts" / "optimization_candidates.json").read_text(encoding="utf-8"))
    by_id = {it["id"]: it for it in cand["items"]}
    assert by_id["N1"]["category"] == "non_invasive"
    assert isinstance(by_id["N1"]["experiment_spec"], dict)
    assert by_id["Q1"]["category"] == "invasive_pending_decision"

    # Directly verify check_candidates accepts auto-generated optimization_candidates.json
    import importlib.util
    spec = importlib.util.spec_from_file_location("_val_cand", str(VALIDATE))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    errs: list[str] = []
    mod.check_candidates(str(out / "artifacts" / "optimization_candidates.json"), errs)
    assert errs == []


def test_validate_p4_warns_when_profile_summary_missing(tmp_path: Path):
    out = tmp_path / "out"
    (out / "agent").mkdir(parents=True)
    _write_json(out / "agent" / "state.json", {"input": {"task": "profiling", "analysis_scope": "slo"}})
    (out / "profiling_analysis.md").write_text("# profiling\n", encoding="utf-8")
    res = _run(VALIDATE, "--out-dir", str(out), "--stage", "P4")
    assert res.returncode == 0, res.stdout + res.stderr
    payload = json.loads(res.stdout)
    assert any("profile_summary.json" in w for w in payload["warnings"])
