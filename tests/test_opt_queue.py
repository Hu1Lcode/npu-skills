"""Tests for async FIFO `opt_queue.py`, independent `gate-check`, and P5b dual-source integration."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPT_QUEUE = ROOT / "skills" / "npu-op-optimize" / "scripts" / "opt_queue.py"
MANAGE_P5B = ROOT / "skills" / "npu-op-optimize" / "scripts" / "manage_stack_p5b.py"


def _run(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_fifo_order_lossy_blocking_and_single_concurrency(tmp_path: Path):
    out = tmp_path / "run"
    assert _run(OPT_QUEUE, "init", "--out-dir", str(out)).returncode == 0

    # Lossy items intercepted at enqueue time
    r_lossy = _run(OPT_QUEUE, "enqueue", "--out-dir", str(out), "--expert", "npu_compute", "--title", "Enable W8A8 quantization", "--category", "quantization")
    assert r_lossy.returncode == 0, r_lossy.stderr
    assert json.loads(r_lossy.stdout)["status"] == "deferred_lossy"

    r_rf = _run(OPT_QUEUE, "enqueue", "--out-dir", str(out), "--expert", "npu_compute", "--title", "Apply RainFusion sparse attn", "--category", "other")
    assert r_rf.returncode == 0
    assert json.loads(r_rf.stdout)["status"] == "deferred_lossy"

    # Two lossless items enqueued FIFO
    r1 = _run(OPT_QUEUE, "enqueue", "--out-dir", str(out), "--expert", "cpu_host", "--title", "Eliminate nonzero sync", "--file-line", "m/h.py:10", "--expected-gain-pct", "4.0")
    r2 = _run(OPT_QUEUE, "enqueue", "--out-dir", str(out), "--expert", "npu_compute", "--title", "SwiGLU fusion", "--file-line", "m/n.py:20", "--expected-gain-pct", "8.0")
    assert r1.returncode == 0 and r2.returncode == 0
    id1 = json.loads(r1.stdout)["item"]["item_id"]
    id2 = json.loads(r2.stdout)["item"]["item_id"]

    # First claim gets id1
    c1 = _run(OPT_QUEUE, "claim", "--out-dir", str(out))
    assert c1.returncode == 0
    assert json.loads(c1.stdout)["item"]["item_id"] == id1

    # Second claim blocked while id1 is running (strict single concurrency)
    c_block = _run(OPT_QUEUE, "claim", "--out-dir", str(out))
    assert c_block.returncode == 2
    assert "single_concurrency_violation" in c_block.stderr

    # Completing exec releases stage 6 slot immediately (awaiting_hard_gate)
    ce1 = _run(
        OPT_QUEUE, "complete-exec", "--out-dir", str(out),
        "--item-id", id1, "--gain-pct", "4.2", "--tier", "full",
        "--p6-passed", "true", "--significant", "true",
        "--precision-cosine", "0.9999", "--jitter-pct", "1.2",
    )
    assert ce1.returncode == 0, ce1.stderr
    assert json.loads(ce1.stdout)["stage6_slot_released"] is True

    # Stage 6 can now claim id2 even before id1 finishes gate-check/review
    c2 = _run(OPT_QUEUE, "claim", "--out-dir", str(out))
    assert c2.returncode == 0
    assert json.loads(c2.stdout)["item"]["item_id"] == id2


def test_hard_gate_locks_accept_and_enforces_independent_check(tmp_path: Path):
    out = tmp_path / "run"
    assert _run(OPT_QUEUE, "init", "--out-dir", str(out)).returncode == 0
    id1 = json.loads(_run(OPT_QUEUE, "enqueue", "--out-dir", str(out), "--expert", "npu_compute", "--title", "RMSNorm fusion").stdout)["item"]["item_id"]
    assert _run(OPT_QUEUE, "claim", "--out-dir", str(out)).returncode == 0
    assert _run(
        OPT_QUEUE, "complete-exec", "--out-dir", str(out),
        "--item-id", id1, "--gain-pct", "5.0", "--tier", "full",
        "--p6-passed", "true", "--significant", "true",
        "--precision-cosine", "0.997", "--jitter-pct", "2.0",
    ).returncode == 0

    # Cannot skip gate-check
    skip = _run(OPT_QUEUE, "review-commit", "--out-dir", str(out), "--item-id", id1, "--expert", "npu_compute", "--decision", "accept")
    assert skip.returncode == 2
    assert "missing_hard_gate" in skip.stderr

    # Independent Hard-Gate Verifier catches precision < 0.999
    gc = _run(OPT_QUEUE, "gate-check", "--out-dir", str(out), "--item-id", id1, "--frozen-ok", "true")
    assert gc.returncode == 0, gc.stderr
    hg = json.loads(gc.stdout)["hard_gate"]
    assert hg["allow_accept"] is False
    assert any("precision_below_threshold" in r for r in hg["blocked_reasons"])

    # Wrong expert cannot review
    wrong = _run(OPT_QUEUE, "review-commit", "--out-dir", str(out), "--item-id", id1, "--expert", "cpu_host", "--decision", "discard")
    assert wrong.returncode == 2
    assert "expert_mismatch" in wrong.stderr

    # Original expert cannot force accept when hard_gate blocks it
    forced = _run(OPT_QUEUE, "review-commit", "--out-dir", str(out), "--item-id", id1, "--expert", "npu_compute", "--decision", "accept")
    assert forced.returncode == 2
    assert "hard_gate_blocks_accept" in forced.stderr

    # Discard succeeds cleanly
    disc = _run(OPT_QUEUE, "review-commit", "--out-dir", str(out), "--item-id", id1, "--expert", "npu_compute", "--decision", "discard", "--rationale", "precision drop")
    assert disc.returncode == 0


def test_screen_auto_promotes_to_full_without_consuming_revision(tmp_path: Path):
    out = tmp_path / "run"
    assert _run(OPT_QUEUE, "init", "--out-dir", str(out)).returncode == 0
    id1 = json.loads(_run(OPT_QUEUE, "enqueue", "--out-dir", str(out), "--expert", "memory_graph", "--title", "ACLGraph static capture", "--tier-required", "screen").stdout)["item"]["item_id"]
    assert _run(OPT_QUEUE, "claim", "--out-dir", str(out)).returncode == 0
    assert _run(
        OPT_QUEUE, "complete-exec", "--out-dir", str(out),
        "--item-id", id1, "--gain-pct", "9.5", "--tier", "screen",
        "--p6-passed", "true", "--significant", "true",
        "--precision-cosine", "0.9999", "--jitter-pct", "1.0",
    ).returncode == 0

    gc = _run(OPT_QUEUE, "gate-check", "--out-dir", str(out), "--item-id", id1, "--frozen-ok", "true")
    assert gc.returncode == 0
    payload = json.loads(gc.stdout)
    assert payload["status"] == "promoted_to_full"
    assert payload["hard_gate"]["force_promote_to_full"] is True
    prom_id = payload["promoted_item_id"]
    assert prom_id is not None

    q = json.loads((out / "artifacts" / "opt_queue.json").read_text(encoding="utf-8"))
    prom = [it for it in q["items"] if it["item_id"] == prom_id][0]
    assert prom["tier_required"] == "full" and prom["revision"] == 0 and prom["status"] == "queued"


def test_revision_breakers_dedup_lossy_and_budget(tmp_path: Path):
    out = tmp_path / "run"
    assert _run(OPT_QUEUE, "init", "--out-dir", str(out), "--max-revisions", "2", "--max-experiments", "4").returncode == 0
    cur_id = json.loads(_run(OPT_QUEUE, "enqueue", "--out-dir", str(out), "--expert", "cpu_host", "--title", "Cache static RoPE").stdout)["item"]["item_id"]

    # v1 -> missing delta rejected
    assert _run(OPT_QUEUE, "claim", "--out-dir", str(out)).returncode == 0
    assert _run(OPT_QUEUE, "complete-exec", "--out-dir", str(out), "--item-id", cur_id, "--gain-pct", "0.5", "--tier", "full", "--p6-passed", "true", "--significant", "false").returncode == 0
    assert _run(OPT_QUEUE, "gate-check", "--out-dir", str(out), "--item-id", cur_id).returncode == 0
    assert _run(OPT_QUEUE, "review-commit", "--out-dir", str(out), "--item-id", cur_id, "--expert", "cpu_host", "--decision", "revise").returncode == 2

    # v1 -> lossy revision blocked
    r_lossy = _run(OPT_QUEUE, "review-commit", "--out-dir", str(out), "--item-id", cur_id, "--expert", "cpu_host", "--decision", "revise", "--delta-from-prev", "switch to fp8", "--revised-proposal", "Use FP8 quant")
    assert r_lossy.returncode == 2 and "lossy_revision_blocked" in r_lossy.stderr

    # v1 -> v2 ok
    r_v2 = _run(OPT_QUEUE, "review-commit", "--out-dir", str(out), "--item-id", cur_id, "--expert", "cpu_host", "--decision", "revise", "--delta-from-prev", "move cache outside loop")
    assert r_v2.returncode == 0
    v2_id = json.loads(r_v2.stdout)["enqueued_revision_id"]

    # v2 -> duplicate delta rejected
    assert _run(OPT_QUEUE, "claim", "--out-dir", str(out)).returncode == 0
    assert _run(OPT_QUEUE, "complete-exec", "--out-dir", str(out), "--item-id", v2_id, "--gain-pct", "1.0", "--tier", "full", "--p6-passed", "true", "--significant", "false").returncode == 0
    assert _run(OPT_QUEUE, "gate-check", "--out-dir", str(out), "--item-id", v2_id).returncode == 0
    dup = _run(OPT_QUEUE, "review-commit", "--out-dir", str(out), "--item-id", v2_id, "--expert", "cpu_host", "--decision", "revise", "--delta-from-prev", "move   cache outside loop")
    assert dup.returncode == 2 and "duplicate_revision_delta" in dup.stderr

    # v2 -> v3 ok (revision=2)
    r_v3 = _run(OPT_QUEUE, "review-commit", "--out-dir", str(out), "--item-id", v2_id, "--expert", "cpu_host", "--decision", "revise", "--delta-from-prev", "fuse sin/cos table init")
    assert r_v3.returncode == 0
    v3_id = json.loads(r_v3.stdout)["enqueued_revision_id"]

    # v3 -> cannot revise past max_revisions=2
    assert _run(OPT_QUEUE, "claim", "--out-dir", str(out)).returncode == 0
    assert _run(OPT_QUEUE, "complete-exec", "--out-dir", str(out), "--item-id", v3_id, "--gain-pct", "1.2", "--tier", "full", "--p6-passed", "true", "--significant", "false").returncode == 0
    assert _run(OPT_QUEUE, "gate-check", "--out-dir", str(out), "--item-id", v3_id).returncode == 0
    too_many = _run(OPT_QUEUE, "review-commit", "--out-dir", str(out), "--item-id", v3_id, "--expert", "cpu_host", "--decision", "revise", "--delta-from-prev", "try v4")
    assert too_many.returncode == 2 and "max_revisions_exceeded" in too_many.stderr


def test_drain_audit_export_and_p5b_dual_source(tmp_path: Path):
    out = tmp_path / "run"
    assert _run(OPT_QUEUE, "init", "--out-dir", str(out), "--active-scouts", "cpu_host,npu_compute").returncode == 0

    # Enqueue two npu_compute items (gain 3% and 9%) and one cpu_host item (gain 5%)
    id_low = json.loads(_run(OPT_QUEUE, "enqueue", "--out-dir", str(out), "--expert", "npu_compute", "--title", "Low fusion", "--file-line", "m/a.py:1").stdout)["item"]["item_id"]
    id_high = json.loads(_run(OPT_QUEUE, "enqueue", "--out-dir", str(out), "--expert", "npu_compute", "--title", "High fusion", "--file-line", "m/b.py:2").stdout)["item"]["item_id"]
    id_cpu = json.loads(_run(OPT_QUEUE, "enqueue", "--out-dir", str(out), "--expert", "cpu_host", "--title", "CPU sync fix", "--file-line", "m/c.py:3").stdout)["item"]["item_id"]

    # Drain not ready until scouts done & items closed
    assert json.loads(_run(OPT_QUEUE, "next-action", "--out-dir", str(out)).stdout)["drain_ready"] is False
    assert _run(OPT_QUEUE, "mark-scout-done", "--out-dir", str(out), "--expert", "cpu_host").returncode == 0
    assert _run(OPT_QUEUE, "mark-scout-done", "--out-dir", str(out), "--expert", "npu_compute").returncode == 0

    for iid, gain, role in ((id_low, "3.0", "npu_compute"), (id_high, "9.0", "npu_compute"), (id_cpu, "5.0", "cpu_host")):
        c = json.loads(_run(OPT_QUEUE, "claim", "--out-dir", str(out)).stdout)["item"]
        assert c["item_id"] == iid
        assert _run(OPT_QUEUE, "complete-exec", "--out-dir", str(out), "--item-id", iid, "--gain-pct", gain, "--tier", "full", "--p6-passed", "true", "--significant", "true").returncode == 0
        assert _run(OPT_QUEUE, "gate-check", "--out-dir", str(out), "--item-id", iid).returncode == 0
        assert _run(OPT_QUEUE, "review-commit", "--out-dir", str(out), "--item-id", iid, "--expert", role, "--decision", "accept").returncode == 0

    assert json.loads(_run(OPT_QUEUE, "next-action", "--out-dir", str(out)).stdout)["drain_ready"] is True
    assert _run(OPT_QUEUE, "audit", "--out-dir", str(out)).returncode == 0

    exp = _run(OPT_QUEUE, "export-p5b", "--out-dir", str(out))
    assert exp.returncode == 0, exp.stderr
    items = json.loads(exp.stdout)["items"]
    assert [x["id"] for x in items] == [id_cpu, id_high, id_low]

    # manage_stack_p5b.py init consumes opt_queue.json directly without experiment_review.json
    p5b = _run(MANAGE_P5B, "init", "--out-dir", str(out))
    assert p5b.returncode == 0, p5b.stderr
    p5b_state = json.loads((out / "artifacts" / "p5b_stack.json").read_text(encoding="utf-8"))
    assert [q["id"] for q in p5b_state["queue"]] == [id_cpu, id_high, id_low]

    # Tampering audit catches forged accept
    qpath = out / "artifacts" / "opt_queue.json"
    qdata = json.loads(qpath.read_text(encoding="utf-8"))
    qdata["items"][0]["hard_gate"]["allow_accept"] = False
    qpath.write_text(json.dumps(qdata, ensure_ascii=False, indent=2), encoding="utf-8")
    assert _run(OPT_QUEUE, "audit", "--out-dir", str(out)).returncode == 1
