"""Tests for 3-stage progressive experience recall, mixed CJK/ASCII scoring,
full-schema R5 draft/harvest with recall_feedback, sanitization, and local-to-git promote."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPERIENCE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "experience.py"
ROUTE_TASK = ROOT / "skills" / "npu-model-tuning" / "scripts" / "route_task.py"
HARVEST = ROOT / "skills" / "npu-model-tuning" / "scripts" / "harvest_experience.py"
VALIDATE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "validate_artifacts.py"


def _run(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
    )


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def test_experience_zero_hit_verified_excluded_and_cjk_bigrams(tmp_path: Path):
    store = tmp_path / "exp"
    _write_json(
        store / "device-issues.json",
        [
            {
                "id": "dev-irrelevant-verified",
                "category": "device",
                "title": "Totally unrelated verified camera driver issue",
                "symptom": "webcam timeout",
                "action": "reboot usb hub",
                "confidence": "verified",
                "tags": ["usb"],
                "last_verified": "2026-12-20",
                "source_run": "run:test",
                "evidence": {"ok": True},
            },
            {
                "id": "dev-cjk-match",
                "category": "device",
                "title": "流式卸载场景显存碎片导致重映射",
                "symptom": "显存不足与碎片抖动",
                "action": "检查 expandable_segments 与 allocator",
                "confidence": "observed",
                "tags": ["显存", "碎片"],
                "error_patterns": ["aclrtFreePhysical"],
            },
        ],
    )
    out1 = tmp_path / "r1.json"
    res1 = _run(EXPERIENCE, "--store", str(store), "search", "--query", "xyznonexistent", "--json", str(out1))
    assert res1.returncode == 0
    assert json.loads(out1.read_text(encoding="utf-8")) == []

    out2 = tmp_path / "r2.json"
    res2 = _run(EXPERIENCE, "--store", str(store), "search", "--query", "显存碎片重映射", "--json", str(out2))
    assert res2.returncode == 0
    ids2 = [e["id"] for e in json.loads(out2.read_text(encoding="utf-8"))]
    assert ids2 == ["dev-cjk-match"]

    out3 = tmp_path / "r3.json"
    res3 = _run(EXPERIENCE, "--store", str(store), "search", "--query", "aclrtFreePhysical", "--json", str(out3))
    assert res3.returncode == 0
    ids3 = [e["id"] for e in json.loads(out3.read_text(encoding="utf-8"))]
    assert ids3 == ["dev-cjk-match"]


def test_experience_promote_merges_and_rejects_secrets(tmp_path: Path):
    src = tmp_path / "local_skill_store"
    dst = tmp_path / "git_repo_store"
    _write_json(
        dst / "optimization-methods.json",
        [
            {
                "id": "opt-existing",
                "category": "optimization",
                "sub_category": "layer1_cpu_host",
                "expert_role": "cpu_host",
                "edit_layer": 1,
                "precision_impact": "lossless",
                "sop_phases": ["P4", "P5a"],
                "polarity": "positive",
                "title": "Existing cache index",
                "symptom": "repeated unique",
                "action": "cache static indices",
                "confidence": "observed",
                "usage": {"applied": 1, "success": 1, "failed": 0},
                "notes": [],
            }
        ],
    )
    _write_json(
        src / "optimization-methods.json",
        [
            {
                "id": "opt-existing",
                "category": "optimization",
                "title": "Existing cache index",
                "symptom": "repeated unique",
                "action": "cache static indices",
                "confidence": "observed",
                "usage": {"applied": 3, "success": 3, "failed": 0},
                "notes": ["verified on H3"],
            },
            {
                "id": "opt-new-clean",
                "category": "optimization",
                "title": "VideoVAE SwiGLU fusion",
                "symptom": "unfused feedforward in decoder",
                "action": "use npu_swiglu",
                "confidence": "verified",
                "source_run": "/mnt/sfs_turbo/wjh/run_abc",
                "evidence": {"gain_pct": 11.0},
            },
            {
                "id": "opt-bad-secret",
                "category": "optimization",
                "title": "Bad entry with token",
                "symptom": "leak",
                "action": "password=supersecretvalue123",
                "confidence": "observed",
            },
        ],
    )
    res = _run(EXPERIENCE, "promote", "--from", str(src), "--to", str(dst))
    assert res.returncode == 0, res.stderr
    rep = json.loads(res.stdout)
    assert [x["id"] for x in rep["promoted_added"]] == ["opt-new-clean"]
    assert [x["id"] for x in rep["promoted_updated"]] == ["opt-existing"]
    assert [x["id"] for x in rep["rejected"]] == ["opt-bad-secret"]

    # Legacy 3-file store promoted into Scheme A sharded destination!
    cpu_shard = json.loads((dst / "optimization" / "cpu_host.json").read_text(encoding="utf-8"))
    npu_shard = json.loads((dst / "optimization" / "npu_compute.json").read_text(encoding="utf-8"))
    assert [e["id"] for e in cpu_shard] == ["opt-existing"]
    assert cpu_shard[0]["usage"]["applied"] == 3
    assert "verified on H3" in cpu_shard[0]["notes"]
    assert [e["id"] for e in npu_shard] == ["opt-new-clean"]
    assert npu_shard[0]["source_run"] == "run:run_abc"
    assert npu_shard[0]["sub_category"] == "layer2_npu_compute"
    assert npu_shard[0]["expert_scope"] == "npu_compute"


def test_route_task_3stage_p0_and_p4_per_expert_refresh(tmp_path: Path):
    out_dir = tmp_path / "run"
    _write_json(
        out_dir / "agent" / "input_check.json",
        {
            "status": "ok",
            "task": "end_to_end",
            "provided": {"mode": "inference", "repo": "repo", "entry": "run.sh"},
        },
    )
    store = tmp_path / "store"
    _write_json(store / "code-reading.json", [
        {"id": "c1", "category": "code", "title": "DiT pipeline", "symptom": "entry", "action": "read forward", "confidence": "observed", "sub_category": "pipeline_structure"},
    ])
    _write_json(store / "device-issues.json", [
        {"id": "d-910b", "category": "device", "title": "910B only bug", "symptom": "aclrtFreePhysical", "action": "fix", "confidence": "observed", "applies_to": {"soc_versions": ["Ascend910B"]}},
        {"id": "d-910c", "category": "device", "title": "910C DLO issue", "symptom": "aclrtFreePhysical", "action": "unset conf", "confidence": "verified", "source_run": "run:x", "evidence": {"ok": 1}, "applies_to": {"soc_versions": ["Ascend910C"]}, "error_patterns": ["aclrtFreePhysical"]},
    ])
    _write_json(store / "optimization-methods.json", [
        {"id": "o-host", "category": "optimization", "expert_role": "cpu_host", "edit_layer": 1, "precision_impact": "lossless", "title": "cache indices", "symptom": "nonzero", "action": "cache", "confidence": "observed"},
        {"id": "o-npu", "category": "optimization", "expert_role": "npu_compute", "edit_layer": 2, "precision_impact": "lossless", "title": "VAE SwiGLU", "symptom": "unfused", "action": "npu_swiglu", "confidence": "observed"},
        {"id": "o-lossy", "category": "optimization", "expert_role": "npu_compute", "edit_layer": 2, "precision_impact": "lossy", "title": "W8A8 quant", "symptom": "slow", "action": "quant", "confidence": "observed"},
        {"id": "o-anti", "category": "optimization", "expert_role": "memory_graph", "edit_layer": 4, "precision_impact": "lossless", "polarity": "anti_pattern", "failure_boundary": "without hook", "title": "resident alone regresses", "symptom": "DLO", "action": "pair hook", "confidence": "verified", "source_run": "run:x", "evidence": {"ok": 1}},
    ])

    # R2 cold start
    r2 = _run(ROUTE_TASK, "--task", "end_to_end", "--out-dir", str(out_dir), "--store", str(store))
    assert r2.returncode == 0, r2.stderr
    rec2 = json.loads((out_dir / "agent" / "experience_recall.json").read_text(encoding="utf-8"))
    ids2 = {e["id"] for e in rec2}
    assert {"c1", "o-host", "o-npu", "o-anti"} <= ids2
    assert "o-lossy" not in ids2

    # P0 refresh with Ascend910C scope
    _write_json(out_dir / "artifacts" / "env_info.json", {"soc_version": "Ascend910C", "cann_version": "9.3.0"})
    _write_json(out_dir / "artifacts" / "model_info.json", {"model_type": "DiT", "framework": "vllm-omni"})
    p0 = _run(ROUTE_TASK, "--task", "end_to_end", "--stage", "P0", "--out-dir", str(out_dir), "--store", str(store))
    assert p0.returncode == 0, p0.stderr
    route_p0 = json.loads((out_dir / "agent" / "route.json").read_text(encoding="utf-8"))
    assert route_p0["experience_recall"]["status"] == "refreshed_p0"
    assert route_p0["experience_recall"]["scope"]["soc_version"] == "Ascend910C"
    ids_p0 = {e["id"] for e in json.loads((out_dir / "agent" / "experience_recall.json").read_text(encoding="utf-8"))}
    assert "d-910c" in ids_p0 and "d-910b" not in ids_p0

    # P3 Roofline isolation refresh (ONLY roofline_profiling)
    _write_json(store / "roofline-profiling.json", [
        {"id": "rf-1", "category": "roofline_profiling", "expert_scope": "orchestrator", "sub_category": "profiler_and_roofline", "title": "Vector FMA microbench", "symptom": "silu HBM bound", "action": "use chained FMA", "confidence": "verified", "source_run": "run:x", "evidence": {"ok": 1}, "applies_to": {"soc_versions": ["Ascend910C"]}},
    ])
    _write_json(store / "env-setup.json", [
        {"id": "env-1", "category": "env_setup", "expert_scope": "orchestrator", "sub_category": "env_dependency", "title": "libGL missing", "symptom": "ImportError libGL", "action": "apt install libgl1", "confidence": "observed"},
    ])
    p3 = _run(ROUTE_TASK, "--task", "end_to_end", "--stage", "P3", "--out-dir", str(out_dir), "--store", str(store))
    assert p3.returncode == 0, p3.stderr
    route_p3 = json.loads((out_dir / "agent" / "route.json").read_text(encoding="utf-8"))
    assert route_p3["experience_recall"]["status"] == "refreshed_p3"
    rec_p3 = json.loads((out_dir / "agent" / "experience_recall.json").read_text(encoding="utf-8"))
    assert rec_p3 and all(e["category"] == "roofline_profiling" for e in rec_p3)
    assert "rf-1" in {e["id"] for e in rec_p3}

    # P4 symptom refresh (ONLY optimization domain; zero env_setup/roofline_profiling leakage)
    (out_dir / "profiling_analysis.md").write_text("Top hotspot: aclrtFreePhysical 4443ms\n", encoding="utf-8")
    p4 = _run(ROUTE_TASK, "--task", "end_to_end", "--stage", "P4", "--out-dir", str(out_dir), "--store", str(store))
    assert p4.returncode == 0, p4.stderr
    route_p4 = json.loads((out_dir / "agent" / "route.json").read_text(encoding="utf-8"))
    assert route_p4["experience_recall"]["status"] == "refreshed_p4"
    assert "aclrtFreePhysical" in route_p4["experience_recall"]["symptoms_extracted"]
    assert route_p4["experience_recall"]["by_expert_counts"]["cpu_host"] >= 1
    assert route_p4["experience_recall"]["by_expert_counts"]["npu_compute"] >= 1
    rec_p4 = json.loads((out_dir / "agent" / "experience_recall.json").read_text(encoding="utf-8"))
    assert rec_p4 and all(e["category"] == "optimization" for e in rec_p4)
    assert "env-1" not in {e["id"] for e in rec_p4}
    assert "rf-1" not in {e["id"] for e in rec_p4}


def test_harvest_full_schema_draft_and_r5_recall_feedback_gate(tmp_path: Path):
    out_dir = tmp_path / "run_h3"
    store = tmp_path / "store"
    _write_json(store / "optimization-methods.json", [
        {"id": "opt-r1", "category": "optimization", "title": "Old tip", "symptom": "s", "action": "a", "confidence": "observed", "usage": {"applied": 0, "success": 0, "failed": 0}},
    ])
    _write_json(out_dir / "agent" / "experience_recall.json", [{"id": "opt-r1", "category": "optimization", "title": "Old tip"}])
    _write_json(out_dir / "artifacts" / "env_info.json", {"soc_version": "Ascend910_9362", "cann_version": "9.3.0"})
    _write_json(out_dir / "artifacts" / "model_info.json", {"model_type": "DiT", "framework": "vllm-omni"})
    _write_json(out_dir / "artifacts" / "optimization_analysis.json", {
        "mode": "inference",
        "items": [{"id": "OA-1", "name": "Cache embed", "stage": "dit_denoise", "component": "dit", "expert_role": "cpu_host", "edit_layer": 1}],
    })
    _write_json(out_dir / "artifacts" / "experiment_reports.json", {
        "mode": "inference",
        "reports": [{"id": "OA-1", "change_summary": "cache indices", "performance": {"gain_pct": 3.5, "metric": "e2e_ms"}}],
    })
    _write_json(out_dir / "artifacts" / "experiment_review.json", {
        "mode": "inference",
        "reviews": [{"id": "OA-1", "verdict": "accept", "reason": "ok"}],
    })

    # --draft generates recall stub + positive verified draft
    dr = _run(HARVEST, "--out-dir", str(out_dir), "--draft")
    assert dr.returncode == 0, dr.stderr
    d_sum = json.loads(dr.stdout)
    assert d_sum["recall_stubs"] == 1 and d_sum["positive_drafts"] == 1

    # Reject anti_pattern without failure_boundary
    _write_json(out_dir / "agent" / "experience_candidates.json", [
        {"category": "optimization", "title": "Bad anti", "symptom": "slow", "action": "avoid", "polarity": "anti_pattern"},
    ])
    bad_ap = _run(HARVEST, "--out-dir", str(out_dir), "--store", str(store))
    assert bad_ap.returncode == 3
    assert "failure_boundary" in json.loads((out_dir / "agent" / "experience_harvest.json").read_text(encoding="utf-8"))["skipped"][0]["reason"]

    # Harvest full-schema item with flattened top-level scope + sanitized source_run + MISSING recall feedback
    _write_json(out_dir / "agent" / "experience_candidates.json", [
        {
            "category": "optimization",
            "title": "H3 allocator unset",
            "symptom": "aclrtFreePhysical 956 pairs",
            "action": "unset PYTORCH_NPU_ALLOC_CONF",
            "confidence": "verified",
            "polarity": "anti_pattern",
            "failure_boundary": "only on streaming DLO; keep expandable_segments on 50-layer resident",
            "model_types": ["DiT"],
            "frameworks": ["vllm-omni"],
            "soc_versions": ["Ascend910"],
            "modes": ["inference"],
            "source_run": "/mnt/sfs_turbo/wjh/H3/perf_reports/20261223_v2",
            "evidence": {"gain_pct": 5.06},
        }
    ])
    hv1 = _run(HARVEST, "--out-dir", str(out_dir), "--store", str(store))
    assert hv1.returncode == 0, hv1.stderr
    h_rep1 = json.loads((out_dir / "agent" / "experience_harvest.json").read_text(encoding="utf-8"))
    assert h_rep1["recall_feedback"]["unaccounted_ids"] == ["opt-r1"]

    mem_shard = json.loads((store / "optimization" / "memory_graph.json").read_text(encoding="utf-8"))
    new_e = [e for e in mem_shard if e["title"] == "H3 allocator unset"][0]
    assert new_e["polarity"] == "anti_pattern"
    assert new_e["applies_to"]["model_types"] == ["DiT"]
    assert new_e["applies_to"]["soc_versions"] == ["Ascend910"]
    assert new_e["source_run"] == "run:20261223_v2"
    assert new_e["sub_category"] == "layer4_memory_graph"
    assert new_e["expert_scope"] == "memory_graph"

    # R5 validate warns on unaccounted recall_feedback
    (out_dir / "agent" / "result_summary.md").write_text("# summary\n", encoding="utf-8")
    v_warn = _run(VALIDATE, "--out-dir", str(out_dir), "--stage", "R5")
    assert any("unaccounted_ids" in w for w in json.loads(v_warn.stdout)["warnings"])

    # Account recall item with not_applicable -> does NOT bump usage.applied, clears warning!
    _write_json(out_dir / "agent" / "experience_candidates.json", [
        {"update_id": "opt-r1", "category": "optimization", "result": "not_applicable"},
    ])
    hv2 = _run(HARVEST, "--out-dir", str(out_dir), "--store", str(store))
    assert hv2.returncode == 0, hv2.stderr
    stored2 = json.loads((store / "optimization-methods.json").read_text(encoding="utf-8"))
    assert [e for e in stored2 if e["id"] == "opt-r1"][0]["usage"]["applied"] == 0
    v_ok = _run(VALIDATE, "--out-dir", str(out_dir), "--stage", "R5", "--strict")
    assert v_ok.returncode == 0, v_ok.stdout
