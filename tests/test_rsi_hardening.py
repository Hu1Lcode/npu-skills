"""Tests for P0-P2 Infra RSI hardening upgrades and repo orphan hygiene."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK_REPORTS = ROOT / "skills" / "npu-op-optimize" / "scripts" / "check_experiment_reports.py"
PLAN_EXPERTS = ROOT / "skills" / "npu-op-optimize" / "scripts" / "plan_experts.py"
LEASE_SCRIPT = ROOT / "skills" / "npu-op-optimize" / "scripts" / "manage_worktree_lease.py"
PROBE_SCRIPT = ROOT / "skills" / "npu-pipeline-analysis" / "scripts" / "probe_model_info.py"
SHAPE_SCRIPT = ROOT / "skills" / "npu-precision-compare" / "scripts" / "check_shape_generalization.py"
SOP_STATE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "sop_state.py"
VALIDATE = ROOT / "skills" / "npu-model-tuning" / "scripts" / "validate_artifacts.py"


def _write_json(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _write_report_md(out_dir: Path, report_id: str) -> None:
    d = out_dir / "experiment_reports"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{report_id}.md").write_text(
        "## 1. 概述\n## 4. 性能结果\n## 5. 精度结果\n## 6. P6 安全实施红线\n## 8. 结论与建议\n## 9. 回退\n",
        encoding="utf-8",
    )


def _valid_report(report_id: str, **extra) -> dict:
    rep = {
        "id": report_id,
        "status": "completed",
        "experiment_type": "fusion_op",
        "analysis_track": "profiling",
        "change_summary": "test change",
        "change_scope": ["model/dit.py"],
        "rollback": "revert",
        "execution": {
            "phase": "screening",
            "device": {"npu_id": 0, "ascend_rt_visible_devices": "0", "exclusive": True},
            "worktree": "/tmp/wt",
            "cards_before": "before.json",
            "cards_after": "after.json",
        },
        "performance": {
            "metric": "e2e_ms",
            "baseline_value": 100.0,
            "candidate_value": 90.0,
            "gain_pct": 10.0,
            "jitter_pct": 1.0,
            "jitter_threshold_pct": 10.0,
            "repeat_count": 3,
            "significant": True,
        },
        "precision": {"checked": True, "metric": "cosine", "threshold": 0.999, "passed": True},
        "p6_gate": {
            "passed": True,
            "precision_passed": True,
            "other_impacts": [{"name": "memory", "detail": "ok", "passed": True}],
            "notes": "ok",
        },
        "expectation": {"expected_gain_pct": [3, 15], "met": "yes", "reason": "ok"},
    }
    rep.update(extra)
    return rep


def test_check_experiment_reports_links_expert_plan_exemptions_and_blocks_lossy(tmp_path: Path):
    _write_json(
        tmp_path / "artifacts" / "optimization_analysis.json",
        {
            "mode": "inference",
            "items": [
                {"id": "F1", "priority_rank": 1, "name": "SwiGLU fusion", "category": "fusion"},
                {"id": "Q1", "priority_rank": 2, "name": "W8A8 quantization", "category": "quantization"},
            ],
        },
    )
    _write_json(
        tmp_path / "artifacts" / "expert_plan.json",
        {
            "schema_version": "2.0",
            "lossless_only": True,
            "active_experts": ["npu_compute"],
            "waves": [],
            "stack_order": [{"id": "F1", "expert_role": "npu_compute", "edit_layer": 2}],
            "deferred_lossy_items": [{"id": "Q1", "name": "W8A8 quantization", "reason": "lossy"}],
            "unassigned_items": [],
        },
    )
    # Valid: Q1 omitted (exempted by deferred_lossy_items), F1 matches npu_compute
    _write_json(
        tmp_path / "artifacts" / "experiment_reports.json",
        {
            "schema_version": "1.0",
            "mode": "inference",
            "optimization_analysis_ref": "artifacts/optimization_analysis.json",
            "reports": [_valid_report("F1", expert_role="npu_compute", edit_layer=2)],
        },
    )
    _write_report_md(tmp_path, "F1")
    ok = subprocess.run([sys.executable, str(CHECK_REPORTS), "--out-dir", str(tmp_path)], capture_output=True, text=True)
    assert ok.returncode == 0, ok.stdout

    # Invalid: executing deferred lossy item Q1 + mismatched role on F1
    _write_json(
        tmp_path / "artifacts" / "experiment_reports.json",
        {
            "schema_version": "1.0",
            "mode": "inference",
            "optimization_analysis_ref": "artifacts/optimization_analysis.json",
            "reports": [
                _valid_report("F1", expert_role="cpu_host", edit_layer=1),
                _valid_report("Q1"),
            ],
        },
    )
    _write_report_md(tmp_path, "Q1")
    bad = subprocess.run([sys.executable, str(CHECK_REPORTS), "--out-dir", str(tmp_path)], capture_output=True, text=True)
    assert bad.returncode == 1
    errs = json.loads(bad.stdout)["errors"]
    assert any("越权执行" in e for e in errs)
    assert any("不一致" in e for e in errs)


def test_plan_experts_detects_conflict_groups(tmp_path: Path):
    _write_json(
        tmp_path / "artifacts" / "optimization_analysis.json",
        {
            "mode": "inference",
            "items": [
                {"id": "A1", "priority_rank": 1, "name": "RMSNorm fusion", "category": "fusion", "file_line": "model/dit.py:42"},
                {"id": "A2", "priority_rank": 2, "name": "RoPE fusion", "category": "fusion", "file_line": "model/dit.py:118"},
                {"id": "B1", "priority_rank": 3, "name": "Async loader", "category": "io", "file_line": "data/loader.py:15"},
            ],
        },
    )
    res = subprocess.run(
        [sys.executable, str(PLAN_EXPERTS), "--out-dir", str(tmp_path), "--devices", "0,1"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(res.stdout)["ok"] is True
    plan = json.loads((tmp_path / "artifacts" / "expert_plan.json").read_text(encoding="utf-8"))
    assert plan["summary"]["conflict_group_count"] == 1
    cg = plan["conflict_groups"][0]
    assert cg["file"] == "model/dit.py"
    assert cg["item_ids"] == ["A1", "A2"]
    assert "## 6. 潜在补丁冲突组" in (tmp_path / "expert_plan.md").read_text(encoding="utf-8")


def test_manage_worktree_lease_acquire_conflict_run_timeout_release(tmp_path: Path):
    out = tmp_path / "run"
    # Acquire card 0 for item1
    a1 = subprocess.run(
        [sys.executable, str(LEASE_SCRIPT), "acquire", "--out-dir", str(out), "--item-id", "item1", "--devices", "0"],
        capture_output=True,
        text=True,
    )
    assert a1.returncode == 0, a1.stderr

    # Conflict on card 0
    a2 = subprocess.run(
        [sys.executable, str(LEASE_SCRIPT), "acquire", "--out-dir", str(out), "--item-id", "item2", "--devices", "0"],
        capture_output=True,
        text=True,
    )
    assert a2.returncode == 2

    # Run env check inside lease
    r_ok = subprocess.run(
        [
            sys.executable, str(LEASE_SCRIPT), "run", "--out-dir", str(out), "--item-id", "item1", "--timeout", "10", "--",
            sys.executable, "-c", "import os; print(os.environ['ASCEND_RT_VISIBLE_DEVICES'])",
        ],
        capture_output=True,
        text=True,
    )
    assert r_ok.returncode == 0, r_ok.stderr
    rec = json.loads((out / "artifacts" / "leases" / "item1_run.json").read_text(encoding="utf-8"))
    assert rec["stdout_tail"].strip() == "0"

    # Run timeout kill
    r_to = subprocess.run(
        [
            sys.executable, str(LEASE_SCRIPT), "run", "--out-dir", str(out), "--item-id", "item1", "--timeout", "0.3", "--",
            sys.executable, "-c", "import time; time.sleep(5)",
        ],
        capture_output=True,
        text=True,
    )
    assert r_to.returncode == 124

    # Release and verify status
    rel = subprocess.run(
        [sys.executable, str(LEASE_SCRIPT), "release", "--out-dir", str(out), "--item-id", "item1"],
        capture_output=True,
        text=True,
    )
    assert rel.returncode == 0
    st = subprocess.run(
        [sys.executable, str(LEASE_SCRIPT), "status", "--out-dir", str(out)],
        capture_output=True,
        text=True,
        check=True,
    )
    st_json = json.loads(st.stdout)
    assert st_json["locked_devices"] == []
    assert st_json["active_count"] == 0


def test_probe_model_info_cli_and_prober(tmp_path: Path):
    trace = tmp_path / "trace.json"
    _write_json(
        trace,
        {
            "stages": {
                "text_encoder": {"params": 4_000_000_000, "calls": 1, "input_shapes": [[1, 128]], "dtype": "bfloat16"},
                "dit": {"params": 14_000_000_000, "calls": 50, "layers": 40, "hidden_size": 5120, "cfg_mult": 2, "dtype": "bfloat16"},
                "vae": {"params": 200_000_000, "calls": 1, "output_shapes": [[1, 3, 1024, 1024]], "dtype": "bfloat16"},
            }
        },
    )
    out = tmp_path / "model_info.json"
    proc = subprocess.run(
        [sys.executable, str(PROBE_SCRIPT), "--from-json", str(trace), "--out", str(out), "--model-name", "Wan2.1"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout)["ok"] is True
    info = json.loads(out.read_text(encoding="utf-8"))
    assert info["structure"] == ["text_encoder", "dit", "vae"]
    assert info["dit"]["layers"] == 40
    assert info["dit"]["cfg_mult"] == 2
    assert info["dtype"] == "bfloat16"

    # Also test ModelInfoProber class without torch
    spec = importlib.util.spec_from_file_location("probe_model_info", PROBE_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _DummyTensor:
        def __init__(self, shape, dtype="bfloat16"):
            self.shape = shape
            self.dtype = dtype

    class _DummyParam:
        def __init__(self, n):
            self._n = n
        def numel(self):
            return self._n

    class _DummyMod:
        def __init__(self, n):
            self._n = n
            self._hooks = []
        def parameters(self):
            return [_DummyParam(self._n)]
        def register_forward_hook(self, fn):
            self._hooks.append(fn)
            class _H:
                def remove(self_h):
                    self._hooks.remove(fn)
            return _H()
        def __call__(self, x):
            out_t = _DummyTensor((1, 8, 64))
            for fn in self._hooks:
                fn(self, (x,), out_t)
            return out_t

    m = _DummyMod(1024)
    prober = mod.ModelInfoProber("DummyDiT")
    prober.attach(dit=m)
    m(_DummyTensor((1, 8, 64)))
    m(_DummyTensor((1, 8, 64)))
    prober.detach()
    d = prober.to_model_info()
    assert d["dit"]["params"] == 1024
    assert d["dit"]["calls"] == 2


def test_check_shape_generalization(tmp_path: Path):
    good = _write_json(
        tmp_path / "good.json",
        {
            "runs": [
                {"shape": "1024x1024", "is_primary": True, "oom": False, "precision_passed": True, "baseline_ms": 1000, "first_run_ms": 1100, "steady_ms": 950, "recompile_count": 0},
                {"shape": "768x768", "is_primary": False, "oom": False, "precision_passed": True, "baseline_ms": 700, "first_run_ms": 750, "steady_ms": 680, "recompile_count": 0},
            ]
        },
    )
    ok = subprocess.run([sys.executable, str(SHAPE_SCRIPT), "--input", str(good)], capture_output=True, text=True)
    assert ok.returncode == 0, ok.stdout

    bad = _write_json(
        tmp_path / "bad.json",
        {
            "runs": [
                {"shape": "1280x720", "is_primary": False, "oom": False, "precision_passed": True, "baseline_ms": 900, "first_run_ms": 3000, "steady_ms": 1050, "recompile_count": 2},
            ]
        },
    )
    fail = subprocess.run([sys.executable, str(SHAPE_SCRIPT), "--input", str(bad)], capture_output=True, text=True)
    assert fail.returncode == 1
    rep = json.loads(fail.stdout)
    issues = rep["results"][0]["issues"]
    assert any("recompile_count" in i for i in issues)
    assert any("recompile_ratio" in i for i in issues)
    assert any("latency_regression" in i for i in issues)


def test_sop_state_lite_mode_downgrades_optional_markdown(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    out = tmp_path / "out"
    init = subprocess.run(
        [sys.executable, str(SOP_STATE), "init", "--out-dir", str(out), "--repo", str(repo), "--profile", "lite", "--target", "100"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(init.stdout)["ok"] is True
    state = json.loads((out / "agent" / "state.json").read_text(encoding="utf-8"))
    assert state["execution_profile"] == "lite"

    # Provide required P0 JSONs but omit env_intake_report.md
    _write_json(out / "agent" / "route.json", {"schema_version": "1.0", "status": "ready", "task": "end_to_end", "target_skill": "npu-model-tuning", "experience_recall_ref": "agent/experience_recall.json"})
    _write_json(out / "agent" / "experience_recall.json", [])
    _write_json(out / "artifacts" / "env_info.json", {})
    _write_json(
        out / "artifacts" / "model_info.json",
        {
            "model_name": "m", "model_type": "DiT", "framework": "torch_npu",
            "structure": ["dit"], "dtype": "bf16", "input_spec": {},
            "parallel_strategy": "single", "code_version": "v1",
        },
    )
    val = subprocess.run([sys.executable, str(VALIDATE), "--out-dir", str(out), "--stage", "P0"], capture_output=True, text=True)
    res = json.loads(val.stdout)
    assert not any("env_intake_report.md" in e for e in res["errors"]), res
    assert any("env_intake_report.md" in w for w in res["warnings"]), res


def test_experience_seed_entries_and_no_orphan_files():
    opt_dir = ROOT / "skills" / "npu-model-tuning" / "assets" / "experience" / "optimization"
    exp = [e for p in sorted(opt_dir.glob("*.json")) for e in json.loads(p.read_text(encoding="utf-8"))]
    ids = {e.get("id") for e in exp}
    assert {"opt-20261222-dit001", "opt-20261222-dit002", "opt-20261222-dit003"} <= ids

    all_text = []
    for sub in ("skills", "docs", "tests"):
        for p in (ROOT / sub).rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                try:
                    all_text.append(p.read_text(encoding="utf-8"))
                except UnicodeDecodeError:
                    pass
    blob = "\n".join(all_text)
    orphans = []
    for p in sorted((ROOT / "skills").glob("*/*/*")):
        if p.is_file() and "__pycache__" not in p.parts:
            if p.name not in blob:
                orphans.append(str(p.relative_to(ROOT)))
    assert orphans == [], f"发现未引用孤立文件: {orphans}"


def test_no_legacy_architecture_remnants():
    import re
    banned = [
        ("legacy_xiaodi", re.compile(r"小弟")),
        ("legacy_subagent_abc", re.compile(r"子代理\s*A/B/C")),
        ("legacy_handoff_abc", re.compile(r"handoff_[ABC]\b")),
        ("legacy_impl_b", re.compile(r"实施方\s*B")),
        ("legacy_two_layer_bound", re.compile(r"两层(?:性能)?下界")),
        ("legacy_jitter_10_default", re.compile(r"jitter_threshold_pct[`'\"]?\s*[:=]?\s*(?:默认\s*)?`?10\b")),
        ("legacy_jitter_gt_10", re.compile(r"抖动\s*[>≤<=]+\s*10%")),
        ("legacy_only_env_fusion_1", re.compile(r"只自动做\*{0,2}环境变量与融合算子")),
        ("legacy_only_env_fusion_2", re.compile(r"只自动实施\*{0,2}无侵入\*{0,2}项——环境变量")),
        ("legacy_p5b_decision_list", re.compile(r"(?:列|归入|进入)\s*P5b\s*(?:决策)?清单|P5b\s*(?:决策)?清单")),
        ("legacy_only_env_fusion_ctx", re.compile(r"只允许无侵入（环境变量/融合算子）")),
        ("legacy_graph_list_only", re.compile(r"图模式与调度（中侵入，列清单）")),
        ("legacy_env_fusion_outside", re.compile(r"环境变量\s*[/与和]\s*融合算子以外")),
        ("legacy_old_op_optimize_title", re.compile(r"无侵入调优与侵入性优化清单")),
        ("legacy_p5b_decision_route", re.compile(r"(?:交|进入)\s*P5b\s*(?:`?invasive_candidates\.md`?\s*)?决策")),
        ("legacy_p5b_revert_bisect", re.compile(r"退化即回滚二分|失败(?:则)?回退最后一个\s*patch，必要时二分定位|任一步失败\s*→\s*回退最后一个\s*patch")),
        ("legacy_no_stage_bounds", re.compile(r"不构造[“\"]?每?阶段(?:级)?理论下界")),
        ("legacy_exp_cat_triplet", re.compile(r"类别：`?<code/device/optimization>`?|category`?（`?optimization`?/`?device`?/`?code`?）")),
        ("legacy_noise_3_5_pct", re.compile(r"经验上?[:：]?\s*(?:>|达不到)\s*3%[–\-]5%")),
    ]
    targets = [ROOT / "README.md"]
    for sub in ("skills", "docs"):
        for p in (ROOT / sub).rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix in {".md", ".py", ".json"}:
                targets.append(p)
    hits = []
    for p in targets:
        text = p.read_text(encoding="utf-8")
        for label, pat in banned:
            m = pat.search(text)
            if m:
                hits.append(f"{label} in {p.relative_to(ROOT)}: {m.group(0)!r}")
    assert hits == [], "发现残留老版本设计描述:\n" + "\n".join(hits)


def test_rainfusion_lossy_parity_and_state_schema_fields():
    pe = (ROOT / "skills" / "npu-op-optimize" / "scripts" / "plan_experts.py").read_text(encoding="utf-8").lower()
    ps = (ROOT / "skills" / "npu-optimization-analysis" / "scripts" / "plan_p4_scouts.py").read_text(encoding="utf-8").lower()
    assert "rainfusion" in pe and "rainfusion" in ps

    schema = json.loads((ROOT / "skills" / "npu-model-tuning" / "assets" / "state.schema.json").read_text(encoding="utf-8"))
    assert "execution_profile" in schema["properties"]
    it_props = schema["properties"]["iteration"]["properties"]
    assert {"round", "max_rounds", "converged", "stop_reason", "required_profile_dir"} <= set(it_props)
    assert it_props["round"]["maximum"] == 3 and it_props["max_rounds"]["maximum"] == 3


def test_skill_md_char_budget():
    oversized = []
    for p in sorted((ROOT / "skills").glob("*/SKILL.md")):
        n = len(p.read_text(encoding="utf-8"))
        if n >= 19950:
            oversized.append(f"{p.relative_to(ROOT)}={n}")
    assert oversized == [], f"SKILL.md 超过 19,950 字符预算: {oversized}"
