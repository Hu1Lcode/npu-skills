"""SOP 工作流回归测试：状态管理、阶段产物校验、经验库、patch 生成与栈验证。

全部使用临时目录与临时 git 仓库，不依赖 Ascend NPU。
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills"
SCRIPTS = SKILLS / "npu-model-tuning" / "scripts"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run_script(script: str, *args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPTS / script), *args],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(cwd) if cwd else None,
    )


def git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )


def make_git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test User")
    (repo / "model.py").write_text("VALUE = 1\n", encoding="utf-8")
    git(repo, "add", "model.py")
    git(repo, "commit", "-q", "-m", "base")
    return repo


def commit_file(repo: Path, relative: str, content: str, message: str) -> str:
    path = repo / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    git(repo, "add", relative)
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD").stdout.strip()


# ---------------------------------------------------------------------------
# sop_state.py
# ---------------------------------------------------------------------------

def test_sop_state_init_advance_resume(tmp_path: Path):
    out_dir = tmp_path / "out"
    repo = tmp_path / "repo"
    repo.mkdir()

    init = run_script("sop_state.py", "init", "--out-dir", str(out_dir), "--repo", str(repo),
                      "--mode", "inference", "--metric", "e2e_ms", "--target", "<= 800")
    assert init.returncode == 0, init.stderr
    state_path = out_dir / "agent" / "state.json"
    plan_path = out_dir / "agent" / "plan.md"
    assert state_path.exists() and plan_path.exists()
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["phase"] == "P0"
    assert state["goal"]["metric"] == "e2e_ms"
    assert state["history"][0]["phase"] == "P0"

    # 重复 init 必须要求 --force
    again = run_script("sop_state.py", "init", "--out-dir", str(out_dir), "--repo", str(repo))
    assert again.returncode == 1

    advance = run_script("sop_state.py", "advance", "--out-dir", str(out_dir), "--to", "P4")
    assert advance.returncode == 0, advance.stderr
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["phase"] == "P4"
    assert state["history"][-1]["phase"] == "P4"

    backward = run_script("sop_state.py", "advance", "--out-dir", str(out_dir), "--to", "P2")
    assert backward.returncode == 1

    resume = run_script("sop_state.py", "resume", "--out-dir", str(out_dir))
    assert resume.returncode == 0, resume.stderr
    payload = json.loads(resume.stdout)
    assert payload["phase"] == "P4"
    assert payload["next_phase"] == "P5"
    assert payload["valid"] is True


class _StateModule:
    @staticmethod
    def load():
        return load_module(SCRIPTS / "sop_state.py", "_test_sop_state")


def test_validate_state_rejects_bad_phase(tmp_path: Path):
    module = _StateModule.load()
    state = {
        "schema_version": 1,
        "goal": {},
        "protocol": {},
        "repo": "/repo",
        "out_dir": "/out",
        "phase": "PX",
        "status": "in_progress",
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
        "history": [],
    }
    errors = module.validate_state(state)
    assert any("phase" in error for error in errors)


# ---------------------------------------------------------------------------
# validate_artifacts.py
# ---------------------------------------------------------------------------

def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _make_p0_out(tmp_path: Path) -> Path:
    out_dir = tmp_path / "P0"
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    init = run_script("sop_state.py", "init", "--out-dir", str(out_dir), "--repo", str(repo))
    assert init.returncode == 0, init.stderr
    _write_json(out_dir / "artifacts" / "env_info.json", {"python": "3.11"})
    _write_json(out_dir / "agent" / "route.json", {
        "schema_version": 1,
        "status": "ready",
        "task": "end_to_end",
        "target_skill": "npu-model-tuning",
        "planned_skills": ["npu-pipeline-analysis", "npu-baseline-benchmark"],
        "input_check": {"status": "ok"},
        "experience_recall": {"status": "no_match", "count": 0},
    })
    _write_json(out_dir / "agent" / "experience_recall.json", [])
    _write_json(out_dir / "artifacts" / "model_info.json", {
        "model_name": "demo",
        "model_type": "DiT",
        "framework": "diffusers",
        "structure": "text_encoder+DiT+VAE",
        "dtype": "bf16",
        "input_spec": {"height": 720, "width": 1280},
        "parallel_strategy": "single",
        "code_version": "abc123",
    })
    (out_dir / "env_intake_report.md").write_text("# P0\n", encoding="utf-8")
    return out_dir


def test_validate_artifacts_p0_ok(tmp_path: Path):
    out_dir = _make_p0_out(tmp_path)
    result = run_script("validate_artifacts.py", "--out-dir", str(out_dir), "--stage", "P0")
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["errors"] == []


def _manifest(purpose: str, rank: int = 0, active: int = 10) -> dict:
    return {
        "purpose": purpose,
        "command": "bash run.sh",
        "env": {"NPU_TUNE_PROBE": "0"},
        "warmup": 2,
        "active": active,
        "denoise_steps": active,
        "profiler_config": {"level": "Level1", "aic_metrics": "PipeUtilization"},
        "versions": {"torch_npu": "2.x"},
        "model": {"name": "demo"},
        "rank": rank,
        "input_spec": {"shape": [1, 3, 64, 64], "dtype": "float16"},
        "timestamp": "2026-12-01T00:00:00+08:00",
    }


def _make_p75_out(tmp_path: Path) -> Path:
    out_dir = tmp_path / "P75"
    (out_dir / "prof" / "baseline").mkdir(parents=True)
    (out_dir / "prof" / "final").mkdir(parents=True)
    _write_json(out_dir / "prof" / "baseline" / "manifest.json", _manifest("baseline"))
    _write_json(out_dir / "prof" / "final" / "manifest.json", _manifest("final"))
    (out_dir / "final_profiling_analysis.md").write_text("# final\n", encoding="utf-8")
    _write_json(out_dir / "artifacts" / "profile_compare.json", {
        "baseline": {"dir": "prof/baseline"},
        "final": {"dir": "prof/final"},
        "delta": {"computing_pct": 10.0},
        "task_type_share_pct": {"baseline": {}, "final": {}},
        "new_top_kernels": [],
        "missing_top_kernels": [],
        "new_top_ops": [],
        "missing_top_ops": [],
    })
    (out_dir / "optimization_verification.md").write_text(
        "| 优化点 | 状态 | 证据 |\n|---|---|---|\n"
        "| O1 | verified | prof/final 出现 kernel_a |\n"
        "| O2 | time_only | P7 result.json 成对性能 |\n",
        encoding="utf-8",
    )
    return out_dir


def test_validate_artifacts_p75_ok(tmp_path: Path):
    out_dir = _make_p75_out(tmp_path)
    result = run_script("validate_artifacts.py", "--out-dir", str(out_dir), "--stage", "P7.5")
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["ok"] is True


def test_validate_artifacts_p75_manifest_mismatch(tmp_path: Path):
    out_dir = _make_p75_out(tmp_path)
    _write_json(out_dir / "prof" / "final" / "manifest.json", _manifest("final", rank=1))
    result = run_script("validate_artifacts.py", "--out-dir", str(out_dir), "--stage", "P7.5")
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert any("不同口径" in error for error in payload["errors"])


def test_validate_artifacts_p75_failed_blocks(tmp_path: Path):
    out_dir = _make_p75_out(tmp_path)
    (out_dir / "optimization_verification.md").write_text(
        "| 优化点 | 状态 | 证据 |\n|---|---|---|\n"
        "| O1 | verified | ok |\n"
        "| O2 | failed | 未见 kernel 变化 |\n",
        encoding="utf-8",
    )
    result = run_script("validate_artifacts.py", "--out-dir", str(out_dir), "--stage", "P7.5")
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert any("failed" in error for error in payload["errors"])


def test_validate_artifacts_p8_ok(tmp_path: Path):
    out_dir = tmp_path / "P8"
    sections = "\n".join(f"## {index}. 章节{index}\n\n内容\n" for index in range(1, 9))
    (out_dir).mkdir()
    (out_dir / "final_report.md").write_text(
        "# demo\n\n" + sections + "\nP7.5 复核通过。\n优化后 vs 基线：提升。\n",
        encoding="utf-8",
    )
    _write_json(out_dir / "final_summary.json", {
        "schema_version": 1,
        "model": "demo",
        "mode": "inference",
        "baseline": {"e2e_ms": 1000.0},
        "final": {"e2e_ms": 900.0},
        "precision": {"cosine": 0.9995, "pass": True},
        "p7_5": {"manifest_match": True, "verified": 1, "mechanism_verified": 0,
                 "time_only": 0, "failed": 0},
        "patches": [],
        "conclusion": "ok",
        "generated_at": "2026-12-01T00:00:00+08:00",
    })
    _write_json(out_dir / "patches" / "index.json", [
        {"number": 1, "commit": "abc", "subject": "opt(1): x", "patch": "001-x.patch"},
        {"number": "all", "commit": "HEAD", "subject": "all", "patch": "all.patch"},
    ])
    (out_dir / "patches" / "all.patch").write_text("diff --git a/model.py b/model.py\n", encoding="utf-8")
    result = run_script("validate_artifacts.py", "--out-dir", str(out_dir), "--stage", "P8")
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["ok"] is True


def test_validate_artifacts_p8_missing_section(tmp_path: Path):
    out_dir = tmp_path / "P8bad"
    out_dir.mkdir()
    (out_dir / "final_report.md").write_text("# demo\n\n## 1. 环境信息\n", encoding="utf-8")
    result = run_script("validate_artifacts.py", "--out-dir", str(out_dir), "--stage", "P8")
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert any("8 节" in error for error in payload["errors"])


def test_optimization_candidates_contract(tmp_path: Path):
    module = load_module(SCRIPTS / "validate_artifacts.py", "_test_validate_artifacts")
    errors: list[str] = []
    _write_json(tmp_path / "candidates.json", {
        "mode": "inference",
        "items": [
            {
                "id": "O1",
                "category": "non_invasive",
                "priority_rank": 1,
                "name": "RMSNorm fusion",
                "why": "AICPU 占比高",
                "change": "npu_rms_norm",
                "expected_gain": "5%",
                "expected_gain_basis": "P4",
                "change_scope": "model/norm.py:42",
                "rollback": "git revert",
                "intrusion": "none",
                "experiment_spec": {"patch": "001.patch", "command": "bash run.sh"},
            },
            {
                "id": "O2",
                "category": "invasive_pending_decision",
                "priority_rank": 2,
                "name": "Attention rewrite",
                "why": "热点",
                "change": "flash attention",
                "expected_gain": "10%",
                "expected_gain_basis": "估算",
                "change_scope": "model/attn.py",
                "rollback": "branch",
                "intrusion": "high",
            },
        ],
    })
    module.check_candidates(str(tmp_path / "candidates.json"), errors)
    assert errors == []


def test_final_summary_contract_rejects_non_object():
    module = load_module(SCRIPTS / "validate_artifacts.py", "_test_validate_artifacts")
    errors: list[str] = []
    module.check_final_summary([], errors)
    assert any("顶层必须是对象" in error for error in errors)


# ---------------------------------------------------------------------------
# experience.py
# ---------------------------------------------------------------------------

@pytest.fixture()
def exp_store(tmp_path: Path) -> str:
    return str(tmp_path / "experience")


def _add_experience(store: str, *extra: str) -> subprocess.CompletedProcess:
    return run_script(
        "experience.py", "add",
        "--category", "optimization",
        "--title", "RMSNorm AICPU 优化",
        "--symptom", "AICPU 占比 60%",
        "--action", "替换 npu_rms_norm",
        "--store", store,
        *extra,
    )


def test_experience_verified_requires_evidence(exp_store: str):
    result = _add_experience(exp_store, "--confidence", "verified")
    assert result.returncode == 1
    assert "source_run" in result.stderr or "evidence" in result.stderr


def test_experience_verified_with_evidence_and_dedupe(exp_store: str):
    first = _add_experience(
        exp_store,
        "--confidence", "verified",
        "--source-run", "run-001",
        "--evidence", '{"gain": "4%"}',
    )
    assert first.returncode == 0, first.stderr

    duplicate = _add_experience(
        exp_store,
        "--confidence", "observed",
    )
    assert duplicate.returncode == 1
    assert "相似经验" in duplicate.stderr

    forced = _add_experience(exp_store, "--confidence", "observed", "--force")
    assert forced.returncode == 0, forced.stderr

    opt_dir = Path(exp_store) / "optimization"
    entries = [e for p in sorted(opt_dir.glob("*.json")) for e in json.loads(p.read_text(encoding="utf-8"))]
    assert len(entries) == 2


def test_experience_store_as_global_option(exp_store: str):
    result = run_script(
        "experience.py", "--store", exp_store, "stats",
    )
    assert result.returncode == 0, result.stderr
    assert "total: 0" in result.stdout


def test_experience_search_relevance_prefers_model_match(tmp_path: Path):
    module = load_module(SCRIPTS / "experience.py", "_test_experience")
    entries = [
        {
            "title": "DiT AICPU RMSNorm 慢",
            "symptom": "AICPU 占比高",
            "action": "npu_rms_norm",
            "tags": ["AICPU", "RMSNorm"],
            "applies_to": {"model_types": ["DiT"], "frameworks": ["diffusers"]},
            "confidence": "verified",
        },
        {
            "title": "HCCL 通信慢",
            "symptom": "allreduce 等待",
            "action": "检查 HCCL 配置",
            "tags": ["HCCL"],
            "applies_to": {"model_types": ["other"], "frameworks": ["other"]},
            "confidence": "observed",
        },
    ]
    _write_json(tmp_path / "optimization-methods.json", entries)
    loaded = module.load_entries(str(tmp_path), "optimization")
    terms = ["AICPU", "RMSNorm"]
    scored = sorted(
        loaded,
        key=lambda entry: -module.score_entry(entry, terms, "DiT", "diffusers", query="AICPU RMSNorm"),
    )
    assert scored[0]["title"].startswith("DiT AICPU")


def test_experience_search_task_mapping_filters_categories(tmp_path: Path):
    store = tmp_path / "experience"
    _write_json(store / "device-issues.json", [
        {
            "id": "dev-001",
            "title": "训练基线抖动大",
            "symptom": "3 次推理抖动超 10%",
            "action": "检查抢卡与冷启动",
            "tags": ["抖动", "基线"],
            "confidence": "observed",
        },
    ])
    _write_json(store / "optimization-methods.json", [
        {
            "id": "opt-001",
            "title": "RMSNorm 融合",
            "symptom": "AICPU 占比高",
            "action": "npu_rms_norm",
            "tags": ["AICPU"],
            "confidence": "observed",
        },
    ])
    output = tmp_path / "recall.json"
    result = run_script("experience.py", "search", "--task", "baseline_benchmark",
                        "--query", "抖动", "--store", str(store), "--json", str(output))
    assert result.returncode == 0, result.stderr
    entries = json.loads(output.read_text(encoding="utf-8"))
    assert entries and all(entry["category"] == "roofline_profiling" for entry in entries)


def _make_route_input_check(out_dir: Path, task: str = "baseline_benchmark") -> Path:
    path = out_dir / "agent" / "input_check.json"
    _write_json(path, {
        "schema_version": 1,
        "task": task,
        "status": "ok",
        "requirements": {"L1": ["task", "mode", "out_dir"], "L2": ["repo", "entry", "devices"], "L3": ["metric"], "L4": []},
        "provided": {
            "task": task,
            "mode": "training",
            "out_dir": str(out_dir),
            "repo": "/repo/minimind",
            "entry": "/repo/minimind/scripts/train.sh",
            "devices": "1",
            "metric": "s_per_step",
        },
        "missing": [],
        "questions": [],
        "defaults_applied": {},
        "errors": [],
        "generated_at": "2026-12-02T00:00:00+00:00",
    })
    return path


def test_route_task_requires_input_check_and_writes_recall(tmp_path: Path):
    out_dir = tmp_path / "out"
    result = run_script("route_task.py", "--task", "baseline_benchmark", "--out-dir", str(out_dir))
    assert result.returncode == 1
    route = json.loads((out_dir / "agent" / "route.json").read_text(encoding="utf-8"))
    assert route["status"] == "blocked"

    _make_route_input_check(out_dir)
    store = tmp_path / "experience"
    _write_json(store / "device-issues.json", [
        {
            "id": "dev-002",
            "title": "训练 20 step 基线抖动",
            "symptom": "后 10 步耗时波动大",
            "action": "确认卡空闲并固定输入",
            "tags": ["训练", "抖动"],
            "confidence": "observed",
        },
    ])
    result = run_script("route_task.py", "--task", "baseline_benchmark",
                        "--out-dir", str(out_dir), "--store", str(store), "--query", "抖动")
    assert result.returncode == 0, result.stderr
    route = json.loads((out_dir / "agent" / "route.json").read_text(encoding="utf-8"))
    assert route["status"] == "ready"
    assert route["target_skill"] == "npu-baseline-benchmark"
    assert route["experience_recall"]["status"] == "matched"
    assert route["experience_recall"]["count"] >= 1
    assert json.loads((out_dir / "agent" / "experience_recall.json").read_text(encoding="utf-8"))

    # 已有召回结果复用，不重复检索
    reused = run_script("route_task.py", "--task", "baseline_benchmark",
                        "--out-dir", str(out_dir), "--store", str(store))
    assert reused.returncode == 0, reused.stderr
    route = json.loads((out_dir / "agent" / "route.json").read_text(encoding="utf-8"))
    assert route["experience_recall"]["status"] == "reused"


def test_route_task_merges_categories_for_planned_skills(tmp_path: Path):
    """局部组合必须按 planned_skills 合并经验类别（device + code）。"""
    out_dir = tmp_path / "out"
    _make_route_input_check(out_dir)
    store = tmp_path / "experience"
    _write_json(store / "code-reading.json", [
        {
            "id": "code-001",
            "title": "Pipeline 入口定位",
            "symptom": "找不到调用链",
            "action": "从启动脚本逐层追踪",
            "tags": ["调用链"],
            "confidence": "observed",
        },
    ])
    _write_json(store / "device-issues.json", [
        {
            "id": "dev-003",
            "title": "训练基线卡抖动",
            "symptom": "耗时波动",
            "action": "固定卡并保持输入一致",
            "tags": ["抖动"],
            "confidence": "observed",
        },
    ])
    result = run_script("route_task.py", "--task", "baseline_benchmark",
                        "--out-dir", str(out_dir), "--store", str(store),
                        "--planned-skill", "npu-pipeline-analysis",
                        "--planned-skill", "npu-baseline-benchmark",
                        "--query", "调用链 抖动")
    assert result.returncode == 0, result.stderr
    route = json.loads((out_dir / "agent" / "route.json").read_text(encoding="utf-8"))
    assert route["planned_skills"] == ["npu-pipeline-analysis", "npu-baseline-benchmark"]
    assert route["experience_recall"]["categories"] == ["roofline_profiling", "env_setup"]
    recalled = json.loads((out_dir / "agent" / "experience_recall.json").read_text(encoding="utf-8"))
    assert {"dev-003", "code-001"} <= {entry["id"] for entry in recalled}


# ---------------------------------------------------------------------------
# harvest_experience.py / R5
# ---------------------------------------------------------------------------

def test_harvest_experience_no_candidates_records_no_update(tmp_path: Path):
    out_dir = tmp_path / "out"
    (out_dir / "agent").mkdir(parents=True)
    (out_dir / "agent" / "experience_candidates.json").write_text("[]", encoding="utf-8")
    result = run_script("harvest_experience.py", "--out-dir", str(out_dir),
                        "--store", str(tmp_path / "store"))
    assert result.returncode == 0, result.stderr
    report = json.loads((out_dir / "agent" / "experience_harvest.json").read_text(encoding="utf-8"))
    assert report["status"] == "no_update"
    assert report["candidates_reviewed"] == 0
    assert report["added"] == [] and report["updated"] == []


def test_harvest_experience_adds_dedupes_and_updates(tmp_path: Path):
    out_dir = tmp_path / "out"
    (out_dir / "agent").mkdir(parents=True)
    store = tmp_path / "store"
    candidate = {
        "category": "optimization",
        "title": "RMSNorm 融合算子替换",
        "symptom": "AICPU RMSNorm 占比高",
        "action": "使用 npu_rms_norm 替换小算子链",
        "confidence": "observed",
        "tags": ["RMSNorm", "AICPU"],
        "evidence": {"gain": "5.2%"},
        "source_run": "perf_reports/20261202",
    }
    candidates_path = out_dir / "agent" / "experience_candidates.json"
    candidates_path.write_text(json.dumps([candidate], ensure_ascii=False), encoding="utf-8")
    result = run_script("harvest_experience.py", "--out-dir", str(out_dir), "--store", str(store))
    assert result.returncode == 0, result.stderr
    report = json.loads((out_dir / "agent" / "experience_harvest.json").read_text(encoding="utf-8"))
    assert report["status"] == "updated"
    assert len(report["added"]) == 1
    entry_id = report["added"][0]["id"]

    # 重复候选（未给 update_id）必须拒绝新增
    candidates_path.write_text(json.dumps([candidate], ensure_ascii=False), encoding="utf-8")
    duplicate = run_script("harvest_experience.py", "--out-dir", str(out_dir), "--store", str(store))
    assert duplicate.returncode == 3
    report = json.loads((out_dir / "agent" / "experience_harvest.json").read_text(encoding="utf-8"))
    assert report["status"] == "rejected"
    assert "update_id" in report["skipped"][0]["reason"]

    # 指定 update_id 时记录使用结果，不新增
    candidates_path.write_text(json.dumps([{
        "update_id": entry_id,
        "result": "success",
        "note": "在 MiniMind 上复现",
        "evidence": {"gain": "5.1%"},
    }], ensure_ascii=False), encoding="utf-8")
    updated = run_script("harvest_experience.py", "--out-dir", str(out_dir), "--store", str(store))
    assert updated.returncode == 0, updated.stderr
    report = json.loads((out_dir / "agent" / "experience_harvest.json").read_text(encoding="utf-8"))
    assert report["status"] == "updated"
    assert len(report["updated"]) == 1
    opt_dir = store / "optimization"
    entries = [e for p in sorted(opt_dir.glob("*.json")) for e in json.loads(p.read_text(encoding="utf-8"))]
    assert entries[0]["usage"] == {"applied": 1, "success": 1, "failed": 0}


def test_harvest_experience_rejects_verified_without_evidence(tmp_path: Path):
    out_dir = tmp_path / "out"
    (out_dir / "agent").mkdir(parents=True)
    (out_dir / "agent" / "experience_candidates.json").write_text(json.dumps([{
        "category": "device",
        "title": "HCCL 挂起",
        "symptom": "多卡训练卡住",
        "action": "检查网卡配置",
        "confidence": "verified",
    }], ensure_ascii=False), encoding="utf-8")
    result = run_script("harvest_experience.py", "--out-dir", str(out_dir),
                        "--store", str(tmp_path / "store"))
    assert result.returncode == 3
    report = json.loads((out_dir / "agent" / "experience_harvest.json").read_text(encoding="utf-8"))
    assert report["status"] == "rejected"
    assert "source_run" in report["skipped"][0]["reason"]


def test_validate_artifacts_r5_requires_harvest_report(tmp_path: Path):
    out_dir = tmp_path / "out"
    (out_dir / "agent").mkdir(parents=True)
    (out_dir / "agent" / "result_summary.md").write_text("# 结果摘要\n", encoding="utf-8")
    (out_dir / "agent" / "experience_candidates.json").write_text("[]", encoding="utf-8")
    missing = run_script("validate_artifacts.py", "--out-dir", str(out_dir), "--stage", "R5")
    assert missing.returncode == 1
    assert "experience_harvest.json" in missing.stdout

    harvested = run_script("harvest_experience.py", "--out-dir", str(out_dir),
                           "--store", str(tmp_path / "store"))
    assert harvested.returncode == 0, harvested.stderr
    passed = run_script("validate_artifacts.py", "--out-dir", str(out_dir), "--stage", "R5")
    assert passed.returncode == 0, passed.stdout


# ---------------------------------------------------------------------------
# make_patches.py
# ---------------------------------------------------------------------------

def test_make_patches_rejects_dirty_worktree(tmp_path: Path):
    repo = make_git_repo(tmp_path)
    (repo / "dirty.txt").write_text("dirty", encoding="utf-8")
    output = repo / "perf_reports" / "20260101" / "patches"
    result = run_script("make_patches.py", "--repo", str(repo),
                        "--base", "HEAD", "--output", str(output))
    assert result.returncode == 2
    assert "脏工作区" in result.stderr


def test_make_patches_probe_free_and_ignores_output_dir(tmp_path: Path):
    repo = make_git_repo(tmp_path)
    base = git(repo, "rev-parse", "HEAD").stdout.strip()
    commit_file(repo, "model.py", "VALUE = 2\n", "opt(1): speed up")
    output = repo / "perf_reports" / "20260101" / "patches"
    result = run_script("make_patches.py", "--repo", str(repo), "--base", base, "--output", str(output))
    assert result.returncode == 0, result.stderr
    index = json.loads((output / "index.json").read_text(encoding="utf-8"))
    assert [item["number"] for item in index] == [1, "all"]
    assert all(item["probe_free"] for item in index)
    assert (output / "001-speed-up.patch").exists()

    # 输出目录内的生成物不应被视为脏工作区
    again = run_script("make_patches.py", "--repo", str(repo), "--base", base, "--output", str(output))
    assert again.returncode == 0, again.stderr


def test_make_patches_blocks_probe_markers(tmp_path: Path):
    repo = make_git_repo(tmp_path)
    base = git(repo, "rev-parse", "HEAD").stdout.strip()
    commit_file(repo, "model.py", "VALUE = 2\n# StageTimer probe\n", "opt(2): add probe instrumentation")
    output = tmp_path / "patches"
    result = run_script("make_patches.py", "--repo", str(repo), "--base", base, "--output", str(output))
    assert result.returncode == 3
    assert "打点标记" in result.stderr


# ---------------------------------------------------------------------------
# verify_stack.py
# ---------------------------------------------------------------------------

def _make_patch_dir(repo: Path, tmp_path: Path, base: str) -> Path:
    commit_file(repo, "model.py", "VALUE = 2\n", "opt(1): speed up")
    diff = git(repo, "diff", "--binary", base, "HEAD").stdout
    patch_dir = tmp_path / "patches"
    patch_dir.mkdir()
    (patch_dir / "001-speed-up.patch").write_text(diff, encoding="utf-8")
    return patch_dir


def test_verify_stack_reports_smoke_full(tmp_path: Path):
    repo = make_git_repo(tmp_path)
    base = git(repo, "rev-parse", "HEAD").stdout.strip()
    patch_dir = _make_patch_dir(repo, tmp_path, base)
    ok_cmd = f'"{sys.executable}" -c "raise SystemExit(0)"' if sys.platform == "win32" else "true"
    bad_cmd = f'"{sys.executable}" -c "raise SystemExit(1)"' if sys.platform == "win32" else "false"
    result = run_script(
        "verify_stack.py", "--repo", str(repo), "--base", base,
        "--patches", str(patch_dir),
        "--smoke-command", ok_cmd, "--full-command", bad_cmd,
    )
    assert result.returncode == 1
    payload = json.loads((patch_dir / "stack_verify.json").read_text(encoding="utf-8"))
    assert [command["name"] for command in payload["commands"]] == ["smoke", "full"]
    assert payload["commands"][0]["ok"] is True
    assert payload["commands"][1]["ok"] is False
    assert payload["ok"] is False
    assert payload["command_returncode"] == 1


def test_verify_stack_skips_full_after_smoke_failure(tmp_path: Path):
    repo = make_git_repo(tmp_path)
    base = git(repo, "rev-parse", "HEAD").stdout.strip()
    patch_dir = _make_patch_dir(repo, tmp_path, base)
    ok_cmd = f'"{sys.executable}" -c "raise SystemExit(0)"' if sys.platform == "win32" else "true"
    bad_cmd = f'"{sys.executable}" -c "raise SystemExit(1)"' if sys.platform == "win32" else "false"
    result = run_script(
        "verify_stack.py", "--repo", str(repo), "--base", base,
        "--patches", str(patch_dir),
        "--smoke-command", bad_cmd, "--full-command", ok_cmd,
    )
    assert result.returncode == 1
    payload = json.loads((patch_dir / "stack_verify.json").read_text(encoding="utf-8"))
    assert payload["commands"][0]["ok"] is False
    assert payload["commands"][1]["skipped"] is True


# ---------------------------------------------------------------------------
# env_check.py 可见卡映射
# ---------------------------------------------------------------------------

def test_env_check_expands_visible_devices(monkeypatch):
    module = load_module(SCRIPTS / "env_check.py", "_test_env_check")
    assert module._expand_device_ids("0,1,4-5") == ["0", "1", "4", "5"]
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2-3,6")
    mapping = module._visible_device_mapping()
    assert mapping["physical_ids"] == ["2", "3", "6"]
    assert mapping["logical_to_physical"] == {"0": "2", "1": "3", "2": "6"}

def test_validate_artifacts_p75_mechanism_verified_requires_enabler_or_p7_evidence(tmp_path: Path):
    out_dir = _make_p75_out(tmp_path)
    (out_dir / "optimization_verification.md").write_text(
        "| 优化点 | 状态 | 证据 |\n|---|---|---|\n"
        "| O1 | mechanism_verified | trace 看到 kernel_a 消失 |\n",
        encoding="utf-8",
    )
    bad = run_script("validate_artifacts.py", "--out-dir", str(out_dir), "--stage", "P7.5")
    assert bad.returncode == 1
    assert any("mechanism_verified" in e for e in json.loads(bad.stdout)["errors"])

    (out_dir / "optimization_verification.md").write_text(
        "| 优化点 | 状态 | 证据 |\n|---|---|---|\n"
        "| O1 | mechanism_verified | enabler 前置依赖 OA-02，P7 配对净收益 +11.4% |\n",
        encoding="utf-8",
    )
    ok = run_script("validate_artifacts.py", "--out-dir", str(out_dir), "--stage", "P7.5")
    assert ok.returncode == 0, ok.stdout + ok.stderr
