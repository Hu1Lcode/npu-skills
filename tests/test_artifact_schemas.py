"""产物契约测试：JSON schema 与关键脚本的输入/输出兼容性。

这里不依赖真实 NPU：用最小 fixture 覆盖 `docs/artifact-contracts.md` 中的核心契约，
并用真实脚本解析这些 fixture，防止文档与实现漂移。
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


BASELINE_STATS = load_module(
    SKILLS / "npu-baseline-benchmark/scripts/baseline_stats.py", "_test_baseline_stats"
)
COMPARE_OUTPUTS = load_module(
    SKILLS / "npu-precision-compare/scripts/compare_outputs.py", "_test_compare_outputs"
)
EXPERIENCE = load_module(
    SKILLS / "npu-model-tuning/scripts/experience.py", "_test_experience"
)


def _assert_required_keys(payload: dict, required: set[str], label: str):
    missing = required - payload.keys()
    assert not missing, f"{label} missing keys: {sorted(missing)}"


def test_baseline_stats_inference_contract(tmp_path: Path):
    baseline = {
        "schema_version": 1,
        "mode": "inference",
        "protocol": {
            "warmup_runs": 1,
            "measured_runs": 3,
            "denoise_steps": 10,
            "jitter_threshold_pct": 10,
            "probe_enabled": False,
        },
        "runs": [
            {"run": 1, "e2e_ms": 1000.0},
            {"run": 2, "e2e_ms": 1010.0},
            {"run": 3, "e2e_ms": 1005.0},
        ],
        "baseline": {
            "metric": "e2e_ms",
            "mean_ms": 1005.0,
            "min_ms": 1000.0,
            "max_ms": 1010.0,
            "jitter_pct": 0.995,
            "jitter_threshold_pct": 10,
            "valid": True,
        },
        "stage_breakdown": {
            "probe_enabled": True,
            "stages": [{"name": "dit_denoise", "mean_ms": 900.0, "share_pct": 89.6}],
        },
    }
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(baseline), encoding="utf-8")
    values, label, unit = BASELINE_STATS.from_baseline(str(path))
    assert label == "e2e_ms"
    assert unit == "ms"
    assert values == [1000.0, 1010.0, 1005.0]
    stats = BASELINE_STATS.compute(values, 10.0)
    _assert_required_keys(
        stats,
        {"values", "count", "mean", "median", "min", "max", "jitter_pct", "threshold_pct", "valid"},
        "baseline_stats",
    )
    assert stats["mean"] == pytest.approx(1005.0)
    assert stats["valid"] is True


def test_baseline_stats_rejects_instrumented_baseline(tmp_path: Path):
    baseline = {
        "mode": "inference",
        "protocol": {"probe_enabled": True},
        "runs": [{"e2e_ms": 1.0}, {"e2e_ms": 1.0}, {"e2e_ms": 1.0}],
    }
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(baseline), encoding="utf-8")
    with pytest.raises(ValueError):
        BASELINE_STATS.from_baseline(str(path))


def test_baseline_stats_training_contract(tmp_path: Path):
    baseline = {
        "schema_version": 1,
        "mode": "training",
        "protocol": {
            "total_steps": 20,
            "warmup_steps": 10,
            "measure_steps": 10,
            "jitter_threshold_pct": 10,
            "probe_enabled": False,
        },
        "step_times": [
            {"step": 11, "time_ms": 2630.0},
            {"step": 12, "time_ms": 2645.0},
            {"step": 13, "time_ms": 2628.0},
            {"step": 14, "time_ms": 2652.0},
            {"step": 15, "time_ms": 2638.0},
            {"step": 16, "time_ms": 2641.0},
            {"step": 17, "time_ms": 2635.0},
            {"step": 18, "time_ms": 2648.0},
            {"step": 19, "time_ms": 2633.0},
            {"step": 20, "time_ms": 2644.0},
        ],
        "baseline": {
            "metric": "s_per_step",
            "mean_s_per_step": 2.6394,
            "min_s_per_step": 2.628,
            "max_s_per_step": 2.652,
            "jitter_pct": 0.91,
            "jitter_threshold_pct": 10,
            "valid": True,
        },
        "stage_breakdown": {
            "probe_enabled": True,
            "stages": [{"name": "forward", "mean_ms": 1500.0, "share_pct": 56.8}],
        },
    }
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(baseline), encoding="utf-8")
    values, label, unit = BASELINE_STATS.from_baseline(str(path))
    assert label == "s_per_step"
    assert unit == "s/step"
    assert len(values) == 10
    assert values[0] == pytest.approx(2.63)
    stats = BASELINE_STATS.compute(values, 10.0)
    assert stats["valid"] is True


def test_validate_baseline_contract():
    module = load_module(
        SKILLS / "npu-model-tuning/scripts/validate_artifacts.py",
        "_test_validate_artifacts_baseline",
    )
    errors: list[str] = []
    warnings: list[str] = []
    payload = {
        "schema_version": 1,
        "mode": "inference",
        "protocol": {"warmup_runs": 1, "measured_runs": 3, "denoise_steps": 10,
                     "jitter_threshold_pct": 10, "probe_enabled": False},
        "runs": [
            {"run": 1, "e2e_ms": 1000.0},
            {"run": 2, "e2e_ms": 1010.0},
            {"run": 3, "e2e_ms": 1005.0},
        ],
        "baseline": {"metric": "e2e_ms", "mean_ms": 1005.0, "min_ms": 1000.0,
                     "max_ms": 1010.0, "jitter_pct": 0.995, "valid": True},
        "stage_breakdown": {"probe_enabled": True,
                            "stages": [{"name": "dit_denoise", "mean_ms": 900.0}]},
    }
    module.check_baseline(payload, errors, warnings)
    assert errors == []


def test_validate_baseline_training_contract():
    module = load_module(
        SKILLS / "npu-model-tuning/scripts/validate_artifacts.py",
        "_test_validate_artifacts_training_baseline",
    )
    errors: list[str] = []
    warnings: list[str] = []
    payload = {
        "schema_version": 1,
        "mode": "training",
        "protocol": {"total_steps": 20, "warmup_steps": 10, "measure_steps": 10,
                     "jitter_threshold_pct": 10, "probe_enabled": False},
        "step_times": [
            {"step": step, "time_ms": 2630.0 + step}
            for step in range(11, 21)
        ],
        "baseline": {"metric": "s_per_step", "mean_s_per_step": 2.64,
                     "min_s_per_step": 2.641, "max_s_per_step": 2.651,
                     "jitter_pct": 0.38, "valid": True},
        "stage_breakdown": {"probe_enabled": True,
                            "stages": [
                                {"name": "forward", "mean_ms": 1500.0},
                                {"name": "forward.dit", "parent": "forward", "mean_ms": 1200.0},
                            ]},
    }
    module.check_baseline(payload, errors, warnings)
    assert errors == []
    assert warnings == []


def test_validate_baseline_warns_on_subcomponent_stage_granularity():
    module = load_module(
        SKILLS / "npu-model-tuning/scripts/validate_artifacts.py",
        "_test_validate_artifacts_stage_granularity",
    )
    errors: list[str] = []
    warnings: list[str] = []
    payload = {
        "schema_version": 1,
        "mode": "training",
        "protocol": {"total_steps": 20, "warmup_steps": 10, "measure_steps": 10,
                     "jitter_threshold_pct": 10, "probe_enabled": False},
        "step_times": [
            {"step": step, "time_ms": 2630.0 + step}
            for step in range(11, 21)
        ],
        "baseline": {"metric": "s_per_step", "mean_s_per_step": 2.64,
                     "min_s_per_step": 2.641, "max_s_per_step": 2.651,
                     "jitter_pct": 0.38, "valid": True},
        "stage_breakdown": {"probe_enabled": True,
                            "stages": [
                                {"name": "forward", "mean_ms": 1500.0},
                                {"name": "forward.dit", "parent": "forward", "mean_ms": 1200.0},
                                {"name": "forward.dit.attention", "parent": "forward.dit", "mean_ms": 800.0},
                            ]},
    }
    module.check_baseline(payload, errors, warnings)
    assert errors == []
    assert any("超过模型组件粒度" in warning for warning in warnings)


def test_precision_metrics_contract():
    reference = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    candidate = np.array([1.0, 2.0, 2.999], dtype=np.float32)
    result = COMPARE_OUTPUTS.metrics(reference, candidate)
    _assert_required_keys(
        result,
        {"max_abs_diff", "mean_abs_diff", "rmse", "cosine", "cosine_defined", "rel_l2", "psnr", "shape", "element_count"},
        "precision_report.json",
    )
    assert result["cosine"] is not None and result["cosine"] > 0.9999
    assert result["shape"] == [3]
    with pytest.raises(ValueError):
        COMPARE_OUTPUTS.metrics(reference, np.array([1.0, 2.0], dtype=np.float32))


def test_profile_compare_json_contract(tmp_path: Path):
    def write_profile(root: Path, step: tuple[int, int, int], kernels: list[tuple[str, str, int]], ops: list[tuple[str, int, int]]):
        root.mkdir(parents=True)
        (root / "step_trace_time.csv").write_text(
            "Step,Computing,Communication(Not Overlapped),Free\n1,%d,%d,%d\n" % step,
            encoding="utf-8",
        )
        kernel_lines = ["Kernel Name,Task Type,Duration(us)"] + [f"{n},{t},{d}" for n, t, d in kernels]
        (root / "kernel_details.csv").write_text("\n".join(kernel_lines) + "\n", encoding="utf-8")
        op_lines = ["Op Type,Count,Total Time(us)"] + [f"{n},{c},{d}" for n, c, d in ops]
        (root / "op_statistics.csv").write_text("\n".join(op_lines) + "\n", encoding="utf-8")

    baseline = tmp_path / "prof/baseline"
    final = tmp_path / "prof/final"
    write_profile(baseline, (80, 10, 10), [("kernel_a", "KERNEL_AICORE", 80), ("kernel_b", "KERNEL_AICPU", 20)], [("op_a", 10, 80), ("op_b", 2, 20)])
    write_profile(final, (90, 5, 5), [("kernel_a", "KERNEL_AICORE", 90), ("kernel_c", "KERNEL_AICPU", 10)], [("op_a", 10, 90), ("op_c", 1, 10)])
    out = tmp_path / "profile_compare.json"
    result = subprocess.run(
        [
            sys.executable,
            str(SKILLS / "npu-profiling/scripts/profile_compare.py"),
            "--baseline", str(baseline),
            "--final", str(final),
            "--json", str(out),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(out.read_text(encoding="utf-8"))
    _assert_required_keys(
        payload,
        {"baseline", "final", "delta", "task_type_share_pct", "new_top_kernels", "missing_top_kernels", "new_top_ops", "missing_top_ops"},
        "profile_compare.json",
    )
    assert payload["delta"]["computing_pct"] == 10.0
    assert {item["name"] for item in payload["new_top_kernels"]} == {"kernel_c"}
    assert {item["name"] for item in payload["missing_top_kernels"]} == {"kernel_b"}
    assert payload["task_type_share_pct"]["baseline"]["KERNEL_AICORE"] == 80.0


def test_manifest_contract_fixture():
    manifest = {
        "purpose": "baseline",
        "command": "bash run.sh",
        "env": {"NPU_TUNE_PROBE": "0"},
        "warmup": 2,
        "active": 3,
        "denoise_steps": 5,
        "profiler_config": {"level": "Level1", "aic_metrics": "PipeUtilization"},
        "versions": {"torch_npu": "2.x"},
        "model": {"name": "demo"},
        "rank": 0,
        "input_spec": {"shape": [1, 3, 64, 64], "dtype": "float16"},
        "timestamp": "2026-12-01T00:00:00+08:00",
    }
    _assert_required_keys(
        manifest,
        {"purpose", "command", "env", "warmup", "active", "denoise_steps", "profiler_config", "versions", "model", "rank", "input_spec", "timestamp"},
        "manifest.json",
    )


def test_stack_verify_contract_fixture():
    payload = {
        "repo": "/repo",
        "base": "abc123",
        "patches": [{"patch": "/out/patches/001-x.patch", "applied": True, "error": None}],
        "command": "bash run.sh --smoke",
        "command_returncode": 0,
        "ok": True,
    }
    _assert_required_keys(payload, {"repo", "base", "patches", "command", "command_returncode", "ok"}, "stack_verify.json")
    _assert_required_keys(payload["patches"][0], {"patch", "applied", "error"}, "stack_verify.json patches[]")


def test_patches_index_contract_fixture():
    entry = {"number": 1, "commit": "abc123", "subject": "opt(1): demo", "patch": "001-demo.patch"}
    _assert_required_keys(entry, {"number", "commit", "subject", "patch"}, "patches/index.json")


def test_experience_store_entries_valid():
    store = SKILLS / "npu-model-tuning/assets/experience"
    files = {
        "roofline-profiling.json": "roofline_profiling",
        "env-setup.json": "env_setup",
        "optimization/common.json": "optimization",
        "optimization/cpu_host.json": "optimization",
        "optimization/npu_compute.json": "optimization",
        "optimization/comm_parallel.json": "optimization",
        "optimization/memory_graph.json": "optimization",
    }
    all_ids: set[str] = set()
    total = 0
    for filename, category in files.items():
        path = store / filename
        assert path.exists(), f"missing experience file: {path}"
        entries = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(entries, list), f"{filename} must be a JSON array"
        for index, entry in enumerate(entries, 1):
            _assert_required_keys(entry, {"id", "title", "symptom", "action", "confidence"}, f"{filename}:{index}")
            assert entry.get("category") == category, f"{filename}:{index} category mismatch"
            assert entry["id"] not in all_ids, f"duplicate experience id: {entry['id']}"
            assert entry["confidence"] in {"verified", "observed", "hypothesis"}
            all_ids.add(entry["id"])
            total += 1
    assert total >= 78, f"expected at least 78 experience entries, found {total}"


def test_experience_script_reads_legacy_jsonl_store(tmp_path: Path):
    legacy = tmp_path / "device-issues.jsonl"
    legacy.write_text(
        json.dumps(
            {
                "id": "dev-legacy-000001",
                "category": "device",
                "title": "legacy entry",
                "symptom": "s",
                "action": "a",
                "confidence": "observed",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    entries = EXPERIENCE.load_entries(str(tmp_path))
    assert [entry["id"] for entry in entries] == ["dev-legacy-000001"]
    assert entries[0]["category"] == "env_setup"
