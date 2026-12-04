"""SLO 可行性分析与优化点分析的回归测试。

覆盖 `npu-optimization-analysis` 的计算脚本、两个专用校验器，以及
`check_task_inputs.py` / `validate_artifacts.py` 在 P3–P5 的任务矩阵与门禁。
全部使用临时目录，不依赖 Ascend NPU。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills"
SCRIPTS = SKILLS / "npu-model-tuning" / "scripts"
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


def make_profile(tmp_path: Path, rows, header=None, with_kernel_details=None) -> Path:
    """Create a minimal prof/baseline directory with step_trace_time.csv."""
    profile = tmp_path / "prof" / "baseline"
    profile.mkdir(parents=True)
    header = header or ["Step", "Computing(us)", "Communication(Not Overlapped)(us)", "Free(us)"]
    lines = [",".join(header)]
    for step, (computing, communication, free) in enumerate(rows, 1):
        lines.append(f"{step},{computing},{communication},{free}")
    (profile / "step_trace_time.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if with_kernel_details is not None:
        kernel_rows, kernel_header = with_kernel_details
        kernel_lines = [",".join(kernel_header)]
        for row in kernel_rows:
            kernel_lines.append(",".join(str(item) for item in row))
        (profile / "kernel_details.csv").write_text("\n".join(kernel_lines) + "\n", encoding="utf-8")
    return profile


def make_baseline(tmp_path: Path, mode="inference", mean_ms=1000.0, mean_s=2.0) -> Path:
    path = tmp_path / "baseline.json"
    if mode == "inference":
        baseline = {"metric": "e2e_ms", "mean_ms": mean_ms, "min_ms": mean_ms, "max_ms": mean_ms,
                    "jitter_pct": 1.0, "valid": True}
        runs = [{"run": 1, "e2e_ms": mean_ms}, {"run": 2, "e2e_ms": mean_ms},
                {"run": 3, "e2e_ms": mean_ms}]
        payload = {"schema_version": 1, "mode": "inference", "protocol": {"probe_enabled": False},
                   "baseline": baseline, "runs": runs}
    else:
        baseline = {"metric": "s_per_step", "mean_s_per_step": mean_s, "min_s_per_step": mean_s,
                    "max_s_per_step": mean_s, "jitter_pct": 1.0, "valid": True}
        steps = [{"step": index, "time_ms": mean_s * 1000} for index in range(11, 21)]
        payload = {"schema_version": 1, "mode": "training", "protocol": {"probe_enabled": False},
                   "baseline": baseline, "step_times": steps}
    write_json(path, payload)
    return path


def run_slo(tmp_path: Path, profile: Path, baseline: Path, *extra: str) -> subprocess.CompletedProcess:
    out = tmp_path / "out" / "artifacts" / "slo_feasibility.json"
    return run_script(
        ANALYSIS_SCRIPTS / "compute_slo_bounds.py",
        "--baseline", str(baseline),
        "--profile-dir", str(profile),
        "--out", str(out),
        *extra,
    )


# ---------------------------------------------------------------------------
# check_task_inputs.py: optimization_analysis matrix
# ---------------------------------------------------------------------------

def test_check_task_inputs_optimization_points_needs_no_slo(tmp_path: Path):
    out_dir = tmp_path / "out"
    repo = tmp_path / "repo"
    repo.mkdir()
    result = run_script(
        SCRIPTS / "check_task_inputs.py",
        "--task", "optimization_analysis", "--mode", "inference",
        "--out-dir", str(out_dir), "--repo", str(repo),
        "--analysis-scope", "optimization_points",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok"
    assert payload["requirements"]["L2"] == ["repo"]
    assert payload["requirements"]["L3"] == []


def test_check_task_inputs_optimization_points_requires_repo(tmp_path: Path):
    out_dir = tmp_path / "out"
    result = run_script(
        SCRIPTS / "check_task_inputs.py",
        "--task", "optimization_analysis", "--mode", "inference",
        "--out-dir", str(out_dir), "--analysis-scope", "optimization_points",
    )
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["status"] == "blocked"
    assert {item["field"] for item in payload["missing"]} == {"repo"}
    assert any("代码逻辑审查" in question for question in payload["questions"])


def test_check_task_inputs_slo_scope_requires_metric_and_target(tmp_path: Path):
    out_dir = tmp_path / "out"
    result = run_script(
        SCRIPTS / "check_task_inputs.py",
        "--task", "optimization_analysis", "--mode", "inference",
        "--out-dir", str(out_dir), "--analysis-scope", "slo",
    )
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["status"] == "blocked"
    assert {item["field"] for item in payload["missing"]} == {"metric", "target"}


def test_check_task_inputs_slo_scope_does_not_require_repo(tmp_path: Path):
    out_dir = tmp_path / "out"
    result = run_script(
        SCRIPTS / "check_task_inputs.py",
        "--task", "optimization_analysis", "--mode", "inference",
        "--out-dir", str(out_dir), "--analysis-scope", "slo",
        "--metric", "e2e_ms", "--target", "<= 800",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok"
    assert payload["requirements"]["L2"] == []


def test_check_task_inputs_rejects_relative_speedup_target(tmp_path: Path):
    out_dir = tmp_path / "out"
    repo = tmp_path / "repo"
    repo.mkdir()
    result = run_script(
        SCRIPTS / "check_task_inputs.py",
        "--task", "optimization_analysis", "--mode", "inference",
        "--out-dir", str(out_dir), "--repo", str(repo),
        "--metric", "e2e_ms", "--target", ">= 1.20x",
    )
    # The shared checker only asks for an absolute time value; it must not silently accept it.
    payload = json.loads(result.stdout)
    assert payload["status"] == "blocked"
    assert any("绝对时间" in question for question in payload["questions"])


def test_check_task_inputs_rejects_invalid_analysis_scope(tmp_path: Path):
    out_dir = tmp_path / "out"
    input_json = tmp_path / "input.json"
    write_json(input_json, {
        "task": "optimization_analysis", "mode": "inference",
        "out_dir": str(out_dir), "analysis_scope": "everything",
    })
    result = run_script(
        SCRIPTS / "check_task_inputs.py", "--input-json", str(input_json),
    )
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert any(item["field"] == "analysis_scope" for item in payload["missing"])


# ---------------------------------------------------------------------------
# compute_slo_bounds.py
# ---------------------------------------------------------------------------

def test_compute_slo_inference_feasible(tmp_path: Path):
    baseline = make_baseline(tmp_path, mode="inference", mean_ms=1000.0)
    profile = make_profile(tmp_path, [(800_000, 100_000, 100_000)])
    result = run_slo(tmp_path, profile, baseline, "--metric", "e2e_ms",
                     "--target", "<= 950", "--unit", "ms")
    assert result.returncode == 0, result.stderr
    payload = read_json(tmp_path / "out" / "artifacts" / "slo_feasibility.json")
    assert payload["bounds"]["T_emp"]["value_ms"] == 900.0
    assert payload["verdict"]["state"] == "feasible"
    assert payload["slo"]["comparison"] == "<="


def test_compute_slo_normalizes_profiler_overhead(tmp_path: Path):
    """profile 总耗时高于无打点 baseline 时，T_emp 必须按 baseline/profile_total 归一。"""
    baseline = make_baseline(tmp_path, mode="inference", mean_ms=1000.0)
    # profile 总耗时 1200 ms（比 baseline 高 20%），原始 T_emp = 1100 ms。
    profile = make_profile(tmp_path, [(1_000_000, 100_000, 100_000)])
    model_info = tmp_path / "model_info.json"
    hardware = tmp_path / "hardware_spec.json"
    write_json(model_info, {"dtype": "bf16", "theoretical_flops_per_step": 6e14,
                            "theoretical_bytes_per_step": 1e9})
    write_json(hardware, {"peak_tflops": 1000, "peak_hbm_bandwidth_gbps": 1000})
    result = run_slo(tmp_path, profile, baseline, "--metric", "e2e_ms",
                     "--target", "<= 900", "--unit", "ms",
                     "--model-info", str(model_info), "--hardware-spec", str(hardware))
    assert result.returncode == 0, result.stderr
    payload = read_json(tmp_path / "out" / "artifacts" / "slo_feasibility.json")
    t_emp = payload["bounds"]["T_emp"]
    assert t_emp["raw_value_ms"] == 1100.0
    assert t_emp["profile_total_ms"] == 1200.0
    assert t_emp["profiler_overhead_pct"] == 20.0
    assert t_emp["normalization"] == "baseline/profile_total"
    assert t_emp["value_ms"] == 916.666667
    assert payload["verdict"]["state"] == "marginal"
    assert payload["verdict"]["speedup_ceiling"] == 1.0909


def test_compute_slo_inference_marginal_with_roofline(tmp_path: Path):
    baseline = make_baseline(tmp_path, mode="inference", mean_ms=1000.0)
    profile = make_profile(tmp_path, [(800_000, 100_000, 100_000)])
    model_info = tmp_path / "model_info.json"
    hardware = tmp_path / "hardware_spec.json"
    write_json(model_info, {"dtype": "bf16", "theoretical_flops_per_step": 6e14,
                            "theoretical_bytes_per_step": 1e9})
    write_json(hardware, {"peak_tflops": 1000, "peak_hbm_bandwidth_gbps": 1000})
    result = run_slo(tmp_path, profile, baseline, "--metric", "e2e_ms",
                     "--target", "<= 700", "--unit", "ms",
                     "--model-info", str(model_info), "--hardware-spec", str(hardware))
    assert result.returncode == 0, result.stderr
    payload = read_json(tmp_path / "out" / "artifacts" / "slo_feasibility.json")
    assert payload["bounds"]["T_hw"]["value_ms"] == 600.0
    assert payload["bounds"]["T_hw"]["method"] == "roofline"
    assert payload["verdict"]["state"] == "marginal"
    assert payload["verdict"]["required_speedup"] == 1.4286


def test_compute_slo_infeasible_below_roofline(tmp_path: Path):
    baseline = make_baseline(tmp_path, mode="inference", mean_ms=1000.0)
    profile = make_profile(tmp_path, [(800_000, 100_000, 100_000)])
    model_info = tmp_path / "model_info.json"
    hardware = tmp_path / "hardware_spec.json"
    write_json(model_info, {"dtype": "bf16", "theoretical_flops_per_step": 6e14,
                            "theoretical_bytes_per_step": 1e9})
    write_json(hardware, {"peak_tflops": 1000, "peak_hbm_bandwidth_gbps": 1000})
    result = run_slo(tmp_path, profile, baseline, "--metric", "e2e_ms",
                     "--target", "<= 500", "--unit", "ms",
                     "--model-info", str(model_info), "--hardware-spec", str(hardware))
    assert result.returncode == 0, result.stderr
    payload = read_json(tmp_path / "out" / "artifacts" / "slo_feasibility.json")
    assert payload["verdict"]["state"] == "infeasible"


def test_compute_slo_undetermined_without_theoretical_data(tmp_path: Path):
    baseline = make_baseline(tmp_path, mode="inference", mean_ms=1000.0)
    profile = make_profile(tmp_path, [(800_000, 100_000, 100_000)])
    result = run_slo(tmp_path, profile, baseline, "--metric", "e2e_ms",
                     "--target", "<= 500", "--unit", "ms")
    assert result.returncode == 0, result.stderr
    payload = read_json(tmp_path / "out" / "artifacts" / "slo_feasibility.json")
    assert payload["bounds"]["T_hw"]["status"] == "undetermined"
    assert payload["bounds"]["T_hw"]["value_ms"] is None
    assert payload["verdict"]["state"] == "undetermined"
    assert payload["unresolved"]


def test_compute_slo_utilization_fallback(tmp_path: Path):
    baseline = make_baseline(tmp_path, mode="inference", mean_ms=1000.0)
    profile = make_profile(
        tmp_path,
        [(800_000, 100_000, 100_000)],
        with_kernel_details=(
            [["k1", 1_000_000, 0.4]],
            ["Kernel Name", "Duration(us)", "aic_mac_ratio"],
        ),
    )
    result = run_slo(tmp_path, profile, baseline, "--metric", "e2e_ms",
                     "--target", "<= 500", "--unit", "ms")
    assert result.returncode == 0, result.stderr
    payload = read_json(tmp_path / "out" / "artifacts" / "slo_feasibility.json")
    assert payload["bounds"]["T_hw"]["method"] == "utilization_normalized"
    assert payload["bounds"]["T_hw"]["value_ms"] == 400.0
    assert payload["verdict"]["state"] == "marginal"


def test_compute_slo_converts_explicit_target_unit(tmp_path: Path):
    baseline = make_baseline(tmp_path, mode="inference", mean_ms=1000.0)
    profile = make_profile(tmp_path, [(800_000, 100_000, 100_000)])
    result = run_slo(tmp_path, profile, baseline, "--metric", "e2e_ms",
                     "--target", "<= 0.95 s", "--unit", "ms")
    assert result.returncode == 0, result.stderr
    payload = read_json(tmp_path / "out" / "artifacts" / "slo_feasibility.json")
    assert payload["slo"]["target_value"] == 950.0
    assert payload["verdict"]["state"] == "feasible"


def test_compute_slo_rejects_relative_speedup(tmp_path: Path):
    baseline = make_baseline(tmp_path, mode="inference", mean_ms=1000.0)
    profile = make_profile(tmp_path, [(800_000, 100_000, 100_000)])
    result = run_slo(tmp_path, profile, baseline, "--metric", "e2e_ms",
                     "--target", ">= 1.20x", "--unit", "ms")
    assert result.returncode == 2
    assert not (tmp_path / "out" / "artifacts" / "slo_feasibility.json").exists()


def test_compute_slo_training_averages_steps(tmp_path: Path):
    baseline = make_baseline(tmp_path, mode="training", mean_s=2.0)
    profile = make_profile(tmp_path, [
        (1_500_000, 100_000, 0),
        (1_500_000, 100_000, 0),
    ])
    result = run_slo(tmp_path, profile, baseline, "--metric", "s_per_step",
                     "--target", "<= 2.5", "--unit", "s")
    assert result.returncode == 0, result.stderr
    payload = read_json(tmp_path / "out" / "artifacts" / "slo_feasibility.json")
    assert payload["bounds"]["T_emp"]["value_ms"] == 1600.0
    assert payload["slo"]["target_value"] == 2.5
    assert payload["verdict"]["state"] == "feasible"


def test_compute_slo_training_does_not_fallback_to_kernel_details(tmp_path: Path):
    baseline = make_baseline(tmp_path, mode="training", mean_s=2.0)
    profile = tmp_path / "prof" / "baseline"
    profile.mkdir(parents=True)
    (profile / "kernel_details.csv").write_text(
        "Kernel Name,Duration(us)\nk1,1000\n", encoding="utf-8")
    result = run_slo(tmp_path, profile, baseline, "--metric", "s_per_step",
                     "--target", "<= 2.5", "--unit", "s")
    assert result.returncode == 2
    assert not (tmp_path / "out" / "artifacts" / "slo_feasibility.json").exists()


def test_compute_slo_inference_kernel_fallback(tmp_path: Path):
    baseline = make_baseline(tmp_path, mode="inference", mean_ms=1000.0)
    profile = tmp_path / "prof" / "baseline"
    profile.mkdir(parents=True)
    (profile / "kernel_details.csv").write_text(
        "Kernel Name,Duration(us)\nk1,400000\nk2,500000\n", encoding="utf-8")
    result = run_slo(tmp_path, profile, baseline, "--metric", "e2e_ms",
                     "--target", "<= 950", "--unit", "ms")
    assert result.returncode == 0, result.stderr
    payload = read_json(tmp_path / "out" / "artifacts" / "slo_feasibility.json")
    assert payload["bounds"]["T_emp"]["method"] == "kernel_total"
    assert payload["bounds"]["T_emp"]["value_ms"] == 900.0


# ---------------------------------------------------------------------------
# check_slo_feasibility.py / check_optimization_analysis.py
# ---------------------------------------------------------------------------

def _make_slo_report(out_dir: Path) -> None:
    (out_dir / "slo_feasibility.md").write_text(
        "# SLO\n\n## 1. 分析口径\n\n## 2. 两层下界\n\nT_emp / T_hw\n\n"
        "## 3. SLO 判定\n\nfeasible\n\n## 4. 假设、限制与后续动作\n",
        encoding="utf-8",
    )


def test_check_slo_feasibility_accepts_valid_output(tmp_path: Path):
    baseline = make_baseline(tmp_path, mode="inference", mean_ms=1000.0)
    profile = make_profile(tmp_path, [(800_000, 100_000, 100_000)])
    result = run_slo(tmp_path, profile, baseline, "--metric", "e2e_ms",
                     "--target", "<= 950", "--unit", "ms")
    assert result.returncode == 0, result.stderr
    out_dir = tmp_path / "out"
    _make_slo_report(out_dir)
    check = run_script(ANALYSIS_SCRIPTS / "check_slo_feasibility.py", "--out-dir", str(out_dir))
    assert check.returncode == 0, check.stdout + check.stderr


def test_check_slo_feasibility_rejects_inconsistent_verdict(tmp_path: Path):
    baseline = make_baseline(tmp_path, mode="inference", mean_ms=1000.0)
    profile = make_profile(tmp_path, [(800_000, 100_000, 100_000)])
    run_slo(tmp_path, profile, baseline, "--metric", "e2e_ms",
            "--target", "<= 950", "--unit", "ms")
    out_dir = tmp_path / "out"
    _make_slo_report(out_dir)
    payload = read_json(out_dir / "artifacts" / "slo_feasibility.json")
    payload["verdict"]["state"] = "infeasible"
    write_json(out_dir / "artifacts" / "slo_feasibility.json", payload)
    check = run_script(ANALYSIS_SCRIPTS / "check_slo_feasibility.py", "--out-dir", str(out_dir))
    assert check.returncode == 1
    assert any("阈值不一致" in item for item in json.loads(check.stdout)["errors"])


def _valid_optimization_analysis() -> dict:
    return {
        "schema_version": "1.0",
        "mode": "inference",
        "baseline_ref": "baseline.json",
        "profile_ref": "prof/baseline",
        "pipeline_ref": "pipeline_breakdown.md",
        "profiling_analysis_ref": "profiling_analysis.md",
        "summary": {
            "candidate_count": 1,
            "do_not_pursue_count": 0,
            "top_priority": "O1",
            "expected_total_gain_pct": [3, 8],
            "confidence": "medium",
        },
        "items": [{
            "id": "O1", "priority_rank": 1, "name": "RMSNorm fusion",
            "analysis_track": "profiling",
            "category": "fusion", "stage": "dit_denoise", "component": "DiT",
            "file_line": "model/norm.py:42",
            "evidence": [{"type": "profiling", "ref": "profiling_analysis.md",
                          "detail": "rms_norm 占 12%"}],
            "expected_gain_pct": [3, 8], "gain_basis": "profiling_share_x_elimination",
            "confidence": "medium", "intrusion": "none", "effort": "low",
            "risk": "精度需复测", "dependencies": [], "rollback": "关闭开关并恢复原实现",
        }],
        "do_not_pursue": [],
        "assumptions": [],
        "unresolved": [],
    }


def _pending_code_logic_analysis() -> dict:
    return {
        "schema_version": "1.0",
        "mode": "inference",
        "baseline_ref": "baseline.json",
        "profile_ref": "prof/baseline",
        "pipeline_ref": "pipeline_breakdown.md",
        "profiling_analysis_ref": "profiling_analysis.md",
        "summary": {
            "candidate_count": 1,
            "do_not_pursue_count": 0,
            "top_priority": "O1",
            "expected_total_gain_pct": None,
            "confidence": "low",
        },
        "items": [{
            "id": "O1", "priority_rank": 1, "name": "Remove repeated float64 cast in RoPE",
            "analysis_track": "code_logic",
            "category": "other", "stage": "dit_denoise", "component": "DiT",
            "file_line": "model/rope.py:88",
            "evidence": [{"type": "code", "ref": "model/rope.py:88",
                          "detail": "每个 block 重复 .double() 后再 .float()"}],
            "expected_gain_pct": None, "gain_basis": "pending_measurement",
            "measurement_plan": "P5 小实验：仅删除 double/float 转换，同口径测 20 step，抖动 <= 10%",
            "confidence": "medium", "intrusion": "low", "effort": "low",
            "risk": "可能出现数值差异", "dependencies": [], "rollback": "恢复原实现",
        }],
        "do_not_pursue": [],
        "assumptions": [],
        "unresolved": [],
    }


def _write_optimization_report(out_dir: Path) -> None:
    (out_dir / "optimization_analysis.md").write_text(
        "# 优化点\n\n## 1. 分析口径与输入\n- 分析轨道：`profiling` 1 条\n"
        "## 2. 优化点总表\n| 优先级 | ID | 来源 | 优化点 | 预期收益区间 |\n"
        "## 3. 逐项依据\n## 4. 暂不推进项（`do_not_pursue`）\n## 5. 汇总与执行建议\n",
        encoding="utf-8",
    )


def test_check_optimization_analysis_accepts_valid_output(tmp_path: Path):
    out_dir = tmp_path / "out"
    write_json(out_dir / "artifacts" / "optimization_analysis.json", _valid_optimization_analysis())
    _write_optimization_report(out_dir)
    check = run_script(ANALYSIS_SCRIPTS / "check_optimization_analysis.py", "--out-dir", str(out_dir))
    assert check.returncode == 0, check.stdout + check.stderr


def test_check_optimization_analysis_accepts_pending_code_logic_item(tmp_path: Path):
    out_dir = tmp_path / "out"
    write_json(out_dir / "artifacts" / "optimization_analysis.json", _pending_code_logic_analysis())
    _write_optimization_report(out_dir)
    check = run_script(ANALYSIS_SCRIPTS / "check_optimization_analysis.py", "--out-dir", str(out_dir))
    assert check.returncode == 0, check.stdout + check.stderr


def test_check_optimization_analysis_rejects_pending_without_measurement_plan(tmp_path: Path):
    out_dir = tmp_path / "out"
    payload = _pending_code_logic_analysis()
    del payload["items"][0]["measurement_plan"]
    write_json(out_dir / "artifacts" / "optimization_analysis.json", payload)
    _write_optimization_report(out_dir)
    check = run_script(ANALYSIS_SCRIPTS / "check_optimization_analysis.py", "--out-dir", str(out_dir))
    assert check.returncode == 1
    assert any("measurement_plan" in item for item in json.loads(check.stdout)["errors"])


def test_check_optimization_analysis_rejects_pending_low_confidence(tmp_path: Path):
    out_dir = tmp_path / "out"
    payload = _pending_code_logic_analysis()
    payload["items"][0]["confidence"] = "low"
    write_json(out_dir / "artifacts" / "optimization_analysis.json", payload)
    _write_optimization_report(out_dir)
    check = run_script(ANALYSIS_SCRIPTS / "check_optimization_analysis.py", "--out-dir", str(out_dir))
    assert check.returncode == 1
    assert any("confidence 至少为 medium" in item for item in json.loads(check.stdout)["errors"])


def test_check_optimization_analysis_rejects_non_specific_file_line(tmp_path: Path):
    out_dir = tmp_path / "out"
    payload = _pending_code_logic_analysis()
    payload["items"][0]["file_line"] = "unknown"
    write_json(out_dir / "artifacts" / "optimization_analysis.json", payload)
    _write_optimization_report(out_dir)
    check = run_script(ANALYSIS_SCRIPTS / "check_optimization_analysis.py", "--out-dir", str(out_dir))
    assert check.returncode == 1
    assert any("具体 `file:line`" in item for item in json.loads(check.stdout)["errors"])


def test_check_optimization_analysis_rejects_code_track_without_code_evidence(tmp_path: Path):
    out_dir = tmp_path / "out"
    payload = _pending_code_logic_analysis()
    payload["items"][0]["evidence"] = [{
        "type": "profiling", "ref": "profiling_analysis.md", "detail": "无对应热点",
    }]
    write_json(out_dir / "artifacts" / "optimization_analysis.json", payload)
    _write_optimization_report(out_dir)
    check = run_script(ANALYSIS_SCRIPTS / "check_optimization_analysis.py", "--out-dir", str(out_dir))
    assert check.returncode == 1
    assert any("code 证据" in item for item in json.loads(check.stdout)["errors"])


def test_check_optimization_analysis_rejects_bad_gain_interval(tmp_path: Path):
    out_dir = tmp_path / "out"
    payload = _valid_optimization_analysis()
    payload["items"][0]["expected_gain_pct"] = [9, 2]
    write_json(out_dir / "artifacts" / "optimization_analysis.json", payload)
    _write_optimization_report(out_dir)
    check = run_script(ANALYSIS_SCRIPTS / "check_optimization_analysis.py", "--out-dir", str(out_dir))
    assert check.returncode == 1
    assert any("下限不能大于上限" in item for item in json.loads(check.stdout)["errors"])


# ---------------------------------------------------------------------------
# validate_artifacts.py: P3 / P4 / P5 gates
# ---------------------------------------------------------------------------

def _init_state(tmp_path: Path, repo: Path, scope: str = "both") -> Path:
    out_dir = tmp_path / "out"
    result = run_script(
        SCRIPTS / "sop_state.py", "init", "--out-dir", str(out_dir), "--repo", str(repo),
        "--task", "end_to_end", "--mode", "inference", "--metric", "e2e_ms",
        "--target", "<= 800", "--analysis-scope", scope,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return out_dir


def test_validate_artifacts_p3_requires_slo_outputs(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    out_dir = _init_state(tmp_path, repo)
    result = run_script(SCRIPTS / "validate_artifacts.py", "--out-dir", str(out_dir), "--stage", "P3")
    assert result.returncode == 1
    assert any("slo_feasibility" in item for item in json.loads(result.stdout)["errors"])


def test_validate_artifacts_p3_and_p4_accept_analysis_outputs(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    out_dir = _init_state(tmp_path, repo)
    baseline = make_baseline(tmp_path, mode="inference", mean_ms=1000.0)
    profile = make_profile(tmp_path, [(800_000, 100_000, 100_000)])
    result = run_slo(tmp_path, profile, baseline, "--metric", "e2e_ms",
                     "--target", "<= 950", "--unit", "ms")
    assert result.returncode == 0, result.stderr
    # Move the generated JSON into the SOP out_dir layout.
    write_json(out_dir / "artifacts" / "slo_feasibility.json",
               read_json(tmp_path / "out" / "artifacts" / "slo_feasibility.json"))
    _make_slo_report(out_dir)
    p3 = run_script(SCRIPTS / "validate_artifacts.py", "--out-dir", str(out_dir), "--stage", "P3")
    assert p3.returncode == 0, p3.stdout + p3.stderr

    (out_dir / "profiling_analysis.md").write_text("# profiling\n", encoding="utf-8")
    write_json(out_dir / "artifacts" / "optimization_analysis.json", _valid_optimization_analysis())
    _write_optimization_report(out_dir)
    p4 = run_script(SCRIPTS / "validate_artifacts.py", "--out-dir", str(out_dir), "--stage", "P4")
    assert p4.returncode == 0, p4.stdout + p4.stderr


def test_validate_artifacts_p5_blocks_infeasible_slo(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    out_dir = _init_state(tmp_path, repo)
    write_json(out_dir / "artifacts" / "slo_feasibility.json", {
        "mode": "inference",
        "verdict": {"state": "infeasible"},
    })
    (out_dir / "optimization_ledger.md").write_text("# ledger\n", encoding="utf-8")
    write_json(out_dir / "artifacts" / "optimization_candidates.json", {
        "mode": "inference", "items": [],
    })
    result = run_script(SCRIPTS / "validate_artifacts.py", "--out-dir", str(out_dir), "--stage", "P5")
    assert result.returncode == 1
    assert any("infeasible" in item for item in json.loads(result.stdout)["errors"])


def test_validate_artifacts_p5_marginal_requires_approved_decision(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    out_dir = _init_state(tmp_path, repo)
    write_json(out_dir / "artifacts" / "slo_feasibility.json", {
        "mode": "inference",
        "verdict": {"state": "marginal"},
    })
    (out_dir / "optimization_ledger.md").write_text("# ledger\n", encoding="utf-8")
    write_json(out_dir / "artifacts" / "optimization_candidates.json", {
        "mode": "inference", "items": [],
    })
    blocked = run_script(SCRIPTS / "validate_artifacts.py", "--out-dir", str(out_dir), "--stage", "P5")
    assert blocked.returncode == 1
    assert any("slo_decision.json" in item for item in json.loads(blocked.stdout)["errors"])

    write_json(out_dir / "agent" / "slo_decision.json", {"status": "pending_user_decision"})
    pending = run_script(SCRIPTS / "validate_artifacts.py", "--out-dir", str(out_dir), "--stage", "P5")
    assert pending.returncode == 1
    assert any("pending_user_decision" in item for item in json.loads(pending.stdout)["errors"])

    write_json(out_dir / "agent" / "slo_decision.json", {"status": "approved"})
    approved = run_script(SCRIPTS / "validate_artifacts.py", "--out-dir", str(out_dir), "--stage", "P5")
    assert approved.returncode == 0, approved.stdout + approved.stderr
