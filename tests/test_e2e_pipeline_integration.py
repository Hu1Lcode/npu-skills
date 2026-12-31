"""Zero-mock end-to-end pipeline integration tests and P0/P1 regression tests.

Pipes REAL outputs of each stage script directly into the next stage script
without faking intermediate JSON schemas.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills"

ENV_CHECK = SKILLS / "npu-model-tuning" / "scripts" / "env_check.py"
CHECK_INPUTS = SKILLS / "npu-model-tuning" / "scripts" / "check_task_inputs.py"
ROUTE_TASK = SKILLS / "npu-model-tuning" / "scripts" / "route_task.py"
EXPERIENCE = SKILLS / "npu-model-tuning" / "scripts" / "experience.py"
SOP_STATE = SKILLS / "npu-model-tuning" / "scripts" / "sop_state.py"
MAKE_PATCHES = SKILLS / "npu-model-tuning" / "scripts" / "make_patches.py"
VERIFY_STACK = SKILLS / "npu-model-tuning" / "scripts" / "verify_stack.py"
COST_LEDGER = SKILLS / "npu-model-tuning" / "scripts" / "cost_ledger.py"
VALIDATE = SKILLS / "npu-model-tuning" / "scripts" / "validate_artifacts.py"
FINALIZE = SKILLS / "npu-model-tuning" / "scripts" / "finalize_deliverables.py"
HARVEST = SKILLS / "npu-model-tuning" / "scripts" / "harvest_experience.py"

SCAN_PIPELINE = SKILLS / "npu-pipeline-analysis" / "scripts" / "scan_pipeline.py"
PROBE_MODEL = SKILLS / "npu-pipeline-analysis" / "scripts" / "probe_model_info.py"
CHECK_PIPELINE = SKILLS / "npu-pipeline-analysis" / "scripts" / "check_pipeline_breakdown.py"

BASELINE_STATS = SKILLS / "npu-baseline-benchmark" / "scripts" / "baseline_stats.py"

PROFILE_SUMMARY = SKILLS / "npu-profiling" / "scripts" / "profile_summary.py"
PROFILE_COMPARE = SKILLS / "npu-profiling" / "scripts" / "profile_compare.py"

CALIBRATE_HW = SKILLS / "npu-optimization-analysis" / "scripts" / "calibrate_hardware.py"
COMPUTE_SLO = SKILLS / "npu-optimization-analysis" / "scripts" / "compute_slo_bounds.py"
CHECK_SLO = SKILLS / "npu-optimization-analysis" / "scripts" / "check_slo_feasibility.py"
PLAN_SCOUTS = SKILLS / "npu-optimization-analysis" / "scripts" / "plan_p4_scouts.py"
CHECK_OPT = SKILLS / "npu-optimization-analysis" / "scripts" / "check_optimization_analysis.py"
REVIEW_EXP = SKILLS / "npu-optimization-analysis" / "scripts" / "review_experiment_reports.py"

PLAN_EXPERTS = SKILLS / "npu-op-optimize" / "scripts" / "plan_experts.py"
LEASE_MGR = SKILLS / "npu-op-optimize" / "scripts" / "manage_worktree_lease.py"
CHECK_EXP = SKILLS / "npu-op-optimize" / "scripts" / "check_experiment_reports.py"
STACK_P5B = SKILLS / "npu-op-optimize" / "scripts" / "manage_stack_p5b.py"

COMPARE_OUT = SKILLS / "npu-precision-compare" / "scripts" / "compare_outputs.py"
CHECK_TRAIN_INV = SKILLS / "npu-precision-compare" / "scripts" / "check_training_invariants.py"
CHECK_SHAPE_GEN = SKILLS / "npu-precision-compare" / "scripts" / "check_shape_generalization.py"


def _run(script: Path, *args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        cwd=str(cwd) if cwd else None,
        timeout=120,
    )


def _git(repo: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _write_json(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _init_sample_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "model").mkdir(parents=True, exist_ok=True)
    (repo / "scripts").mkdir(parents=True, exist_ok=True)
    (repo / "eval_anchor.py").write_text("THRESHOLD = 0.999\n", encoding="utf-8")
    (repo / "model" / "dit.py").write_text(
        "class DummyDiT:\n"
        "    def forward(self, x):\n"
        "        # RMSNorm baseline\n"
        "        return x * 1.0\n",
        encoding="utf-8",
    )
    (repo / "infer.py").write_text(
        "import os\n"
        "from model.dit import DummyDiT\n"
        "def main():\n"
        "    m = DummyDiT()\n"
        "    flag = os.environ.get('OPT_FLAG', '0')\n"
        "    print('INFER_OK', flag, m.forward(1.0))\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (repo / "scripts" / "run_infer.sh").write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        "python3 \\\n"
        "  infer.py \\\n"
        "  --num_inference_steps 10\n",
        encoding="utf-8",
    )
    _git(repo, "init")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init baseline")
    return _git(repo, "rev-parse", "HEAD")


def _write_prof_dir(prof_dir: Path, purpose: str, computing_us: float, free_us: float, transdata_us: float) -> None:
    prof_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        prof_dir / "manifest.json",
        {
            "purpose": purpose,
            "mode": "inference",
            "command": "bash scripts/run_infer.sh",
            "env": {"TASK_QUEUE_ENABLE": "2"},
            "profiler_config": {"profiler_level": "Level1", "aic_metrics": "PipeUtilization"},
            "versions": {"cann": "8.1.0", "torch_npu": "2.5.1"},
            "model": {"name": "MiniDiT", "dtype": "bfloat16"},
            "rank": 0,
            "warmup": 1,
            "active_steps": 5,
            "denoise_steps": 5,
            "input_spec": {"resolution": "1024x1024", "dtype": "bfloat16"},
            "timestamp": "2026-12-27T00:00:00Z",
        },
    )
    (prof_dir / "step_trace_time.csv").write_text(
        "Step,Computing,Communication(Not Overlapped),Overlapped,Communication,Free,Stage,Bubble,Communication(Not Overlapped and Exclude Receive),Preparing\n"
        f"1,{computing_us},0,0,0,{free_us},0,0,0,0\n"
        f"Total,{computing_us},0,0,0,{free_us},0,0,0,0\n",
        encoding="utf-8",
    )
    (prof_dir / "kernel_details.csv").write_text(
        "Step Id,Name,Type,Accelerator Core,Duration(us),aic_mac_ratio,aic_vec_ratio,aic_mte2_ratio\n"
        f"1,MatMulV2_0,MatMulV2,AI_CORE,{computing_us * 0.65:.1f},0.72,0.05,0.40\n"
        f"1,Conv2DTranspose_0,Conv2DTranspose,AI_CORE,{computing_us * 0.15:.1f},0.55,0.10,0.35\n"
        f"1,TransData_0,TransData,AI_VECTOR_CORE,{transdata_us:.1f},0.0,0.20,0.60\n"
        f"1,NonZero_0,NonZero,AI_CPU,{computing_us * 0.05:.1f},0.0,0.0,0.0\n",
        encoding="utf-8",
    )
    (prof_dir / "op_statistic.csv").write_text(
        "OP Type,Core Type,Count,Total Time(us),Avg Time(us),Max Time(us),Min Time(us)\n"
        f"MatMulV2,AI_CORE,20,{computing_us * 0.65:.1f},{computing_us * 0.65 / 20:.1f},5000,1000\n"
        f"TransData,AI_VECTOR_CORE,10,{transdata_us:.1f},{transdata_us / 10:.1f},500,100\n",
        encoding="utf-8",
    )


def test_e2e_full_pipeline_real_piping(tmp_path: Path):
    """Pipe real script outputs from P0 through P8 & R5 without mocking schemas."""
    repo = tmp_path / "repo"
    base_sha = _init_sample_repo(repo)
    out = tmp_path / "out"

    # --- P0: env_check -> check_task_inputs -> route_task (R2 + P0) -> sop_state ---
    env_res = _run(ENV_CHECK, "--repo", str(repo), "--json")
    assert env_res.returncode == 0, env_res.stderr
    env_data = json.loads(env_res.stdout)
    for k in ("soc_version", "chip", "cann_version", "torch_npu_version"):
        assert k in env_data
    _write_json(out / "artifacts" / "env_info.json", env_data)

    inp_res = _run(
        CHECK_INPUTS,
        "--task", "end_to_end",
        "--mode", "inference",
        "--repo", str(repo),
        "--entry", "scripts/run_infer.sh",
        "--devices", "0-3",
        "--out-dir", str(out),
        "--metric", "e2e_ms",
        "--target", "<= 800",
    )
    assert inp_res.returncode == 0, inp_res.stdout + inp_res.stderr

    r2_res = _run(ROUTE_TASK, "--task", "end_to_end", "--out-dir", str(out), "--query", "DiT RMSNorm")
    assert r2_res.returncode == 0, r2_res.stderr
    route_r2 = json.loads((out / "agent" / "route.json").read_text(encoding="utf-8"))
    assert route_r2["experience_recall"]["scope"]["world_size"] == 4
    assert route_r2["experience_recall"]["lossless_only"] is True

    init_res = _run(
        SOP_STATE, "init",
        "--out-dir", str(out), "--repo", str(repo),
        "--task", "end_to_end", "--mode", "inference",
        "--entry", "scripts/run_infer.sh", "--devices", "0-3",
        "--metric", "e2e_ms", "--target", "<= 800",
    )
    assert init_res.returncode == 0, init_res.stderr
    frz_res = _run(SOP_STATE, "freeze", "--out-dir", str(out), "--file", "eval_anchor.py")
    assert frz_res.returncode == 0, frz_res.stderr
    assert _run(SOP_STATE, "verify-frozen", "--out-dir", str(out)).returncode == 0

    # --- P1: scan_pipeline -> probe_model_info -> check_pipeline_breakdown ---
    scan_res = _run(
        SCAN_PIPELINE,
        "--repo", str(repo),
        "--entry", "scripts/run_infer.sh",
        "--mode", "inference",
        "--out-dir", str(out),
    )
    assert scan_res.returncode == 0, scan_res.stderr
    scan_data = json.loads((out / "artifacts" / "pipeline_scan.json").read_text(encoding="utf-8"))
    assert scan_data["entry"]["invocations"][0]["line"] == 3

    trace_path = _write_json(
        tmp_path / "model_trace.json",
        {
            "stages": {
                "dit": {"params": 1_000_000_000, "calls": 10, "layers": 12, "hidden_size": 1024, "cfg_mult": 2, "input_shapes": [[1, 1024, 1024]], "dtype": "bfloat16"},
                "vae": {"params": 100_000_000, "calls": 1, "flops": 5e11, "bytes": 2e9, "dtype": "bfloat16"},
                "audio_vae": {"params": 50_000_000, "calls": 1, "flops": 1e11, "bytes": 5e8, "dtype": "bfloat16"},
            }
        },
    )
    probe_res = _run(
        PROBE_MODEL,
        "--from-json", str(trace_path),
        "--out", str(out / "artifacts" / "model_info.json"),
        "--model-name", "MiniDiT",
        "--mode", "inference",
    )
    assert probe_res.returncode == 0, probe_res.stderr
    minfo = json.loads((out / "artifacts" / "model_info.json").read_text(encoding="utf-8"))
    assert minfo["dit"]["num_layers"] == 12 and minfo["dit"]["layers"] == 12
    assert minfo["dit"]["denoise_steps"] == 10 and minfo["dit"]["steps"] == 10
    assert minfo["dit"]["cfg_multiplier"] == 2 and minfo["dit"]["cfg_mult"] == 2
    assert "audio_vae" in minfo["structure"]

    # P0 recall refresh consuming REAL env_info.json + REAL model_info.json
    p0_res = _run(ROUTE_TASK, "--task", "end_to_end", "--stage", "P0", "--out-dir", str(out))
    assert p0_res.returncode == 0, p0_res.stderr

    # Pipeline breakdown containing code comparison (< 0.5 ... >) must not trigger false placeholder error
    (out / "pipeline_breakdown.md").write_text(
        "# 调用链拆解\n\n"
        "## 1. 启动入口与运行模式\n"
        "- 入口：`scripts/run_infer.sh:3` -> `infer.py:3`\n"
        "- 模式：inference（用户已确认）；条件 `if x < 0.5 and y > 0.1:` 无占位符。\n\n"
        "## 2. Pipeline 阶段切分表\n"
        "| 阶段 | 模型/模块 | 源码 file:line | 输入 → 输出 | 打点位置 | 先验热点 |\n"
        "|---|---|---|---|---|---|\n"
        "| dit_denoise | DummyDiT | `infer.py:5` | latent -> latent | T1 / T2 | DiT |\n\n"
        "## 3. 模型结构拆解\n"
        "```text\n"
        "MiniDiT\n"
        "└── dit (model/dit.py:1)\n"
        "```\n\n"
        "| 组件 | 模型类/函数 | 定义位置 | 构造/加载点 | Pipeline 调用点 | Forward 入口 | 关键算子 | 证据/置信度 |\n"
        "|---|---|---|---|---|---|---|---|\n"
        "| dit | DummyDiT | `model/dit.py:1` | `infer.py:4` | `infer.py:6` | `model/dit.py:2` | RMSNorm `model/dit.py:3` | source / high |\n\n"
        "## 4. 调用流程图与打点位\n"
        "```text\n"
        "scripts/run_infer.sh:3 -> infer.py:3 -> DummyDiT.forward (model/dit.py:2) [T1/T2]\n"
        "```\n\n"
        "## 5. 未解决项\n"
        "- 无未解决动态入口（原因：全部调用已静态定位）。\n",
        encoding="utf-8",
    )
    chk_p1 = _run(CHECK_PIPELINE, "--out-dir", str(out), "--repo", str(repo))
    assert chk_p1.returncode == 0, chk_p1.stdout + chk_p1.stderr

    # --- P2: baseline_stats (inherits threshold from baseline.json) + prof/baseline + profile_summary ---
    _write_json(
        out / "baseline.json",
        {
            "schema_version": 1,
            "mode": "inference",
            "device": {"chip": "Ascend910B2", "cards": 4},
            "command": "bash scripts/run_infer.sh",
            "protocol": {"warmup_runs": 1, "measured_runs": 3, "denoise_steps": 10, "jitter_threshold_pct": 5.0, "probe_enabled": False},
            "runs": [{"run": 1, "e2e_ms": 1000.0}, {"run": 2, "e2e_ms": 1010.0}, {"run": 3, "e2e_ms": 990.0}],
            "baseline": {"metric": "e2e_ms", "mean_ms": 1000.0, "min_ms": 990.0, "max_ms": 1010.0, "jitter_pct": 2.0, "jitter_threshold_pct": 5.0, "valid": True},
            "stage_breakdown": {
                "probe_enabled": True,
                "run_count": 1,
                "stages": [
                    {"name": "dit_denoise", "mean_ms": 820.0, "share_pct": 82.0},
                    {"name": "vae_decode", "mean_ms": 180.0, "share_pct": 18.0},
                ],
            },
        },
    )
    bstat_res = _run(
        BASELINE_STATS,
        "--baseline", str(out / "baseline.json"),
        "--json-out", str(out / "artifacts" / "baseline_stats.json"),
    )
    assert bstat_res.returncode == 0, bstat_res.stderr
    bstat = json.loads((out / "artifacts" / "baseline_stats.json").read_text(encoding="utf-8"))
    assert bstat["threshold_pct"] == 5.0 and bstat["valid"] is True

    _write_prof_dir(out / "prof" / "baseline", "baseline", computing_us=700_000.0, free_us=250_000.0, transdata_us=100_000.0)
    psum_res = _run(PROFILE_SUMMARY, str(out / "prof" / "baseline"), "--json", str(out / "artifacts" / "profile_summary_baseline.json"))
    assert psum_res.returncode == 0, psum_res.stderr
    psum = json.loads((out / "artifacts" / "profile_summary_baseline.json").read_text(encoding="utf-8"))
    assert len(psum["step_trace_time"]["per_step"]) == 1  # Total row skipped
    layout_ops = psum["kernel_details"]["op_families"].get("layout_format", {}).get("top_ops", [])
    assert all("Conv2DTranspose" not in str(op) for op in layout_ops)

    # --- P3: calibrate_hardware -> compute_slo_bounds -> check_slo_feasibility ---
    meas_path = _write_json(tmp_path / "measured.json", {"cube_tflops": 260.0, "vector_tflops": 30.0, "hbm_bw_gb_s": 1350.0})
    cal_res = _run(
        CALIBRATE_HW,
        "--chip", "Ascend910B2", "--dtype", "bf16",
        "--measured-json", str(meas_path),
        "--out", str(out / "artifacts" / "hardware_calibration.json"),
    )
    assert cal_res.returncode == 0, cal_res.stderr

    slo_res = _run(
        COMPUTE_SLO,
        "--baseline", str(out / "baseline.json"),
        "--profile-dir", str(out / "prof" / "baseline"),
        "--model-info", str(out / "artifacts" / "model_info.json"),
        "--calibration", str(out / "artifacts" / "hardware_calibration.json"),
        "--chip", "Ascend910B2",
        "--metric", "e2e_ms", "--target", "<= 800", "--unit", "ms",
        "--out", str(out / "artifacts" / "slo_feasibility.json"),
    )
    assert slo_res.returncode == 0, slo_res.stdout + slo_res.stderr
    slo_data = json.loads((out / "artifacts" / "slo_feasibility.json").read_text(encoding="utf-8"))
    assert slo_data["bounds"]["T_hw_achievable"]["value_ms"] > 0
    assert slo_data["verdict"]["state"] in {"feasible", "marginal", "infeasible"}
    (out / "slo_feasibility.md").write_text(
        f"# SLO 可行性分析\n\n"
        f"## 1. SLO 判定结论\n- SLO 判定: `{slo_data['verdict']['state']}`\n\n"
        f"## 2. 基线与目标\n- baseline: 1000.0 ms, target: <= 800 ms\n\n"
        f"## 3. Roofline v2.0 三层下界\n- T_emp: {slo_data['bounds']['T_emp']['value_ms']} ms\n"
        f"- T_hw_achievable: {slo_data['bounds']['T_hw_achievable']['value_ms']} ms\n"
        f"- T_hw: {slo_data['bounds']['T_hw']['value_ms']} ms\n\n"
        f"## 4. 风险与建议\n- 继续 P4。\n",
        encoding="utf-8",
    )
    assert _run(CHECK_SLO, "--out-dir", str(out)).returncode == 0

    # --- P4: route P4 -> plan_p4_scouts (plan + merge with ID collision & lossy guard) -> check_optimization_analysis ---
    (out / "profiling_analysis.md").write_text("# Profiling\n- TransData 100ms, NonZero AI_CPU 35ms\n", encoding="utf-8")
    assert _run(ROUTE_TASK, "--task", "end_to_end", "--stage", "P4", "--out-dir", str(out)).returncode == 0
    sp_res = _run(PLAN_SCOUTS, "plan", "--out-dir", str(out), "--world-size", "4", "--round", "1")
    assert sp_res.returncode == 0, sp_res.stderr

    _write_json(
        out / "artifacts" / "p4_scouts" / "scout_cpu_host.json",
        {
            "round": 1,
            "expert_role": "cpu_host",
            "audited_components": [
                {"component": "host_runtime", "status": "verified_clean", "evidence_ref": "infer.py:3", "note": "checked host loop"},
            ],
            "items": [
                {
                    "id": "OA-01",
                    "name": "Eliminate NonZero sync",
                    "component": "dit_denoise",
                    "stage": "dit_denoise",
                    "category": "other",
                    "analysis_track": "both",
                    "file_line": "model/dit.py:3",
                    "evidence": [
                        {"type": "code", "ref": "model/dit.py:3", "detail": "nonzero sync"},
                        {"type": "profiling", "ref": "prof/baseline", "detail": "NonZero AI_CPU 35ms"},
                    ],
                    "expected_gain_pct": [4.0, 10.0],
                    "gain_basis": "profiling_share_x_elimination",
                    "confidence": "high",
                    "intrusion": "low",
                    "effort": "low",
                    "risk": "low",
                    "dependencies": [],
                    "rollback": "env flag",
                },
            ],
            "do_not_pursue": [],
        },
    )
    _write_json(
        out / "artifacts" / "p4_scouts" / "scout_npu_compute.json",
        {
            "round": 1,
            "expert_role": "npu_compute",
            "audited_components": [
                {"component": "vae_decode", "status": "verified_clean", "evidence_ref": "model/dit.py:2", "note": "vae already fused"},
            ],
            "items": [
                {
                    "id": "OA-01",  # Intentional cross-scout ID collision -> renamed OA-01__npu_compute
                    "name": "RMSNorm fusion",
                    "component": "dit_denoise",
                    "stage": "dit_denoise",
                    "category": "fusion",
                    "analysis_track": "both",
                    "file_line": "model/dit.py:3",
                    "evidence": [
                        {"type": "code", "ref": "model/dit.py:3", "detail": "unfused RMSNorm"},
                        {"type": "profiling", "ref": "prof/baseline", "detail": "TransData 100ms"},
                    ],
                    "expected_gain_pct": [5.0, 12.0],
                    "gain_basis": "profiling_share_x_elimination",
                    "confidence": "high",
                    "intrusion": "low",
                    "effort": "low",
                    "risk": "low",
                    "dependencies": [],
                    "rollback": "env flag",
                },
                {
                    "id": "OA-LOSSY",
                    "name": "Enable npu_quant_matmul FP4",
                    "component": "dit_denoise",
                    "stage": "dit_denoise",
                    "category": "fusion",
                    "analysis_track": "code_logic",
                    "file_line": "model/dit.py:2",
                    "evidence": "FP4 matmul",
                    "expected_gain_pct": [15.0, 25.0],
                    "gain_basis": "roofline",
                    "confidence": "medium",
                    "intrusion": "high",
                    "effort": "medium",
                    "risk": "high",
                    "dependencies": [],
                    "rollback": "env flag",
                },
            ],
            "do_not_pursue": [],
        },
    )
    sm_res = _run(PLAN_SCOUTS, "merge", "--out-dir", str(out), "--write-md")
    assert sm_res.returncode == 0, sm_res.stdout + sm_res.stderr
    oa_data = json.loads((out / "artifacts" / "optimization_analysis.json").read_text(encoding="utf-8"))
    oa_ids = [it["id"] for it in oa_data["items"]]
    assert "OA-01" in oa_ids and "OA-01__npu_compute" in oa_ids
    assert "OA-LOSSY" not in oa_ids
    assert any("OA-LOSSY" in d.get("name", "") for d in oa_data.get("do_not_pursue", []))
    assert _run(CHECK_OPT, "--out-dir", str(out)).returncode == 0

    # --- P5a -> P4 Review -> P5b ---
    pe_res = _run(PLAN_EXPERTS, "--out-dir", str(out), "--devices", "0-3", "--world-size", "4")
    assert pe_res.returncode == 0, pe_res.stderr
    ep_data = json.loads((out / "artifacts" / "expert_plan.json").read_text(encoding="utf-8"))
    assert ep_data["lossless_only"] is True

    # Lease lifecycle on OA-01
    assert _run(LEASE_MGR, "acquire", "--out-dir", str(out), "--item-id", "OA-01", "--devices", "0").returncode == 0
    assert _run(LEASE_MGR, "run", "--out-dir", str(out), "--item-id", "OA-01", "--timeout", "10", "--", sys.executable, "-c", "print('ok')").returncode == 0
    assert _run(LEASE_MGR, "release", "--out-dir", str(out), "--item-id", "OA-01").returncode == 0

    # Experiment reports: OA-01 passes, OA-01__npu_compute fails precision in screening -> flows to rollback
    _write_json(
        out / "artifacts" / "experiment_reports.json",
        {
            "schema_version": "1.0",
            "mode": "inference",
            "optimization_analysis_ref": "artifacts/optimization_analysis.json",
            "reports": [
                {
                    "id": "OA-01",
                    "status": "completed",
                    "expert_role": "cpu_host",
                    "edit_layer": 1,
                    "experiment_type": "code_logic",
                    "analysis_track": "both",
                    "change_summary": "eliminate nonzero",
                    "change_scope": ["model/dit.py:3"],
                    "rollback": "env flag",
                    "execution": {
                        "phase": "screening",
                        "device": {"npu_id": 0, "ascend_rt_visible_devices": "0", "exclusive": True},
                        "worktree": "/tmp/wt_oa01",
                        "cards_before": "artifacts/tests/OA-01/cards_before.json",
                        "cards_after": "artifacts/tests/OA-01/cards_after.json",
                    },
                    "performance": {
                        "metric": "e2e_ms",
                        "baseline_value": 1000.0,
                        "candidate_value": 920.0,
                        "gain_pct": 8.0,
                        "jitter_pct": 1.0,
                        "jitter_threshold_pct": 5.0,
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
                    "expectation": {"expected_gain_pct": [4.0, 10.0], "met": "yes", "reason": "8% in [4,10]"},
                },
                {
                    "id": "OA-01__npu_compute",
                    "status": "completed",
                    "expert_role": "npu_compute",
                    "edit_layer": 2,
                    "experiment_type": "fusion_op",
                    "analysis_track": "both",
                    "change_summary": "rmsnorm fusion",
                    "change_scope": ["model/dit.py:3"],
                    "rollback": "env flag",
                    "execution": {
                        "phase": "screening",
                        "device": {"npu_id": 1, "ascend_rt_visible_devices": "1", "exclusive": True},
                        "worktree": "/tmp/wt_oa02",
                        "cards_before": "artifacts/tests/OA-02/cards_before.json",
                        "cards_after": "artifacts/tests/OA-02/cards_after.json",
                    },
                    "performance": {
                        "metric": "e2e_ms",
                        "baseline_value": 1000.0,
                        "candidate_value": 930.0,
                        "gain_pct": 7.0,
                        "jitter_pct": 1.2,
                        "jitter_threshold_pct": 5.0,
                        "repeat_count": 3,
                        "significant": True,
                    },
                    "precision": {"checked": True, "metric": "cosine", "threshold": 0.999, "passed": False},
                    "p6_gate": {
                        "passed": False,
                        "precision_passed": False,
                        "other_impacts": [{"name": "memory", "detail": "ok", "passed": True}],
                        "notes": "cosine 0.991 < 0.999",
                    },
                    "expectation": {"expected_gain_pct": [5.0, 12.0], "met": "no", "reason": "precision failed"},
                },
            ],
        },
    )
    for rid in ("OA-01", "OA-01__npu_compute"):
        p = out / "experiment_reports" / f"{rid}.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            f"# 实验报告 {rid}\n## 1. 概述\n## 4. 性能结果\n## 5. 精度结果\n## 6. P6 安全实施红线\n## 8. 结论与建议\n## 9. 回退\n",
            encoding="utf-8",
        )

    chk_exp = _run(CHECK_EXP, "--out-dir", str(out))
    assert chk_exp.returncode == 0, chk_exp.stdout + chk_exp.stderr
    assert any("精度未通过" in w for w in json.loads(chk_exp.stdout)["warnings"])

    rev_res = _run(REVIEW_EXP, "--out-dir", str(out))
    assert rev_res.returncode == 0, rev_res.stdout + rev_res.stderr
    rev_data = json.loads((out / "artifacts" / "experiment_review.json").read_text(encoding="utf-8"))
    verdicts = {r["id"]: r["verdict"] for r in rev_data["reviews"]}
    assert verdicts["OA-01"] == "accept"
    assert verdicts["OA-01__npu_compute"] == "rollback"

    # P5b stack init -> record -> status
    assert _run(STACK_P5B, "init", "--out-dir", str(out)).returncode == 0
    rec_p5b = _run(
        STACK_P5B, "record", "--out-dir", str(out),
        "--item-id", "OA-01", "--stacked-gain-pct", "7.8",
        "--cumulative-gain-pct", "7.8", "--p6-passed", "true", "--significant", "true",
    )
    assert rec_p5b.returncode == 0, rec_p5b.stdout + rec_p5b.stderr
    st_p5b = json.loads(_run(STACK_P5B, "status", "--out-dir", str(out)).stdout)
    assert st_p5b["active_stack_ids"] == ["OA-01"]

    # --- P7: real opt(01) + reverted opt(02) -> make_patches -> verify_stack (shell syntax) -> compare_outputs dir ---
    (repo / "model" / "dit.py").write_text(
        "class DummyDiT:\n"
        "    def forward(self, x):\n"
        "        # opt(01) eliminate nonzero\n"
        "        return x * 1.0\n",
        encoding="utf-8",
    )
    _git(repo, "add", "model/dit.py")
    _git(repo, "commit", "-m", "opt(01): eliminate nonzero")

    (repo / "model" / "dit.py").write_text(
        "class DummyDiT:\n"
        "    def forward(self, x):\n"
        "        # opt(02) bad rmsnorm\n"
        "        return x * 2.0\n",
        encoding="utf-8",
    )
    _git(repo, "add", "model/dit.py")
    _git(repo, "commit", "-m", "opt(02): bad rmsnorm")
    _git(repo, "revert", "--no-edit", "HEAD")

    mp_res = _run(MAKE_PATCHES, "--repo", str(repo), "--base", base_sha, "--output", str(out / "patches"))
    assert mp_res.returncode == 0, mp_res.stdout + mp_res.stderr
    idx_data = json.loads((out / "patches" / "index.json").read_text(encoding="utf-8"))
    indiv_patches = [p for p in idx_data if p.get("number") != "all"]
    assert isinstance(idx_data, list) and len(indiv_patches) == 1  # opt(02) excluded because reverted!
    assert "opt(01)" in indiv_patches[0]["subject"]

    smoke_cmd = (
        f'set "OPT_FLAG=1" && "{sys.executable}" infer.py && echo SHELL_OK'
        if sys.platform == "win32"
        else f"OPT_FLAG=1 {sys.executable} infer.py && echo SHELL_OK"
    )
    vs_res = _run(
        VERIFY_STACK,
        "--repo", str(repo), "--base", base_sha,
        "--patches", str(out / "patches"),
        "--smoke-command", smoke_cmd,
    )
    assert vs_res.returncode == 0, vs_res.stdout + vs_res.stderr
    assert "SHELL_OK" in vs_res.stdout

    # Directory-mode compare_outputs (no --gate-tier -> default pass=True)
    ref_dir = tmp_path / "ref_dumps"
    cand_dir = tmp_path / "cand_dumps"
    ref_dir.mkdir()
    cand_dir.mkdir()
    arr = np.linspace(0.1, 1.0, 64, dtype=np.float32)
    np.save(ref_dir / "out0.npy", arr)
    np.save(cand_dir / "out0.npy", arr + 1e-6)
    cmp_res = _run(COMPARE_OUT, str(ref_dir), str(cand_dir), "--json", str(out / "artifacts" / "precision" / "precision_report.json"))
    assert cmp_res.returncode == 0, cmp_res.stdout + cmp_res.stderr
    cmp_data = json.loads((out / "artifacts" / "precision" / "precision_report.json").read_text(encoding="utf-8"))
    assert cmp_data["type"] == "directory" and cmp_data["pass"] is True

    # --- P7.5: prof/final -> profile_compare -> validate_artifacts P7.5 ---
    _write_prof_dir(out / "prof" / "final", "final", computing_us=680_000.0, free_us=200_000.0, transdata_us=20_000.0)
    pc_res = _run(
        PROFILE_COMPARE,
        "--baseline", str(out / "prof" / "baseline"),
        "--final", str(out / "prof" / "final"),
        "--json", str(out / "artifacts" / "profile_compare.json"),
    )
    assert pc_res.returncode == 0, pc_res.stderr
    pc_data = json.loads((out / "artifacts" / "profile_compare.json").read_text(encoding="utf-8"))
    assert "op_families" in pc_data
    assert pc_data["delta"]["total_us"] < 0 and pc_data["delta"]["step_trace_time_ms"]["total_us"] < 0

    (out / "final_profiling_analysis.md").write_text("# Final Profiling\n- TransData 100ms -> 20ms (-80%)\n", encoding="utf-8")
    (out / "optimization_verification.md").write_text(
        "# 优化生效矩阵\n\n"
        "| id | 预期签名 | baseline 证据 | final 证据 | 收益 | 状态 |\n"
        "|---|---|---|---|---|---|\n"
        "| OA-01 | TransData 下降 | TransData 100.0 ms | TransData 20.0 ms (-80%), P7 全栈净收益 +8.0% | +8.0% | mechanism_verified |\n",
        encoding="utf-8",
    )
    vp75_ok = _run(VALIDATE, "--out-dir", str(out), "--stage", "P7.5")
    assert vp75_ok.returncode == 0, vp75_ok.stdout + vp75_ok.stderr

    # --- P8: cost_ledger -> validate P8 -> finalize_deliverables (archive + idempotent re-run) -> harvest --draft ---
    assert _run(
        COST_LEDGER, "record", "--out-dir", str(out),
        "--phase", "P5", "--outcome", "accepted",
        "--npu-seconds", "120", "--num-cards", "1",
        "--llm-input-tokens", "5000", "--llm-output-tokens", "1000",
        "--opt-id", "OA-01",
    ).returncode == 0

    (out / "final_report.md").write_text(
        "# 最终调优报告\n\n"
        "## 1. 结论\n优化后 vs 基线 收益 +8.0%。\n\n"
        "## 2. 环境与基线\n1000 ms。\n\n"
        "## 3. 调用链与瓶颈\nDiT 82%。\n\n"
        "## 4. SLO 与 Roofline\nRoofline T_hw 已验证。\n\n"
        "## 5. 优化点与实验\nOA-01 接受。\n\n"
        "## 6. 精度验收\ncosine >= 0.999。\n\n"
        "## 7. P7.5 复核\nTransData -80%。\n\n"
        "## 8. 交付清单与回退\npatches/all.patch；Roofline T_hw 达成率。\n",
        encoding="utf-8",
    )
    _write_json(
        out / "final_summary.json",
        {
            "schema_version": "1.0",
            "model": {"name": "MiniDiT", "type": "DiT"},
            "mode": "inference",
            "baseline": {"metric": "e2e_ms", "value": 1000.0},
            "final": {"metric": "e2e_ms", "value": 920.0},
            "gain_pct": 8.0,
            "precision": {"passed": True, "cosine": 0.9999},
            "p7_5": {"passed": True, "verified": 1, "failed": 0},
            "patches": ["patches/001-opt-01-eliminate-nonzero.patch"],
            "conclusion": "SLO achieved with +8.0% E2E gain.",
            "generated_at": "2026-12-27T00:00:00Z",
        },
    )
    (out / "precision_report.md").write_text("# 精度报告\nPASS\n", encoding="utf-8")
    (out / "stack_verification.md").write_text("# 全栈复测\nPASS\n", encoding="utf-8")
    (out / "optimization_ledger.md").write_text("# 台账\nOA-01 kept\n", encoding="utf-8")
    (out / "baseline_report.md").write_text("# 基线报告\n1000ms\n", encoding="utf-8")

    v_p8 = _run(VALIDATE, "--out-dir", str(out), "--stage", "P8")
    assert v_p8.returncode == 0, v_p8.stdout

    # Run R5 harvest --draft + harvest before --prune (real prune safety gate!)
    dr = _run(HARVEST, "--out-dir", str(out), "--draft")
    assert dr.returncode == 0, dr.stderr
    _write_json(out / "agent" / "experience_candidates.json", [])
    hv = _run(HARVEST, "--out-dir", str(out), "--store", str(tmp_path / "tmp_exp_store"))
    assert hv.returncode == 0, hv.stdout + hv.stderr

    # Finalize with --prune + --archive-dir (outside out_dir)
    arch_dir = tmp_path / "archive"
    fin1 = _run(FINALIZE, "--out-dir", str(out), "--prune", "--archive-dir", str(arch_dir))
    assert fin1.returncode == 0, fin1.stdout + fin1.stderr
    html1 = (out / "final_report.html").read_text(encoding="utf-8")
    assert 'id="npu-skills-deliverable-meta"' in html1
    assert (arch_dir / "artifacts" / "profile_compare.json").is_file()

    # Re-run finalize_deliverables.py after --prune -> idempotent guard must preserve existing HTML
    fin2 = _run(FINALIZE, "--out-dir", str(out))
    assert fin2.returncode == 0, fin2.stdout + fin2.stderr
    fin2_json = json.loads(fin2.stdout)
    assert fin2_json.get("already_pruned") is True
    assert fin2_json.get("rebuilt_html") is False
    assert (out / "final_report.html").read_text(encoding="utf-8") == html1


def test_p0_p1_targeted_regressions(tmp_path: Path):
    """Targeted regression tests for version boundary, strict inputs, NaN/zero compare, and sop_state replan dedup."""
    # 1. experience.py: 8.1 must NOT match 8.10; last_verified DESC tie-breaker; full-JSON private-path scan
    store = tmp_path / "exp_store"
    _write_json(
        store / "optimization" / "npu_compute.json",
        [
            {
                "id": "opt-v81",
                "category": "optimization",
                "expert_scope": "npu_compute",
                "expert_role": "npu_compute",
                "edit_layer": 2,
                "precision_impact": "lossless",
                "polarity": "positive",
                "title": "CANN 8.1 rule",
                "symptom": "rmsnorm slow",
                "action": "use fusion",
                "confidence": "observed",
                "last_verified": "2026-01-01",
                "applies_to": {"cann_versions": ["8.1"]},
            },
            {
                "id": "opt-newer",
                "category": "optimization",
                "expert_scope": "npu_compute",
                "expert_role": "npu_compute",
                "edit_layer": 2,
                "precision_impact": "lossless",
                "polarity": "positive",
                "title": "Newer RMSNorm rule",
                "symptom": "rmsnorm slow",
                "action": "use fusion v2",
                "confidence": "observed",
                "last_verified": "2026-12-20",
                "applies_to": {"cann_versions": ["8.10"]},
            },
            {
                "id": "opt-older",
                "category": "optimization",
                "expert_scope": "npu_compute",
                "expert_role": "npu_compute",
                "edit_layer": 2,
                "precision_impact": "lossless",
                "polarity": "positive",
                "title": "Older RMSNorm rule",
                "symptom": "rmsnorm slow",
                "action": "use fusion v1",
                "confidence": "observed",
                "last_verified": "2026-02-01",
                "applies_to": {"cann_versions": ["8.10"]},
            },
        ],
    )
    out_q = tmp_path / "q.json"
    res_q = _run(EXPERIENCE, "--store", str(store), "search", "--query", "rmsnorm", "--cann", "8.10.0", "--json", str(out_q))
    assert res_q.returncode == 0, res_q.stderr
    ids = [e["id"] for e in json.loads(out_q.read_text(encoding="utf-8"))]
    assert "opt-v81" not in ids
    assert ids == ["opt-newer", "opt-older"]

    # Reject private path inside evidence JSON and anti_pattern without failure_boundary
    bad_ev = _run(
        EXPERIENCE, "--store", str(store), "add",
        "--category", "optimization", "--title", "Leaked path",
        "--symptom", "slow", "--action", "fix",
        "--evidence", '{"source": "/home/alice/run/log.json"}',
    )
    assert bad_ev.returncode != 0
    bad_ap = _run(
        EXPERIENCE, "--store", str(store), "add",
        "--category", "optimization", "--title", "Missing boundary",
        "--symptom", "slow", "--action", "avoid",
        "--polarity", "anti_pattern",
    )
    assert bad_ap.returncode != 0

    # 2. check_task_inputs.py: reject <= 0 target and out-of-range thresholds
    bad_tgt = _run(
        CHECK_INPUTS, "--task", "end_to_end", "--mode", "inference",
        "--repo", str(tmp_path), "--entry", "run.sh", "--devices", "0",
        "--out-dir", str(tmp_path / "bad_out"), "--metric", "e2e_ms", "--target", "<= 0",
    )
    assert bad_tgt.returncode != 0

    bad_prec = _run(
        CHECK_INPUTS, "--task", "end_to_end", "--mode", "inference",
        "--repo", str(tmp_path), "--entry", "run.sh", "--devices", "0",
        "--out-dir", str(tmp_path / "bad_out2"), "--metric", "e2e_ms", "--target", "<= 100",
        "--precision-threshold", "1.5",
    )
    assert bad_prec.returncode != 0

    # 3. compare_outputs.py: NaN/Inf, zero-vs-nonzero, and strict RFC 8259 JSON (no Infinity)
    a_ok = tmp_path / "a.npy"
    b_nan = tmp_path / "b_nan.npy"
    b_zero = tmp_path / "b_zero.npy"
    np.save(a_ok, np.array([1.0, 2.0, 3.0], dtype=np.float32))
    np.save(b_nan, np.array([1.0, np.nan, 3.0], dtype=np.float32))
    np.save(b_zero, np.array([0.0, 0.0, 0.0], dtype=np.float32))

    r_nan = _run(COMPARE_OUT, str(a_ok), str(b_nan), "--json", str(tmp_path / "nan.json"))
    assert r_nan.returncode == 1
    assert json.loads((tmp_path / "nan.json").read_text(encoding="utf-8"))["pass"] is False

    r_zero = _run(COMPARE_OUT, str(a_ok), str(b_zero), "--json", str(tmp_path / "zero.json"))
    assert r_zero.returncode == 1
    assert json.loads((tmp_path / "zero.json").read_text(encoding="utf-8"))["pass"] is False

    r_ident = _run(COMPARE_OUT, str(a_ok), str(a_ok), "--json", str(tmp_path / "ident.json"))
    assert r_ident.returncode == 0
    ident_raw = (tmp_path / "ident.json").read_text(encoding="utf-8")
    assert "Infinity" not in ident_raw and "NaN" not in ident_raw
    ident_obj = json.loads(ident_raw)
    assert ident_obj["pass"] is True

    # 4. check_training_invariants.py: empty {} and missing candidate keys fail closed
    empty_p = _write_json(tmp_path / "empty.json", {})
    assert _run(CHECK_TRAIN_INV, "--baseline", str(empty_p), "--candidate", str(empty_p)).returncode == 1

    base_tr = _write_json(tmp_path / "base_tr.json", {"global_batch_size": 32, "optimizer_steps": 20, "dtype": "torch.bfloat16", "loss": 1.5, "grad_norm": 0.8})
    cand_miss = _write_json(tmp_path / "cand_miss.json", {"loss": 1.51})
    assert _run(CHECK_TRAIN_INV, "--baseline", str(base_tr), "--candidate", str(cand_miss)).returncode == 1

    cand_alias = _write_json(tmp_path / "cand_alias.json", {"global_batch_size": 32, "optimizer_steps": 20, "dtype": "bf16", "loss": 1.51, "grad_norm": 0.81})
    assert _run(CHECK_TRAIN_INV, "--baseline", str(base_tr), "--candidate", str(cand_alias)).returncode == 0

    # 5. sop_state.py: consumed_replan_keys prevents sticky Round 1 conflict pairs from looping forever
    out_st = tmp_path / "sop_loop"
    assert _run(SOP_STATE, "init", "--out-dir", str(out_st), "--repo", str(tmp_path), "--target", "best_effort").returncode == 0
    for st in ("P1", "P2", "P3", "P4", "P5"):
        assert _run(SOP_STATE, "advance", "--out-dir", str(out_st), "--to", st).returncode == 0
    _write_json(out_st / "artifacts" / "p5b_stack.json", {"stack_conflict_pairs": [{"round": 1, "winner_id": "A", "loser_id": "B"}]})
    nr1 = _run(SOP_STATE, "next-round", "--out-dir", str(out_st), "--gain-pct", "0.5", "--remaining-candidates", "0")
    assert nr1.returncode == 0, nr1.stderr
    nr1_data = json.loads(nr1.stdout)
    assert nr1_data["action"] == "continue" and nr1_data["auto_detected_replan_seeds"] == 1
    # Second low-gain round with the SAME old Round 1 conflict pair must NOT keep looping!
    assert _run(SOP_STATE, "advance", "--out-dir", str(out_st), "--to", "P5").returncode == 0
    nr2 = _run(SOP_STATE, "next-round", "--out-dir", str(out_st), "--gain-pct", "0.5", "--remaining-candidates", "0")
    assert nr2.returncode == 0, nr2.stderr
    nr2_data = json.loads(nr2.stdout)
    assert nr2_data["auto_detected_replan_seeds"] == 0
    assert nr2_data["action"] == "stop_exhausted"

    # 6. validate_artifacts.py: training jitter > threshold is an error + negated pseudo-evidence rejected
    out_val = tmp_path / "val_neg"
    _write_json(
        out_val / "baseline.json",
        {
            "mode": "training",
            "protocol": {"total_steps": 20, "warmup_steps": 10, "measure_steps": 10, "jitter_threshold_pct": 5.0},
            "step_times": [{"step": i, "time_ms": 900.0 if i % 2 else 1100.0} for i in range(11, 21)],
            "baseline": {"metric": "s_per_step", "mean_s_per_step": 1.0, "jitter_pct": 12.0, "jitter_threshold_pct": 5.0, "valid": True},
        },
    )
    vp2 = _run(VALIDATE, "--out-dir", str(out_val), "--stage", "P2")
    assert vp2.returncode == 1
    assert any("抖动" in e for e in json.loads(vp2.stdout)["errors"])

    _write_prof_dir(out_val / "prof" / "baseline", "baseline", 700_000.0, 200_000.0, 100_000.0)
    _write_prof_dir(out_val / "prof" / "final", "final", 700_000.0, 200_000.0, 100_000.0)
    _write_json(out_val / "artifacts" / "profile_compare.json", {"step_trace_time": {}})
    (out_val / "final_profiling_analysis.md").write_text("# Final\n", encoding="utf-8")
    (out_val / "optimization_verification.md").write_text(
        "| id | sig | base | final | gain | 状态 |\n"
        "|---|---|---|---|---|---|\n"
        "| OA-01 | TransData | 100ms | 未在 P7 验证，无净收益 | 0% | mechanism_verified |\n",
        encoding="utf-8",
    )
    vp75 = _run(VALIDATE, "--out-dir", str(out_val), "--stage", "P7.5")
    assert vp75.returncode == 1
    assert any("mechanism_verified" in e for e in json.loads(vp75.stdout)["errors"])

