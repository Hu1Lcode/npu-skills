"""Roofline v2.0 unit tests:
- Built-in Ascend 4D chip spec catalog lookup
- Hardware calibration & anomaly detection (healthy / throttled / mismatch)
- Piecewise additive Roofline for DiT inference (TE + DiT + VAE + CPU) & training (incl. recompute, optimizer, comm)
- Fixed 6-bucket kernel_details analysis (training step_divisor, profiler scale, eliminable_overhead floor=0)
- P3 -> P4 diagnosis recommendations & check_slo_feasibility.py v2.0 validation
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills" / "npu-optimization-analysis" / "scripts"
CALIBRATE = SCRIPTS / "calibrate_hardware.py"
COMPUTE_SLO = SCRIPTS / "compute_slo_bounds.py"
CHECK_SLO = SCRIPTS / "check_slo_feasibility.py"


def run_script(script: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, header: list[str], rows: list[list]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def make_baseline(tmp_path: Path, mode="inference", mean_val=1000.0, stages=None) -> Path:
    path = tmp_path / "baseline.json"
    if mode == "inference":
        payload = {
            "mode": "inference",
            "baseline": {"metric": "e2e_ms", "mean_ms": mean_val, "valid": True},
        }
    else:
        payload = {
            "mode": "training",
            "baseline": {"metric": "s_per_step", "mean_s_per_step": mean_val, "valid": True},
        }
    if stages:
        payload["stage_breakdown"] = {"stages": stages}
    write_json(path, payload)
    return path


def test_calibrate_hardware_healthy_and_anomalies(tmp_path: Path):
    # Healthy Ascend910B1 (~80% of spec)
    ok_m = tmp_path / "ok.json"
    write_json(ok_m, {"cube_tflops": 320.0, "hbm_bandwidth_gbps": 1440.0, "vector_tflops": 18.0})
    r_ok = run_script(
        CALIBRATE, "--chip", "Ascend 910B1", "--dtype", "bf16",
        "--measured-json", str(ok_m), "--out", str(tmp_path / "cal_ok.json"),
    )
    assert r_ok.returncode == 0, r_ok.stderr
    d_ok = json.loads((tmp_path / "cal_ok.json").read_text(encoding="utf-8"))
    assert d_ok["chip"] == "Ascend910B1"
    assert d_ok["hardware_anomaly"] is False
    assert d_ok["status"] == "ok"

    # Throttled / degraded (30% of spec -> exit code 3)
    bad_m = tmp_path / "bad.json"
    write_json(bad_m, {"cube_tflops": 120.0, "hbm_bandwidth_gbps": 600.0})
    r_bad = run_script(
        CALIBRATE, "--chip", "Ascend910C", "--dtype", "bf16",
        "--measured-json", str(bad_m), "--out", str(tmp_path / "cal_bad.json"),
    )
    assert r_bad.returncode == 3
    d_bad = json.loads((tmp_path / "cal_bad.json").read_text(encoding="utf-8"))
    assert d_bad["hardware_anomaly"] is True
    assert len(d_bad["anomaly_reasons"]) >= 2

    # Chip mismatch (> 135% of 910B4 spec -> exit code 3)
    hi_m = tmp_path / "hi.json"
    write_json(hi_m, {"cube_tflops": 450.0, "hbm_bandwidth_gbps": 1900.0})
    r_hi = run_script(
        CALIBRATE, "--chip", "Ascend910B4", "--dtype", "bf16",
        "--measured-json", str(hi_m), "--out", str(tmp_path / "cal_hi.json"),
    )
    assert r_hi.returncode == 3
    assert json.loads((tmp_path / "cal_hi.json").read_text(encoding="utf-8"))["hardware_anomaly"] is True


def test_piecewise_roofline_dit_inference(tmp_path: Path):
    out_dir = tmp_path / "out"
    prof = out_dir / "prof" / "baseline"
    write_csv(prof / "step_trace_time.csv",
              ["Computing", "Communication(Not Overlapped)", "Free"],
              [[800_000, 0, 200_000]])
    baseline = make_baseline(
        tmp_path, mode="inference", mean_val=1000.0,
        stages=[
            {"name": "preprocess", "mean_ms": 20.0},
            {"name": "prompt_encode", "mean_ms": 100.0},
            {"name": "dit_denoise", "mean_ms": 700.0},
            {"name": "vae_decode", "mean_ms": 150.0},
            {"name": "postprocess", "mean_ms": 30.0},
        ],
    )
    model_info = tmp_path / "model_info.json"
    write_json(model_info, {
        "dtype": "bf16",
        "text_encoder": {"batch_size": 1, "seq_len": 256, "hidden_size": 1024, "num_layers": 12},
        "dit": {"batch_size": 1, "seq_len": 4096, "hidden_size": 2048, "num_layers": 28,
                "denoise_steps": 10, "cfg_multiplier": 2.0, "tp": 1, "sp": 1},
        "vae": {"output_elements": 1 * 3 * 512 * 512, "channels": 128, "num_blocks": 6},
        "cpu_overhead": {"min_floor_ms": 10.0},
    })
    out_json = out_dir / "artifacts" / "slo_feasibility.json"
    res = run_script(
        COMPUTE_SLO,
        "--baseline", str(baseline), "--profile-dir", str(prof),
        "--model-info", str(model_info), "--chip", "Ascend910B1",
        "--metric", "e2e_ms", "--target", "<= 900", "--unit", "ms",
        "--out", str(out_json),
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "2.0"
    assert payload["hardware"]["chip"] == "Ascend910B1"
    assert payload["bounds"]["T_hw"]["method"] == "piecewise_roofline"
    assert payload["bounds"]["T_hw_achievable"]["value_ms"] >= payload["bounds"]["T_hw"]["value_ms"]
    stages = {s["stage"] for s in payload["stage_bounds"]}
    assert {"text_encoder", "dit", "vae", "cpu_framework_overhead"} == stages

    # check_slo_feasibility.py validates v2.0 payload
    (out_dir / "slo_feasibility.md").write_text(
        "# SLO\n## 1.\n## 2.\n## 3.\n## 4.\nT_emp T_hw SLO 判定\n", encoding="utf-8"
    )
    chk = run_script(CHECK_SLO, "--out-dir", str(out_dir))
    assert chk.returncode == 0, chk.stdout + chk.stderr


def test_piecewise_roofline_dit_training_with_comm_and_anomaly(tmp_path: Path):
    out_dir = tmp_path / "out"
    prof = out_dir / "prof" / "baseline"
    write_csv(prof / "step_trace_time.csv",
              ["Computing", "Communication(Not Overlapped)", "Free"],
              [[1_500_000, 300_000, 200_000], [1_500_000, 300_000, 200_000]])
    baseline = make_baseline(
        tmp_path, mode="training", mean_val=2.0,
        stages=[
            {"name": "dataloader", "mean_ms": 80.0},
            {"name": "forward.dit", "mean_ms": 600.0},
            {"name": "optimizer", "mean_ms": 120.0},
        ],
    )
    model_info = tmp_path / "model_info.json"
    write_json(model_info, {
        "dtype": "bf16",
        "dit": {"batch_size": 1, "seq_len": 4096, "hidden_size": 2048, "num_layers": 24,
                "tp": 2, "sp": 2, "dp": 2, "recompute": True},
    })
    cal_path = tmp_path / "cal.json"
    write_json(cal_path, {
        "schema_version": "2.0", "chip": "Ascend910C", "status": "anomaly",
        "hardware_anomaly": True, "anomaly_reasons": ["Cube 实测严重低于规格"],
        "ratios": {"cube": 0.35},
        "spec": {"cube_peak_tflops": 376.0, "vector_peak_tflops": 24.0,
                 "peak_hbm_bandwidth_gbps": 1600.0, "comm_bandwidth_gbps": 280.0,
                 "achievable_factors": {"cube": 0.8, "vector": 0.7, "hbm": 0.8, "comm": 0.8}},
        "achievable_peaks": {"cube_tflops": 131.6, "vector_tflops": 16.8,
                             "hbm_bandwidth_gbps": 1280.0, "comm_bandwidth_gbps": 224.0},
    })
    out_json = out_dir / "artifacts" / "slo_feasibility.json"
    res = run_script(
        COMPUTE_SLO,
        "--baseline", str(baseline), "--profile-dir", str(prof),
        "--model-info", str(model_info), "--calibration", str(cal_path),
        "--metric", "s_per_step", "--target", "<= 1.5", "--unit", "s",
        "--out", str(out_json),
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    stages = {s["stage"]: s for s in payload["stage_bounds"]}
    assert "optimizer" in stages
    assert stages["dit"]["t_comm_ms"] > 0
    assert payload["hardware"]["calibration"]["hardware_anomaly"] is True
    assert any("硬件标定异常" in r for r in payload["verdict"]["reasons"])


def test_kernel_roofline_fixes_all_three_v1_bugs(tmp_path: Path):
    """Bug 1: training divides by step_count (2 steps -> /2).
    Bug 2: profiler overhead scaling applied (profile_total 2000ms > baseline 1000ms -> scale 0.5).
    Bug 3: AICPU / TransData / Cast classified as eliminable_overhead with floor_ms == 0.
    """
    out_dir = tmp_path / "out"
    prof = out_dir / "prof" / "baseline"
    # 2 training steps, each total = 2000ms (2x baseline 1000ms -> scale = 0.5)
    write_csv(prof / "step_trace_time.csv",
              ["Computing", "Communication(Not Overlapped)", "Free"],
              [[1_800_000, 0, 200_000], [1_800_000, 0, 200_000]])
    # 2 steps in kernel_details: per step = 400ms Cube (ratio 0.8), 400ms AICPU, 200ms TransData
    write_csv(prof / "kernel_details.csv",
              ["Step Id", "Task Type", "Name", "Duration(us)", "aic_mac_ratio", "aiv_vec_ratio", "mte2_ratio"],
              [
                  ["1", "AI_CORE", "MatMulV2", "400000", "0.80", "0.0", "0.2"],
                  ["1", "AI_CPU", "RmsNormAicpu", "400000", "", "", ""],
                  ["1", "AI_VECTOR_CORE", "TransData", "200000", "0.0", "0.0", "0.95"],
                  ["2", "AI_CORE", "MatMulV2", "400000", "0.80", "0.0", "0.2"],
                  ["2", "AI_CPU", "RmsNormAicpu", "400000", "", "", ""],
                  ["2", "AI_VECTOR_CORE", "TransData", "200000", "0.0", "0.0", "0.95"],
              ])
    baseline = make_baseline(tmp_path, mode="training", mean_val=1.0)
    out_json = out_dir / "artifacts" / "slo_feasibility.json"
    res = run_script(
        COMPUTE_SLO,
        "--baseline", str(baseline), "--profile-dir", str(prof),
        "--metric", "s_per_step", "--target", "<= 0.5", "--unit", "s",
        "--out", str(out_json),
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    kr = payload["kernel_roofline"]
    assert kr["step_divisor"] == 2.0
    assert kr["scale_applied"] == 0.5
    elim = kr["by_bucket"]["eliminable_overhead"]
    assert elim["floor_ms"] == 0.0
    # 600ms/step * scale 0.5 = 300ms
    assert abs(elim["duration_ms"] - 300.0) < 0.01
    # Floor = 400ms * 0.8 * scale 0.5 = 160ms (NOT 2 steps * 400 * 0.8 + TransData!)
    assert abs(payload["bounds"]["T_hw"]["value_ms"] - 160.0) < 0.01
    assert any("AICPU" in d for d in payload["roofline_diagnosis"]["recommended_directions"])



def test_calibrate_hardware_vector_bench_uses_chained_fma():
    src = (ROOT / "skills" / "npu-optimization-analysis" / "scripts" / "calibrate_hardware.py").read_text(encoding="utf-8")
    assert "inner_steps" in src
    assert "2.0 * vnumel * inner_steps" in src
    assert "silu(vx)" not in src
