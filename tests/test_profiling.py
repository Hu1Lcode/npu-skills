"""npu-profiling 脚本的回归测试：profile_summary 列名兼容性。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE_SUMMARY = ROOT / "skills" / "npu-profiling" / "scripts" / "profile_summary.py"


def test_profile_summary_falls_back_to_accelerator_core(tmp_path: Path):
    """kernel_details.csv 无 Task Type 时，按 Accelerator Core 聚合 by_task。"""
    prof = tmp_path / "prof"
    prof.mkdir()
    (prof / "kernel_details.csv").write_text(
        "Name,Accelerator Core,Duration(us)\n"
        "k1,AI_CORE,100\n"
        "k2,MIX_AIC,300\n"
        "k3,AI_CORE,50\n",
        encoding="utf-8",
    )
    out = tmp_path / "summary.json"
    result = subprocess.run(
        [sys.executable, str(PROFILE_SUMMARY), str(prof), "--json", str(out)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(out.read_text(encoding="utf-8"))
    kernel = payload["kernel_details"]
    assert kernel["task_column"] == "Accelerator Core"
    assert kernel["by_task"] == [["MIX_AIC", 300.0], ["AI_CORE", 150.0]]


def test_profile_summary_reads_singular_op_statistic(tmp_path: Path):
    """CANN 部分版本产物名为 op_statistic.csv（单数），应能正常解析算子聚合。"""
    prof = tmp_path / "prof"
    prof.mkdir()
    (prof / "op_statistic.csv").write_text(
        "Device_id,OP Type,Core Type,Count,Total Time(us)\n"
        "15,Mul,MIX_AIC,2,100\n"
        "15,MatMulV3,AI_CORE,1,300\n",
        encoding="utf-8",
    )
    out = tmp_path / "summary.json"
    result = subprocess.run(
        [sys.executable, str(PROFILE_SUMMARY), str(prof), "--json", str(out)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["op_statistics"]["total_us"] == 400.0
    assert payload["op_statistics"]["top_ops"][0][0] == "MatMulV3"


def test_profile_summary_prefers_task_type(tmp_path: Path):
    """同时存在 Task Type 与 Accelerator Core 时，仍优先按 Task Type 聚合。"""
    prof = tmp_path / "prof"
    prof.mkdir()
    (prof / "kernel_details.csv").write_text(
        "Name,Task Type,Accelerator Core,Duration(us)\n"
        "k1,AI_CORE,AI_CORE,100\n"
        "k2,AIV,AI_VECTOR_CORE,300\n",
        encoding="utf-8",
    )
    out = tmp_path / "summary.json"
    result = subprocess.run(
        [sys.executable, str(PROFILE_SUMMARY), str(prof), "--json", str(out)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(out.read_text(encoding="utf-8"))
    kernel = payload["kernel_details"]
    assert kernel["task_column"] == "Task Type"
    assert kernel["by_task"] == [["AIV", 300.0], ["AI_CORE", 100.0]]
