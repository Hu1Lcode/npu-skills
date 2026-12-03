"""npu-pipeline-analysis 与统一输入契约的回归测试。

全部使用临时目录与合成 Python 仓库，不依赖 Ascend NPU。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills"
PIPELINE_SCRIPTS = SKILLS / "npu-pipeline-analysis" / "scripts"
TUNING_SCRIPTS = SKILLS / "npu-model-tuning" / "scripts"


def run_script(script: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


def write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


@pytest.fixture()
def demo_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "demo-repo"
    write(repo / "scripts" / "run_infer.sh", "\n".join([
        "export ASCEND_RT_VISIBLE_DEVICES=0",
        "export TASK_QUEUE_ENABLE=1",
        "python demo_pipeline.py --num_inference_steps 10",
        "",
    ]))
    write(repo / "demo_pipeline.py", "\n".join([
        "from diffusers import DiffusionPipeline",
        "",
        "class DemoPipeline:",
        "    def __init__(self):",
        "        self.text_encoder = None",
        "        self.transformer = None",
        "        self.vae = None",
        "        self.num_inference_steps = 10",
        "",
        "    def __call__(self, prompt):",
        "        embeds = self.text_encoder(prompt)",
        "        latent = embeds",
        "        for _ in range(self.num_inference_steps):",
        "            latent = self.transformer(latent)",
        "        return self.vae.decode(latent)",
        "",
        "def main():",
        "    pipe = DemoPipeline()",
        "    return pipe('demo')",
        "",
        "if __name__ == '__main__':",
        "    main()",
        "",
    ]))
    write(repo / "models" / "transformer.py", "\n".join([
        "class DemoTransformer:",
        "    def forward(self, x):",
        "        return x",
        "",
    ]))
    return repo


@pytest.fixture()
def train_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "train-repo"
    write(repo / "run_train.sh", "\n".join([
        "torchrun --nproc_per_node=8 train.py --config config.yaml",
        "",
    ]))
    write(repo / "train.py", "\n".join([
        "import torch",
        "from torch.utils.data import DataLoader",
        "",
        "def train_step(model, batch, optimizer):",
        "    loss = model(batch)",
        "    loss.backward()",
        "    optimizer.step()",
        "    optimizer.zero_grad()",
        "",
        "if __name__ == '__main__':",
        "    train_step(None, None, None)",
        "",
    ]))
    return repo


def make_report(path: Path, repo: Path, *, flowchart: bool = True,
                model_diagram: bool = True, missing_file: bool = False,
                external_without_version: bool = False) -> None:
    transformer_line = "missing.py:1" if missing_file else "models/transformer.py:1"
    external_pkg = "external:diffusers" if external_without_version else "external:diffusers==0.31.0"
    model_block = """```text
DemoPipeline  # demo_pipeline.py:3
├── text_encoder: T5EncoderModel  # external:transformers==4.44.0
├── transformer: DemoTransformer  # models/transformer.py:1
└── vae: AutoencoderKL  # external:diffusers==0.31.0
```""" if model_diagram else "模型结构图待补。"
    flow_block = """```text
scripts/run_infer.sh
        │
        ▼
demo_pipeline.py · main
        │
        ▼
DemoPipeline  [T1/T2]
```""" if flowchart else "调用图待补。"
    content = f"""# Demo Pipeline Breakdown

## 1. 启动入口与运行模式

| 项 | 值 |
|---|---|
| 启动脚本/命令 | `scripts/run_infer.sh` |
| 实际 Python 入口 | `demo_pipeline.py:18` |
| 运行模式 | `inference` |
| 关键参数 | `num_inference_steps=10` |
| 环境变量 | `ASCEND_RT_VISIBLE_DEVICES=0` |
| 模式判定证据 | `demo_pipeline.py:8` |

## 2. 阶段切分表

| 阶段 | 模型/模块 | 源码 file:line | 输入 → 输出 | 打点位置 | 先验热点 |
|---|---|---|---|---|---|
| prompt_encode | text_encoder | `demo_pipeline.py:11` | prompt → embeds | T1: `demo_pipeline.py:10`, T2: `demo_pipeline.py:12` | 低 |
| dit_denoise | transformer | `demo_pipeline.py:14` | latent → latent | T3: `demo_pipeline.py:13`, T4: `demo_pipeline.py:15` | 高 |
| vae_decode | vae | `demo_pipeline.py:15` | latent → output | T5: `demo_pipeline.py:15`, T6: `demo_pipeline.py:16` | 中 |

## 3. 模型结构拆解

### 3.1 模型结构图

{model_block}

### 3.2 组件与源码映射表

| 组件 | 模型类/函数 | 定义 file:line | 构造/加载点 | pipeline 调用点 | forward 入口 | 关键算子/融合候选 | 证据/置信度 |
|---|---|---|---|---|---|---|---|
| text_encoder | `T5EncoderModel` | `external:transformers==4.44.0` | `demo_pipeline.py:5` | `demo_pipeline.py:11` | `external:transformers==4.44.0` | LayerNorm / FFN | external/medium |
| transformer | `DemoTransformer` | `{transformer_line}` | `demo_pipeline.py:6` | `demo_pipeline.py:14` | `models/transformer.py:2` | Attention / FFN | source/high |
| vae | `AutoencoderKL` | `{external_pkg}` | `demo_pipeline.py:7` | `demo_pipeline.py:15` | `{external_pkg}` | conv | external/medium |

## 4. 调用流程图与打点位置

{flow_block}

## 5. 未解决项与假设

- 无
"""
    write(path, content)


def test_scan_pipeline_inference(demo_repo: Path, tmp_path: Path):
    out_dir = tmp_path / "out"
    result = run_script(
        PIPELINE_SCRIPTS / "scan_pipeline.py",
        "--repo", str(demo_repo), "--entry", "scripts/run_infer.sh",
        "--mode", "inference", "--out-dir", str(out_dir),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads((out_dir / "artifacts" / "pipeline_scan.json").read_text(encoding="utf-8"))
    assert payload["mode"] == "inference"
    assert payload["mode_suggestion"] == "inference"
    assert payload["mode_confidence"] == "high"
    assert any(item["name"] == "DemoPipeline" for item in payload["candidates"]["pipelines"])
    assert any(item["name"] == "DemoTransformer" for item in payload["candidates"]["components"])
    skeleton = (out_dir / "artifacts" / "pipeline_breakdown.skeleton.md").read_text(encoding="utf-8")
    assert "## 2. 阶段切分表" in skeleton
    assert "## 3. 模型结构拆解" in skeleton
    assert "### 3.1 模型结构图" in skeleton
    assert "## 4. 调用流程图与打点位置" in skeleton


def test_scan_pipeline_suggest_only_does_not_write(demo_repo: Path, tmp_path: Path):
    out_dir = tmp_path / "suggest-out"
    result = run_script(
        PIPELINE_SCRIPTS / "scan_pipeline.py",
        "--repo", str(demo_repo), "--entry", "scripts/run_infer.sh",
        "--out-dir", str(out_dir), "--suggest-only",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["mode_suggestion"] == "inference"
    assert not out_dir.exists()


def test_scan_pipeline_training_signals(train_repo: Path, tmp_path: Path):
    result = run_script(
        PIPELINE_SCRIPTS / "scan_pipeline.py",
        "--repo", str(train_repo), "--entry", "run_train.sh",
        "--out-dir", str(tmp_path / "train-out"), "--suggest-only",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["mode_suggestion"] == "training"
    assert payload["mode_confidence"] in ("medium", "high")


def test_check_pipeline_breakdown_valid(demo_repo: Path, tmp_path: Path):
    out_dir = tmp_path / "valid"
    make_report(out_dir / "pipeline_breakdown.md", demo_repo)
    result = run_script(
        PIPELINE_SCRIPTS / "check_pipeline_breakdown.py",
        "--out-dir", str(out_dir), "--repo", str(demo_repo), "--strict",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["stats"]["stage_rows"] == 3
    assert payload["stats"]["mapping_rows"] == 3


def test_check_pipeline_breakdown_rejects_missing_model_diagram(demo_repo: Path, tmp_path: Path):
    out_dir = tmp_path / "no-model-diagram"
    make_report(out_dir / "pipeline_breakdown.md", demo_repo, model_diagram=False)
    result = run_script(
        PIPELINE_SCRIPTS / "check_pipeline_breakdown.py",
        "--out-dir", str(out_dir), "--repo", str(demo_repo),
    )
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert any("模型结构图" in error for error in payload["errors"])


def test_check_pipeline_breakdown_rejects_missing_flowchart_and_bad_file(demo_repo: Path, tmp_path: Path):
    out_dir = tmp_path / "invalid"
    make_report(out_dir / "pipeline_breakdown.md", demo_repo, flowchart=False, missing_file=True)
    result = run_script(
        PIPELINE_SCRIPTS / "check_pipeline_breakdown.py",
        "--out-dir", str(out_dir), "--repo", str(demo_repo),
    )
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert any("流程图" in error for error in payload["errors"])
    assert any("不存在的文件" in error for error in payload["errors"])


def test_check_pipeline_breakdown_rejects_mermaid(demo_repo: Path, tmp_path: Path):
    out_dir = tmp_path / "mermaid"
    make_report(out_dir / "pipeline_breakdown.md", demo_repo)
    report = out_dir / "pipeline_breakdown.md"
    text = report.read_text(encoding="utf-8")
    text = text.replace(
        "```text\nscripts/run_infer.sh",
        "```mermaid\nflowchart TD\n    A[scripts/run_infer.sh]",
    )
    text = text.replace("DemoPipeline  [T1/T2]\n```", "    A --> B[DemoPipeline]\n```")
    report.write_text(text, encoding="utf-8")
    result = run_script(
        PIPELINE_SCRIPTS / "check_pipeline_breakdown.py",
        "--out-dir", str(out_dir), "--repo", str(demo_repo),
    )
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert any("Mermaid" in error for error in payload["errors"])


def test_check_pipeline_breakdown_strict_external_version(demo_repo: Path, tmp_path: Path):
    out_dir = tmp_path / "strict"
    make_report(out_dir / "pipeline_breakdown.md", demo_repo, external_without_version=True)
    result = run_script(
        PIPELINE_SCRIPTS / "check_pipeline_breakdown.py",
        "--out-dir", str(out_dir), "--repo", str(demo_repo), "--strict",
    )
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert any("external" in warning for warning in payload["warnings"])


def test_pipeline_map_consistency(demo_repo: Path, tmp_path: Path):
    out_dir = tmp_path / "map"
    make_report(out_dir / "pipeline_breakdown.md", demo_repo)
    mapping = {
        "schema_version": 1,
        "repo": str(demo_repo),
        "mode": "inference",
        "entry": "scripts/run_infer.sh",
        "pipeline": {"name": "DemoPipeline", "file": "demo_pipeline.py", "line": 3},
        "components": [
            {"name": "text_encoder", "model_class": "T5EncoderModel"},
            {"name": "transformer", "model_class": "DemoTransformer"},
            {"name": "vae", "model_class": "AutoencoderKL"},
        ],
        "stages": [
            {"name": "prompt_encode"},
            {"name": "dit_denoise"},
            {"name": "vae_decode"},
        ],
        "probes": [{"id": "T1"}, {"id": "T2"}, {"id": "T3"}, {"id": "T4"}, {"id": "T5"}, {"id": "T6"}],
        "unresolved": [],
        "evidence": [],
    }
    write(out_dir / "artifacts" / "pipeline_map.json", json.dumps(mapping, ensure_ascii=False))
    result = run_script(
        PIPELINE_SCRIPTS / "check_pipeline_breakdown.py",
        "--out-dir", str(out_dir), "--repo", str(demo_repo),
    )
    assert result.returncode == 0, result.stdout
    mapping["stages"].append({"name": "extra_stage"})
    write(out_dir / "artifacts" / "pipeline_map.json", json.dumps(mapping, ensure_ascii=False))
    result = run_script(
        PIPELINE_SCRIPTS / "check_pipeline_breakdown.py",
        "--out-dir", str(out_dir), "--repo", str(demo_repo),
    )
    assert result.returncode == 1
    assert any("extra_stage" in error for error in json.loads(result.stdout)["errors"])


def test_check_task_inputs_blocks_missing_mode(demo_repo: Path, tmp_path: Path):
    out_dir = tmp_path / "inputs"
    result = run_script(
        TUNING_SCRIPTS / "check_task_inputs.py",
        "--task", "pipeline_analysis", "--repo", str(demo_repo),
        "--entry", "scripts/run_infer.sh", "--out-dir", str(out_dir),
    )
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["status"] == "blocked"
    assert any(item["field"] == "mode" for item in payload["missing"])
    assert (out_dir / "agent" / "input_request.md").exists()


def test_check_task_inputs_pipeline_ok(demo_repo: Path, tmp_path: Path):
    out_dir = tmp_path / "input-ok"
    result = run_script(
        TUNING_SCRIPTS / "check_task_inputs.py",
        "--task", "pipeline_analysis", "--mode", "inference", "--repo", str(demo_repo),
        "--entry", "scripts/run_infer.sh", "--out-dir", str(out_dir),
    )
    assert result.returncode == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok"
    assert payload["defaults_applied"]["precision_threshold"] == 0.999
    assert (out_dir / "agent" / "input_check.json").exists()


def test_check_task_inputs_end_to_end_requires_metric_target(demo_repo: Path, tmp_path: Path):
    result = run_script(
        TUNING_SCRIPTS / "check_task_inputs.py",
        "--task", "end_to_end", "--mode", "inference", "--repo", str(demo_repo),
        "--entry", "scripts/run_infer.sh", "--devices", "0", "--out-dir", str(tmp_path / "e2e"),
    )
    assert result.returncode == 1
    missing = {item["field"] for item in json.loads(result.stdout)["missing"]}
    assert {"metric", "target"} <= missing


def test_check_task_inputs_profiling_and_precision_variants(tmp_path: Path):
    profile_dir = tmp_path / "prof"
    profile_dir.mkdir()
    result = run_script(
        TUNING_SCRIPTS / "check_task_inputs.py",
        "--task", "profiling", "--mode", "inference", "--profile-dir", str(profile_dir),
        "--out-dir", str(tmp_path / "prof-out"),
    )
    assert result.returncode == 0, result.stdout
    result = run_script(
        TUNING_SCRIPTS / "check_task_inputs.py",
        "--task", "precision_compare", "--mode", "inference",
        "--reference", str(tmp_path / "ref.pt"), "--candidate", str(tmp_path / "cand.pt"),
        "--run-command", "extra-command",
        "--out-dir", str(tmp_path / "precision-out"),
    )
    assert result.returncode == 0, result.stdout


def test_sop_state_records_input_block(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    out_dir = tmp_path / "state"
    result = run_script(
        TUNING_SCRIPTS / "sop_state.py", "init", "--out-dir", str(out_dir), "--repo", str(repo),
        "--task", "pipeline_analysis", "--mode", "inference", "--entry", "run.sh", "--devices", "0,1",
        "--profile-dir", str(tmp_path / "prof"), "--reference", "ref.pt", "--candidate", "cand.pt",
        "--run-command", "run ref", "--run-command", "run cand",
    )
    assert result.returncode == 0, result.stderr
    state = json.loads((out_dir / "agent" / "state.json").read_text(encoding="utf-8"))
    assert state["input"]["task"] == "pipeline_analysis"
    assert state["input"]["entry"] == "run.sh"
    assert state["input"]["devices"] == "0,1"
    assert state["input"]["profile_dir"] == str(tmp_path / "prof")
    assert state["input"]["reference"] == "ref.pt"
    assert state["input"]["candidate"] == "cand.pt"
    assert state["input"]["run_commands"] == ["run ref", "run cand"]
    assert state["goal"]["mode"] == "inference"


def test_validate_artifacts_p1_delegates(demo_repo: Path, tmp_path: Path):
    out_dir = tmp_path / "p1"
    make_report(out_dir / "pipeline_breakdown.md", demo_repo)
    state_dir = out_dir / "agent"
    write(state_dir / "state.json", json.dumps({
        "schema_version": 1,
        "goal": {"mode": "inference", "metric": "e2e_ms", "target": "", "precision": "cosine>=0.999"},
        "protocol": {},
        "input": {"task": "pipeline_analysis", "mode": "inference"},
        "repo": str(demo_repo),
        "out_dir": str(out_dir),
        "phase": "P1",
        "status": "in_progress",
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
        "history": [{"phase": "P1", "at": "2026-01-01T00:00:00+00:00"}],
    }, ensure_ascii=False))
    result = run_script(
        TUNING_SCRIPTS / "validate_artifacts.py", "--out-dir", str(out_dir), "--stage", "P1",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["ok"] is True
