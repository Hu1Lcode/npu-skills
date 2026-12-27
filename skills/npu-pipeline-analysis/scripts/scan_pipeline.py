#!/usr/bin/env python3
"""静态扫描调用链候选：解析启动脚本、扫描模型/Pipeline 定义与模式信号。

本脚本只做候选发现，不生成最终报告：
  - `<out_dir>/artifacts/pipeline_scan.json`：机器可读扫描结果
  - `<out_dir>/artifacts/pipeline_breakdown.skeleton.md`：供人工核实的报告骨架

真正的 `pipeline_breakdown.md` 必须由 Agent 阅读源码后确认并填写。`mode_suggestion`
只是启动脚本/代码信号的建议，必须由用户确认，不能自动作为最终 mode。

用法:
    python scan_pipeline.py --repo /path/to/model --entry scripts/run_infer.sh \
        --out-dir /path/to/model/perf_reports/20261201
    python scan_pipeline.py --repo /path/to/model --entry "python demo.py" --suggest-only
"""
import argparse
import ast
import json
import os
import re
import shlex
import sys
from datetime import datetime, timezone

SKIP_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", ".venv", "venv", "env",
    "node_modules", "build", "dist", ".mypy_cache", ".pytest_cache",
    "site-packages", "perf_reports",
}
PIPELINE_RE = re.compile(r"(Pipeline|Diffusion|Generator|Trainer|Engine)", re.IGNORECASE)
COMPONENT_RE = re.compile(
    r"(Transformer|Model|Encoder|Decoder|DiT|UNet|VAE|Autoencoder|Attention|Block|Tokenizer|Scheduler|Backbone)",
    re.IGNORECASE,
)
COMPONENT_ATTRS = {
    "text_encoder", "text_encoder_2", "image_encoder", "vision_encoder", "audio_encoder",
    "transformer", "dit", "unet", "vae", "decoder", "encoder", "backbone", "model",
    "scheduler", "tokenizer", "pipeline",
}
FUNCTION_NAMES = {"__call__", "forward", "generate", "train_step", "main", "decode", "encode"}
FRAMEWORKS = {
    "diffusers": "diffusers",
    "transformers": "transformers",
    "torch_npu": "torch_npu",
    "torch": "torch",
    "accelerate": "accelerate",
    "deepspeed": "deepspeed",
    "megatron": "megatron",
    "hydra": "hydra",
    "omegaconf": "omegaconf",
}
TRAIN_PATTERNS = (
    (re.compile(r"\boptimizer\.step\s*\("), 4, "optimizer.step"),
    (re.compile(r"\.backward\s*\("), 3, "loss.backward"),
    (re.compile(r"\btrain_step\b"), 3, "train_step"),
    (re.compile(r"\bDataLoader\b"), 2, "DataLoader"),
    (re.compile(r"\bzero_grad\s*\("), 2, "zero_grad"),
    (re.compile(r"\bDistributedDataParallel\b|\bDDP\b"), 2, "DDP"),
    (re.compile(r"\btorchrun\b"), 3, "torchrun"),
)
INFERENCE_PATTERNS = (
    (re.compile(r"\bnum_inference_steps\b"), 4, "num_inference_steps"),
    (re.compile(r"\bdenoise\b|\bdenoising\b", re.IGNORECASE), 3, "denoise"),
    (re.compile(r"\bDiffusionPipeline\b|\bDiffusionModel\b"), 4, "DiffusionPipeline"),
    (re.compile(r"\bgenerate\s*\("), 2, "generate"),
    (re.compile(r"\.vae\.decode\s*\("), 3, "vae.decode"),
    (re.compile(r"\bpipeline\s*\("), 2, "pipeline call"),
    (re.compile(r"\binfer\b|\binference\b", re.IGNORECASE), 2, "inference"),
)
TORCHRUN_OPTIONS_WITH_VALUE = {
    "--nproc_per_node", "--nnodes", "--node_rank", "--master_addr", "--master_port",
    "--rdzv_backend", "--rdzv_endpoint", "--rdzv_id", "--max_restarts",
    "--monitor_interval", "--tee", "--log_dir", "--redirects", "--local_ranks_filter",
}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rel(path, repo):
    try:
        return os.path.relpath(path, repo)
    except ValueError:
        return path


def read_text(path):
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        return handle.read()


def line_of(text, offset):
    return text.count("\n", 0, offset) + 1


def call_path(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = call_path(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def resolve_repo_path(repo, value):
    if not value:
        return None
    if os.path.isabs(value):
        return value if os.path.exists(value) else None
    candidate = os.path.join(repo, value)
    if os.path.exists(candidate):
        return candidate
    if os.path.exists(value):
        return os.path.abspath(value)
    return None


LAUNCHER_RE = re.compile(
    r"(?:python\d*(?:\.\d+)?|\$\{?PYTHON\}?|torchrun|deepspeed|accelerate|vllm|mpirun|msrun)",
    re.IGNORECASE,
)


def parse_python_invocation(tokens):
    """从命令 token 中找 python / torchrun / deepspeed / accelerate / vllm / mpirun / msrun 及其入口。"""
    for index, token in enumerate(tokens):
        base = os.path.basename(token)
        low = base.lower()
        if base in ("python", "python3", "$PYTHON", "${PYTHON}") or base.startswith("python3."):
            cursor = index + 1
            while cursor < len(tokens):
                value = tokens[cursor]
                if value == "-m" and cursor + 1 < len(tokens):
                    return {"kind": "module", "module": tokens[cursor + 1],
                            "args": tokens[cursor + 2:], "runner": base}
                if value in ("-c",) and cursor + 1 < len(tokens):
                    return {"kind": "inline", "inline": tokens[cursor + 1],
                            "args": tokens[cursor + 2:], "runner": base}
                if value.startswith("-"):
                    cursor += 1
                    continue
                return {"kind": "script", "script": value,
                        "args": tokens[cursor + 1:], "runner": base}
        if low in ("torchrun", "msrun"):
            cursor = index + 1
            while cursor < len(tokens):
                value = tokens[cursor]
                if value.startswith("--") and "=" not in value:
                    cursor += 2 if value in TORCHRUN_OPTIONS_WITH_VALUE else 1
                    continue
                if value.startswith("-"):
                    cursor += 1
                    continue
                return {"kind": low, "script": value,
                        "args": tokens[cursor + 1:], "runner": low}
        if low == "deepspeed":
            cursor = index + 1
            while cursor < len(tokens):
                value = tokens[cursor]
                if value.startswith("-"):
                    cursor += 2 if ("=" not in value and cursor + 1 < len(tokens) and not tokens[cursor + 1].startswith("-")) else 1
                    continue
                return {"kind": "deepspeed", "script": value,
                        "args": tokens[cursor + 1:], "runner": "deepspeed"}
        if low == "accelerate" and index + 1 < len(tokens) and tokens[index + 1] == "launch":
            cursor = index + 2
            while cursor < len(tokens):
                value = tokens[cursor]
                if value.startswith("-"):
                    cursor += 2 if ("=" not in value and cursor + 1 < len(tokens) and not tokens[cursor + 1].startswith("-")) else 1
                    continue
                return {"kind": "accelerate", "script": value,
                        "args": tokens[cursor + 1:], "runner": "accelerate"}
        if low == "vllm":
            sub = tokens[index + 1] if index + 1 < len(tokens) else ""
            return {"kind": "vllm", "module": f"vllm.{sub}" if sub else "vllm",
                    "script": None, "args": tokens[index + 2:], "runner": "vllm"}
        if low == "mpirun":
            # 跳过 mpirun 参数并递归解析内层 python/torchrun 命令
            inner = parse_python_invocation(tokens[index + 1:])
            if inner:
                inner["launcher"] = "mpirun"
                return inner
    return None


def _iter_shell_logical_lines(text):
    """合并反斜杠续行同时保留每条逻辑命令在原文件中的真实起始行号。"""
    lines = text.splitlines()
    buf = []
    start_line = 1
    for lineno, raw in enumerate(lines, 1):
        if not buf:
            start_line = lineno
        stripped_r = raw.rstrip()
        if stripped_r.endswith("\\") and not stripped_r.endswith("\\\\"):
            buf.append(stripped_r[:-1])
        else:
            buf.append(raw)
            yield start_line, " ".join(part.strip() for part in buf if part.strip())
            buf = []
    if buf:
        yield start_line, " ".join(part.strip() for part in buf if part.strip())


def parse_shell_entry(path, repo):
    text = read_text(path)
    env = {}
    parsed_invocations = []
    unresolved = []
    for line_number, line in _iter_shell_logical_lines(text):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*?)\s*;?\s*$", line)
        if match and not LAUNCHER_RE.match(line):
            value = match.group(2).strip().strip("'\"")
            env[match.group(1)] = value
        if not LAUNCHER_RE.search(line):
            continue
        try:
            tokens = shlex.split(line, comments=True)
        except ValueError:
            unresolved.append({
                "kind": "shell_parse_error", "file": rel(path, repo), "line": line_number,
                "reason": "shlex 无法解析该命令行",
                "suggested_fallback": "人工阅读该行或检查引号配对",
            })
            continue
        invocation = parse_python_invocation(tokens)
        if invocation:
            invocation["line"] = line_number
            invocation["command"] = line
            parsed_invocations.append(invocation)
        else:
            unresolved.append({
                "kind": "unrecognized_command", "file": rel(path, repo), "line": line_number,
                "reason": "未识别出 python/torchrun 启动入口", "suggested_fallback": "人工确认启动命令",
            })
    first = parsed_invocations[0] if parsed_invocations else None
    return {
        "input": path,
        "kind": "shell",
        "script": rel(path, repo),
        "env": env,
        "commands": [item["command"] for item in parsed_invocations],
        "invocations": parsed_invocations,
        "python_entry": first.get("script") if first else None,
        "module": first.get("module") if first else None,
        "args": first.get("args", []) if first else [],
        "unresolved": unresolved,
    }


def parse_python_entry(path, repo):
    text = read_text(path)
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError as exc:
        return {
            "input": path, "kind": "python", "script": rel(path, repo),
            "python_entry": rel(path, repo), "module": None, "args": [],
            "imports": [], "argparse": [], "unresolved": [{
                "kind": "python_parse_error", "file": rel(path, repo), "line": exc.lineno or 1,
                "reason": f"Python 语法解析失败: {exc.msg}",
                "suggested_fallback": "检查语法或跳过该文件，用运行日志确认入口",
            }],
        }
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module.split(".")[0])
    argparse_args = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "add_argument" and node.args:
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                item = {"name": first.value, "default": None}
                for keyword in node.keywords:
                    if keyword.arg == "default" and isinstance(keyword.value, ast.Constant):
                        item["default"] = keyword.value.value
                argparse_args.append(item)
    has_main_block = False
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            left = node.test.left
            comparators = node.test.comparators
            if isinstance(left, ast.Name) and left.id == "__name__" and any(
                isinstance(value, ast.Constant) and value.value == "__main__" for value in comparators
            ):
                has_main_block = True
                break
    return {
        "input": path, "kind": "python", "script": rel(path, repo),
        "python_entry": rel(path, repo), "module": None, "args": [],
        "imports": sorted(set(imports)), "argparse": argparse_args,
        "has_main_block": has_main_block, "unresolved": [],
    }


def parse_entry(repo, entry):
    candidate = resolve_repo_path(repo, entry)
    if candidate and os.path.isfile(candidate):
        if candidate.endswith(".py"):
            return parse_python_entry(candidate, repo)
        return parse_shell_entry(candidate, repo)
    # 整条命令字符串；支持 bash/sh run.sh 包装。
    try:
        tokens = shlex.split(entry)
    except ValueError as exc:
        return {"input": entry, "kind": "command", "python_entry": None,
                "unresolved": [{"kind": "command_parse_error", "file": "", "line": 0,
                                "reason": f"命令解析失败: {exc}", "suggested_fallback": "改用脚本路径"}]}
    if tokens and os.path.basename(tokens[0]) in ("bash", "sh", "source") and len(tokens) > 1:
        wrapped = resolve_repo_path(repo, tokens[1])
        if wrapped and os.path.isfile(wrapped):
            return parse_shell_entry(wrapped, repo)
    invocation = parse_python_invocation(tokens)
    if not invocation:
        return {"input": entry, "kind": "command", "python_entry": None,
                "unresolved": [{"kind": "no_python_entry", "file": "", "line": 0,
                                "reason": "命令中没有 python/torchrun 入口",
                                "suggested_fallback": "提供启动脚本路径或完整 python 命令"}]}
    return {
        "input": entry, "kind": "command", "script": None,
        "env": {}, "commands": [entry], "invocations": [invocation],
        "python_entry": invocation.get("script"), "module": invocation.get("module"),
        "args": invocation.get("args", []), "unresolved": [],
    }


def collect_class_node(node, item, path, repo):
    if PIPELINE_RE.search(node.name):
        item["pipelines"].append({"name": node.name, "file": rel(path, repo),
                                  "line": node.lineno})
    if COMPONENT_RE.search(node.name):
        item["components"].append({"name": node.name, "file": rel(path, repo),
                                   "line": node.lineno})
    for child in node.body:
        if isinstance(child, ast.FunctionDef) and child.name in FUNCTION_NAMES:
            item["functions"].append({
                "name": f"{node.name}.{child.name}", "file": rel(path, repo),
                "line": child.lineno,
            })


def collect_function_node(node, item, path, repo):
    if node.name in FUNCTION_NAMES or node.name.startswith(("train", "run", "build_")):
        item["functions"].append({"name": node.name, "file": rel(path, repo),
                                  "line": node.lineno})


def collect_assign_node(node, item, path, repo):
    if not isinstance(node.value, ast.Call):
        return
    value_name = call_path(node.value.func)
    for target in node.targets:
        target_path = call_path(target)
        short = target_path.split(".")[-1]
        if short in COMPONENT_ATTRS or short in {"text_encoder", "transformer", "vae"}:
            item["constructions"].append({
                "target": target_path, "call": value_name,
                "file": rel(path, repo), "line": node.lineno,
            })


def collect_call_node(node, item, path, repo, max_items):
    name = call_path(node.func)
    short = name.split(".")[-1]
    if name and (
        short in COMPONENT_ATTRS
        or short in {"decode", "encode", "generate", "forward"}
        or "pipeline" in name.lower()
    ):
        item["call_sites"].append({
            "name": name, "short": short, "file": rel(path, repo),
            "line": node.lineno,
        })
    if len(item["call_sites"]) < max_items:
        return False
    item["unresolved"].append({
        "kind": "scan_limit", "file": rel(path, repo), "line": node.lineno,
        "reason": f"单文件调用点超过 {max_items}，已截断",
        "suggested_fallback": "用 rg 搜索具体组件名后人工核对",
    })
    return True


def scan_python_file(path, repo, max_items=300):
    text = read_text(path)
    item = {
        "file": rel(path, repo), "pipelines": [], "components": [], "functions": [],
        "call_sites": [], "constructions": [], "imports": [], "unresolved": [],
    }
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError as exc:
        item["unresolved"].append({
            "kind": "python_parse_error", "file": rel(path, repo), "line": exc.lineno or 1,
            "reason": f"Python 语法解析失败: {exc.msg}",
            "suggested_fallback": "人工检查该文件；静态扫描跳过它",
        })
        return item
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            item["imports"].extend(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            item["imports"].append(node.module.split(".")[0])
        if isinstance(node, ast.ClassDef):
            collect_class_node(node, item, path, repo)
        elif isinstance(node, ast.FunctionDef):
            collect_function_node(node, item, path, repo)
        elif isinstance(node, ast.Assign):
            collect_assign_node(node, item, path, repo)
        elif isinstance(node, ast.Call) and collect_call_node(node, item, path, repo, max_items):
            break
    return item


def collect_python_files(repo, max_files):
    result = []
    truncated = False
    for root, dirs, files in os.walk(repo):
        dirs[:] = sorted(directory for directory in dirs if directory not in SKIP_DIRS)
        for name in sorted(files):
            if name.endswith(".py"):
                result.append(os.path.join(root, name))
                if len(result) >= max_files:
                    truncated = True
                    return result, truncated
    return result, truncated


def mode_signals(repo, entry_info, max_files=5000):
    evidence = []
    training_score = 0.0
    inference_score = 0.0
    command_text = " ".join(str(item) for item in entry_info.get("commands", []))
    entry_name = (
        entry_info.get("python_entry")
        or entry_info.get("module")
        or entry_info.get("script")
        or ""
    )
    if any(tok in command_text for tok in ("torchrun", "deepspeed", "msrun")):
        training_score += 6
        evidence.append("启动命令包含分布式训练启动器")
    if "vllm" in command_text:
        inference_score += 6
        evidence.append("启动命令包含 vllm 推理服务/引擎")
    lowered_entry = entry_name.lower()
    if any(token in lowered_entry for token in ("train", "finetune", "pretrain")):
        training_score += 6
        evidence.append(f"入口文件名提示训练: {entry_name}")
    if any(token in lowered_entry for token in ("infer", "generate", "predict", "sample", "serve")):
        inference_score += 6
        evidence.append(f"入口文件名提示推理: {entry_name}")
    combined = " ".join(str(item) for item in entry_info.get("args", []))
    if "num_inference_steps" in combined or "--steps" in combined:
        inference_score += 3
        evidence.append("启动参数包含推理步数信号")

    entry_file = resolve_repo_path(repo, entry_info.get("python_entry"))
    entry_abs = os.path.abspath(entry_file) if entry_file and os.path.isfile(entry_file) else None
    entry_imports = set()
    if entry_abs:
        try:
            tree = ast.parse(read_text(entry_abs), filename=entry_abs)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        entry_imports.update(a.name.split("."))
                elif isinstance(node, ast.ImportFrom) and node.module:
                    entry_imports.update(node.module.split("."))
        except SyntaxError:
            pass

    all_py = collect_python_files(repo, max_files)[0]
    # 优先扫描入口文件及其直接导入模块（权重 3x/1.5x），其余无关文件权重降为 0.5x 且限幅
    ordered_files = []
    if entry_abs and entry_abs in all_py:
        ordered_files.append((entry_abs, 3.0))
    for path in all_py:
        if path == entry_abs:
            continue
        stem = os.path.splitext(os.path.basename(path))[0]
        weight_mul = 1.5 if stem in entry_imports else 0.5
        ordered_files.append((path, weight_mul))

    bg_train = 0.0
    bg_infer = 0.0
    for path, weight_mul in ordered_files:
        text = read_text(path)
        for pattern, weight, label in TRAIN_PATTERNS:
            matches = list(pattern.finditer(text))
            if matches:
                delta = min(len(matches), 3) * weight * weight_mul
                if weight_mul < 1.0:
                    bg_train += delta
                else:
                    training_score += delta
                if len(evidence) < 6:
                    evidence.append(f"{rel(path, repo)}:{line_of(text, matches[0].start())} {label}")
        for pattern, weight, label in INFERENCE_PATTERNS:
            matches = list(pattern.finditer(text))
            if matches:
                delta = min(len(matches), 3) * weight * weight_mul
                if weight_mul < 1.0:
                    bg_infer += delta
                else:
                    inference_score += delta
                if len(evidence) < 6:
                    evidence.append(f"{rel(path, repo)}:{line_of(text, matches[0].start())} {label}")

    # 背景文件分数有上限，避免大型仓库的无关脚本压过入口脚本信号
    if entry_abs:
        training_score += min(bg_train, 6.0)
        inference_score += min(bg_infer, 6.0)
    else:
        training_score += bg_train
        inference_score += bg_infer

    training_score = round(training_score, 2)
    inference_score = round(inference_score, 2)
    difference = training_score - inference_score
    if difference >= 2:
        suggestion = "training"
    elif difference <= -2:
        suggestion = "inference"
    else:
        suggestion = "unknown"
    magnitude = abs(difference)
    strong_entry = "torchrun" in command_text or any(
        token in lowered_entry for token in ("train", "infer", "generate")
    )
    if suggestion == "unknown":
        confidence = "low"
    elif magnitude >= 8 or (strong_entry and magnitude >= 4):
        confidence = "high"
    elif magnitude >= 4:
        confidence = "medium"
    else:
        confidence = "low"
    return {
        "mode_suggestion": suggestion,
        "mode_confidence": confidence,
        "mode_evidence": evidence[:8],
        "scores": {"training": training_score, "inference": inference_score},
    }


def scan_repo(repo, entry_info, max_files):
    files, truncated = collect_python_files(repo, max_files)
    pipelines, components, functions, call_sites, constructions, imports, unresolved = [], [], [], [], [], [], []
    for path in files:
        item = scan_python_file(path, repo)
        pipelines.extend(item["pipelines"])
        components.extend(item["components"])
        functions.extend(item["functions"])
        call_sites.extend(item["call_sites"])
        constructions.extend(item["constructions"])
        imports.extend(item["imports"])
        unresolved.extend(item["unresolved"])
    if truncated:
        unresolved.append({
            "kind": "repo_scan_limit", "file": "", "line": 0,
            "reason": f"Python 文件数超过 --max-files={max_files}，扫描已截断",
            "suggested_fallback": "提高 --max-files 或缩小仓库范围后重新扫描",
        })
    framework_counts = {}
    for name in imports:
        if name in FRAMEWORKS:
            framework_counts[name] = framework_counts.get(name, 0) + 1
    framework_hints = [
        {"name": name, "files": count}
        for name, count in sorted(framework_counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    return {
        "files_scanned": len(files),
        "truncated": truncated,
        "framework_hints": framework_hints,
        "candidates": {
            "pipelines": pipelines[:300],
            "components": components[:500],
            "functions": functions[:500],
            "call_sites": call_sites[:1000],
            "constructions": constructions[:500],
        },
        "unresolved": unresolved[:200],
    }


def build_scan(repo, entry_info, max_files, supplied_mode=None):
    scan = scan_repo(repo, entry_info, max_files)
    signals = mode_signals(repo, entry_info, max_files)
    unresolved = list(entry_info.get("unresolved", [])) + list(scan.pop("unresolved", []))
    if not scan["candidates"]["pipelines"]:
        unresolved.append({
            "kind": "no_pipeline_candidate", "file": "", "line": 0,
            "reason": "未发现名称含 Pipeline/Generator/Trainer 的类或函数",
            "suggested_fallback": "从 main() 或启动命令追实际编排函数，并阅读 references/framework-patterns.md",
        })
    if not scan["candidates"]["components"]:
        unresolved.append({
            "kind": "no_component_candidate", "file": "", "line": 0,
            "reason": "未发现明显的模型组件类",
            "suggested_fallback": "检查动态注册/importlib 入口，或用运行时 with_stack=True 抓调用栈",
        })
    return {
        "schema_version": 1,
        "generated_at": now(),
        "repo": os.path.abspath(repo),
        "mode": supplied_mode,
        "mode_source": "user" if supplied_mode else "none",
        **signals,
        "entry": entry_info,
        "framework_hints": scan["framework_hints"],
        "candidates": scan["candidates"],
        "unresolved": unresolved,
        "stats": {
            "files_scanned": scan["files_scanned"],
            "truncated": scan["truncated"],
            "pipeline_candidates": len(scan["candidates"]["pipelines"]),
            "component_candidates": len(scan["candidates"]["components"]),
            "call_sites": len(scan["candidates"]["call_sites"]),
        },
    }


def skeleton_markdown(scan):
    entry = scan.get("entry", {})
    lines = [
        "# <模型名> Pipeline Breakdown",
        "",
        "> 本文件由 `scan_pipeline.py` 生成，是待人工核实的骨架；请阅读源码后填写，不要直接作为最终报告。",
        "",
        "## 1. 启动入口与运行模式",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| 启动入口 | `{entry.get('input', '')}` |",
        f"| Python 入口 | `{entry.get('python_entry') or entry.get('module') or '<待确认>'}` |",
        f"| 运行模式 | `{scan.get('mode') or scan.get('mode_suggestion') or '<待用户确认>'}` |",
        f"| 模式证据 | {'；'.join(str(item) for item in scan.get('mode_evidence', [])) or '<待核实>'} |",
        f"| 框架线索 | {', '.join(item['name'] for item in scan.get('framework_hints', [])) or '<待核实>'} |",
        "",
        "## 2. 阶段切分表",
        "",
        "| 阶段 | 模型/模块 | 源码 file:line | 输入 → 输出 | 打点位置 | 先验热点 |",
        "|---|---|---|---|---|---|",
        "| <待填写> | <待核实> | <file:line> | <输入 → 输出> | <T1/T2> | <高/中/低> |",
        "",
        "## 3. 模型结构拆解",
        "",
        "### 3.1 模型结构图",
        "",
        "```text",
        "<顶层模型类>",
        "├── <组件 A>  # <file:line>",
        "└── <组件 B>  # <file:line>",
        "```",
        "",
        "### 3.2 组件与源码映射表",
        "",
        "| 组件 | 模型类/函数 | 定义 file:line | 构造/加载点 | pipeline 调用点 | forward 入口 | 关键算子/融合候选 | 证据/置信度 |",
        "|---|---|---|---|---|---|---|---|",
        "| <待填写> | <待核实> | <file:line> | <file:line> | <file:line> | <file:line> | <算子> | <source/high> |",
        "",
        "## 4. 调用流程图与打点位置",
        "",
        "```text",
        "启动脚本",
        "    │",
        "    ▼",
        "Python 入口",
        "    │",
        "    ▼",
        "待核实的 Pipeline  [T1/T2]",
        "```",
        "",
        "## 5. 未解决项与假设",
        "",
    ]
    unresolved = scan.get("unresolved", [])
    if unresolved:
        for item in unresolved:
            location = item.get("file") or "unknown"
            if item.get("line"):
                location += f":{item['line']}"
            lines.append(f"- `{item.get('kind')}` {location}：{item.get('reason')}；建议：{item.get('suggested_fallback')}")
    else:
        lines.append("- 无")
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="静态扫描 Ascend NPU 模型调用链候选")
    parser.add_argument("--repo", required=True, help="目标模型代码目录")
    parser.add_argument("--entry", required=True, help="启动脚本路径或完整启动命令")
    parser.add_argument("--out-dir", default=None, help="默认 <repo>/perf_reports/<YYYYMMDD>/")
    parser.add_argument("--mode", choices=("inference", "training"), default=None,
                        help="用户已确认的 mode；不传则只给建议")
    parser.add_argument("--json", default=None, help="pipeline_scan.json 路径")
    parser.add_argument("--skeleton", default=None, help="报告骨架路径")
    parser.add_argument("--max-files", type=int, default=5000)
    parser.add_argument("--suggest-only", action="store_true", help="只输出 mode 建议，不写文件")
    args = parser.parse_args()

    repo = os.path.abspath(args.repo)
    if not os.path.isdir(repo):
        print(f"[scan_pipeline] 代码目录不存在: {repo}", file=sys.stderr)
        return 2
    entry_info = parse_entry(repo, args.entry)
    out_dir = os.path.abspath(args.out_dir or os.path.join(repo, "perf_reports", datetime.now().strftime("%Y%m%d")))
    scan = build_scan(repo, entry_info, args.max_files, args.mode)
    scan["out_dir"] = out_dir
    if args.suggest_only:
        print(json.dumps({
            "repo": scan["repo"],
            "entry": scan["entry"],
            "mode_suggestion": scan["mode_suggestion"],
            "mode_confidence": scan["mode_confidence"],
            "mode_evidence": scan["mode_evidence"],
            "scores": scan["scores"],
        }, ensure_ascii=False, indent=2))
        return 0
    os.makedirs(os.path.join(out_dir, "artifacts"), exist_ok=True)
    json_path = os.path.abspath(args.json or os.path.join(out_dir, "artifacts", "pipeline_scan.json"))
    skeleton_path = os.path.abspath(args.skeleton or os.path.join(
        out_dir, "artifacts", "pipeline_breakdown.skeleton.md"))
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    os.makedirs(os.path.dirname(skeleton_path), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(scan, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    with open(skeleton_path, "w", encoding="utf-8") as handle:
        handle.write(skeleton_markdown(scan) + "\n")
    print(json.dumps({
        "ok": True,
        "repo": scan["repo"],
        "mode_suggestion": scan["mode_suggestion"],
        "mode_confidence": scan["mode_confidence"],
        "mode_evidence": scan["mode_evidence"],
        "scan_json": json_path,
        "skeleton_md": skeleton_path,
        "stats": scan["stats"],
        "unresolved_count": len(scan["unresolved"]),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
