#!/usr/bin/env python3
"""在临时 worktree 中按顺序应用优化 patch，验证堆叠能干净落地。

这是“集成验证”的机械部分：只验证 patch 可应用性、可选跑一条 smoke/full 命令；
性能与精度的最终判定仍由 P5b/P7 同卡成对测试与精度门禁给出。

用法:
    python verify_stack.py --repo /path/to/model --base <commit> --patches perf_reports/20260101/patches
    python verify_stack.py --repo /path/to/model --base <commit> --patches perf_reports/20260101/patches \\
        --smoke-command "bash run.sh --smoke" --full-command "bash run.sh"
    python verify_stack.py --repo /path/to/model --base <commit> --patches perf_reports/20260101/patches \\
        --command "bash run.sh --smoke"    # 兼容旧参数：单条命令
    python verify_stack.py ... --keep    # 保留临时 worktree 便于排查（默认删除）

输出:
    <patches>/stack_verify.json
"""
import argparse
import glob
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time


_SHELL_META_RE = re.compile(r"(&&|\|\||[;|><`$]|\n)")
_SHELL_PREFIX_RE = re.compile(r"^\s*(?:[A-Za-z_][A-Za-z0-9_]*=\S*\s+|(?:source|\.|export|cd|eval|unset)\s+)")


def _needs_shell(command):
    """检测命令是否包含环境变量赋值、管道、逻辑连接、重定向或 shell 内建语法。"""
    return bool(_SHELL_META_RE.search(command) or _SHELL_PREFIX_RE.match(command))


def run_git(repo, *args, check=True):
    result = subprocess.run(
        ["git", "-C", repo, *args], capture_output=True, text=True, check=False
    )
    if check and result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result


def resolve_patches(path):
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.patch")))
        return [item for item in files if os.path.basename(item) != "all.patch"]
    if os.path.isfile(path):
        return [path]
    raise FileNotFoundError(path)


def run_validation_command(worktree, name, command, timeout):
    """执行一条验证命令，保留原始返回码、耗时与失败原因。"""
    entry = {
        "name": name,
        "command": command,
        "returncode": None,
        "duration_s": None,
        "ok": False,
        "error": None,
        "skipped": False,
    }
    started = time.monotonic()
    try:
        if _needs_shell(command):
            bash_path = shutil.which("bash")
            if bash_path:
                completed = subprocess.run(
                    [bash_path, "-lc", command],
                    cwd=worktree,
                    shell=False,
                    text=True,
                    timeout=timeout,
                    check=False,
                )
            else:
                completed = subprocess.run(
                    command,
                    cwd=worktree,
                    shell=True,
                    text=True,
                    timeout=timeout,
                    check=False,
                )
        else:
            completed = subprocess.run(
                shlex.split(command),
                cwd=worktree,
                shell=False,
                text=True,
                timeout=timeout,
                check=False,
            )
        entry["returncode"] = completed.returncode
        entry["ok"] = completed.returncode == 0
        if not entry["ok"]:
            entry["error"] = f"command exited with {completed.returncode}"
    except subprocess.TimeoutExpired:
        entry["returncode"] = -1
        entry["error"] = f"timeout after {timeout}s"
    except Exception as exc:  # noqa: BLE001
        entry["returncode"] = -1
        entry["error"] = str(exc)
    finally:
        entry["duration_s"] = round(time.monotonic() - started, 2)
    return entry


def main():
    parser = argparse.ArgumentParser(description="验证优化 patch 堆叠")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--base", required=True, help="调优前基线 commit")
    parser.add_argument("--patches", required=True, help="patch 目录或单个 patch 文件")
    parser.add_argument("--command", default=None, help="兼容旧参数：单条可选验证命令")
    parser.add_argument("--smoke-command", default=None, help="应用全部 patch 后执行的 smoke 命令")
    parser.add_argument("--full-command", default=None, help="smoke 通过后执行的 full 命令")
    parser.add_argument("--command-timeout", type=int, default=None, help="单条命令超时秒数（默认不限制）")
    parser.add_argument("--output", default=None, help="结果 JSON 路径")
    parser.add_argument("--keep", action="store_true", help="保留临时 worktree")
    args = parser.parse_args()

    patches = resolve_patches(args.patches)
    if not patches:
        print("[verify_stack] 没有找到 patch 文件", file=sys.stderr)
        return 1

    commands = []
    if args.smoke_command:
        commands.append(("smoke", args.smoke_command))
    if args.full_command:
        commands.append(("full", args.full_command))
    if args.command:
        commands.append(("command", args.command))

    output = args.output or os.path.join(
        args.patches if os.path.isdir(args.patches) else os.path.dirname(args.patches) or ".",
        "stack_verify.json",
    )

    worktree = tempfile.mkdtemp(prefix="npu_tune_stack_")
    result = {
        "repo": os.path.abspath(args.repo),
        "base": args.base,
        "worktree": worktree,
        "patches": [],
        "command": args.command or (" && ".join(command for _name, command in commands) or None),
        "command_returncode": None,
        "commands": [],
        "ok": False,
    }
    try:
        run_git(args.repo, "worktree", "add", "--detach", worktree, args.base)
        ok = True
        for patch in patches:
            entry = {"patch": os.path.abspath(patch), "applied": False, "error": None}
            check = run_git(worktree, "apply", "--check", os.path.abspath(patch), check=False)
            if check.returncode != 0:
                entry["error"] = check.stderr.strip() or check.stdout.strip()
                ok = False
                result["patches"].append(entry)
                print(f"[verify_stack] FAIL {os.path.basename(patch)}: {entry['error']}", file=sys.stderr)
                break
            apply_result = run_git(worktree, "apply", os.path.abspath(patch), check=False)
            if apply_result.returncode != 0:
                entry["error"] = apply_result.stderr.strip() or apply_result.stdout.strip()
                ok = False
                result["patches"].append(entry)
                print(f"[verify_stack] FAIL {os.path.basename(patch)}: {entry['error']}", file=sys.stderr)
                break
            entry["applied"] = True
            result["patches"].append(entry)
            print(f"[verify_stack] applied {os.path.basename(patch)}")

        first_failure = None
        for name, command in commands:
            if not ok:
                result["commands"].append({
                    "name": name,
                    "command": command,
                    "returncode": None,
                    "duration_s": None,
                    "ok": False,
                    "error": "skipped after previous failure",
                    "skipped": True,
                })
                continue
            entry = run_validation_command(worktree, name, command, args.command_timeout)
            result["commands"].append(entry)
            if not entry["ok"]:
                ok = False
                first_failure = entry
                print(f"[verify_stack] {name} command failed: {command}", file=sys.stderr)
        if commands:
            result["command_returncode"] = 0 if ok else (first_failure or {}).get("returncode", -1)

        result["ok"] = ok
        with open(output, "w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
        print(f"[verify_stack] {'OK' if ok else 'FAILED'} -> {output}")
        return 0 if ok else 1
    except Exception as exc:  # noqa: BLE001
        result["error"] = str(exc)
        with open(output, "w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
        print(f"[verify_stack] ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        if not args.keep:
            run_git(args.repo, "worktree", "remove", "--force", worktree, check=False)
            if os.path.isdir(worktree):
                shutil.rmtree(worktree, ignore_errors=True)
        else:
            print(f"[verify_stack] kept worktree: {worktree}")


if __name__ == "__main__":
    sys.exit(main())
