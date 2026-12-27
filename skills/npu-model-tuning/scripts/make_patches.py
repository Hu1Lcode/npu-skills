#!/usr/bin/env python3
"""从 git 提交历史生成每个优化点的 patch 和 all.patch。

约定：每个已固化优化点一个 commit，subject 以 `opt(N):` 开头（如 `opt(01): attention 后端替换`）。
用法:
    python make_patches.py --repo /path/to/model --base <基线commit> --output perf_reports/20260101/patches
    python make_patches.py --repo . --base HEAD~5 --output patches
"""
import argparse
import json
import os
import re
import subprocess
import sys


def git(repo, *args):
    result = subprocess.run(
        ["git", "-C", repo, *args], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


PROBE_MARKERS = ("StageTimer", "NPU_TUNE_PROBE", "stage_timer")


def slugify(subject):
    cleaned = re.sub(r"^opt\(?\d+\)?[:：\s-]*", "", subject, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"[^\w一-鿿.-]+", "-", cleaned)
    cleaned = cleaned.strip("-_.")
    return cleaned[:80] or "optimization"


def _status_paths(line):
    """从 `git status --porcelain` 一行提取路径（兼容 rename 的 `a -> b` 与引号包裹）。"""
    path = line[3:].strip()
    return [item.strip().strip('"') for item in path.split(" -> ")]


def _inside(path, root):
    path = os.path.abspath(path)
    root = os.path.abspath(root)
    return path == root or path.startswith(root + os.sep)


def dirty_worktree(repo, output):
    """返回不允许的未提交路径；输出目录和 perf_reports 生成物不计入脏工作区。"""
    result = git(repo, "-c", "core.quotepath=false", "status", "--porcelain")
    dirty = []
    for line in result.splitlines():
        if not line.strip():
            continue
        for path in _status_paths(line):
            absolute = os.path.abspath(os.path.join(repo, path))
            if _inside(absolute, output):
                continue
            if path.startswith("perf_reports/"):
                continue
            dirty.append(path)
    return dirty


def has_probe_markers(diff_bytes):
    text = diff_bytes.decode("utf-8", errors="replace")
    return [marker for marker in PROBE_MARKERS if marker in text]


def main():
    parser = argparse.ArgumentParser(description="按优化 commit 生成 patch")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--base", required=True, help="调优前基线 commit")
    parser.add_argument("--output", required=True, help="patch 输出目录")
    parser.add_argument("--pattern", default=r"^opt\(?\d+\)?[:：]", help="匹配优化 commit 的 subject 正则")
    args = parser.parse_args()

    dirty = dirty_worktree(args.repo, args.output)
    if dirty:
        print(
            "[make_patches] 拒绝在脏工作区生成 patch；请先提交/还原以下路径：\n  "
            + "\n  ".join(dirty[:20]),
            file=sys.stderr,
        )
        return 2

    os.makedirs(args.output, exist_ok=True)
    log = git(args.repo, "log", "--reverse", "--format=%H%x00%s%x00%b%x1e", f"{args.base}..HEAD")
    entries = []
    for record in log.split("\x1e"):
        record = record.strip("\r\n")
        if not record:
            continue
        parts = record.split("\x00", 2)
        if len(parts) < 2:
            continue
        sha = parts[0].strip()
        subject = parts[1].strip()
        body = parts[2] if len(parts) > 2 else ""
        if sha:
            entries.append((sha, subject, body))

    # 追踪被后续 git revert 撤销的 commit（支持 SHA 精确匹配及 Revert "<subject>" 兜底）
    active_state = {}
    subject_stack = {}
    reverted_shas = set()
    for sha, subject, body in entries:
        rev_shas = re.findall(r"This reverts commit\s+([0-9a-fA-F]{7,40})", body)
        if rev_shas:
            for rsha in rev_shas:
                rlow = rsha.lower()
                for known_sha in list(active_state):
                    if known_sha.lower().startswith(rlow) or rlow.startswith(known_sha.lower()):
                        active_state[known_sha] = not active_state[known_sha]
            continue
        m_rev_subj = re.fullmatch(r'Revert\s+"(.+)"', subject)
        if m_rev_subj:
            orig_subj = m_rev_subj.group(1)
            stack = subject_stack.get(orig_subj) or []
            for cand_sha in reversed(stack):
                if active_state.get(cand_sha):
                    active_state[cand_sha] = False
                    break
            continue
        active_state[sha] = True
        subject_stack.setdefault(subject, []).append(sha)

    reverted_shas = {sha for sha, is_active in active_state.items() if not is_active}

    probe_like = [
        subject for _sha, subject, _body in entries
        if any(marker.lower() in subject.lower() for marker in ("probe", "打点", "instrument"))
    ]
    if probe_like:
        print(
            "[make_patches] 警告：历史中存在 probe/打点相关 commit，已从逐点 patch 中排除：\n  "
            + "\n  ".join(probe_like)
            + "\nall.patch 仍会做 probe 标记检查；建议在 P8 前 revert 这些 commit。",
            file=sys.stderr,
        )

    matched = []
    skipped_reverted = []
    for sha, subject, _body in entries:
        if not re.match(args.pattern, subject):
            continue
        if any(marker.lower() in subject.lower() for marker in ("probe", "打点", "instrument")):
            continue
        if sha in reverted_shas:
            skipped_reverted.append(f"{sha[:8]} {subject}")
            continue
        matched.append((sha, subject))

    if skipped_reverted:
        print(
            "[make_patches] 已排除被后续 revert 撤销的优化 commit：\n  "
            + "\n  ".join(skipped_reverted),
            file=sys.stderr,
        )

    if not matched:
        print("[make_patches] 未找到以 opt(N): 开头的 commit，只生成 all.patch", file=sys.stderr)

    generated = []
    for number, (sha, subject) in enumerate(matched, start=1):
        parent = git(args.repo, "rev-parse", f"{sha}^").strip()
        diff = subprocess.run(
            ["git", "-C", args.repo, "diff", "--binary", parent, sha],
            capture_output=True, check=False,
        )
        if diff.returncode != 0:
            print(f"[make_patches] diff {sha} 失败: {diff.stderr.decode(errors='replace')}", file=sys.stderr)
            continue
        markers = has_probe_markers(diff.stdout)
        if markers:
            print(
                f"[make_patches] 错误：commit {sha} 的 patch 包含打点标记 {markers}；"
                "请先 revert 打点代码再生成最终 patch。",
                file=sys.stderr,
            )
            return 3
        generated.append((number, sha, subject, diff.stdout))

    all_diff = subprocess.run(
        ["git", "-C", args.repo, "diff", "--binary", args.base, "HEAD"],
        capture_output=True, check=False,
    )
    if all_diff.returncode != 0:
        print(f"[make_patches] all.patch diff 失败: {all_diff.stderr.decode(errors='replace')}", file=sys.stderr)
        return 1
    markers = has_probe_markers(all_diff.stdout)
    if markers:
        print(
            f"[make_patches] 错误：all.patch 包含打点标记 {markers}；"
            "请先 revert 打点代码再生成最终 patch。",
            file=sys.stderr,
        )
        return 3

    index = []
    for number, sha, subject, diff_bytes in generated:
        filename = f"{number:03d}-{slugify(subject)}.patch"
        path = os.path.join(args.output, filename)
        with open(path, "wb") as handle:
            handle.write(diff_bytes)
        index.append({"number": number, "commit": sha, "subject": subject, "patch": filename, "probe_free": True})

    all_path = os.path.join(args.output, "all.patch")
    with open(all_path, "wb") as handle:
        handle.write(all_diff.stdout)
    index.append({
        "number": "all",
        "commit": "HEAD",
        "subject": "all optimizations",
        "patch": "all.patch",
        "probe_free": True,
    })

    with open(os.path.join(args.output, "index.json"), "w", encoding="utf-8") as handle:
        json.dump(index, handle, ensure_ascii=False, indent=2)

    print(f"[make_patches] wrote {len(generated)} per-optimization patch(es) + all.patch -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
