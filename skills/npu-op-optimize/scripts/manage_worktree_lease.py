#!/usr/bin/env python3
"""P5a 多 Agent 卡租约与隔离工作区托管脚本（acquire / run / release / status）。

硬约束 P5a 子 Agent 的生命周期：
  1. acquire: 文件锁锁定指定 NPU 卡（冲突返回 exit 2）+ 创建隔离目录/git worktree + 独立 ASCEND_OPP_CACHE
  2. run:     注入 ASCEND_RT_VISIBLE_DEVICES 与 ASCEND_OPP_CACHE，新进程组运行，超时强杀整组（exit 124）
  3. release: 释放卡锁 + 清理临时工作区（除非 --keep-worktree）+ 标记 released
  4. status:  查询当前租约与锁状态

仅使用 Python 标准库。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any

_ITEM_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _validate_item_id(item_id: str) -> str:
    s = str(item_id or "").strip()
    if not s or not _ITEM_ID_RE.match(s) or s in (".", "..") or s.endswith("_run") or ".." in s:
        raise ValueError(f"非法 --item-id: {item_id!r}（仅允许字母/数字/._-，禁止路径穿越与 _run 后缀）")
    return s


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _leases_dir(out_dir: str) -> str:
    return os.path.join(out_dir, "artifacts", "leases")


def _lease_path(out_dir: str, item_id: str) -> str:
    return os.path.join(_leases_dir(out_dir), f"{_validate_item_id(item_id)}.json")


def _lock_path(out_dir: str, dev: int) -> str:
    return os.path.join(_leases_dir(out_dir), f"npu_{dev}.lock")


def _parse_devices(raw: str) -> list[int]:
    devs: list[int] = []
    for tok in raw.split(","):
        s = tok.strip()
        if not s:
            continue
        if "-" in s:
            left_s, right_s = s.split("-", 1)
            lo, hi = int(left_s.strip()), int(right_s.strip())
            if lo < 0 or hi < lo:
                raise ValueError(f"非法卡号范围: {s!r}")
            for val in range(lo, hi + 1):
                if val not in devs:
                    devs.append(val)
            continue
        val = int(s)
        if val < 0:
            raise ValueError(f"卡号必须 >= 0: {val}")
        if val not in devs:
            devs.append(val)
    if not devs:
        raise ValueError("--devices 不能为空")
    return sorted(devs)


def _write_json(path: str, payload: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def cmd_acquire(args: argparse.Namespace) -> int:
    try:
        item_id = _validate_item_id(args.item_id)
        devices = _parse_devices(args.devices)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1

    ldir = _leases_dir(args.out_dir)
    os.makedirs(ldir, exist_ok=True)
    lpath = _lease_path(args.out_dir, item_id)
    if os.path.exists(lpath):
        existing = _load_json(lpath)
        if existing.get("status") == "active":
            print(json.dumps({
                "ok": False,
                "error": f"item_id={item_id} 已有 active 租约，请先 release",
            }, ensure_ascii=False), file=sys.stderr)
            return 2

    acquired_locks: list[str] = []
    try:
        for dev in devices:
            lk = _lock_path(args.out_dir, dev)
            try:
                fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                # 必须回滚本次已持有的前序卡锁，避免多卡租约冲突时泄漏孤儿锁
                for prev_lk in acquired_locks:
                    try:
                        os.unlink(prev_lk)
                    except OSError:
                        pass
                acquired_locks.clear()
                holder = ""
                try:
                    with open(lk, "r", encoding="utf-8") as h:
                        holder = h.read().strip()
                except OSError:
                    pass
                print(json.dumps({
                    "ok": False,
                    "error": f"NPU 卡 {dev} 已被占用（锁冲突）",
                    "lock_file": lk,
                    "holder": holder,
                }, ensure_ascii=False), file=sys.stderr)
                return 2
            with os.fdopen(fd, "w", encoding="utf-8") as h:
                json.dump({"item_id": item_id, "device": dev, "acquired_at": _now(), "pid": os.getpid()}, h)
            acquired_locks.append(lk)

        wt_root = os.path.join(args.out_dir, "artifacts", "worktrees")
        os.makedirs(wt_root, exist_ok=True)
        worktree = os.path.join(wt_root, item_id)
        opp_cache = os.path.join(args.out_dir, "artifacts", "opp_cache", item_id)
        os.makedirs(opp_cache, exist_ok=True)

        if args.mode == "git-worktree":
            if not args.repo:
                raise RuntimeError("--mode git-worktree 需要传入 --repo")
            if os.path.exists(worktree):
                subprocess.run(["git", "-C", args.repo, "worktree", "remove", "--force", worktree], capture_output=True, text=True)
                shutil.rmtree(worktree, ignore_errors=True)
            subprocess.run(["git", "-C", args.repo, "worktree", "prune"], capture_output=True, text=True)
            proc = subprocess.run(
                ["git", "-C", args.repo, "worktree", "add", "--detach", worktree, "HEAD"],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"git worktree add 失败: {proc.stderr.strip()}")
        else:
            os.makedirs(worktree, exist_ok=True)

        lease = {
            "schema_version": "1.0",
            "item_id": item_id,
            "status": "active",
            "mode": args.mode,
            "repo": os.path.abspath(args.repo) if args.repo else None,
            "devices": devices,
            "ascend_rt_visible_devices": ",".join(str(d) for d in devices),
            "worktree": os.path.abspath(worktree),
            "opp_cache": os.path.abspath(opp_cache),
            "lock_files": [os.path.abspath(p) for p in acquired_locks],
            "acquired_at": _now(),
            "released_at": None,
        }
        _write_json(lpath, lease)
        print(json.dumps({"ok": True, "lease": lease}, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        for lk in acquired_locks:
            try:
                os.unlink(lk)
            except OSError:
                pass
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


def cmd_run(args: argparse.Namespace) -> int:
    try:
        item_id = _validate_item_id(args.item_id)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    lpath = _lease_path(args.out_dir, item_id)
    if not os.path.exists(lpath):
        print(json.dumps({"ok": False, "error": f"找不到租约: {lpath}"}, ensure_ascii=False), file=sys.stderr)
        return 1
    lease = _load_json(lpath)
    if lease.get("status") != "active":
        print(json.dumps({"ok": False, "error": f"租约未处于 active 状态: {lease.get('status')}"}, ensure_ascii=False), file=sys.stderr)
        return 1

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print(json.dumps({"ok": False, "error": "缺少待执行命令（在 -- 之后提供）"}, ensure_ascii=False), file=sys.stderr)
        return 1

    run_lock = os.path.join(_leases_dir(args.out_dir), f"{item_id}.running")
    try:
        rfd = os.open(run_lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(rfd, "w", encoding="utf-8") as h:
            h.write(str(os.getpid()))
    except FileExistsError:
        print(json.dumps({"ok": False, "error": f"item_id={item_id} 已有正在执行的 run 进程"}, ensure_ascii=False), file=sys.stderr)
        return 2

    env = os.environ.copy()
    env["ASCEND_RT_VISIBLE_DEVICES"] = lease["ascend_rt_visible_devices"]
    env["ASCEND_OPP_CACHE"] = lease["opp_cache"]
    cwd = args.cwd or lease["worktree"]
    start = time.monotonic()
    timed_out = False
    stdout_text = ""
    stderr_text = ""
    returncode = 0

    try:
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
        except OSError as exc:
            print(json.dumps({"ok": False, "error": f"命令启动失败: {exc}", "command": cmd}, ensure_ascii=False), file=sys.stderr)
            return 127

        try:
            stdout_text, stderr_text = proc.communicate(timeout=args.timeout)
            returncode = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            returncode = 124
            try:
                if hasattr(os, "killpg"):
                    os.killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
            except OSError:
                proc.terminate()
            try:
                stdout_text, stderr_text = proc.communicate(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    if hasattr(os, "killpg"):
                        os.killpg(proc.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
                    else:
                        proc.kill()
                except OSError:
                    proc.kill()
                try:
                    stdout_text, stderr_text = proc.communicate(timeout=5.0)
                except subprocess.TimeoutExpired:
                    stdout_text, stderr_text = "", "process group refused to close pipes after SIGKILL"
    finally:
        try:
            os.unlink(run_lock)
        except OSError:
            pass

    elapsed = round(time.monotonic() - start, 4)
    record = {
        "schema_version": "1.0",
        "item_id": item_id,
        "command": cmd,
        "cwd": os.path.abspath(cwd),
        "ascend_rt_visible_devices": lease["ascend_rt_visible_devices"],
        "ascend_opp_cache": lease["opp_cache"],
        "timeout_sec": args.timeout,
        "timed_out": timed_out,
        "returncode": returncode,
        "elapsed_sec": elapsed,
        "stdout_tail": (stdout_text or "")[-4000:],
        "stderr_tail": (stderr_text or "")[-4000:],
        "finished_at": _now(),
    }
    run_path = os.path.join(_leases_dir(args.out_dir), f"{item_id}_run.json")
    _write_json(run_path, record)
    print(json.dumps({
        "ok": returncode == 0,
        "run_record": run_path,
        "returncode": returncode,
        "timed_out": timed_out,
        "elapsed_sec": elapsed,
    }, ensure_ascii=False, indent=2))
    return returncode


def cmd_release(args: argparse.Namespace) -> int:
    try:
        item_id = _validate_item_id(args.item_id)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    lpath = _lease_path(args.out_dir, item_id)
    if not os.path.exists(lpath):
        print(json.dumps({"ok": False, "error": f"找不到租约: {lpath}"}, ensure_ascii=False), file=sys.stderr)
        return 1
    lease = _load_json(lpath)
    if lease.get("status") != "active":
        print(json.dumps({
            "ok": True,
            "item_id": item_id,
            "removed_locks": [],
            "worktree_removed": bool(lease.get("worktree_removed", False)),
            "status": lease.get("status"),
            "already_released": True,
        }, ensure_ascii=False, indent=2))
        return 0

    removed_locks: list[str] = []
    for lk in lease.get("lock_files", []):
        if os.path.exists(lk):
            try:
                holder = _load_json(lk)
                if isinstance(holder, dict) and holder.get("item_id") not in (None, item_id):
                    continue  # 锁已被其他 item 持有，严禁误删
            except (OSError, json.JSONDecodeError):
                pass
            try:
                os.unlink(lk)
                removed_locks.append(lk)
            except OSError:
                pass

    cleaned_worktree = False
    worktree = lease.get("worktree")
    if not args.keep_worktree and worktree and os.path.exists(worktree):
        if lease.get("mode") == "git-worktree" and lease.get("repo"):
            subprocess.run(
                ["git", "-C", lease["repo"], "worktree", "remove", "--force", worktree],
                capture_output=True,
                text=True,
            )
            subprocess.run(["git", "-C", lease["repo"], "worktree", "prune"], capture_output=True, text=True)
        if os.path.exists(worktree):
            shutil.rmtree(worktree, ignore_errors=True)
        cleaned_worktree = not os.path.exists(worktree)

    opp_cache = lease.get("opp_cache")
    if not args.keep_worktree and opp_cache and os.path.exists(opp_cache):
        shutil.rmtree(opp_cache, ignore_errors=True)

    lease["status"] = "released"
    lease["released_at"] = _now()
    lease["worktree_removed"] = cleaned_worktree
    _write_json(lpath, lease)
    print(json.dumps({
        "ok": True,
        "item_id": item_id,
        "removed_locks": removed_locks,
        "worktree_removed": cleaned_worktree,
        "status": "released",
    }, ensure_ascii=False, indent=2))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    ldir = _leases_dir(args.out_dir)
    leases: list[dict[str, Any]] = []
    locked_devices: list[int] = []
    if os.path.isdir(ldir):
        for name in sorted(os.listdir(ldir)):
            full = os.path.join(ldir, name)
            if name.startswith("npu_") and name.endswith(".lock"):
                try:
                    locked_devices.append(int(name[len("npu_") : -len(".lock")]))
                except ValueError:
                    pass
            elif name.endswith(".json") and not name.endswith("_run.json"):
                try:
                    leases.append(_load_json(full))
                except (OSError, json.JSONDecodeError):
                    pass
    active = [l for l in leases if l.get("status") == "active"]
    print(json.dumps({
        "ok": True,
        "out_dir": os.path.abspath(args.out_dir),
        "locked_devices": sorted(locked_devices),
        "active_count": len(active),
        "total_leases": len(leases),
        "leases": leases,
    }, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="P5a 多 Agent 卡租约与隔离工作区托管")
    sub = parser.add_subparsers(dest="command", required=True)

    p_acq = sub.add_parser("acquire", help="锁定卡并创建隔离 worktree/OPP_CACHE")
    p_acq.add_argument("--out-dir", required=True)
    p_acq.add_argument("--item-id", required=True)
    p_acq.add_argument("--devices", required=True)
    p_acq.add_argument("--repo", default=None)
    p_acq.add_argument("--mode", choices=("dir", "git-worktree"), default="dir")

    p_run = sub.add_parser("run", help="在隔离租约环境中带超时执行命令")
    p_run.add_argument("--out-dir", required=True)
    p_run.add_argument("--item-id", required=True)
    p_run.add_argument("--timeout", type=float, default=600.0)
    p_run.add_argument("--cwd", default=None)
    p_run.add_argument("cmd", nargs=argparse.REMAINDER)

    p_rel = sub.add_parser("release", help="释放卡锁并清理工作区")
    p_rel.add_argument("--out-dir", required=True)
    p_rel.add_argument("--item-id", required=True)
    p_rel.add_argument("--keep-worktree", action="store_true")

    p_st = sub.add_parser("status", help="查看当前租约与锁状态")
    p_st.add_argument("--out-dir", required=True)

    args = parser.parse_args()
    dispatch = {
        "acquire": cmd_acquire,
        "run": cmd_run,
        "release": cmd_release,
        "status": cmd_status,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
