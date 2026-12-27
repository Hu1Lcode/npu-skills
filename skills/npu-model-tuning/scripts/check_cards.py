#!/usr/bin/env python3
"""检查指定 NPU 卡是否空闲（无其他进程、AICore 利用率低），用于测试前卡占用校验。

用法:
    python check_cards.py                          # 检查当前可见卡
    python check_cards.py --devices 0,1,2,3        # 只检查指定 chip logic id
    python check_cards.py --devices 0,1 --wait 120 # 最多等 120 秒直到空闲
    python check_cards.py --devices 0,1 --json out.json

退出码:
    0 = 全部空闲
    1 = 有卡被占用/不空闲
    2 = 查询失败

说明:
    - 卡号使用 npu-smi 的 chip logic id（与 ASCEND_RT_VISIBLE_DEVICES 的取值一致）。
    - 优先依据 npu-smi 进程表判断；HBM 在空闲时也可能有数 GB 预留，不能只看显存。
    - 真正跑性能测试前，还应记录 npu-smi 快照和同卡其他租户信息。
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

_NUMBER = r"(?:\d+(?:\.\d+)?|N/A|-)"
_CHIP_METRICS = re.compile(
    rf"^\s*({_NUMBER})\s+({_NUMBER})\s*/\s*({_NUMBER})\s+({_NUMBER})\s*/\s*({_NUMBER})\s*$"
)


def _query(*arguments, timeout=10):
    return subprocess.run(
        ["npu-smi", *arguments], capture_output=True, text=True, check=True, timeout=timeout
    ).stdout


def _chip_map():
    """Map (NPU id, chip id) -> chip logic id used by torch_npu."""
    mapping = {}
    for line in _query("info", "-m").splitlines():
        fields = line.split()
        if len(fields) >= 4 and all(field.isdigit() for field in fields[:4]) and fields[2] != "-":
            mapping[(int(fields[0]), int(fields[1]))] = int(fields[2])
    return mapping


def _parse_devices_spec(value):
    """解析逗号/范围卡号规格（如 '0,1,4-5'）为物理 chip logic id 列表。"""
    devices = []
    for item in str(value or "").split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start_s, end_s = item.split("-", 1)
            start, end = int(start_s.strip()), int(end_s.strip())
            if start > end:
                raise ValueError(f"非法卡号范围: {item!r}")
            devices.extend(range(start, end + 1))
        else:
            devices.append(int(item))
    return devices


def _visible_devices():
    """Physical chip logic ids exposed to torch_npu, in logical-index order."""
    value = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if not value:
        return None
    try:
        devices = _parse_devices_spec(value)
    except ValueError:
        return None
    return devices or None


def _number(value):
    return float(value) if value not in ("-", "N/A") else 0.0


def sample(mapping, info_text=None):
    """Return one row per chip: (index, memory_used, memory_total, aicore, power, temp)."""
    rows = []
    power = None
    temperature = None
    npu_id = None
    text = info_text if info_text is not None else _query("info")
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 3:
            continue
        head = cells[0].split()
        if not head or not head[0].isdigit():
            continue
        if len(head) >= 2 and head[1].isdigit():
            chip_id = int(head[0])
            metrics = _CHIP_METRICS.match(cells[2])
            if not metrics:
                continue
            aicore, memory_used, memory_total, hbm_used, hbm_total = (
                _number(value) for value in metrics.groups()
            )
            if hbm_total:
                memory_used, memory_total = hbm_used, hbm_total
            index = mapping.get((npu_id, chip_id), int(head[1]))
            rows.append((index, memory_used, memory_total, aicore, power, temperature))
        else:
            npu_id = int(head[0])
            fields = cells[2].split()
            if len(fields) >= 2:
                current = _number(fields[0]) if fields[0] not in ("-", "N/A") else None
                if current is not None:
                    power = current
                temperature = _number(fields[1]) if fields[1] not in ("-", "N/A") else None
    return sorted(rows)


def parse_processes(mapping=None, info_text=None):
    """从 npu-smi info 的进程表解析每张卡的进程。返回 logic_id -> process list。"""
    chip_map = mapping if mapping is not None else _chip_map()
    text = info_text if info_text is not None else _query("info")
    processes = {}
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not cells:
            continue
        head = cells[0].split()
        # 进程行格式：| NPU Chip | Process id | Process name | Process memory(MB) |
        if len(cells) >= 4 and len(head) >= 2 and head[0].isdigit() and head[1].isdigit():
            pid = cells[1]
            if not pid.isdigit():
                continue
            npu_id, chip_id = int(head[0]), int(head[1])
            logic_id = chip_map.get((npu_id, chip_id))
            if logic_id is None:
                continue
            try:
                memory_mib = int(float(cells[3]))
            except ValueError:
                memory_mib = None
            processes.setdefault(logic_id, []).append(
                {"npu_id": npu_id, "chip_id": chip_id, "pid": int(pid), "name": cells[2], "memory_mib": memory_mib}
            )
    return processes


def snapshot(devices=None, max_util_pct=5.0, max_memory_mib=4096):
    mapping = _chip_map()
    info_text = _query("info")
    processes = parse_processes(mapping=mapping, info_text=info_text)
    rows = []
    for index, used, total, aicore, power, temperature in sample(mapping, info_text=info_text):
        if devices is not None and index not in devices:
            continue
        procs = processes.get(index, [])
        idle = (len(procs) == 0) and (aicore <= max_util_pct)
        rows.append(
            {
                "index": index,
                "memory_used_mib": round(used, 0),
                "memory_total_mib": round(total, 0),
                "utilization_pct": round(aicore, 1),
                "power_w": round(power, 1) if power is not None else None,
                "temperature_c": round(temperature, 0) if temperature is not None else None,
                "process_count": len(procs),
                "processes": procs,
                "idle": idle,
                "memory_high": used > max_memory_mib,
            }
        )
    return sorted(rows, key=lambda item: item["index"])


def main():
    parser = argparse.ArgumentParser(description="检查 NPU 卡是否空闲")
    parser.add_argument("--devices", default=None, help="逗号分隔的 chip logic id；默认使用 ASCEND_RT_VISIBLE_DEVICES 或全部")
    parser.add_argument("--max-util-pct", type=float, default=5.0, help="判定空闲的 AICore 利用率上限")
    parser.add_argument("--max-memory-mib", type=float, default=4096, help="仅用于标记显存偏高的参考阈值")
    parser.add_argument("--wait", type=float, default=0, help="最多等待多少秒直到全部空闲；0=不等待")
    parser.add_argument("--interval", type=float, default=2.0, help="等待时的轮询间隔（秒）")
    parser.add_argument("--json", default=None, help="把结果写到 JSON 文件")
    args = parser.parse_args()

    devices = None
    if args.devices:
        try:
            devices = set(_parse_devices_spec(args.devices))
        except ValueError as exc:
            print(f"[check_cards] 非法 --devices 参数: {exc}", file=sys.stderr)
            return 2
    else:
        visible = _visible_devices()
        devices = set(visible) if visible else None

    deadline = time.monotonic() + max(0.0, args.wait)
    missing_devices = []
    while True:
        try:
            rows = snapshot(devices, args.max_util_pct, args.max_memory_mib)
        except Exception as exc:  # noqa: BLE001
            print(f"[check_cards] 查询 npu-smi 失败: {exc}", file=sys.stderr)
            return 2
        found_ids = {item["index"] for item in rows}
        missing_devices = sorted(devices - found_ids) if devices is not None else []
        all_idle = bool(rows) and not missing_devices and all(item["idle"] for item in rows)
        if all_idle or time.monotonic() >= deadline:
            break
        time.sleep(max(0.1, args.interval))

    if missing_devices:
        print(f"[check_cards] 警告：以下目标卡号未在 npu-smi 中找到: {missing_devices}", file=sys.stderr)

    payload = {
        "all_idle": all_idle,
        "checked_devices": [item["index"] for item in rows],
        "missing_devices": missing_devices,
        "max_util_pct": args.max_util_pct,
        "max_memory_mib": args.max_memory_mib,
        "devices": rows,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    print(f"{'chip':<6}{'util%':>8}{'mem(MiB)':>12}{'proc':>8}{'power(W)':>10}{'temp(C)':>9}{'idle':>7}")
    for item in rows:
        print(
            f"{item['index']:<6}{item['utilization_pct']:>8.1f}{item['memory_used_mib']:>12.0f}"
            f"{item['process_count']:>8}{item['power_w'] if item['power_w'] is not None else '-':>10}"
            f"{item['temperature_c'] if item['temperature_c'] is not None else '-':>9}"
            f"{'YES' if item['idle'] else 'NO':>7}"
        )
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        print(f"[check_cards] wrote {args.json}")
    return 0 if all_idle else 1


if __name__ == "__main__":
    sys.exit(main())
