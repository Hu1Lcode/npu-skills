#!/usr/bin/env python3
"""输出级精度对比：张量 / 图像 / 视频（可选）。

用法:
    python compare_outputs.py reference.pt candidate.pt --json out.json
    python compare_outputs.py ref.png cand.png
    python compare_outputs.py ref.mp4 cand.mp4 --frames 10

支持:
    .pt / .pth / .npy        张量（多个张量需 shape 一致；也可传目录）
    .png / .jpg / .bmp       图像
    .mp4 / .avi / .mov       视频（需要 PyAV；比较等间隔采样帧）
"""
import argparse
import json
import os
import sys

import numpy as np


def load_tensor(path):
    if path.endswith(".npy"):
        return np.load(path, allow_pickle=False)
    import torch

    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict):
        # 常见 checkpoint/dump 结构：优先取唯一张量或 "output"/"latents" 字段
        tensor_values = [value for value in obj.values() if hasattr(value, "detach")]
        if len(tensor_values) == 1:
            obj = tensor_values[0]
        elif "output" in obj:
            obj = obj["output"]
        else:
            raise ValueError(f"{path} 中有多个张量，无法自动选择；请先提取单个张量")
    if hasattr(obj, "detach"):
        obj = obj.detach().float().cpu().numpy()
    return np.asarray(obj)


def load_image(path):
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def load_video(path, frames=None):
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("比较视频需要安装 PyAV（pip install av）") from exc
    with av.open(path) as container:
        stream = container.streams.video[0]
        images = [frame.to_ndarray(format="rgb24").astype(np.float32) / 255.0 for frame in container.decode(stream)]
    if not images:
        raise ValueError(f"{path} 没有可解码帧")
    if frames and frames > 0 and len(images) > frames:
        indices = np.linspace(0, len(images) - 1, frames).astype(int)
        images = [images[index] for index in indices]
    return np.stack(images, axis=0)


def load_any(path, frames=None):
    lower = path.lower()
    if lower.endswith((".pt", ".pth", ".npy")):
        return load_tensor(path), "tensor"
    if lower.endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
        return load_image(path), "image"
    if lower.endswith((".mp4", ".avi", ".mov", ".mkv")):
        return load_video(path, frames), "video"
    raise ValueError(f"不支持的格式: {path}")


def metrics(reference, candidate):
    reference = reference.astype(np.float64)
    candidate = candidate.astype(np.float64)
    if reference.shape != candidate.shape:
        raise ValueError(f"shape 不一致: reference={reference.shape}, candidate={candidate.shape}")
    diff = reference - candidate
    abs_diff = np.abs(diff)
    max_abs = float(abs_diff.max()) if abs_diff.size else 0.0
    mean_abs = float(abs_diff.mean()) if abs_diff.size else 0.0
    rmse = float(np.sqrt(np.mean(diff**2))) if diff.size else 0.0
    ref_flat = reference.reshape(-1)
    cand_flat = candidate.reshape(-1)
    denom = float(np.linalg.norm(ref_flat) * np.linalg.norm(cand_flat))
    cosine_defined = denom > 0
    cosine = float(np.dot(ref_flat, cand_flat) / denom) if cosine_defined else None
    rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(ref_flat) + 1e-12))
    mse = float(np.mean(diff**2)) if diff.size else 0.0
    psnr = float("inf") if mse == 0 else float(10 * np.log10(1.0 / mse))
    result = {
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "rmse": rmse,
        "cosine": cosine,
        "cosine_defined": cosine_defined,
        "rel_l2": rel_l2,
        "psnr": psnr,
        "shape": list(reference.shape),
        "element_count": int(reference.size),
    }
    try:
        from skimage.metrics import structural_similarity as ssim

        if reference.ndim >= 2:
            result["ssim"] = float(ssim(reference, candidate, data_range=1.0, channel_axis=-1 if reference.ndim == 3 else None))
    except Exception:  # noqa: BLE001
        pass
    return result


def evaluate_gate(result, kind, tier, overrides=None):
    """按改动分级评估精度门禁: lossless / op_approx / algorithmic。"""
    overrides = overrides or {}
    checks = []
    failed = []

    def check_min(name, actual, threshold):
        passed = actual is not None and actual >= threshold
        checks.append({"metric": name, "op": ">=", "actual": actual, "threshold": threshold, "passed": passed})
        if not passed:
            failed.append(f"{name}={actual} < {threshold}")

    def check_max(name, actual, threshold):
        passed = actual is not None and actual <= threshold
        checks.append({"metric": name, "op": "<=", "actual": actual, "threshold": threshold, "passed": passed})
        if not passed:
            failed.append(f"{name}={actual} > {threshold}")

    is_media = kind in ("image", "video")
    if tier == "lossless":
        if is_media:
            thr = 0.0 if overrides.get("max_abs") is None else overrides["max_abs"]
            check_max("max_abs_diff", result["max_abs_diff"], thr)
        else:
            thr = 1e-6 if overrides.get("max_abs") is None else overrides["max_abs"]
            check_max("max_abs_diff", result["max_abs_diff"], thr)
            if result.get("cosine_defined"):
                cthr = 0.999999 if overrides.get("cosine") is None else overrides["cosine"]
                check_min("cosine", result["cosine"], cthr)
    elif tier == "op_approx":
        if result.get("cosine_defined"):
            cthr = 0.999 if overrides.get("cosine") is None else overrides["cosine"]
            check_min("cosine", result["cosine"], cthr)
        if is_media:
            pthr = 35.0 if overrides.get("psnr") is None else overrides["psnr"]
            check_min("psnr", result["psnr"], pthr)
            if "ssim" in result:
                sthr = 0.99 if overrides.get("ssim") is None else overrides["ssim"]
                check_min("ssim", result["ssim"], sthr)
        else:
            rthr = 0.05 if overrides.get("rel_l2") is None else overrides["rel_l2"]
            check_max("rel_l2", result["rel_l2"], rthr)
    elif tier == "algorithmic":
        if is_media:
            pthr = 28.0 if overrides.get("psnr") is None else overrides["psnr"]
            check_min("psnr", result["psnr"], pthr)
            if "ssim" in result:
                sthr = 0.92 if overrides.get("ssim") is None else overrides["ssim"]
                check_min("ssim", result["ssim"], sthr)
        else:
            if result.get("cosine_defined"):
                cthr = 0.98 if overrides.get("cosine") is None else overrides["cosine"]
                check_min("cosine", result["cosine"], cthr)
    else:
        raise ValueError(f"非法 gate_tier: {tier!r}")

    return {"tier": tier, "passed": len(failed) == 0, "checks": checks, "failed_checks": failed}


def main():
    parser = argparse.ArgumentParser(description="输出级精度对比（支持分级门禁）")
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--frames", type=int, default=10, help="视频采样帧数")
    parser.add_argument("--gate-tier", choices=("lossless", "op_approx", "algorithmic"), default=None,
                        help="分级门禁：lossless / op_approx / algorithmic")
    parser.add_argument("--cosine-threshold", type=float, default=None)
    parser.add_argument("--max-abs-threshold", type=float, default=None)
    parser.add_argument("--psnr-threshold", type=float, default=None)
    parser.add_argument("--ssim-threshold", type=float, default=None)
    parser.add_argument("--rel-l2-threshold", type=float, default=None)
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    reference, kind = load_any(args.reference, args.frames)
    candidate, _ = load_any(args.candidate, args.frames)
    if kind == "video" and reference.shape[0] != candidate.shape[0]:
        raise SystemExit(f"视频帧数不一致: {reference.shape[0]} vs {candidate.shape[0]}")

    result = metrics(reference, candidate)
    result["type"] = kind
    print(f"type: {kind}")
    print(f"shape: {result['shape']}")
    print(f"max_abs_diff : {result['max_abs_diff']:.6e}")
    print(f"mean_abs_diff: {result['mean_abs_diff']:.6e}")
    print(f"rmse         : {result['rmse']:.6e}")
    cosine_text = f"{result['cosine']:.8f}" if result["cosine"] is not None else "undefined（reference 或 candidate 全零，需人工确认口径）"
    print(f"cosine       : {cosine_text}")
    print(f"rel_l2       : {result['rel_l2']:.6e}")
    print(f"psnr         : {result['psnr']:.4f}")
    if "ssim" in result:
        print(f"ssim         : {result['ssim']:.6f}")

    exit_code = 0
    if args.gate_tier:
        overrides = {
            "cosine": args.cosine_threshold,
            "max_abs": args.max_abs_threshold,
            "psnr": args.psnr_threshold,
            "ssim": args.ssim_threshold,
            "rel_l2": args.rel_l2_threshold,
        }
        gate = evaluate_gate(result, kind, args.gate_tier, overrides)
        result["gate"] = gate
        result["pass"] = gate["passed"]
        print(f"gate         : {args.gate_tier} -> {'PASS' if gate['passed'] else 'FAIL'}")
        for msg in gate["failed_checks"]:
            print(f"  failed     : {msg}")
        exit_code = 0 if gate["passed"] else 1

    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
        print(f"[compare_outputs] wrote {args.json}")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
