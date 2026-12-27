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


SUPPORTED_EXTENSIONS = (
    ".pt", ".pth", ".npy",
    ".png", ".jpg", ".jpeg", ".bmp", ".webp",
    ".mp4", ".avi", ".mov", ".mkv",
)


def _list_supported_files(root):
    found = {}
    for dirpath, _dirs, files in os.walk(root):
        for fname in sorted(files):
            if fname.lower().endswith(SUPPORTED_EXTENSIONS):
                full = os.path.join(dirpath, fname)
                rel = os.path.relpath(full, root).replace(os.sep, "/")
                found[rel] = full
    return dict(sorted(found.items()))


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

    ref_nonfinite = int(np.size(reference) - np.count_nonzero(np.isfinite(reference)))
    cand_nonfinite = int(np.size(candidate) - np.count_nonzero(np.isfinite(candidate)))
    finite = (ref_nonfinite == 0) and (cand_nonfinite == 0)
    if not finite:
        return {
            "finite": False,
            "ref_nonfinite_count": ref_nonfinite,
            "cand_nonfinite_count": cand_nonfinite,
            "max_abs_diff": None,
            "mean_abs_diff": None,
            "rmse": None,
            "cosine": None,
            "cosine_defined": False,
            "zero_mismatch": False,
            "both_zero": False,
            "rel_l2": None,
            "psnr": None,
            "psnr_inf": False,
            "shape": list(reference.shape),
            "element_count": int(reference.size),
        }

    diff = reference - candidate
    abs_diff = np.abs(diff)
    max_abs = float(abs_diff.max()) if abs_diff.size else 0.0
    mean_abs = float(abs_diff.mean()) if abs_diff.size else 0.0
    rmse = float(np.sqrt(np.mean(diff**2))) if diff.size else 0.0
    ref_flat = reference.reshape(-1)
    cand_flat = candidate.reshape(-1)
    ref_norm = float(np.linalg.norm(ref_flat))
    cand_norm = float(np.linalg.norm(cand_flat))
    denom = ref_norm * cand_norm
    cosine_defined = denom > 0
    both_zero = (ref_norm == 0.0 and cand_norm == 0.0)
    zero_mismatch = (ref_norm > 0.0 and cand_norm == 0.0) or (ref_norm == 0.0 and cand_norm > 0.0)
    cosine = float(np.dot(ref_flat, cand_flat) / denom) if cosine_defined else (1.0 if both_zero else None)
    rel_l2 = float(np.linalg.norm(diff) / (ref_norm + 1e-12))
    mse = float(np.mean(diff**2)) if diff.size else 0.0
    psnr_inf = mse == 0.0
    psnr = None if psnr_inf else float(10 * np.log10(1.0 / mse))
    result = {
        "finite": True,
        "ref_nonfinite_count": 0,
        "cand_nonfinite_count": 0,
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "rmse": rmse,
        "cosine": cosine,
        "cosine_defined": cosine_defined,
        "zero_mismatch": zero_mismatch,
        "both_zero": both_zero,
        "rel_l2": rel_l2,
        "psnr": psnr,
        "psnr_inf": psnr_inf,
        "shape": list(reference.shape),
        "element_count": int(reference.size),
    }
    try:
        from skimage.metrics import structural_similarity as ssim

        if reference.ndim == 4 and reference.shape[-1] in (1, 3, 4):
            frame_ssims = [
                float(ssim(reference[t], candidate[t], data_range=1.0, channel_axis=-1))
                for t in range(reference.shape[0])
            ]
            if frame_ssims:
                result["ssim"] = float(np.mean(frame_ssims))
        elif reference.ndim == 3:
            c_axis = -1 if reference.shape[-1] in (1, 3, 4) else None
            result["ssim"] = float(ssim(reference, candidate, data_range=1.0, channel_axis=c_axis))
        elif reference.ndim == 2:
            result["ssim"] = float(ssim(reference, candidate, data_range=1.0, channel_axis=None))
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

    def check_psnr(threshold):
        if result.get("psnr_inf"):
            checks.append({"metric": "psnr", "op": ">=", "actual": "inf", "threshold": threshold, "passed": True})
            return
        check_min("psnr", result.get("psnr"), threshold)

    if not result.get("finite", True):
        checks.append({"metric": "finite", "op": "==", "actual": False, "threshold": True, "passed": False})
        failed.append(
            f"non_finite_values(ref={result.get('ref_nonfinite_count')}, cand={result.get('cand_nonfinite_count')})"
        )
        return {"tier": tier, "passed": False, "checks": checks, "failed_checks": failed}

    if result.get("zero_mismatch"):
        checks.append({"metric": "zero_mismatch", "op": "==", "actual": True, "threshold": False, "passed": False})
        failed.append("zero_mismatch(一侧全零而另一侧非零，余弦无定义)")
        return {"tier": tier, "passed": False, "checks": checks, "failed_checks": failed}

    is_media = kind in ("image", "video")
    if tier == "default":
        cthr = 0.999 if overrides.get("cosine") is None else overrides["cosine"]
        if result.get("cosine_defined") or result.get("both_zero"):
            check_min("cosine", result["cosine"], cthr)
        else:
            check_min("cosine", None, cthr)
    elif tier == "lossless":
        if is_media:
            thr = 0.0 if overrides.get("max_abs") is None else overrides["max_abs"]
            check_max("max_abs_diff", result["max_abs_diff"], thr)
        else:
            thr = 1e-6 if overrides.get("max_abs") is None else overrides["max_abs"]
            check_max("max_abs_diff", result["max_abs_diff"], thr)
            if result.get("cosine_defined") or result.get("both_zero"):
                cthr = 0.999999 if overrides.get("cosine") is None else overrides["cosine"]
                check_min("cosine", result["cosine"], cthr)
    elif tier == "op_approx":
        if result.get("cosine_defined") or result.get("both_zero"):
            cthr = 0.999 if overrides.get("cosine") is None else overrides["cosine"]
            check_min("cosine", result["cosine"], cthr)
        if is_media:
            pthr = 35.0 if overrides.get("psnr") is None else overrides["psnr"]
            check_psnr(pthr)
            if "ssim" in result:
                sthr = 0.99 if overrides.get("ssim") is None else overrides["ssim"]
                check_min("ssim", result["ssim"], sthr)
        else:
            rthr = 0.05 if overrides.get("rel_l2") is None else overrides["rel_l2"]
            check_max("rel_l2", result["rel_l2"], rthr)
    elif tier == "algorithmic":
        if is_media:
            pthr = 28.0 if overrides.get("psnr") is None else overrides["psnr"]
            check_psnr(pthr)
            if "ssim" in result:
                sthr = 0.92 if overrides.get("ssim") is None else overrides["ssim"]
                check_min("ssim", result["ssim"], sthr)
        else:
            if result.get("cosine_defined") or result.get("both_zero"):
                cthr = 0.98 if overrides.get("cosine") is None else overrides["cosine"]
                check_min("cosine", result["cosine"], cthr)
    else:
        raise ValueError(f"非法 gate_tier: {tier!r}")

    return {"tier": tier, "passed": len(failed) == 0, "checks": checks, "failed_checks": failed}


def compare_directories(ref_dir, cand_dir, frames, tier, overrides):
    ref_files = _list_supported_files(ref_dir)
    cand_files = _list_supported_files(cand_dir)
    matched = sorted(set(ref_files) & set(cand_files))
    missing_in_cand = sorted(set(ref_files) - set(cand_files))
    extra_in_cand = sorted(set(cand_files) - set(ref_files))

    per_file = {}
    all_passed = bool(matched) and not missing_in_cand
    cosines = []
    max_abs_vals = []
    mean_abs_vals = []
    rmse_vals = []
    rel_l2_vals = []
    psnr_vals = []
    all_finite = True
    any_zero_mismatch = False

    for rel in matched:
        try:
            ref_arr, kind = load_any(ref_files[rel], frames)
            cand_arr, _ = load_any(cand_files[rel], frames)
            if kind == "video" and ref_arr.shape[0] != cand_arr.shape[0]:
                raise ValueError(f"视频帧数不一致: {ref_arr.shape[0]} vs {cand_arr.shape[0]}")
            res = metrics(ref_arr, cand_arr)
            res["type"] = kind
            gate = evaluate_gate(res, kind, tier, overrides)
            res["gate"] = gate
            res["pass"] = gate["passed"]
            if not gate["passed"]:
                all_passed = False
            if not res.get("finite", True):
                all_finite = False
            if res.get("zero_mismatch"):
                any_zero_mismatch = True
            if res.get("cosine") is not None:
                cosines.append(res["cosine"])
            if res.get("max_abs_diff") is not None:
                max_abs_vals.append(res["max_abs_diff"])
            if res.get("mean_abs_diff") is not None:
                mean_abs_vals.append(res["mean_abs_diff"])
            if res.get("rmse") is not None:
                rmse_vals.append(res["rmse"])
            if res.get("rel_l2") is not None:
                rel_l2_vals.append(res["rel_l2"])
            if res.get("psnr") is not None:
                psnr_vals.append(res["psnr"])
            per_file[rel] = res
        except Exception as exc:  # noqa: BLE001
            all_passed = False
            per_file[rel] = {"pass": False, "error": str(exc)}

    return {
        "type": "directory",
        "reference": os.path.abspath(ref_dir),
        "candidate": os.path.abspath(cand_dir),
        "file_count": len(ref_files),
        "matched_count": len(matched),
        "missing_in_candidate": missing_in_cand,
        "extra_in_candidate": extra_in_cand,
        "finite": all_finite,
        "zero_mismatch": any_zero_mismatch,
        "cosine": min(cosines) if cosines else None,
        "cosine_defined": bool(cosines),
        "max_abs_diff": max(max_abs_vals) if max_abs_vals else None,
        "mean_abs_diff": float(np.mean(mean_abs_vals)) if mean_abs_vals else None,
        "rmse": max(rmse_vals) if rmse_vals else None,
        "rel_l2": max(rel_l2_vals) if rel_l2_vals else None,
        "psnr": min(psnr_vals) if psnr_vals else None,
        "gate_tier": tier,
        "pass": all_passed,
        "files": per_file,
    }


def _fmt_float(val, spec=".6e"):
    if val is None:
        return "N/A"
    return format(val, spec)


def main():
    parser = argparse.ArgumentParser(description="输出级精度对比（支持单文件与目录递归对比及分级门禁）")
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--frames", type=int, default=10, help="视频采样帧数")
    parser.add_argument("--gate-tier", choices=("lossless", "op_approx", "algorithmic"), default=None,
                        help="分级门禁：lossless / op_approx / algorithmic（缺省执行 cosine>=0.999 + finite 默认门禁）")
    parser.add_argument("--cosine-threshold", type=float, default=None)
    parser.add_argument("--max-abs-threshold", type=float, default=None)
    parser.add_argument("--psnr-threshold", type=float, default=None)
    parser.add_argument("--ssim-threshold", type=float, default=None)
    parser.add_argument("--rel-l2-threshold", type=float, default=None)
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    overrides = {
        "cosine": args.cosine_threshold,
        "max_abs": args.max_abs_threshold,
        "psnr": args.psnr_threshold,
        "ssim": args.ssim_threshold,
        "rel_l2": args.rel_l2_threshold,
    }
    tier = args.gate_tier or "default"

    if os.path.isdir(args.reference) and os.path.isdir(args.candidate):
        result = compare_directories(args.reference, args.candidate, args.frames, tier, overrides)
        print(f"type         : directory ({result['matched_count']}/{result['file_count']} matched)")
        if result["missing_in_candidate"]:
            print(f"missing      : {result['missing_in_candidate']}")
        print(f"finite       : {result['finite']}")
        print(f"worst_cosine : {_fmt_float(result['cosine'], '.8f')}")
        print(f"max_abs_diff : {_fmt_float(result['max_abs_diff'])}")
        print(f"gate         : {tier} -> {'PASS' if result['pass'] else 'FAIL'}")
        exit_code = 0 if result["pass"] else 1
    elif os.path.isdir(args.reference) != os.path.isdir(args.candidate):
        raise SystemExit("reference 与 candidate 必须同为文件或同为目录")
    else:
        reference, kind = load_any(args.reference, args.frames)
        candidate, _ = load_any(args.candidate, args.frames)
        if kind == "video" and reference.shape[0] != candidate.shape[0]:
            raise SystemExit(f"视频帧数不一致: {reference.shape[0]} vs {candidate.shape[0]}")

        result = metrics(reference, candidate)
        result["type"] = kind
        gate = evaluate_gate(result, kind, tier, overrides)
        result["gate"] = gate
        result["pass"] = gate["passed"]

        print(f"type: {kind}")
        print(f"shape: {result['shape']}")
        print(f"finite       : {result['finite']}")
        print(f"max_abs_diff : {_fmt_float(result['max_abs_diff'])}")
        print(f"mean_abs_diff: {_fmt_float(result['mean_abs_diff'])}")
        print(f"rmse         : {_fmt_float(result['rmse'])}")
        cosine_text = f"{result['cosine']:.8f}" if result["cosine"] is not None else "undefined（非有限值或单侧全零）"
        print(f"cosine       : {cosine_text}")
        print(f"rel_l2       : {_fmt_float(result['rel_l2'])}")
        psnr_text = "inf" if result.get("psnr_inf") else _fmt_float(result["psnr"], ".4f")
        print(f"psnr         : {psnr_text}")
        if "ssim" in result:
            print(f"ssim         : {result['ssim']:.6f}")
        print(f"gate         : {tier} -> {'PASS' if gate['passed'] else 'FAIL'}")
        for msg in gate["failed_checks"]:
            print(f"  failed     : {msg}")
        exit_code = 0 if gate["passed"] else 1

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        print(f"[compare_outputs] wrote {args.json}")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
