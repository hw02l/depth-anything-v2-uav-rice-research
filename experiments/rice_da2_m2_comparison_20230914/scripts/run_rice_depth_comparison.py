from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from PIL import Image


EXPECTED = {
    "C0_epoch20_P0": "ce7068a619c41775f0d42553510954fc15eb1be15a5cc269f5a485303b2e5fa4",
    "E3_epoch5_B3": "223b75d1f5d81844bc5702565a8291270a8ae951d6e8e7c12be9f1b3ad12e886",
    "base_weights": "ad065c77a7421ca55159a1f0db9433397a607690f2d76bb8a6fc54b1be7a3124",
    "base_config": "3417ccb9df6fafe7e03c46583db7185d15e8ad4f5bbbdd28295bb06cfb132b48",
}
BASE_MODEL_PROVENANCE = {
    "repo_id": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
    "revision": "fd2c22027eaf20374204f14099b8341e1925ad39",
    "weights_sha256": EXPECTED["base_weights"],
    "config_sha256": EXPECTED["base_config"],
    "training_recorded_initial_weights_sha256": "52769e2e95704d0862e708e8772195b861c647dd4812058eaf698a44305c3bcb",
    "training_recorded_initial_config_sha256": "3c6ab05881e6a76edbfd33ff393fdfb082582084e9262826bb1ac0fd2b1dac7c",
    "training_initial_hashes_match_pinned_revision": False,
    "checkpoint_state_load": "All 287 checkpoint model tensors are loaded with strict=True; the initialized base tensors are fully replaced.",
    "limitation": "The original training base artifact was not located in the searched Drive items. The initial-weight provenance mismatch remains unresolved.",
}
IMAGE_NAMES = [f"DJI_{i:04d}.JPG" for i in range(377, 482)]
SHAPE = (3648, 5472)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def append_jsonl(path: Path, value) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def image_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def absolute_sufficient(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> dict:
    if pred.shape != gt.shape or valid.shape != gt.shape:
        raise ValueError(f"RGB/depth/mask coordinate mismatch: {pred.shape}, {gt.shape}, {valid.shape}")
    p = pred[valid].astype(np.float64)
    g = gt[valid].astype(np.float64)
    if not len(p):
        raise ValueError("M2 common-valid mask contains no pixels")
    if not np.isfinite(p).all() or not np.isfinite(g).all() or np.any(g <= 0):
        raise FloatingPointError("Nonfinite predictions or invalid reference values in M2-valid pixels")
    e = p - g
    return {
        "valid_pixel_count": int(len(p)),
        "valid_pixel_fraction": float(valid.mean()),
        "abs_error_sum_m": float(np.abs(e).sum(dtype=np.float64)),
        "squared_error_sum_m2": float(np.square(e).sum(dtype=np.float64)),
        "abs_rel_sum": float((np.abs(e) / g).sum(dtype=np.float64)),
        "error_sum_m": float(e.sum(dtype=np.float64)),
        "prediction_sum_m": float(p.sum(dtype=np.float64)),
        "reference_sum_m": float(g.sum(dtype=np.float64)),
        "prediction_square_sum_m2": float(np.square(p).sum(dtype=np.float64)),
        "reference_square_sum_m2": float(np.square(g).sum(dtype=np.float64)),
        "cross_sum_m2": float(np.multiply(p, g).sum(dtype=np.float64)),
        "mae_m": float(np.abs(e).mean()),
        "rmse_m": float(np.sqrt(np.square(e).mean())),
        "abs_rel": float((np.abs(e) / g).mean()),
        "bias_m": float(e.mean()),
        "pearson_r": pearson(p, g),
        "prediction_nonpositive_count": int((p <= 0).sum()),
        "prediction_above_80m_count": int((p > 80.001).sum()),
    }


def pearson(p: np.ndarray, g: np.ndarray) -> float | None:
    pc, gc = p - p.mean(), g - g.mean()
    denominator = float(np.sqrt(np.dot(pc, pc) * np.dot(gc, gc)))
    return float(np.dot(pc, gc) / denominator) if denominator > 0 else None


def local14_sufficient(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, image_index: int, sampler) -> dict:
    result = {
        "local14_pair_count": 0, "local14_error_abs_sum_m": 0.0,
        "local14_error_square_sum_m2": 0.0, "local14_gt_delta_abs_sum_m": 0.0,
        "local14_prediction_delta_abs_sum_m": 0.0, "local14_sign_matches": 0,
        "local14_nonzero_gt_pairs": 0, "local14_large_pair_count": 0,
        "local14_large_error_abs_sum_m": 0.0, "local14_large_error_square_sum_m2": 0.0,
        "local14_large_gt_delta_abs_sum_m": 0.0,
        "local14_large_prediction_delta_abs_sum_m": 0.0,
        "local14_large_sign_matches": 0,
    }
    for _axis, y, x, yy, xx in sampler(gt.shape, valid, image_index, 14):
        gd = gt[y, x].astype(np.float64) - gt[yy, xx].astype(np.float64)
        pd = pred[y, x].astype(np.float64) - pred[yy, xx].astype(np.float64)
        error = pd - gd
        result["local14_pair_count"] += int(len(gd))
        result["local14_error_abs_sum_m"] += float(np.abs(error).sum(dtype=np.float64))
        result["local14_error_square_sum_m2"] += float(np.square(error).sum(dtype=np.float64))
        result["local14_gt_delta_abs_sum_m"] += float(np.abs(gd).sum(dtype=np.float64))
        result["local14_prediction_delta_abs_sum_m"] += float(np.abs(pd).sum(dtype=np.float64))
        result["local14_sign_matches"] += int((np.sign(pd) == np.sign(gd)).sum())
        result["local14_nonzero_gt_pairs"] += int((gd != 0).sum())
        large = np.abs(gd) >= 0.2
        gl, pl, el = gd[large], pd[large], error[large]
        result["local14_large_pair_count"] += int(len(gl))
        result["local14_large_error_abs_sum_m"] += float(np.abs(el).sum(dtype=np.float64))
        result["local14_large_error_square_sum_m2"] += float(np.square(el).sum(dtype=np.float64))
        result["local14_large_gt_delta_abs_sum_m"] += float(np.abs(gl).sum(dtype=np.float64))
        result["local14_large_prediction_delta_abs_sum_m"] += float(np.abs(pl).sum(dtype=np.float64))
        result["local14_large_sign_matches"] += int((np.sign(pl) == np.sign(gl)).sum())
    return result


def add_local_rates(row: dict) -> dict:
    row = dict(row)
    n = row["local14_pair_count"]
    large_n = row["local14_large_pair_count"]
    row["local14_mae_m"] = row["local14_error_abs_sum_m"] / n if n else None
    row["local14_rmse_m"] = math.sqrt(row["local14_error_square_sum_m2"] / n) if n else None
    row["local14_sign_match_rate"] = row["local14_sign_matches"] / row["local14_nonzero_gt_pairs"] if row["local14_nonzero_gt_pairs"] else None
    row["local14_large_mae_m"] = row["local14_large_error_abs_sum_m"] / large_n if large_n else None
    row["local14_large_rmse_m"] = math.sqrt(row["local14_large_error_square_sum_m2"] / large_n) if large_n else None
    row["local14_large_amplitude_ratio"] = row["local14_large_prediction_delta_abs_sum_m"] / row["local14_large_gt_delta_abs_sum_m"] if row["local14_large_gt_delta_abs_sum_m"] else None
    row["local14_large_sign_match_rate"] = row["local14_large_sign_matches"] / large_n if large_n else None
    return row


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate_layout(dataset: Path) -> list[Path]:
    image_roots = (dataset / "images", dataset / "images" / "rgb_aligned")
    matching_roots = [root for root in image_roots if root.is_dir() and
                      {p.name for p in root.glob("DJI_*.JPG")} == set(IMAGE_NAMES)]
    if len(matching_roots) != 1:
        raise ValueError(f"Expected exactly one canonical image directory; found {matching_roots}")
    images = sorted(matching_roots[0].glob("DJI_*.JPG"))
    if [path.name for path in images] != IMAGE_NAMES:
        raise ValueError(f"Expected exactly DJI_0377.JPG..DJI_0481.JPG (105); found {len(images)}")
    depth_dir = dataset / "M2" / "depth_rgb_aligned"
    mask_dir = dataset / "M2" / "valid_masks_rgb_aligned"
    expected_depths = {f"{name}_depth_z_m.npy" for name in IMAGE_NAMES}
    expected_masks = {f"{name}_valid_mask.npy" for name in IMAGE_NAMES}
    if {p.name for p in depth_dir.glob("*.npy")} != expected_depths:
        raise ValueError("M2 depth inventory does not match the 105 canonical images")
    if {p.name for p in mask_dir.glob("*.npy")} != expected_masks:
        raise ValueError("M2 mask inventory does not match the 105 canonical images")
    return images


def summarize(rows: list[dict], condition: str) -> dict:
    n = sum(int(r["valid_pixel_count"]) for r in rows)
    abs_sum = sum(float(r["abs_error_sum_m"]) for r in rows)
    sq_sum = sum(float(r["squared_error_sum_m2"]) for r in rows)
    rel_sum = sum(float(r["abs_rel_sum"]) for r in rows)
    error_sum = sum(float(r["error_sum_m"]) for r in rows)
    ps, gs = sum(r["prediction_sum_m"] for r in rows), sum(r["reference_sum_m"] for r in rows)
    p2 = sum(r["prediction_square_sum_m2"] for r in rows)
    g2 = sum(r["reference_square_sum_m2"] for r in rows)
    cross = sum(r["cross_sum_m2"] for r in rows)
    covariance = cross - ps * gs / n
    vp = p2 - ps * ps / n
    vg = g2 - gs * gs / n
    pair_n = sum(r["local14_pair_count"] for r in rows)
    large_n = sum(r["local14_large_pair_count"] for r in rows)
    local_abs = sum(r["local14_error_abs_sum_m"] for r in rows)
    local_sq = sum(r["local14_error_square_sum_m2"] for r in rows)
    large_abs = sum(r["local14_large_error_abs_sum_m"] for r in rows)
    large_sq = sum(r["local14_large_error_square_sum_m2"] for r in rows)
    large_gt = sum(r["local14_large_gt_delta_abs_sum_m"] for r in rows)
    large_pred = sum(r["local14_large_prediction_delta_abs_sum_m"] for r in rows)
    large_sign = sum(r["local14_large_sign_matches"] for r in rows)
    return {
        "condition": condition, "image_count": len(rows), "valid_pixel_count_pooled": n,
        "valid_pixel_fraction_median": float(np.median([r["valid_pixel_fraction"] for r in rows])),
        "mae_m_pooled": abs_sum / n, "rmse_m_pooled": math.sqrt(sq_sum / n),
        "abs_rel_pooled": rel_sum / n, "bias_m_pooled": error_sum / n,
        "pearson_r_pooled": covariance / math.sqrt(vp * vg) if vp > 0 and vg > 0 else None,
        "mae_m_image_mean": float(np.mean([r["mae_m"] for r in rows])),
        "mae_m_image_median": float(np.median([r["mae_m"] for r in rows])),
        "rmse_m_image_mean": float(np.mean([r["rmse_m"] for r in rows])),
        "rmse_m_image_median": float(np.median([r["rmse_m"] for r in rows])),
        "abs_rel_image_mean": float(np.mean([r["abs_rel"] for r in rows])),
        "bias_m_image_mean": float(np.mean([r["bias_m"] for r in rows])),
        "pearson_r_image_mean": float(np.nanmean([r["pearson_r"] for r in rows if r["pearson_r"] is not None])),
        "local14_pair_count": pair_n,
        "local14_delta_mae_m_pooled": local_abs / pair_n if pair_n else None,
        "local14_delta_rmse_m_pooled": math.sqrt(local_sq / pair_n) if pair_n else None,
        "local14_large_delta_threshold_m": 0.2,
        "local14_large_pair_count": large_n,
        "local14_large_delta_mae_m_pooled": large_abs / large_n if large_n else None,
        "local14_large_delta_rmse_m_pooled": math.sqrt(large_sq / large_n) if large_n else None,
        "local14_large_amplitude_ratio_pooled": large_pred / large_gt if large_gt else None,
        "local14_large_sign_match_rate_pooled": large_sign / large_n if large_n else None,
        "prediction_nonpositive_count_on_m2_mask": sum(r["prediction_nonpositive_count"] for r in rows),
        "prediction_above_80m_count_on_m2_mask": sum(r["prediction_above_80m_count"] for r in rows),
    }


def bootstrap_paired(rows_a: list[dict], rows_b: list[dict], n_boot: int = 5000) -> dict:
    if len(rows_a) != 105 or len(rows_b) != 105:
        raise ValueError("Paired image bootstrap requires both complete 105-image runs")
    rng = np.random.default_rng(20261218)
    nimg = len(rows_a)
    sampled = rng.integers(0, nimg, size=(n_boot, nimg))
    out = {}
    for name, sum_key, den_key, transform in (
        ("mae_m_pooled", "abs_error_sum_m", "valid_pixel_count", lambda a, n: a / n),
        ("rmse_m_pooled", "squared_error_sum_m2", "valid_pixel_count", lambda a, n: np.sqrt(a / n)),
        ("abs_rel_pooled", "abs_rel_sum", "valid_pixel_count", lambda a, n: a / n),
        ("bias_m_pooled", "error_sum_m", "valid_pixel_count", lambda a, n: a / n),
        ("local14_large_delta_mae_m_pooled", "local14_large_error_abs_sum_m", "local14_large_pair_count", lambda a, n: a / n),
    ):
        values = []
        for rows in (rows_a, rows_b):
            sums = np.asarray([r[sum_key] for r in rows], dtype=np.float64)
            dens = np.asarray([r[den_key] for r in rows], dtype=np.float64)
            numerator = sums[sampled].sum(axis=1)
            denominator = dens[sampled].sum(axis=1)
            values.append(transform(numerator, denominator))
        difference = values[1] - values[0]
        out[name] = {
            "difference_E3_B3_minus_C0_P0": float(np.median(difference)),
            "ci95_low": float(np.quantile(difference, 0.025)),
            "ci95_high": float(np.quantile(difference, 0.975)),
            "bootstrap_replicates": n_boot,
            "resampling_unit": "image; paired; same sampled image indices for both conditions",
        }
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_condition(condition: str, image_paths: list[Path], dataset: Path, out_root: Path,
                  repo: Path, base: Path, checkpoint: Path, device: str, loader, predictor):
    expected_sha = EXPECTED[condition]
    actual_sha = sha256_file(checkpoint)
    if actual_sha != expected_sha:
        raise ValueError(f"{condition} checkpoint SHA256 mismatch: {actual_sha}")
    output_dir = out_root / condition
    prediction_dir = output_dir / "predictions_float32_npz"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / "progress.jsonl"
    metadata_path = output_dir / "run_metadata.json"
    helper_paths = [
        repo / "experiments/native_resolution_patch_training_20261111/inference.py",
        repo / "experiments/best_model_inference_combination_20261122/run_b3.py",
        repo / "experiments/c0_extended_training_20261126/evaluate_final_b3.py",
        repo / "src/uav_metric_research/multiscale.py",
    ]
    metadata = {
        "condition": condition, "checkpoint_sha256": actual_sha,
        "base_model_weights_sha256": sha256_file(base / "model.safetensors"),
        "base_model_config_sha256": sha256_file(base / "config.json"),
        "input_names_sha256": hashlib.sha256(("\n".join(IMAGE_NAMES) + "\n").encode()).hexdigest(),
        "inference_helper_sha256": {p.relative_to(repo).as_posix(): sha256_file(p) for p in helper_paths},
        "rgb_contract": "PIL RGB uint8 HxWx3, range 0..255; never BGR or unit float",
        "reference": "Metashape M2 rgb_aligned Z depth in meters; saved scale already applied once",
        "common_mask": "M2 valid mask only; no interpolation; identical mask for both model conditions",
        "output": "float32 meters; compressed NPZ with member depth_m; raw values are not clipped or rescaled",
        "python": sys.version, "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0), "gpu_total_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory),
        "repository_revision": subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
            capture_output=True, text=True,
        ).stdout.strip(),
        "created_unix_time": time.time(),
    }
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        for key in ("condition", "checkpoint_sha256", "input_names_sha256", "inference_helper_sha256", "output"):
            if previous.get(key) != metadata.get(key):
                raise ValueError(f"Resume provenance mismatch for {condition}: {key}")
    else:
        write_json(metadata_path, metadata)

    rows = read_jsonl(progress_path)
    processed = {}
    for row in rows:
        image_name = row["image_name"]
        if image_name in processed:
            raise ValueError(f"Duplicate progress row for {image_name}")
        prediction_path = output_dir / row["prediction_relpath"]
        if not prediction_path.is_file() or sha256_file(prediction_path) != row["prediction_sha256"]:
            raise ValueError(f"Saved prediction integrity check failed: {image_name}")
        processed[image_name] = row
    missing = [path for path in image_paths if path.name not in processed]
    if not missing:
        print(f"{condition}: already complete ({len(rows)}/105), verified saved prediction hashes", flush=True)
        return rows, metadata

    model, checkpoint_audit = loader(base, checkpoint, device)
    audit_path = output_dir / "checkpoint_state_load_audit.json"
    if audit_path.exists():
        prior = json.loads(audit_path.read_text(encoding="utf-8"))
        if prior.get("checkpoint_sha256") != actual_sha or prior.get("strict_load") is not True:
            raise ValueError(f"Checkpoint audit does not match {condition}")
    else:
        if condition == "E3_epoch5_B3":
            nested = checkpoint_audit.get("checkpoint_state_load_audit", {})
            loader_sha = nested.get("sha256")
            strict = nested.get("strict_load") is True
        else:
            loader_sha = checkpoint_audit.get("checkpoint_sha256")
            strict = checkpoint_audit.get("strict_load") is True
        if loader_sha != actual_sha or not strict:
            raise ValueError(f"Checkpoint loader audit failed for {condition}: {checkpoint_audit}")
        write_json(audit_path, {
            "checkpoint_sha256": actual_sha, "strict_load": True,
            "loader_audit": checkpoint_audit,
        })

    depth_dir = dataset / "M2" / "depth_rgb_aligned"
    mask_dir = dataset / "M2" / "valid_masks_rgb_aligned"
    for ordinal, image_path in enumerate(image_paths, start=1):
        if image_path.name in processed:
            continue
        rgb = image_rgb(image_path)
        if rgb.dtype != np.uint8 or rgb.shape != (*SHAPE, 3) or int(rgb.max()) <= 1:
            raise ValueError(f"RGB input contract/dimensions failed: {image_path.name}, {rgb.dtype}, {rgb.shape}")
        gt_path = depth_dir / f"{image_path.name}_depth_z_m.npy"
        mask_path = mask_dir / f"{image_path.name}_valid_mask.npy"
        gt = np.load(gt_path, mmap_mode="r", allow_pickle=False)
        raw_mask = np.load(mask_path, mmap_mode="r", allow_pickle=False)
        if gt.shape != SHAPE or gt.dtype != np.float32 or raw_mask.shape != SHAPE or raw_mask.dtype != np.uint8:
            raise ValueError(f"M2 shape/dtype mismatch for {image_path.name}: {gt.shape}/{gt.dtype}, {raw_mask.shape}/{raw_mask.dtype}")
        valid = np.asarray(raw_mask > 0)
        if not np.any(valid) or not np.isfinite(gt[valid]).all() or np.any(gt[valid] <= 0):
            raise ValueError(f"M2 common mask selects invalid reference depth: {image_path.name}")
        filename = image_path.name + "_depth_m.npz"
        dest = prediction_dir / filename
        if dest.exists():
            with np.load(dest, allow_pickle=False) as saved:
                if set(saved.files) != {"depth_m"}:
                    raise ValueError(f"Untracked prediction archive has unexpected members; preserve and inspect: {dest}")
                prediction = np.asarray(saved["depth_m"])
            if prediction.shape != SHAPE or prediction.dtype != np.float32 or not np.isfinite(prediction).all():
                raise ValueError(f"Untracked prediction archive is incomplete or invalid; preserve and inspect: {dest}")
            elapsed = None
            inference_audit = {"recovered_existing_prediction_after_interruption": True}
            peak_allocated = peak_reserved = None
        else:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.monotonic()
            prediction, inference_audit = predictor(model, rgb, device)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start
            prediction = np.asarray(prediction, dtype=np.float32)
            if prediction.shape != SHAPE or not np.isfinite(prediction).all():
                raise FloatingPointError(f"Prediction shape/nonfinite check failed: {condition}/{image_path.name}")
            partial = dest.with_name(dest.name + ".partial")
            with partial.open("xb") as stream:
                np.savez_compressed(stream, depth_m=prediction.astype(np.float32, copy=False))
                stream.flush()
                os.fsync(stream.fileno())
            partial.replace(dest)
            peak_allocated = int(torch.cuda.max_memory_allocated())
            peak_reserved = int(torch.cuda.max_memory_reserved())

        absolute = absolute_sufficient(prediction, gt, valid)
        local = local14_sufficient(prediction, gt, valid, IMAGE_NAMES.index(image_path.name),
                                   __import__("uav_metric_research.multiscale", fromlist=["sample_pairs"]).sample_pairs)
        local = add_local_rates(local)
        digest = sha256_file(dest)
        row = {
            "condition": condition, "image_index": IMAGE_NAMES.index(image_path.name),
            "image_name": image_path.name, "prediction_relpath": dest.relative_to(output_dir).as_posix(),
            "prediction_sha256": digest, "inference_seconds": elapsed,
            "gpu_peak_allocated_bytes": peak_allocated,
            "gpu_peak_reserved_bytes": peak_reserved,
            "prediction_min_m": float(prediction.min()), "prediction_max_m": float(prediction.max()),
            **absolute, **local,
            "fusion_audit": inference_audit,
        }
        append_jsonl(progress_path, row)
        rows.append(row)
        processed[image_path.name] = row
        print(json.dumps({"condition": condition, "done": len(processed), "total": 105,
                          "image": image_path.name, "seconds": round(elapsed, 3),
                          "valid_fraction": round(absolute["valid_pixel_fraction"], 4)}, ensure_ascii=False), flush=True)
        del prediction, rgb, gt, raw_mask, valid
        torch.cuda.empty_cache()

    if len(processed) != 105:
        raise RuntimeError(f"{condition} ended with only {len(processed)}/105 images")
    return rows, metadata


def finalize_visuals(dataset: Path, out_root: Path, rows_a: list[dict], rows_b: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary_a, summary_b = summarize(rows_a, "C0-epoch20-P0"), summarize(rows_b, "E3-epoch5-B3")
    vrows = {"C0_epoch20_P0": {r["image_name"]: r for r in rows_a},
             "E3_epoch5_B3": {r["image_name"]: r for r in rows_b}}
    figures = out_root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    rgb_root = dataset / "images"
    if not (rgb_root / IMAGE_NAMES[0]).is_file():
        rgb_root = rgb_root / "rgb_aligned"
    chosen = [0, 52, 104]
    for index in chosen:
        name = IMAGE_NAMES[index]
        rgb = image_rgb(rgb_root / name)
        gt = np.load(dataset / "M2" / "depth_rgb_aligned" / f"{name}_depth_z_m.npy", mmap_mode="r")
        valid = np.load(dataset / "M2" / "valid_masks_rgb_aligned" / f"{name}_valid_mask.npy", mmap_mode="r") > 0
        with np.load(out_root / "C0_epoch20_P0" / vrows["C0_epoch20_P0"][name]["prediction_relpath"], allow_pickle=False) as saved:
            pred_a = saved["depth_m"].copy()
        with np.load(out_root / "E3_epoch5_B3" / vrows["E3_epoch5_B3"][name]["prediction_relpath"], allow_pickle=False) as saved:
            pred_b = saved["depth_m"].copy()
        sample = np.concatenate([
            np.asarray(gt[::16, ::16])[np.asarray(valid[::16, ::16])],
            pred_a[::16, ::16][valid[::16, ::16]], pred_b[::16, ::16][valid[::16, ::16]],
        ])
        vmin, vmax = np.quantile(sample[np.isfinite(sample)], [0.01, 0.99]).tolist()
        fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)
        axes[0, 0].imshow(rgb); axes[0, 0].set_title(f"RGB {name}")
        panels = [
            (np.ma.masked_where(~valid, gt), "Metashape M2"),
            (np.ma.masked_where(~valid, pred_a), "C0 epoch20 + P0"),
            (np.ma.masked_where(~valid, pred_b), "E3 epoch5 + B3"),
        ]
        for axis, (array, title) in zip(axes[0, 1:], panels):
            im = axis.imshow(array, cmap="viridis", vmin=vmin, vmax=vmax); axis.set_title(title)
            fig.colorbar(im, ax=axis, fraction=0.046, pad=0.04, label="Z depth (m)")
        for axis, array, title in (
            (axes[1, 0], np.ma.masked_where(~valid, np.abs(pred_a - gt)), "|C0-P0 − M2| (m)"),
            (axes[1, 1], np.ma.masked_where(~valid, np.abs(pred_b - gt)), "|E3-B3 − M2| (m)"),
        ):
            im = axis.imshow(array, cmap="magma", vmin=0, vmax=5); axis.set_title(title)
            fig.colorbar(im, ax=axis, fraction=0.046, pad=0.04, label="absolute error (m)")
        row_y = int(np.argmax(valid.sum(axis=1)))
        x = np.arange(SHAPE[1])
        axes[1, 2].plot(x[valid[row_y]], gt[row_y, valid[row_y]], label="M2", linewidth=1)
        axes[1, 2].plot(x[valid[row_y]], pred_a[row_y, valid[row_y]], label="C0-P0", linewidth=1)
        axes[1, 2].plot(x[valid[row_y]], pred_b[row_y, valid[row_y]], label="E3-B3", linewidth=1)
        axes[1, 2].set_title(f"Depth profile, row={row_y}"); axes[1, 2].set_xlabel("x (RGB pixel)"); axes[1, 2].set_ylabel("Z depth (m)"); axes[1, 2].legend()
        for axis in axes.flat:
            axis.set_xticks([]); axis.set_yticks([])
        axes[1, 2].set_xticks(np.linspace(0, SHAPE[1] - 1, 5, dtype=int))
        fig.suptitle(f"Shared M2 valid pixels; common depth scale {vmin:.2f}–{vmax:.2f} m", fontsize=13)
        fig.savefig(figures / f"comparison_{name[:-4]}.png", dpi=140)
        plt.close(fig)

    image_rows = sorted(rows_a, key=lambda r: r["image_index"])
    image_rows_b = sorted(rows_b, key=lambda r: r["image_index"])
    fig, axes = plt.subplots(2, 1, figsize=(16, 9), constrained_layout=True)
    x = np.arange(105)
    axes[0].plot(x, [r["mae_m"] for r in image_rows], label="C0 epoch20 + P0")
    axes[0].plot(x, [r["mae_m"] for r in image_rows_b], label="E3 epoch5 + B3")
    axes[0].set_ylabel("MAE (m)"); axes[0].legend(); axes[0].grid(alpha=.25)
    axes[1].plot(x, [r["valid_pixel_fraction"] for r in image_rows], color="black")
    axes[1].set_ylabel("M2 valid fraction"); axes[1].set_xlabel("image index (DJI_0377–DJI_0481)"); axes[1].grid(alpha=.25)
    fig.savefig(figures / "per_image_mae_and_valid_fraction.png", dpi=150)
    plt.close(fig)

    rows = []
    for condition, source in (("C0-epoch20-P0", rows_a), ("E3-epoch5-B3", rows_b)):
        rows.extend({k: v for k, v in row.items() if k != "fusion_audit"} | {"condition": condition} for row in source)
    write_csv(out_root / "per_image_metrics.csv", rows)
    paired = bootstrap_paired(rows_a, rows_b)
    write_json(out_root / "summary.json", {
        "C0_epoch20_P0": summary_a, "E3_epoch5_B3": summary_b,
        "paired_image_bootstrap_E3_B3_minus_C0_P0": paired,
        "interpretation": "M2 is a photogrammetric reference, not independently surveyed ground truth. Results compare model+inference combinations; they do not isolate model and inference-method effects.",
        "local_metric_caveat": "14 px and 0.2 m thresholds are image-space sampling settings; they do not guarantee the same physical scale as previous datasets.",
        "visual_depth_scale": "For each representative image, one shared 1st–99th percentile scale from M2 and both predictions on the shared M2 mask; error maps use 0–5 m.",
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--base-model-dir", type=Path, required=True)
    parser.add_argument("--c0-checkpoint", type=Path, required=True)
    parser.add_argument("--e3-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU runtime is required")
    if sha256_file(args.base_model_dir / "model.safetensors") != EXPECTED["base_weights"] or sha256_file(args.base_model_dir / "config.json") != EXPECTED["base_config"]:
        raise ValueError("Base Metric Outdoor Small model/config hash mismatch")
    images = validate_layout(args.dataset_root)
    repo = args.repo_root.resolve()
    native = repo / "experiments/native_resolution_patch_training_20261111"
    best = repo / "experiments/best_model_inference_combination_20261122"
    c0 = repo / "experiments/c0_extended_training_20261126"
    sys.path.insert(0, str(repo / "src")); sys.path.insert(0, str(native)); sys.path.insert(0, str(best)); sys.path.insert(0, str(c0))
    import inference as native_inference
    import run_b3 as b3
    import evaluate_final_b3 as c0_eval
    import uav_metric_research.multiscale as multiscale
    # The selected checkpoints record a different initial-file hash from the
    # immutable public snapshot. Their complete model state is verified below;
    # use the public snapshot hash only for the architecture/base-load audit.
    b3.BASE_MODEL_SHA256 = EXPECTED["base_weights"]
    b3.BASE_CONFIG_SHA256 = EXPECTED["base_config"]

    args.output_root.mkdir(parents=True, exist_ok=True)
    provenance = {
        "experiment": "rice UAV DA2 vs Metashape M2 Z-depth",
        "input_images": {"count": 105, "first": IMAGE_NAMES[0], "last": IMAGE_NAMES[-1], "size_px": [5472, 3648]},
        "metashape_reference": "M2 depth_rgb_aligned, float32 meters, camera optical-axis Z; mask applied identically to both conditions",
        "no_metashape_rescaling_or_depth_calibration": True,
        "base_model_provenance": BASE_MODEL_PROVENANCE,
        "gpu": torch.cuda.get_device_name(0), "gpu_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory),
        "torch": torch.__version__, "cuda": torch.version.cuda, "python": sys.version,
        "repo_revision": subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
            capture_output=True, text=True,
        ).stdout.strip(),
    }
    provenance_path = args.output_root / "experiment_provenance.json"
    if provenance_path.exists():
        old = json.loads(provenance_path.read_text(encoding="utf-8"))
        for key in ("experiment", "input_images", "metashape_reference", "no_metashape_rescaling_or_depth_calibration", "base_model_provenance"):
            if old.get(key) != provenance.get(key):
                raise ValueError(f"Existing output root provenance mismatch: {key}")
    else:
        write_json(provenance_path, provenance)

    device = "cuda"
    rows_a, _ = run_condition(
        "C0_epoch20_P0", images, args.dataset_root, args.output_root, repo,
        args.base_model_dir, args.c0_checkpoint, device,
        lambda base, checkpoint, dev: c0_eval.load_epoch20_model(base, checkpoint, dev),
        lambda model, rgb, dev: (native_inference.infer_depth(model, rgb, dev, "P0").prediction, {"method": "P0", "short_side_px": 518}),
    )
    del _
    torch.cuda.empty_cache()
    rows_b, _ = run_condition(
        "E3_epoch5_B3", images, args.dataset_root, args.output_root, repo,
        args.base_model_dir, args.e3_checkpoint, device,
        lambda base, checkpoint, dev: b3.load_model("E3", base, checkpoint, dev),
        lambda model, rgb, dev: b3.predict_b3(model, rgb, dev),
    )
    finalize_visuals(args.dataset_root, args.output_root, rows_a, rows_b)
    write_json(args.output_root / "run_complete.json", {
        "status": "complete", "images_per_condition": {"C0_epoch20_P0": len(rows_a), "E3_epoch5_B3": len(rows_b)},
        "all_prediction_values_preserved_without_clipping_or_scale_adjustment": True,
        "finished_unix_time": time.time(),
    })
    print("RUN_FINISHED", str(args.output_root), flush=True)


if __name__ == "__main__":
    main()

