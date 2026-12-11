#!/usr/bin/env python3
"""Compare two private RGB-aligned depth runs on their shared valid pixels."""

import argparse
import json
from pathlib import Path

import numpy as np


def load_run(work_root, variant, image_name):
    run = work_root / "runs" / variant
    depth_path = run / "depth_rgb_aligned" / (image_name + "_depth_z_m.npy")
    mask_path = run / "valid_masks_rgb_aligned" / (image_name + "_valid_mask.npy")
    depth = np.load(depth_path, allow_pickle=False)
    mask = np.load(mask_path, allow_pickle=False).astype(bool)
    if depth.ndim != 2 or depth.shape != mask.shape:
        raise ValueError(f"Depth/mask shape mismatch for {variant}/{image_name}")
    valid = mask & np.isfinite(depth) & (depth > 0)
    return depth, valid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--variants", nargs=2, required=True)
    parser.add_argument("--images", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    work_root = args.work_root.expanduser().resolve()
    results = []
    for image_name in args.images:
        (left, left_valid), (right, right_valid) = [
            load_run(work_root, variant, image_name) for variant in args.variants
        ]
        if left.shape != right.shape:
            raise ValueError(f"Depth grid mismatch for {image_name}")
        shared = left_valid & right_valid
        difference = np.abs(left[shared].astype(np.float64) - right[shared].astype(np.float64))
        if not difference.size:
            raise ValueError(f"No shared valid pixels for {image_name}")
        percentiles = np.percentile(difference, (50, 90, 99, 100))
        results.append({
            "image": image_name,
            "shared_valid_pixel_count": int(difference.size),
            "grid_pixel_count": int(left.size),
            "shared_valid_fraction": float(difference.size / left.size),
            "absolute_depth_difference_m": {
                "median": float(percentiles[0]),
                "p90": float(percentiles[1]),
                "p99": float(percentiles[2]),
                "max": float(percentiles[3]),
            },
            "fraction_difference_over_0_05m": float(np.mean(difference > 0.05)),
            "fraction_difference_over_0_10m": float(np.mean(difference > 0.10)),
        })

    output = {
        "variants": args.variants,
        "interpretation": "Absolute differences on the shared valid pixel mask; not a ground-truth accuracy estimate.",
        "images": results,
    }
    target = args.output.expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    for row in results:
        stats = row["absolute_depth_difference_m"]
        print(
            f"{row['image']}: shared={row['shared_valid_pixel_count']}; "
            f"p50={stats['median']:.6f} m; p90={stats['p90']:.6f} m; "
            f"p99={stats['p99']:.6f} m; max={stats['max']:.6f} m"
        )
    print(f"Private comparison JSON: {target}")


if __name__ == "__main__":
    main()
