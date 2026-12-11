#!/usr/bin/env python3
"""Create a public-safe aggregate summary from private Metashape reports."""

import argparse
import json
import statistics
from pathlib import Path


def describe(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return None
    return {
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def summarize_variant(path):
    source = json.loads(path.read_text(encoding="utf-8"))
    maps = source["depth_maps"]
    sizes = {}
    for item in maps:
        width, height = item["depth_map_size_px"]
        label = f"{width}x{height}"
        sizes[label] = sizes.get(label, 0) + 1
    native = [item["native_undistorted"] for item in maps]
    rgb = [item["rgb_aligned"] for item in maps]
    return {
        "software_version": source["software_version"],
        "quality": source["description"],
        "downscale": int(source["downscale"]),
        "filter_mode": source["filter_mode"],
        "registered_images": int(source["registered_images_in_base"]),
        "depth_maps_exported": int(source["depth_maps_exported"]),
        "build_depth_maps_runtime_seconds": float(source["build_depth_maps_runtime_seconds"]),
        "map_dimensions_px_counts": sizes,
        "native_undistorted_valid_fraction": describe(item["valid_fraction"] for item in native),
        "rgb_aligned_valid_fraction": describe(item["valid_fraction"] for item in rgb),
        "rgb_aligned_per_image_median_depth_m": describe(item["median_m"] for item in rgb),
        "maximum_rgb_to_depth_mapping_error_px": max(
            float(item["calibration_mapping_max_sample_error_px"]) for item in maps
        ),
        "depth_unit": "m",
        "depth_quantity": "camera optical-axis Z depth; not elevation or crop height",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", default=["M1", "M2", "M3", "M4"])
    args = parser.parse_args()

    variants = {}
    for name in args.variants:
        source = args.work_root / "runs" / name / "reports" / "depth_metrics_private.json"
        if source.is_file():
            variants[name] = summarize_variant(source)
    if not variants:
        raise SystemExit("No complete variant summaries were found")

    sfm_path = args.work_root / "reports" / "sfm_metrics_private.json"
    sfm = json.loads(sfm_path.read_text(encoding="utf-8")) if sfm_path.is_file() else {}
    residual = sfm.get("camera_reference_residual_m", {})
    alignment = sfm.get("alignment", {})
    summary = {
        "dataset": "2023-09-14 low-altitude rice-field UAV sequence",
        "primary_images": 105,
        "camera": "DJI Mavic 2 Pro / Hasselblad L1D-20c",
        "image_resolution_px": [5472, 3648],
        "software_version": next(iter(variants.values())).get("software_version"),
        "sfm": {
            "registered_images": alignment.get("registered_image_count"),
            "tie_point_count": alignment.get("tie_point_count"),
            "mean_tie_point_reprojection_error_px": alignment.get("mean_tie_point_reprojection_error_px"),
            "median_tie_point_reprojection_error_px": alignment.get("median_tie_point_reprojection_error_px"),
            "p90_tie_point_reprojection_error_px": alignment.get("p90_tie_point_reprojection_error_px"),
            "camera_reference_fit_residual_m": {
                key: residual.get(key) for key in ("count", "mean", "median", "p90", "max")
            },
            "metric_scale_coefficient": sfm.get("metric_scale"),
            "interpretation": "GNSS fit residuals are not independent ground-truth accuracy measurements",
        },
        "mvs_variants": variants,
        "limitations": [
            "No independent ground control, RTK/PPK, or measured crop-height reference was available.",
            "GPS-based metric scaling does not establish absolute depth accuracy.",
            "Depth is camera optical-axis Z distance, not terrain elevation or rice plant height.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
