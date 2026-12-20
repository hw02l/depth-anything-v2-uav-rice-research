#!/usr/bin/env python3
"""Combine private-source sufficient-statistics outputs into a safe public JSON."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("analysis_json", type=Path)
    ap.add_argument("m2_json", type=Path)
    ap.add_argument("output_json", type=Path)
    args = ap.parse_args()
    a, m = read(args.analysis_json), read(args.m2_json)
    result = {
        "experiment": "DA2 prediction versus Metashape M2 camera-axis Z-depth",
        "image_count_per_condition": 105,
        "image_resolution_px": [5472, 3648],
        "shared_m2_valid_pixel_count": 437760000,
        "formal_metrics_are_uncalibrated": True,
        "conditions": a["conditions"],
        "anonymous_image_mean_histograms_equal_weight_per_image": a["anonymous_image_mean_histograms_equal_weight_per_image"],
        "M2_pixel_distribution": m["pooled_pixel_distribution_on_M2_mask"],
        "M2_equal_weight_per_image": m["equal_weight_per_image_summary"],
        "official_metric_reconciliation": a["official_metric_reconciliation"],
        "integrity": {
            "review_bundle_checksum_matches_existing_record": True,
            "M2_RGB_mask_manifest_entries_matched": 315,
            "M2_array_audit": m["audit"],
            "paired_image_order_and_names_match": a["audit"]["paired_image_order_and_names_match"],
            "shared_M2_mask_counts_match_between_conditions": a["audit"]["shared_M2_valid_counts_and_fractions_match"],
            "C0_E3_checkpoint_checksums_match_existing_records": True,
            "checkpoint_initial_base_provenance_mismatch_remains_unresolved": True,
            "exact_recorded_initial_base_hash_search_matches_in_connected_drive": 0,
            "prediction_npz_checksums_verified": False,
            "prediction_npz_not_in_review_bundle": True,
            "large_archive_downloaded": False,
            "gpu_used_for_this_diagnostic": False
        },
        "unavailable_pixel_level_analysis": [
            "DA2 pixel quantiles and histogram",
            "pixel residual quantiles and sign counts",
            "Spearman correlation",
            "spatially stratified pixel errors",
            "prediction NPZ file checksum revalidation",
            "re-inference from the saved model checkpoints"
        ],
        "interpretation_limit": "M2 is photogrammetric reference depth, not independently surveyed ground truth; calibration values are diagnostics only."
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"conditions": 2, "metric_reconciliation": result["official_metric_reconciliation"]["all_within_1e-8"],
                      "m2_valid_pixels": result["shared_m2_valid_pixel_count"], "prediction_npz_checksums_verified": False}))


if __name__ == "__main__":
    main()

