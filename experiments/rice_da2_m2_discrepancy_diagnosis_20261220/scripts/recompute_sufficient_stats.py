#!/usr/bin/env python3
"""Recompute public-safe aggregates from the private per-image sufficient-statistics CSV.

The source CSV contains image names and prediction hashes. This script deliberately
does not copy those identifiers or hashes into its output.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


CONDITIONS = ("C0-epoch20-P0", "E3-epoch5-B3")
NUMERIC = (
    "prediction_min_m", "prediction_max_m", "valid_pixel_count",
    "valid_pixel_fraction", "abs_error_sum_m", "squared_error_sum_m2",
    "abs_rel_sum", "error_sum_m", "prediction_sum_m", "reference_sum_m",
    "prediction_square_sum_m2", "reference_square_sum_m2", "cross_sum_m2",
    "mae_m", "rmse_m", "abs_rel", "bias_m", "pearson_r",
    "local14_pair_count", "local14_error_abs_sum_m",
    "local14_error_square_sum_m2", "local14_gt_delta_abs_sum_m",
    "local14_prediction_delta_abs_sum_m", "local14_sign_matches",
    "local14_nonzero_gt_pairs", "local14_large_pair_count",
    "local14_large_error_abs_sum_m", "local14_large_error_square_sum_m2",
    "local14_large_gt_delta_abs_sum_m",
    "local14_large_prediction_delta_abs_sum_m", "local14_large_sign_matches",
    "local14_mae_m", "local14_rmse_m", "local14_sign_match_rate",
    "local14_large_mae_m", "local14_large_rmse_m",
    "local14_large_amplitude_ratio", "local14_large_sign_match_rate",
)


def q(values: list[float], probability: float) -> float:
    """Linear quantile (same interpolation convention as common type-7 quantiles)."""
    s = sorted(values)
    if not s:
        return float("nan")
    pos = (len(s) - 1) * probability
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def finite(row: dict[str, str], key: str) -> float:
    v = float(row[key])
    if not math.isfinite(v):
        raise ValueError(f"non-finite value in {key}")
    return v


def quantiles(values: list[float]) -> dict[str, float]:
    return {f"p{p:02d}": q(values, p / 100) for p in (1, 5, 25, 50, 75, 95, 99)}


def describe(values: list[float]) -> dict[str, float]:
    return {"min": min(values), "max": max(values), "mean": statistics.fmean(values),
            "median": statistics.median(values), "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            **quantiles(values)}


def aggregate(rows: list[dict[str, str]]) -> dict:
    n = sum(int(finite(r, "valid_pixel_count")) for r in rows)
    sums = {k: math.fsum(finite(r, k) for r in rows) for k in (
        "abs_error_sum_m", "squared_error_sum_m2", "abs_rel_sum", "error_sum_m",
        "prediction_sum_m", "reference_sum_m", "prediction_square_sum_m2",
        "reference_square_sum_m2", "cross_sum_m2")}
    mean_p = sums["prediction_sum_m"] / n
    mean_g = sums["reference_sum_m"] / n
    cov = sums["cross_sum_m2"] - sums["prediction_sum_m"] * sums["reference_sum_m"] / n
    var_p = sums["prediction_square_sum_m2"] - sums["prediction_sum_m"] ** 2 / n
    var_g = sums["reference_square_sum_m2"] - sums["reference_sum_m"] ** 2 / n
    err_mean = sums["error_sum_m"] / n
    mse = sums["squared_error_sum_m2"] / n
    pooled_r = cov / math.sqrt(var_p * var_g)
    slope = cov / var_g
    intercept = mean_p - slope * mean_g
    lin_sse = (sums["prediction_square_sum_m2"]
               - 2 * intercept * sums["prediction_sum_m"]
               - 2 * slope * sums["cross_sum_m2"]
               + n * intercept * intercept
               + 2 * intercept * slope * sums["reference_sum_m"]
               + slope * slope * sums["reference_square_sum_m2"])

    # Within-image centered covariance separates within-image pattern from between-image offsets.
    within_cov = math.fsum(finite(r, "cross_sum_m2") - finite(r, "prediction_sum_m") * finite(r, "reference_sum_m") / int(finite(r, "valid_pixel_count")) for r in rows)
    within_var_p = math.fsum(finite(r, "prediction_square_sum_m2") - finite(r, "prediction_sum_m") ** 2 / int(finite(r, "valid_pixel_count")) for r in rows)
    within_var_g = math.fsum(finite(r, "reference_square_sum_m2") - finite(r, "reference_sum_m") ** 2 / int(finite(r, "valid_pixel_count")) for r in rows)
    within_r = within_cov / math.sqrt(within_var_p * within_var_g)
    within_amp_ratio = math.sqrt(within_var_p / within_var_g)

    means_p = [finite(r, "prediction_sum_m") / int(finite(r, "valid_pixel_count")) for r in rows]
    means_g = [finite(r, "reference_sum_m") / int(finite(r, "valid_pixel_count")) for r in rows]
    means_err = [p - g for p, g in zip(means_p, means_g)]
    means_r = statistics.correlation(means_p, means_g)

    image_mae = [finite(r, "mae_m") for r in rows]
    image_rmse = [finite(r, "rmse_m") for r in rows]
    image_bias = [finite(r, "bias_m") for r in rows]
    image_frac = [finite(r, "valid_pixel_fraction") for r in rows]
    image_pred_min = [finite(r, "prediction_min_m") for r in rows]
    image_pred_max = [finite(r, "prediction_max_m") for r in rows]

    bias_removed_rmse = math.sqrt(max(0.0, mse - err_mean * err_mean))
    per_image_bias_sse = math.fsum(finite(r, "squared_error_sum_m2") - finite(r, "error_sum_m") ** 2 / int(finite(r, "valid_pixel_count")) for r in rows)

    # Five contiguous 21-image folds: fit bias-only and affine calibration on the other images,
    # evaluate moments on the held-out block. This is descriptive internal CV, not external validation.
    fold_results = []
    fold_n = 0
    fold_bias_sse = 0.0
    fold_affine_sse = 0.0
    fold_bias_sum = 0.0
    fold_affine_bias_sum = 0.0
    ordered = sorted(rows, key=lambda r: int(r["image_index"]))
    for fold in range(5):
        test = ordered[fold * 21:(fold + 1) * 21]
        train = ordered[:fold * 21] + ordered[(fold + 1) * 21:]
        ta = aggregate_basic(train)
        va = aggregate_basic(test)
        b_bias = ta["bias"]
        b_slope = ta["slope"]
        b_intercept = ta["intercept"]
        bias_rmse = math.sqrt(max(0.0, va["mse"] - 2 * b_bias * va["bias"] + b_bias * b_bias))
        d = b_slope - 1.0
        affine_bias = va["bias"] - b_intercept - d * va["mean_reference"]
        affine_rmse = math.sqrt(max(0.0, va["mse"] + b_intercept*b_intercept + d*d*va["mean_reference_square"] - 2*b_intercept*va["bias"] - 2*d*(va["cov_error_reference"] + va["bias"]*va["mean_reference"]) + 2*b_intercept*d*va["mean_reference"]))
        fold_n += va["n"]
        fold_bias_sse += va["n"] * bias_rmse * bias_rmse
        fold_affine_sse += va["n"] * affine_rmse * affine_rmse
        fold_bias_sum += va["n"] * (va["bias"] - b_bias)
        fold_affine_bias_sum += va["n"] * affine_bias
        fold_results.append({
            "fold": fold + 1,
            "test_images": len(test),
            "bias_only_test_bias_m": va["bias"] - b_bias,
            "bias_only_test_rmse_m": bias_rmse,
            "affine_test_bias_m": affine_bias,
            "affine_test_rmse_m": affine_rmse,
            "test_valid_pixel_count": va["n"],
            "train_affine_slope": b_slope,
            "train_affine_intercept_m": b_intercept,
            "train_bias_m": b_bias,
        })

    local_pairs = sum(int(finite(r, "local14_pair_count")) for r in rows)
    large_pairs = sum(int(finite(r, "local14_large_pair_count")) for r in rows)
    large_gt = math.fsum(finite(r, "local14_large_gt_delta_abs_sum_m") for r in rows)
    large_pred = math.fsum(finite(r, "local14_large_prediction_delta_abs_sum_m") for r in rows)
    large_abs = math.fsum(finite(r, "local14_large_error_abs_sum_m") for r in rows)
    large_sq = math.fsum(finite(r, "local14_large_error_square_sum_m2") for r in rows)
    large_sign_match = sum(int(finite(r, "local14_large_sign_matches")) for r in rows)
    sign_den = sum(int(finite(r, "local14_nonzero_gt_pairs")) for r in rows)
    sign_matches = sum(int(finite(r, "local14_sign_matches")) for r in rows)
    local_abs = math.fsum(finite(r, "local14_error_abs_sum_m") for r in rows)
    local_sq = math.fsum(finite(r, "local14_error_square_sum_m2") for r in rows)
    local_gt_delta = math.fsum(finite(r, "local14_gt_delta_abs_sum_m") for r in rows)
    local_pred_delta = math.fsum(finite(r, "local14_prediction_delta_abs_sum_m") for r in rows)

    return {
        "image_count": len(rows), "valid_pixel_count": n,
        "mae_m": sums["abs_error_sum_m"] / n,
        "rmse_m": math.sqrt(mse), "bias_m_prediction_minus_M2": err_mean,
        "positive_residual_absolute_magnitude_fraction": (sums["abs_error_sum_m"] + sums["error_sum_m"]) / (2 * sums["abs_error_sum_m"]),
        "negative_residual_absolute_magnitude_fraction": (sums["abs_error_sum_m"] - sums["error_sum_m"]) / (2 * sums["abs_error_sum_m"]),
        "abs_rel": sums["abs_rel_sum"] / n, "pooled_pearson_r": pooled_r,
        "pooled_affine_diagnostic_prediction_equals_intercept_plus_slope_M2": {
            "slope": slope, "intercept_m": intercept, "r_squared": pooled_r**2,
            "same_pixel_fit_rmse_m": math.sqrt(max(0.0, lin_sse / n)),
            "warning": "same evaluation pixels fitted and evaluated; diagnostic only"
        },
        "bias_only_same_pixel_diagnostic_rmse_m": bias_removed_rmse,
        "within_image_centered_pearson_r": within_r,
        "within_image_centered_prediction_to_M2_sd_ratio": within_amp_ratio,
        "correlation_of_105_image_means": means_r,
        "image_mean_prediction_m": describe(means_p),
        "image_mean_M2_m": describe(means_g),
        "image_mean_bias_m": describe(means_err),
        "image_mae_m": describe(image_mae), "image_rmse_m": describe(image_rmse),
        "image_bias_m": describe(image_bias), "valid_fraction_by_image": describe(image_frac),
        "prediction_min_by_image_m": describe(image_pred_min),
        "prediction_max_by_image_m": describe(image_pred_max),
        "prediction_global_min_m_from_image_min": min(image_pred_min),
        "prediction_global_max_m_from_image_max": max(image_pred_max),
        "pooled_pixel_moments_on_shared_M2_mask": {
            "prediction_mean_m": mean_p, "M2_mean_m": mean_g,
            "prediction_sd_m": math.sqrt(var_p / n), "M2_sd_m": math.sqrt(var_g / n),
            "prediction_min_max_scope": "full prediction maps; extrema columns are not restricted to M2 mask",
        },
        "per_image_oracle_bias_removed_rmse_m": math.sqrt(max(0.0, per_image_bias_sse / n)),
        "five_block_contiguous_image_cv": {
            "folds": fold_results,
            "pooled_held_out_bias_only_rmse_m": math.sqrt(fold_bias_sse / fold_n),
            "pooled_held_out_bias_only_bias_m": fold_bias_sum / fold_n,
            "pooled_held_out_affine_rmse_m": math.sqrt(fold_affine_sse / fold_n),
            "pooled_held_out_affine_bias_m": fold_affine_bias_sum / fold_n,
            "warning": "five contiguous blocks are from one ordered capture; descriptive image-held-out diagnostics, not external validation",
        },
        "local14": {
            "pair_count": local_pairs, "mae_m": local_abs / local_pairs,
            "rmse_m": math.sqrt(local_sq / local_pairs),
            "all_sampled_pairs_amplitude_ratio": local_pred_delta / local_gt_delta,
            "sign_match_rate": sign_matches / sign_den if sign_den else None,
            "large_delta_threshold_m": 0.2, "large_pair_count": large_pairs,
            "large_delta_mae_m": large_abs / large_pairs,
            "large_delta_rmse_m": math.sqrt(large_sq / large_pairs),
            "large_amplitude_ratio": large_pred / large_gt,
            "large_sign_match_rate": large_sign_match / large_pairs,
        },
        "pixel_level_quantiles_available": False,
    }


def aggregate_basic(rows: list[dict[str, str]]) -> dict[str, float]:
    n = sum(int(finite(r, "valid_pixel_count")) for r in rows)
    sp = math.fsum(finite(r, "prediction_sum_m") for r in rows)
    sg = math.fsum(finite(r, "reference_sum_m") for r in rows)
    spp = math.fsum(finite(r, "prediction_square_sum_m2") for r in rows)
    sgg = math.fsum(finite(r, "reference_square_sum_m2") for r in rows)
    spg = math.fsum(finite(r, "cross_sum_m2") for r in rows)
    se = math.fsum(finite(r, "error_sum_m") for r in rows)
    see = math.fsum(finite(r, "squared_error_sum_m2") for r in rows)
    cov = spg - sp * sg / n
    varg = sgg - sg * sg / n
    slope = cov / varg
    mean_p = sp / n
    mean_g = sg / n
    intercept = mean_p - slope * mean_g
    mean_e = se / n
    cov_pg = spg / n - mean_p * mean_g
    var_g = sgg / n - mean_g * mean_g
    cov_eg = cov_pg - var_g
    return {"n": n, "bias": mean_e, "mse": see / n, "slope": slope, "intercept": intercept,
            "mean_reference": mean_g, "mean_reference_square": sgg / n,
            "cov_error_reference": cov_eg}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path", type=Path)
    ap.add_argument("output_path", type=Path)
    ap.add_argument("--expected-summary", type=Path)
    args = ap.parse_args()
    with args.csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        by = {c: [] for c in CONDITIONS}
        for row in csv.DictReader(f):
            if row["condition"] not in by:
                raise ValueError("unexpected condition")
            by[row["condition"]].append(row)
    if any(len(rows) != 105 for rows in by.values()):
        raise ValueError(f"expected 105 rows per condition: {[len(v) for v in by.values()]}")
    a, b = (by[c] for c in CONDITIONS)
    names_a = [(r["image_index"], r["image_name"]) for r in a]
    names_b = [(r["image_index"], r["image_name"]) for r in b]
    if names_a != names_b or [int(r["image_index"]) for r in a] != list(range(105)):
        raise ValueError("paired image index/name alignment failed")
    for ra, rb in zip(a, b):
        if int(float(ra["valid_pixel_count"])) != int(float(rb["valid_pixel_count"])) or not math.isclose(float(ra["valid_pixel_fraction"]), float(rb["valid_pixel_fraction"]), abs_tol=1e-12):
            raise ValueError("shared M2 mask validity fields differ between conditions")
    out = {
        "source": "private per-image sufficient-statistics CSV; raw prediction arrays not read",
        "audit": {"rows_per_condition": {c: len(by[c]) for c in CONDITIONS},
                  "paired_image_order_and_names_match": True,
                  "shared_M2_valid_counts_and_fractions_match": True,
                  "pooled_valid_pixels": sum(int(float(r["valid_pixel_count"])) for r in a),
                  "prediction_NPZ_hashes_verified": False,
                  "reason_hash_validation_unavailable": "prediction NPZ files are absent from the review bundle and were not downloaded from the 12.27 GB archive"},
        "conditions": {c: aggregate(by[c]) for c in CONDITIONS},
    }
    # A histogram of anonymous per-image masked means; no image names or indices are emitted.
    edges = [i / 4 for i in range(0, 81)]
    image_mean_hist = {}
    for c in CONDITIONS:
        refs = [finite(r, "reference_sum_m") / int(finite(r, "valid_pixel_count")) for r in by[c]]
        preds = [finite(r, "prediction_sum_m") / int(finite(r, "valid_pixel_count")) for r in by[c]]
        def counts(values):
            bins = [0] * (len(edges) - 1)
            for value in values:
                ix = min(len(bins) - 1, max(0, int(value * 4)))
                bins[ix] += 1
            return bins
        image_mean_hist[c] = {"bin_width_m": 0.25, "range_m": [0, 20],
                              "prediction_count_per_bin": counts(preds),
                              "M2_count_per_bin": counts(refs)}
    out["anonymous_image_mean_histograms_equal_weight_per_image"] = image_mean_hist
    if args.expected_summary:
        expected = json.loads(args.expected_summary.read_text(encoding="utf-8"))
        map_keys = {CONDITIONS[0]: "C0_epoch20_P0", CONDITIONS[1]: "E3_epoch5_B3"}
        checks = []
        for c, sk in map_keys.items():
            got = out["conditions"][c]
            e = expected[sk]
            for name, key in (("mae_m", "mae_m_pooled"), ("rmse_m", "rmse_m_pooled"), ("abs_rel", "abs_rel_pooled"), ("bias_m_prediction_minus_M2", "bias_m_pooled"), ("pooled_pearson_r", "pearson_r_pooled")):
                delta = got[name] - e[key]
                checks.append({"condition": c, "metric": name, "recomputed": got[name], "recorded": e[key], "delta": delta, "within_1e-8": abs(delta) <= 1e-8})
        out["official_metric_reconciliation"] = {"checks": checks, "all_within_1e-8": all(x["within_1e-8"] for x in checks)}
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["audit"], ensure_ascii=False))
    if "official_metric_reconciliation" in out:
        print(json.dumps(out["official_metric_reconciliation"], ensure_ascii=False))
    print(f"wrote: {args.output_path}")


if __name__ == "__main__":
    main()

