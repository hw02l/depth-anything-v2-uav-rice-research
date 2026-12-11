#!/usr/bin/env python3
"""Create private visual QA figures from GPU2 RGB/depth exports."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ABSOLUTE_RANGE_M = (5.0, 15.0)
SAMPLES = ("DJI_0377.JPG", "DJI_0420.JPG", "DJI_0481.JPG")


def jet_rgb(values, low, high, valid):
    span = max(float(high) - float(low), 1e-6)
    safe_values = np.where(valid, values, low).astype(np.float32)
    t = np.clip((safe_values - low) / span, 0.0, 1.0)
    red = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
    rgb = np.stack((red, green, blue), axis=-1)
    rgb = np.rint(rgb * 255).astype(np.uint8)
    rgb[~valid] = 0
    return rgb


def safe_depth(run_dir, image_name):
    depth_path = run_dir / "depth_rgb_aligned" / (image_name + "_depth_z_m.npy")
    mask_path = run_dir / "valid_masks_rgb_aligned" / (image_name + "_valid_mask.npy")
    rgb_path = run_dir / "rgb_aligned" / image_name
    if not (depth_path.is_file() and mask_path.is_file() and rgb_path.is_file()):
        raise FileNotFoundError(f"Missing RGB/depth/mask for {image_name} in {run_dir}")
    depth = np.load(depth_path, allow_pickle=False)
    mask = np.load(mask_path, allow_pickle=False).astype(bool)
    if depth.shape != mask.shape:
        raise ValueError(f"Depth/mask shape mismatch for {image_name}")
    rgb = Image.open(rgb_path).convert("RGB")
    if rgb.size != (depth.shape[1], depth.shape[0]):
        raise ValueError(f"RGB/depth shape mismatch for {image_name}")
    valid = mask & np.isfinite(depth) & (depth > 0)
    return rgb, depth, valid


def fit_to_box(image, box):
    return image.resize(box, Image.Resampling.LANCZOS)


def title_bar(draw, x, y, width, text, font):
    draw.rectangle((x, y, x + width, y + 30), fill=(32, 38, 47))
    draw.text((x + 8, y + 5), text, fill=(255, 255, 255), font=font)


def draw_histogram(image, values, box, font):
    x0, y0, width, height = box
    draw = ImageDraw.Draw(image)
    draw.rectangle((x0, y0, x0 + width, y0 + height), fill=(250, 250, 250), outline=(100, 100, 100))
    bins = 40
    counts, edges = np.histogram(values, bins=bins, range=ABSOLUTE_RANGE_M)
    max_count = max(int(counts.max()), 1)
    bar_width = width / bins
    for index, count in enumerate(counts):
        bar_height = (height - 36) * int(count) / max_count
        left = x0 + index * bar_width
        draw.rectangle((left + 1, y0 + height - 24 - bar_height, left + bar_width - 1, y0 + height - 24), fill=(61, 112, 181))
    draw.text((x0 + 4, y0 + height - 21), f"{ABSOLUTE_RANGE_M[0]:.0f} m", fill=(30, 30, 30), font=font)
    draw.text((x0 + width - 50, y0 + height - 21), f"{ABSOLUTE_RANGE_M[1]:.0f} m", fill=(30, 30, 30), font=font)


def draw_center_profile(image, depth, valid, box, font):
    x0, y0, width, height = box
    draw = ImageDraw.Draw(image)
    draw.rectangle((x0, y0, x0 + width, y0 + height), fill=(250, 250, 250), outline=(100, 100, 100))
    draw.text((x0 + 8, y0 + 4), "Center-row Z-depth profile (gaps are invalid pixels)", fill=(30, 30, 30), font=font)
    plot_top, plot_bottom = y0 + 28, y0 + height - 22
    for tick in (5, 7.5, 10, 12.5, 15):
        y = plot_bottom - (tick - ABSOLUTE_RANGE_M[0]) / (ABSOLUTE_RANGE_M[1] - ABSOLUTE_RANGE_M[0]) * (plot_bottom - plot_top)
        draw.line((x0 + 42, y, x0 + width - 8, y), fill=(220, 223, 228), width=1)
        draw.text((x0 + 4, y - 7), f"{tick:g}", fill=(60, 60, 60), font=font)
    row = depth[depth.shape[0] // 2]
    row_valid = valid[valid.shape[0] // 2]
    plot_left, plot_right = x0 + 42, x0 + width - 8
    previous = None
    for index in range(row.size):
        if not row_valid[index]:
            previous = None
            continue
        px = plot_left + index * (plot_right - plot_left) / max(row.size - 1, 1)
        py = plot_bottom - (float(row[index]) - ABSOLUTE_RANGE_M[0]) / (ABSOLUTE_RANGE_M[1] - ABSOLUTE_RANGE_M[0]) * (plot_bottom - plot_top)
        py = min(plot_bottom, max(plot_top, py))
        point = (int(px), int(py))
        if previous is not None:
            draw.line((previous[0], previous[1], point[0], point[1]), fill=(176, 46, 46), width=2)
        previous = point


def make_representative(output_dir, variant, image_name, run_dir):
    rgb, depth, valid = safe_depth(run_dir, image_name)
    values = depth[valid]
    if not values.size:
        raise ValueError(f"No valid depths for {variant}/{image_name}")
    width = 1500
    panel_width = 480
    image_height = int(rgb.height * panel_width / rgb.width)
    header = 66
    gap = 18
    canvas = Image.new("RGB", (width, 76 + image_height + 560), (246, 247, 249))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((20, 14), f"{variant}  {image_name}  |  RGB / depth / valid mask", fill=(20, 20, 20), font=font)

    x_positions = (15, 510, 1005)
    rgb_panel = fit_to_box(rgb, (panel_width, image_height))
    depth_panel = Image.fromarray(jet_rgb(depth, *ABSOLUTE_RANGE_M, valid)).resize((panel_width, image_height), Image.Resampling.NEAREST)
    mask_panel = Image.fromarray(np.repeat((valid.astype(np.uint8) * 255)[:, :, None], 3, axis=2)).resize((panel_width, image_height), Image.Resampling.NEAREST)
    panels = (("RGB", rgb_panel), ("absolute Z-depth 5–15 m", depth_panel), ("valid mask", mask_panel))
    for x, (label, panel) in zip(x_positions, panels):
        title_bar(draw, x, 44, panel_width, label, font)
        canvas.paste(panel, (x, 76))

    crop_w, crop_h = min(1200, rgb.width), min(800, rgb.height)
    cx, cy = rgb.width // 2, rgb.height // 2
    box = (max(0, cx - crop_w // 2), max(0, cy - crop_h // 2), min(rgb.width, cx + crop_w // 2), min(rgb.height, cy + crop_h // 2))
    crop_depth = depth[box[1]:box[3], box[0]:box[2]]
    crop_valid = valid[box[1]:box[3], box[0]:box[2]]
    crop_values = crop_depth[crop_valid]
    local_range = (float(np.percentile(crop_values, 2)), float(np.percentile(crop_values, 98))) if crop_values.size else ABSOLUTE_RANGE_M
    local_panel = Image.fromarray(jet_rgb(crop_depth, *local_range, crop_valid)).resize((panel_width, 350), Image.Resampling.NEAREST)
    crop_rgb = rgb.crop(box).resize((panel_width, 350), Image.Resampling.LANCZOS)
    title_bar(draw, 15, 76 + image_height + 8, panel_width, "center crop RGB", font)
    title_bar(draw, 510, 76 + image_height + 8, panel_width, f"center crop depth {local_range[0]:.2f}–{local_range[1]:.2f} m", font)
    canvas.paste(crop_rgb, (15, 76 + image_height + 38))
    canvas.paste(local_panel, (510, 76 + image_height + 38))
    draw_histogram(canvas, values, (1005, 76 + image_height + 38, panel_width, 350), font)
    draw_center_profile(canvas, depth, valid, (15, 76 + image_height + 408, 1470, 140), font)

    output_dir.mkdir(parents=True, exist_ok=True)
    canvas.save(output_dir / f"{variant}_{image_name.removesuffix('.JPG')}_rgb_depth_mask_hist.png")


def make_contact_sheet(output_dir, variant, run_dir):
    files = sorted((run_dir / "depth_rgb_aligned").glob("DJI_*.JPG_depth_z_m.npy"))
    if len(files) != 105:
        raise ValueError(f"{variant}: expected 105 depth arrays, found {len(files)}")
    columns, cell_w, cell_h = 15, 160, 130
    rows = (len(files) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * cell_w, rows * cell_h), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, depth_path in enumerate(files):
        image_name = depth_path.name.removesuffix("_depth_z_m.npy")
        mask_path = run_dir / "valid_masks_rgb_aligned" / (image_name + "_valid_mask.npy")
        depth = np.load(depth_path, allow_pickle=False)
        mask = np.load(mask_path, allow_pickle=False).astype(bool)
        valid = mask & np.isfinite(depth) & (depth > 0)
        panel = Image.fromarray(jet_rgb(depth, *ABSOLUTE_RANGE_M, valid)).resize((cell_w, cell_h - 22), Image.Resampling.NEAREST)
        x, y = (index % columns) * cell_w, (index // columns) * cell_h
        canvas.paste(panel, (x, y))
        draw.text((x + 3, y + cell_h - 20), image_name.replace("DJI_", ""), fill=(0, 0, 0), font=font)
    output_dir.mkdir(parents=True, exist_ok=True)
    canvas.save(output_dir / f"{variant}_contact_sheet_absolute_5_15m.png")


def make_condition_comparison(output_dir, variants, image_name, work_root):
    available = [name for name in variants if (work_root / "runs" / name / "depth_rgb_aligned" / (image_name + "_depth_z_m.npy")).is_file()]
    if len(available) < 2:
        return
    panel_w, panel_h, title_h = 768, 512, 42
    canvas = Image.new("RGB", (len(available) * panel_w, panel_h + title_h), (248, 249, 250))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, variant in enumerate(available):
        run_dir = work_root / "runs" / variant
        rgb, depth, valid = safe_depth(run_dir, image_name)
        panel = Image.fromarray(jet_rgb(depth, *ABSOLUTE_RANGE_M, valid)).resize((panel_w, panel_h), Image.Resampling.NEAREST)
        canvas.paste(panel, (index * panel_w, title_h))
        depth_summary = float(np.median(depth[valid])) if np.any(valid) else float("nan")
        coverage = float(np.mean(valid))
        draw.text((index * panel_w + 10, 12), f"{variant}: median {depth_summary:.3f} m; valid {coverage:.1%}", fill=(0, 0, 0), font=font)
    output_dir.mkdir(parents=True, exist_ok=True)
    canvas.save(output_dir / f"filter_resolution_comparison_{image_name.removesuffix('.JPG')}.png")


def make_condition_crop_comparison(output_dir, variants, image_name, work_root):
    available = [name for name in variants if (work_root / "runs" / name / "depth_rgb_aligned" / (image_name + "_depth_z_m.npy")).is_file()]
    if len(available) < 2:
        return

    records = []
    pooled_values = []
    for variant in available:
        run_dir = work_root / "runs" / variant
        rgb, depth, valid = safe_depth(run_dir, image_name)
        crop_w, crop_h = min(1200, rgb.width), min(800, rgb.height)
        cx, cy = rgb.width // 2, rgb.height // 2
        box = (max(0, cx - crop_w // 2), max(0, cy - crop_h // 2), min(rgb.width, cx + crop_w // 2), min(rgb.height, cy + crop_h // 2))
        crop_depth = depth[box[1]:box[3], box[0]:box[2]]
        crop_valid = valid[box[1]:box[3], box[0]:box[2]]
        values = crop_depth[crop_valid]
        if values.size:
            pooled_values.append(values[::max(1, values.size // 50000)])
        records.append((variant, rgb.crop(box), crop_depth, crop_valid, values))

    if not pooled_values:
        return
    all_values = np.concatenate(pooled_values)
    low, high = (float(value) for value in np.percentile(all_values, (2, 98)))
    if high <= low:
        high = low + 1e-3

    panel_w, panel_h, title_h = 900, 560, 72
    image_w = (panel_w - 30) // 2
    canvas = Image.new("RGB", (len(records) * panel_w, panel_h + title_h), (248, 249, 250))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, (variant, crop_rgb, crop_depth, crop_valid, values) in enumerate(records):
        x = index * panel_w
        rgb_panel = crop_rgb.resize((image_w, panel_h), Image.Resampling.LANCZOS)
        depth_panel = Image.fromarray(jet_rgb(crop_depth, low, high, crop_valid)).resize((image_w, panel_h), Image.Resampling.NEAREST)
        canvas.paste(rgb_panel, (x, title_h))
        canvas.paste(depth_panel, (x + image_w + 30, title_h))
        median = float(np.median(values)) if values.size else float("nan")
        draw.text((x + 10, 10), f"{variant}: shared {low:.2f}–{high:.2f} m; median {median:.3f} m", fill=(0, 0, 0), font=font)
        draw.text((x + 8, 42), "RGB", fill=(0, 0, 0), font=font)
        draw.text((x + image_w + 38, 42), "Z-depth", fill=(0, 0, 0), font=font)
    output_dir.mkdir(parents=True, exist_ok=True)
    canvas.save(output_dir / f"filter_resolution_crop_comparison_{image_name.removesuffix('.JPG')}.png")


def make_sparse_point_cloud(output_dir, work_root):
    point_path = work_root / "private_visualizations" / "sparse_points_centered_m_private.npy"
    if not point_path.is_file():
        return
    points = np.load(point_path, allow_pickle=False)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 100:
        raise ValueError("Sparse point sample must have shape [N, 3]")
    canvas = Image.new("RGB", (1400, 680), (248, 249, 250))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    panel_boxes = ((55, 65, 640, 570), (705, 65, 640, 570))
    for (axis_a, axis_b, title), box in zip(((0, 1, "Top view: X–Y (centered m)"), (0, 2, "Side view: X–Z (centered m)")), panel_boxes):
        x0, y0, width, height = box
        a, b = points[:, axis_a], points[:, axis_b]
        a_low, a_high = np.percentile(a, (1, 99))
        b_low, b_high = np.percentile(b, (1, 99))
        counts, _, _ = np.histogram2d(a, b, bins=(width, height), range=((a_low, a_high), (b_low, b_high)))
        density = np.log1p(counts.T)
        maximum = max(float(density.max()), 1e-6)
        intensity = np.rint(255.0 * density / maximum).astype(np.uint8)
        colored = np.stack((intensity, np.minimum(255, intensity + 25), 255 - intensity // 3), axis=-1)
        panel = Image.fromarray(colored).resize((width, height), Image.Resampling.NEAREST)
        canvas.paste(panel, (x0, y0))
        draw.rectangle((x0, y0, x0 + width, y0 + height), outline=(50, 50, 50), width=1)
        draw.text((x0, 34), f"{title}  |  {points.shape[0]:,} tie points", fill=(20, 20, 20), font=font)
        draw.text((x0, y0 + height + 8), f"{axis_a} range {a_low:.2f} to {a_high:.2f} m; axis {axis_b} {b_low:.2f} to {b_high:.2f} m", fill=(30, 30, 30), font=font)
    output_dir.mkdir(parents=True, exist_ok=True)
    canvas.save(output_dir / "sparse_point_cloud_centered_private.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument("--images", nargs="+", default=list(SAMPLES))
    args = parser.parse_args()
    output_dir = args.work_root / "private_visualizations"
    for variant in args.variants:
        run_dir = args.work_root / "runs" / variant
        for image_name in args.images:
            if (run_dir / "depth_rgb_aligned" / (image_name + "_depth_z_m.npy")).is_file():
                make_representative(output_dir, variant, image_name, run_dir)
        if len(list((run_dir / "depth_rgb_aligned").glob("DJI_*.JPG_depth_z_m.npy"))) == 105:
            make_contact_sheet(output_dir, variant, run_dir)
    if len(args.variants) > 1:
        for image_name in args.images:
            make_condition_comparison(output_dir, args.variants, image_name, args.work_root)
            make_condition_crop_comparison(output_dir, args.variants, image_name, args.work_root)
    make_sparse_point_cloud(output_dir, args.work_root)


if __name__ == "__main__":
    main()
