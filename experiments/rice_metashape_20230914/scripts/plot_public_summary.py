#!/usr/bin/env python3
"""Draw a public-safe SVG of aggregate MVS coverage (no source imagery or GPS)."""

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape


WIDTH, HEIGHT = 1040, 620
LEFT, RIGHT, TOP, BOTTOM = 170, 40, 105, 100
PLOT_WIDTH = WIDTH - LEFT - RIGHT
PLOT_HEIGHT = HEIGHT - TOP - BOTTOM
COLORS = {"M1": "#3567A6", "M2": "#A64B35", "M3": "#4F8B55", "M4": "#8A62A6"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.summary.read_text(encoding="utf-8"))
    variants = data["mvs_variants"]
    names = [name for name in ("M1", "M2", "M3", "M4") if name in variants]
    if not names:
        raise SystemExit("No variants to plot")

    rows = []
    rows.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">')
    rows.append('<rect width="100%" height="100%" fill="#ffffff"/>')
    rows.append('<style>text{font-family:Arial,sans-serif;fill:#202124}.small{font-size:15px}.label{font-size:19px}.title{font-size:25px;font-weight:700}</style>')
    rows.append(f'<text x="{LEFT}" y="42" class="title">MVS depth coverage on RGB pixel grids</text>')
    rows.append(f'<text x="{LEFT}" y="69" class="small">Median per-image fraction of pixels with valid Z-depth; whiskers show the min–max range</text>')

    for tick in range(0, 11, 2):
        x = LEFT + PLOT_WIDTH * tick / 10
        rows.append(f'<line x1="{x:.1f}" y1="{TOP}" x2="{x:.1f}" y2="{TOP + PLOT_HEIGHT}" stroke="#d8dce2" stroke-width="1"/>')
        rows.append(f'<text x="{x:.1f}" y="{TOP + PLOT_HEIGHT + 28}" text-anchor="middle" class="small">{tick * 10}%</text>')

    band = PLOT_HEIGHT / len(names)
    for index, name in enumerate(names):
        item = variants[name]
        stats = item["rgb_aligned_valid_fraction"]
        median = float(stats["median"])
        minimum = float(stats["min"])
        maximum = float(stats["max"])
        y = TOP + band * (index + 0.5)
        color = COLORS.get(name, "#555555")
        label = f'{name}  {escape(item["quality"])}'
        rows.append(f'<text x="{LEFT - 18}" y="{y + 6:.1f}" text-anchor="end" class="label">{label}</text>')
        rows.append(f'<line x1="{LEFT + PLOT_WIDTH * minimum:.1f}" y1="{y:.1f}" x2="{LEFT + PLOT_WIDTH * maximum:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="5" stroke-linecap="round"/>')
        rows.append(f'<line x1="{LEFT + PLOT_WIDTH * minimum:.1f}" y1="{y - 9:.1f}" x2="{LEFT + PLOT_WIDTH * minimum:.1f}" y2="{y + 9:.1f}" stroke="{color}" stroke-width="2"/>')
        rows.append(f'<line x1="{LEFT + PLOT_WIDTH * maximum:.1f}" y1="{y - 9:.1f}" x2="{LEFT + PLOT_WIDTH * maximum:.1f}" y2="{y + 9:.1f}" stroke="{color}" stroke-width="2"/>')
        rows.append(f'<circle cx="{LEFT + PLOT_WIDTH * median:.1f}" cy="{y:.1f}" r="11" fill="{color}" stroke="#ffffff" stroke-width="2"/>')
        dims = ", ".join(item["map_dimensions_px_counts"].keys())
        rows.append(f'<text x="{LEFT}" y="{y + 35:.1f}" class="small">median {median:.1%}; {item["depth_maps_exported"]} maps; {escape(dims)} px</text>')

    axis_y = TOP + PLOT_HEIGHT + 68
    rows.append(f'<text x="{LEFT + PLOT_WIDTH / 2:.1f}" y="{axis_y}" text-anchor="middle" class="small">Valid pixel coverage (not a depth-accuracy score)</text>')
    rows.append(f'<text x="{LEFT}" y="{HEIGHT - 18}" class="small">Depth unit: m. Absolute accuracy is not independently validated; no source images or coordinates are shown.</text>')
    rows.append('</svg>')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
