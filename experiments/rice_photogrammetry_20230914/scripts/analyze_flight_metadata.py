from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image, __version__ as pillow_version

XMP_RE = re.compile(r'drone-dji:([A-Za-z0-9]+)="([^"]*)"')
PHOTO_RE = re.compile(r"DJI_(\d{4})\.JPG$", re.IGNORECASE)
EARTH_RADIUS_M = 6_371_008.8


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def dms_to_degrees(values: Any, ref: Any) -> float | None:
    if values is None or len(values) != 3:
        return None
    parts = [as_float(v) for v in values]
    if any(v is None for v in parts):
        return None
    result = parts[0] + parts[1] / 60.0 + parts[2] / 3600.0
    if str(ref).upper() in ("S", "W"):
        result = -result
    return result


def haversine_m(latlon1: tuple[float, float], latlon2: tuple[float, float]) -> float:
    lat1, lon1 = map(math.radians, latlon1)
    lat2, lon2 = map(math.radians, latlon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(min(1.0, h)))


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def read_camera_metadata(image_path: Path) -> dict[str, Any]:
    with Image.open(image_path) as image:
        exif = image.getexif()
        base = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif.items()}
        sub = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif.get_ifd(34665).items()}
        gps = {ExifTags.GPSTAGS.get(k, str(k)): v for k, v in exif.get_ifd(34853).items()}
        raw_xmp = image.info.get("xmp", b"")
        xmp_text = raw_xmp.decode("utf-8", "replace") if isinstance(raw_xmp, bytes) else str(raw_xmp)
        xmp = dict(XMP_RE.findall(xmp_text))
        gps_lat = dms_to_degrees(gps.get("GPSLatitude"), gps.get("GPSLatitudeRef"))
        gps_lon = dms_to_degrees(gps.get("GPSLongitude"), gps.get("GPSLongitudeRef"))
        return {
            "width": int(image.width),
            "height": int(image.height),
            "format": image.format,
            "make": str(base.get("Make", "")),
            "model": str(base.get("Model", "")),
            "software": str(base.get("Software", "")),
            "capture_time_exif": str(sub.get("DateTimeOriginal") or base.get("DateTime") or ""),
            "focal_length_mm": as_float(sub.get("FocalLength")),
            "exif_gps_lat": gps_lat,
            "exif_gps_lon": gps_lon,
            "exif_gps_alt_m": as_float(gps.get("GPSAltitude")),
            "xmp_gps_lat": as_float(xmp.get("GpsLatitude")),
            "xmp_gps_lon": as_float(xmp.get("GpsLongitude")),
            "xmp_absolute_altitude_m": as_float(xmp.get("AbsoluteAltitude")),
            "xmp_relative_altitude_m": as_float(xmp.get("RelativeAltitude")),
            "flight_yaw_deg": as_float(xmp.get("FlightYawDegree")),
            "flight_pitch_deg": as_float(xmp.get("FlightPitchDegree")),
            "gimbal_yaw_deg": as_float(xmp.get("GimbalYawDegree")),
            "gimbal_pitch_deg": as_float(xmp.get("GimbalPitchDegree")),
        }


def read_csv_records(csv_path: Path) -> tuple[list[dict[str, Any]], str, int]:
    raw = csv_path.read_bytes()
    csv_hash = hashlib.sha256(raw).hexdigest()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows or len(rows[0]) < 11:
        raise ValueError("Expected the 11-column ine_original_2023-09-14.csv schema")
    all_data = [r for r in rows[1:] if len(r) >= 11 and r[0].strip()]
    selected = [r for r in all_data if "Mavic2P" in r[9] and r[8].strip() == "Hasselblad L1D-20c"]
    records = []
    for row in selected:
        records.append({
            "file_name": row[0].strip(),
            "date": row[1].strip(),
            "time": row[2].strip(),
            "height_category": row[3].strip(),
            "csv_gps_altitude_raw": row[4].strip(),
            "csv_gps_altitude_m": as_float(row[5]),
            "csv_lat": as_float(row[6]),
            "csv_lon": as_float(row[7]),
            "camera": row[8].strip(),
            "folder": row[9].strip(),
            "source_path": row[10].strip(),
        })
    if len({r["file_name"] for r in records}) != len(records):
        raise ValueError("Duplicate image filename in the Mavic 2 Pro CSV subset")
    return records, csv_hash, len(all_data)


def enu_from_origin(lat: float, lon: float, origin_lat: float, origin_lon: float) -> tuple[float, float]:
    east = EARTH_RADIUS_M * math.cos(math.radians(origin_lat)) * math.radians(lon - origin_lon)
    north = EARTH_RADIUS_M * math.radians(lat - origin_lat)
    return east, north


def build_trajectory_svg(records: list[dict[str, Any]], output_path: Path) -> None:
    points = []
    origin = (records[0]["csv_lat"], records[0]["csv_lon"])
    for record in records:
        east, north = enu_from_origin(record["csv_lat"], record["csv_lon"], *origin)
        points.append((record["number"], east, north))
    width, height = 1000, 700
    left, right, top, bottom = 95, 950, 45, 620
    min_e, max_e = min(p[1] for p in points), max(p[1] for p in points)
    min_n, max_n = min(p[2] for p in points), max(p[2] for p in points)
    span_e, span_n = max(max_e - min_e, 1e-6), max(max_n - min_n, 1e-6)
    scale = min((right - left) / span_e, (bottom - top) / span_n)
    draw_w, draw_h = span_e * scale, span_n * scale
    x0 = left + ((right - left) - draw_w) / 2
    y0 = top + ((bottom - top) - draw_h) / 2

    def xy(e: float, n: float) -> tuple[float, float]:
        return x0 + (e - min_e) * scale, y0 + (max_n - n) * scale

    by_num = {number: xy(e, n) for number, e, n in points}
    main = [by_num[n] for n in range(377, 482)]
    high1, high2 = by_num[482], by_num[483]
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in main)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="500" y="25" text-anchor="middle" font-family="sans-serif" font-size="18">2023-09-14 Mavic 2 Pro flight track (local displacement)</text>',
        f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#777"/><line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#777"/>',
        f'<polyline points="{poly}" fill="none" stroke="#345995" stroke-width="2"/>',
    ]
    for number in range(377, 482):
        x, y = by_num[number]
        color = "#25855a" if number == 377 else ("#c43b3b" if number == 481 else "#345995")
        radius = 5 if number in (377, 481) else 2.2
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{color}"/>')
        if number == 377 or number == 481 or number % 10 == 0:
            parts.append(f'<text x="{x+6:.1f}" y="{y-6:.1f}" font-family="sans-serif" font-size="11">{number}</text>')
    x481, y481 = by_num[481]
    parts.extend([
        f'<line x1="{x481:.1f}" y1="{y481:.1f}" x2="{high1[0]:.1f}" y2="{high1[1]:.1f}" stroke="#e69f00" stroke-dasharray="5 4"/>',
        f'<line x1="{high1[0]:.1f}" y1="{high1[1]:.1f}" x2="{high2[0]:.1f}" y2="{high2[1]:.1f}" stroke="#cc79a7" stroke-dasharray="5 4"/>',
        f'<circle cx="{high1[0]:.1f}" cy="{high1[1]:.1f}" r="5" fill="#e69f00"/><text x="{high1[0]+7:.1f}" y="{high1[1]-7:.1f}" font-family="sans-serif" font-size="12">0482 (27.1 m relative)</text>',
        f'<circle cx="{high2[0]:.1f}" cy="{high2[1]:.1f}" r="5" fill="#cc79a7"/><text x="{high2[0]+7:.1f}" y="{high2[1]-7:.1f}" font-family="sans-serif" font-size="12">0483 (126.0 m relative)</text>',
        f'<text x="{(left+right)/2}" y="675" text-anchor="middle" font-family="sans-serif" font-size="14">East displacement from DJI_0377 (m)</text>',
        f'<text x="25" y="{(top+bottom)/2}" transform="rotate(-90 25 {(top+bottom)/2})" text-anchor="middle" font-family="sans-serif" font-size="14">North displacement (m)</text>',
        '<text x="500" y="695" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#555">Axes are relative; GPS-derived positions are not survey-grade coordinates.</text>',
        '</svg>',
    ])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts), encoding="utf-8")


def summarize(values: list[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "mean_m": statistics.mean(values) if values else None,
        "median_m": statistics.median(values) if values else None,
        "q10_m": percentile(values, 0.10),
        "q25_m": percentile(values, 0.25),
        "q75_m": percentile(values, 0.75),
        "q90_m": percentile(values, 0.90),
        "min_m": min(values) if values else None,
        "max_m": max(values) if values else None,
        "within_1_0_to_1_8_m": sum(1 for v in values if 1.0 <= v <= 1.8),
        "over_2_m": sum(1 for v in values if v > 2.0),
    }


def analyze(image_dir: Path, csv_path: Path, private_output: Path, summary_output: Path, figure_output: Path) -> dict[str, Any]:
    csv_records, csv_hash, total_csv_rows = read_csv_records(csv_path)
    images = sorted(image_dir.glob("DJI_*.JPG"), key=lambda p: int(PHOTO_RE.match(p.name).group(1)) if PHOTO_RE.match(p.name) else 10**9)
    image_by_name = {p.name: p for p in images}
    csv_by_name = {r["file_name"]: r for r in csv_records}
    if set(image_by_name) != set(csv_by_name):
        missing_csv = sorted(set(image_by_name) - set(csv_by_name))
        missing_image = sorted(set(csv_by_name) - set(image_by_name))
        raise ValueError(f"CSV/image mismatch; absent CSV={missing_csv}; absent images={missing_image}")
    if len(images) != 107:
        raise ValueError(f"Expected 107 Mavic images, got {len(images)}")

    full = []
    for image_path in images:
        record = dict(csv_by_name[image_path.name])
        match = PHOTO_RE.match(image_path.name)
        if not match:
            raise ValueError(f"Unexpected image filename: {image_path.name}")
        record["number"] = int(match.group(1))
        record.update(read_camera_metadata(image_path))
        record["bytes"] = image_path.stat().st_size
        record["sha256"] = hashlib.sha256(image_path.read_bytes()).hexdigest()
        record["time"] = datetime.strptime(record["date"] + " " + record["time"], "%Y-%m-%d %H:%M:%S")
        if record["csv_lat"] is None or record["csv_lon"] is None:
            raise ValueError(f"Missing CSV GPS for {image_path.name}")
        if record["capture_time_exif"]:
            try:
                record["exif_time"] = datetime.strptime(record["capture_time_exif"], "%Y:%m:%d %H:%M:%S")
            except ValueError:
                record["exif_time"] = None
        else:
            record["exif_time"] = None
        if record["exif_time"] and record["exif_time"] != record["time"]:
            raise ValueError(f"EXIF/CSV time mismatch for {image_path.name}: {record['capture_time_exif']} vs {record['date']} {record['time'].time()}")
        if record["xmp_gps_lat"] is not None and record["xmp_gps_lon"] is not None:
            record["csv_xmp_gps_delta_m"] = haversine_m((record["csv_lat"], record["csv_lon"]), (record["xmp_gps_lat"], record["xmp_gps_lon"]))
        else:
            record["csv_xmp_gps_delta_m"] = None
        record["csv_xmp_altitude_delta_m"] = (
            abs(record["csv_gps_altitude_m"] - record["xmp_absolute_altitude_m"])
            if record["csv_gps_altitude_m"] is not None and record["xmp_absolute_altitude_m"] is not None else None
        )
        full.append(record)

    full.sort(key=lambda r: r["number"])
    for previous, current in zip(full, full[1:]):
        current["step_from_previous_m"] = haversine_m(
            (previous["csv_lat"], previous["csv_lon"]), (current["csv_lat"], current["csv_lon"])
        )
        current["seconds_from_previous"] = (current["time"] - previous["time"]).total_seconds()
    full[0]["step_from_previous_m"] = None
    full[0]["seconds_from_previous"] = None
    main = [r for r in full if 377 <= r["number"] <= 481]
    if [r["number"] for r in main] != list(range(377, 482)):
        raise ValueError("Primary-flight image sequence DJI_0377–DJI_0481 is incomplete")
    main_steps = [r["step_from_previous_m"] for r in main[1:]]
    all_steps = [r["step_from_previous_m"] for r in full[1:]]
    time_steps = [r["seconds_from_previous"] for r in main[1:]]
    gps_residuals = [r["csv_xmp_gps_delta_m"] for r in full if r["csv_xmp_gps_delta_m"] is not None]
    altitude_residuals = [r["csv_xmp_altitude_delta_m"] for r in full if r["csv_xmp_altitude_delta_m"] is not None]
    main_relative = [r["xmp_relative_altitude_m"] for r in main if r["xmp_relative_altitude_m"] is not None]

    private_fields = [
        "file_name", "date", "time", "height_category", "camera", "width", "height", "format", "focal_length_mm",
        "csv_lat", "csv_lon", "csv_gps_altitude_m", "exif_gps_lat", "exif_gps_lon", "exif_gps_alt_m",
        "xmp_gps_lat", "xmp_gps_lon", "xmp_absolute_altitude_m", "xmp_relative_altitude_m", "flight_yaw_deg",
        "flight_pitch_deg", "gimbal_yaw_deg", "gimbal_pitch_deg", "csv_xmp_gps_delta_m", "csv_xmp_altitude_delta_m",
        "step_from_previous_m", "seconds_from_previous", "bytes", "sha256",
    ]
    private_output.parent.mkdir(parents=True, exist_ok=True)
    with private_output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=private_fields, extrasaction="ignore")
        writer.writeheader()
        for record in full:
            row = {k: (v.isoformat(sep=" ") if isinstance(v, datetime) else v) for k, v in record.items()}
            writer.writerow(row)

    summary = {
        "dataset_date": "2023-09-14",
        "drive_folder": "20230914shitadai_Mavic2P_8m",
        "source_csv_sha256": csv_hash,
        "source_csv_bytes": csv_path.stat().st_size,
        "source_csv_total_data_rows": total_csv_rows,
        "source_csv_mavic2pro_rows": len(csv_records),
        "matched_images": len(full),
        "unmatched_images": 0,
        "camera": {"make": full[0]["make"], "model": full[0]["model"], "dimensions_px": [full[0]["width"], full[0]["height"]], "file_format": full[0]["format"], "focal_length_mm_exif": full[0]["focal_length_mm"], "software": full[0]["software"]},
        "primary_flight": {
            "first_image": main[0]["file_name"],
            "last_image": main[-1]["file_name"],
            "image_count": len(main),
            "start_local_time": main[0]["time"].isoformat(sep=" "),
            "end_local_time": main[-1]["time"].isoformat(sep=" "),
            "flight_height_category": "8 m",
            "xmp_relative_altitude_range_m": [min(main_relative), max(main_relative)],
            "consecutive_horizontal_gps_distance_m": summarize(main_steps),
            "inter_capture_time_s": {
                "median": statistics.median(time_steps), "mean": statistics.mean(time_steps),
                "min": min(time_steps), "max": max(time_steps),
            },
            "steps_over_2m": [
                {"from": main[i]["file_name"], "to": main[i + 1]["file_name"], "distance_m": round(main_steps[i], 4), "time_s": time_steps[i]}
                for i in range(len(main_steps)) if main_steps[i] > 2.0
            ],
        },
        "all_107_horizontal_gps_distance_m": summarize(all_steps),
        "additional_high_altitude_images": [
            {"file": r["file_name"], "relative_altitude_m": r["xmp_relative_altitude_m"], "csv_gps_altitude_m": r["csv_gps_altitude_m"], "reason_excluded_from_primary_spacing": "outside DJI_0377–DJI_0481 low-altitude sequence"}
            for r in full if r["number"] >= 482
        ],
        "csv_exif_xmp_crosscheck": {
            "gps_coordinate_residual_m": {"count": len(gps_residuals), "median": statistics.median(gps_residuals), "max": max(gps_residuals)},
            "absolute_altitude_residual_m": {"count": len(altitude_residuals), "median": statistics.median(altitude_residuals), "max": max(altitude_residuals)},
            "capture_times_exact_match_count": sum(1 for r in full if r["exif_time"] == r["time"]),
        },
        "uncertainty_note": "Spacing is calculated from image GPS tags. No RTK/PPK accuracy estimate is present; reported spread is observed sample spread, not a confidence interval for absolute positioning.",
        "analysis_runtime": {"python": __import__("sys").version.split()[0], "pillow": pillow_version},
        "private_manifest_path": "data/lab_rice_uav/metadata_20230914_mavic2p.csv (git-ignored)",
    }
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    build_trajectory_svg(full, figure_output)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--private-output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--figure-output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.image_dir, args.csv, args.private_output, args.summary_output, args.figure_output)
    print(json.dumps({"matched_images": result["matched_images"], "primary_flight": result["primary_flight"], "csv_exif_xmp_crosscheck": result["csv_exif_xmp_crosscheck"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
