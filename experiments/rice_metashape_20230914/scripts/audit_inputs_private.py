#!/usr/bin/env python3
"""Audit the private source CSV and DJI EXIF/XMP without writing GPS coordinates."""

import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
from collections import Counter
from pathlib import Path


EXPECTED_NAMES = {f"DJI_{index:04d}.JPG" for index in range(377, 482)}
CSV_COLUMNS = {
    "image": "画像名",
    "longitude": "経度（十進度）",
    "latitude": "緯度（十進度）",
    "altitude": "EXIF高度（m; GPSAltitudeRef反映）",
    "date": "撮影日（EXIF）",
    "camera": "カメラ",
    "height_class": "フォルダ名由来の高度区分（目安）",
    "source_folder": "元フォルダ（ine_originalからの相対パス）",
}
EXIF_TAGS = (
    "Model",
    "DateTimeOriginal",
    "FocalLength",
    "GPSAltitude",
    "GPSAltitudeRef",
    "AbsoluteAltitude",
    "RelativeAltitude",
    "GimbalPitchDegree",
    "GimbalYawDegree",
    "GimbalRollDegree",
    "ImageWidth",
    "ImageHeight",
    "ExifImageWidth",
    "ExifImageHeight",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize_values(records, tag):
    values = [record[tag] for record in records if tag in record and record[tag] not in (None, "")]
    result = {"present_count": len(values), "unique_count": len({str(value) for value in values})}
    numeric = []
    for value in values:
        try:
            numeric.append(float(value))
        except (TypeError, ValueError):
            pass
    if numeric:
        result["min"] = min(numeric)
        result["median"] = statistics.median(numeric)
        result["max"] = max(numeric)
    else:
        result["examples"] = list(dict.fromkeys(str(value) for value in values))[:5]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    images_root = args.images.expanduser().resolve()
    csv_path = args.csv.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    files = [path for path in images_root.rglob("*") if path.is_file() and path.name.upper() in EXPECTED_NAMES]
    by_name = {}
    duplicates = []
    for path in files:
        name = path.name.upper()
        if name in by_name:
            duplicates.append(name)
        by_name[name] = path
    missing_files = sorted(EXPECTED_NAMES - set(by_name))
    if missing_files or duplicates or len(files) != len(EXPECTED_NAMES):
        raise RuntimeError("JPEG inventory mismatch: missing=%d duplicate_names=%d files=%d" % (
            len(missing_files), len(duplicates), len(files)
        ))

    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing_columns = [name for name in CSV_COLUMNS.values() if name not in (reader.fieldnames or [])]
        if missing_columns:
            raise RuntimeError("CSV columns missing: " + ", ".join(missing_columns))
        csv_rows = list(reader)

    csv_target = {}
    for row in csv_rows:
        raw_name = (row.get(CSV_COLUMNS["image"]) or "").replace("\\", "/")
        name = raw_name.rsplit("/", 1)[-1].upper()
        if name not in EXPECTED_NAMES:
            continue
        if name in csv_target:
            raise RuntimeError("Duplicate target image row in CSV: " + name)
        csv_target[name] = row
    if set(csv_target) != EXPECTED_NAMES:
        raise RuntimeError("CSV inventory mismatch: matched=%d expected=%d" % (len(csv_target), len(EXPECTED_NAMES)))

    for field, expected in (("date", "2023-09-14"), ("camera", "Hasselblad L1D-20c"), ("height_class", "8m")):
        values = {(row.get(CSV_COLUMNS[field]) or "").strip() for row in csv_target.values()}
        if values != {expected}:
            raise RuntimeError("Unexpected target CSV attribute %s: %s" % (field, sorted(values)))
    folders = {(row.get(CSV_COLUMNS["source_folder"]) or "").replace("\\", "/").strip()
               for row in csv_target.values()}
    if not folders or any("Mavic2P 8m" not in folder for folder in folders):
        raise RuntimeError("Target rows do not come from the expected Mavic 2 Pro 8m folder")
    for name, row in csv_target.items():
        for field in ("longitude", "latitude", "altitude"):
            float(row[CSV_COLUMNS[field]])

    ordered_files = [by_name[name] for name in sorted(EXPECTED_NAMES)]
    command = ["exiftool", "-json", "-n"] + ["-" + tag for tag in EXIF_TAGS] + [str(path) for path in ordered_files]
    proc = subprocess.run(command, text=True, capture_output=True)
    if proc.returncode:
        raise RuntimeError("exiftool failed: " + proc.stderr[-1000:])
    exif_records = json.loads(proc.stdout)
    if len(exif_records) != len(EXPECTED_NAMES):
        raise RuntimeError("EXIF/XMP record count mismatch: %d" % len(exif_records))

    image_manifest = []
    for name, path in sorted(by_name.items()):
        image_manifest.append({
            "filename": name,
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        })
    csv_counts = {
        field: dict(Counter((row.get(CSV_COLUMNS[field]) or "").strip() for row in csv_target.values()))
        for field in ("date", "camera", "height_class", "source_folder")
    }
    all_camera_counts = dict(Counter((row.get(CSV_COLUMNS["camera"]) or "").strip() for row in csv_rows))
    gps_values_were_validated = True
    output = {
        "csv_filename": csv_path.name,
        "csv_sha256": sha256(csv_path),
        "csv_total_rows": len(csv_rows),
        "csv_camera_counts_all_rows": all_camera_counts,
        "target_image_count": len(EXPECTED_NAMES),
        "target_csv_attribute_counts": csv_counts,
        "csv_coordinate_and_altitude_fields_numeric": gps_values_were_validated,
        "exif_xmp_summary_without_latitude_or_longitude": {
            tag: summarize_values(exif_records, tag) for tag in EXIF_TAGS
        },
        "photo_hash_manifest": image_manifest,
        "exact_coordinates_included": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("PRIVATE_INPUT_AUDIT", len(EXPECTED_NAMES), "photos;", len(csv_rows), "CSV rows; coordinates omitted")
    for tag in ("Model", "DateTimeOriginal", "FocalLength", "GPSAltitude", "AbsoluteAltitude", "RelativeAltitude", "GimbalPitchDegree", "GimbalYawDegree", "ImageWidth", "ImageHeight"):
        print("EXIF_XMP", tag, output["exif_xmp_summary_without_latitude_or_longitude"][tag])
    print("AUDIT_OUTPUT", output_path.name, "SHA256 entries", len(image_manifest))


if __name__ == "__main__":
    main()
