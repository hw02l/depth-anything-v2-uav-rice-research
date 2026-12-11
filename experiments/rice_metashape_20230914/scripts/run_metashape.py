#!/usr/bin/env python3
"""Independent SfM/MVS and metric depth export using Metashape Professional 2.3."""

import csv
import hashlib
import json
import logging
import math
import os
import re
import shutil
import statistics
import sys
import time
import traceback
from pathlib import Path

import Metashape
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MATRIX = json.loads((ROOT / "config" / "mvs_matrix.json").read_text(encoding="utf-8"))
EXPECTED_VERSION = "2.3.0"
EXPECTED_IMAGES = 105
PILOT_CAMERA = "DJI_0420.JPG"
CSV_COLUMNS = {
    "image": "画像名",
    "longitude": "経度（十進度）",
    "latitude": "緯度（十進度）",
    "altitude": "EXIF高度（m; GPSAltitudeRef反映）",
}
CSV_AUDIT_COLUMNS = {
    "date": "撮影日（EXIF）",
    "camera": "カメラ",
    "height_class": "フォルダ名由来の高度区分（目安）",
    "source_folder": "元フォルダ（ine_originalからの相対パス）",
}
EXPECTED_DATE = "2023-09-14"
EXPECTED_CAMERA = "Hasselblad L1D-20c"
EXPECTED_HEIGHT_CLASS = "8m"


def env_path(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError("環境変数が設定されていません: " + name)
    return Path(value).expanduser().resolve()


def make_logger(work_root, run_name):
    log_dir = work_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("rice_metashape")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_dir / (run_name + ".log"), encoding="utf-8"),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def progress_logger(logger, stage):
    last = [-10]

    def callback(value):
        pct = int(float(value))
        if pct >= last[0] + 10 or pct >= 100:
            logger.info("%s progress=%d%%", stage, pct)
            last[0] = pct

    return callback


def primary_images(image_dir):
    found = []
    for path in image_dir.iterdir():
        if not path.is_file() or path.suffix.lower() not in (".jpg", ".jpeg"):
            continue
        match = re.fullmatch(r"DJI_(\d+)\.(?:jpg|jpeg)", path.name, re.IGNORECASE)
        if match and 377 <= int(match.group(1)) <= 481:
            found.append(path)
    found.sort(key=lambda p: int(p.stem.split("_")[-1]))
    if len(found) != EXPECTED_IMAGES:
        raise RuntimeError("主系列の画像数が105枚ではありません: %d" % len(found))
    return found


def read_references(csv_path, images):
    names = {p.name for p in images}
    refs = {}
    matched_rows = {}
    total_rows = 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        total_rows = 0
        required_columns = list(CSV_COLUMNS.values()) + list(CSV_AUDIT_COLUMNS.values())
        missing = [name for name in required_columns if name not in (reader.fieldnames or [])]
        if missing:
            raise RuntimeError("CSVの必要列がありません: " + ", ".join(missing))
        for row in reader:
            total_rows += 1
            raw_name = (row.get(CSV_COLUMNS["image"]) or "").replace("\\", "/")
            name = raw_name.rsplit("/", 1)[-1]
            if name not in names:
                continue
            if name in matched_rows:
                raise RuntimeError("CSVで対象画像名が重複しています: " + name)
            try:
                refs[name] = (
                    float(row[CSV_COLUMNS["longitude"]]),
                    float(row[CSV_COLUMNS["latitude"]]),
                    float(row[CSV_COLUMNS["altitude"]]),
                )
            except (TypeError, ValueError):
                raise RuntimeError("CSVの位置情報を数値として読めません: " + name)
            matched_rows[name] = row
    if set(refs) != names:
        raise RuntimeError("画像とCSVの位置情報が一致しません: %d/%d" % (len(refs), len(names)))

    for key, expected in (
        ("date", EXPECTED_DATE),
        ("camera", EXPECTED_CAMERA),
        ("height_class", EXPECTED_HEIGHT_CLASS),
    ):
        values = {(row.get(CSV_AUDIT_COLUMNS[key]) or "").strip() for row in matched_rows.values()}
        if values != {expected}:
            raise RuntimeError("対象画像のCSV属性が想定と一致しません: %s=%s" % (key, sorted(values)))
    folders = {(row.get(CSV_AUDIT_COLUMNS["source_folder"]) or "").replace("\\", "/").strip()
               for row in matched_rows.values()}
    if not folders or any("Mavic2P 8m" not in folder for folder in folders):
        raise RuntimeError("対象画像の元フォルダがMavic 2 Pro 8m系列ではありません")

    image_manifest = [
        {"filename": path.name, "size_bytes": path.stat().st_size, "sha256": file_sha256(path)}
        for path in images
    ]
    audit = {
        "csv_filename": csv_path.name,
        "csv_sha256": file_sha256(csv_path),
        "csv_total_rows": total_rows,
        "target_image_count": len(matched_rows),
        "date": EXPECTED_DATE,
        "camera_model": EXPECTED_CAMERA,
        "height_class_from_source_folder": EXPECTED_HEIGHT_CLASS,
        "source_folder_labels": sorted(folders),
        "coordinates_used_for_metric_similarity_alignment": True,
        "exact_coordinates_included": False,
        "image_manifest": image_manifest,
    }
    return refs, audit


def utm_crs_for(refs):
    lon = statistics.median(p[0] for p in refs.values())
    lat = statistics.median(p[1] for p in refs.values())
    zone = max(1, min(60, int(math.floor((lon + 180.0) / 6.0)) + 1))
    epsg = (32600 if lat >= 0 else 32700) + zone
    return Metashape.CoordinateSystem("EPSG::%d" % epsg), epsg


def set_gpu(logger):
    devices = list(Metashape.app.enumGPUDevices())
    if not devices:
        raise RuntimeError("Metashape APIからGPUが認識されません。処理を開始しません。")
    Metashape.app.gpu_mask = 1
    Metashape.app.cpu_enable = True
    version = str(Metashape.app.version)
    logger.info("Metashape version=%s", version)
    logger.info("GPU devices=%d; enabled device mask=%d; CPU enabled", len(devices), Metashape.app.gpu_mask)
    if not version.startswith(EXPECTED_VERSION):
        raise RuntimeError("想定と異なるMetashape版です: " + version)


def camera_list(chunk):
    return [camera for camera in chunk.cameras if camera.type == Metashape.Camera.Type.Regular]


def registered_cameras(chunk):
    return [camera for camera in camera_list(chunk) if camera.transform is not None]


def alignment_metrics(chunk, registered):
    result = {
        "image_count": len(camera_list(chunk)),
        "registered_image_count": len(registered),
        "sensor_count": len(chunk.sensors),
        "tie_point_count": None,
        "mean_tie_point_reprojection_error_px": None,
        "median_tie_point_reprojection_error_px": None,
        "p90_tie_point_reprojection_error_px": None,
    }
    try:
        result["tie_point_count"] = sum(1 for point in chunk.tie_points.points if point.valid)
        filt = Metashape.TiePoints.Filter()
        filt.init(chunk, criterion=Metashape.TiePoints.Filter.ReprojectionError)
        values = np.asarray(filt.values, dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size:
            result["mean_tie_point_reprojection_error_px"] = float(np.mean(values))
            result["median_tie_point_reprojection_error_px"] = float(np.median(values))
            result["p90_tie_point_reprojection_error_px"] = float(np.percentile(values, 90))
    except Exception as exc:
        result["reprojection_error_note"] = "API集計不可: " + type(exc).__name__
    return result


def fit_metric_transform(chunk, cameras, logger):
    geographic = Metashape.CoordinateSystem("EPSG::4326")
    target = chunk.crs
    for camera in cameras:
        camera.reference.location_enabled = True
        camera.reference.rotation_enabled = False
        # Working weights only: consumer GNSS, not an independently measured accuracy.
        camera.reference.location_accuracy = Metashape.Vector([3.0, 3.0, 5.0])
    chunk.updateTransform()
    scale = float(chunk.transform.scale)
    if not math.isfinite(scale) or scale <= 0:
        raise RuntimeError("GNSS参照による変換後の尺度が不正です")

    residuals = []
    for camera in cameras:
        if camera.transform is None or not camera.reference.location:
            continue
        estimated_world = chunk.transform.matrix.mulp(camera.center)
        estimated = target.project(estimated_world)
        reference = Metashape.CoordinateSystem.transform(camera.reference.location, geographic, target)
        residuals.append(float((estimated - reference).norm()))
    if not residuals:
        raise RuntimeError("GNSS位置残差を計算できません")
    logger.info(
        "metric scale=%0.9f; camera-reference residuals n=%d mean=%0.3f m median=%0.3f m p90=%0.3f m max=%0.3f m",
        scale, len(residuals), statistics.mean(residuals), statistics.median(residuals),
        float(np.percentile(residuals, 90)), max(residuals),
    )
    return scale, residuals


def calibration_params(calibration):
    names = ("width", "height", "f", "cx", "cy", "b1", "b2", "k1", "k2", "k3", "k4", "p1", "p2")
    return {name: float(getattr(calibration, name, 0.0)) for name in names}


def matrix_rows(matrix):
    """Serialize the documented 4x4 Metashape transform matrix."""
    return [[float(matrix[row, column]) for column in range(4)] for row in range(4)]


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def distort_xy(calibration, x, y):
    p = calibration_params(calibration)
    r2 = x * x + y * y
    radial = 1.0 + p["k1"] * r2 + p["k2"] * r2**2 + p["k3"] * r2**3 + p["k4"] * r2**4
    xd = x * radial + p["p1"] * (r2 + 2.0 * x * x) + 2.0 * p["p2"] * x * y
    yd = y * radial + p["p2"] * (r2 + 2.0 * y * y) + 2.0 * p["p1"] * x * y
    return xd, yd


def unproject_frame_pixels(calibration, u, v):
    """Vectorized inverse of the Metashape Frame/Brown camera model."""
    p = calibration_params(calibration)
    if not math.isfinite(p["f"]) or p["f"] <= 0 or p["f"] + p["b1"] == 0:
        raise RuntimeError("カメラ焦点距離またはアフィン係数が不正です")
    yd = (v - p["height"] * 0.5 - p["cy"]) / p["f"]
    xd = (u - p["width"] * 0.5 - p["cx"] - yd * p["b2"]) / (p["f"] + p["b1"])
    x, y = xd.copy(), yd.copy()
    for _ in range(12):
        r2 = x * x + y * y
        radial = 1.0 + p["k1"] * r2 + p["k2"] * r2**2 + p["k3"] * r2**3 + p["k4"] * r2**4
        tx = p["p1"] * (r2 + 2.0 * x * x) + 2.0 * p["p2"] * x * y
        ty = p["p2"] * (r2 + 2.0 * y * y) + 2.0 * p["p1"] * x * y
        x = (xd - tx) / radial
        y = (yd - ty) / radial
    return x, y


def project_frame_rays(calibration, x, y):
    """Vectorized projection of normalized camera rays into a frame image."""
    p = calibration_params(calibration)
    xd, yd = distort_xy(calibration, x, y)
    u = p["width"] * 0.5 + p["cx"] + xd * p["f"] + xd * p["b1"] + yd * p["b2"]
    v = p["height"] * 0.5 + p["cy"] + yd * p["f"]
    return u, v


def sample_bilinear_valid(image, x, y, valid):
    """Bilinear sampling without bridging invalid pixels or map boundaries."""
    h, w = image.shape
    ix, iy = x - 0.5, y - 0.5
    x0, y0 = np.floor(ix).astype(np.int32), np.floor(iy).astype(np.int32)
    dx, dy = ix - x0, iy - y0
    out = np.zeros(x.shape, dtype=np.float32)
    accepted = np.ones(x.shape, dtype=bool)
    for ox, oy, weight in (
        (0, 0, (1.0 - dx) * (1.0 - dy)),
        (1, 0, dx * (1.0 - dy)),
        (0, 1, (1.0 - dx) * dy),
        (1, 1, dx * dy),
    ):
        needed = weight > 1e-7
        sx, sy = x0 + ox, y0 + oy
        inside = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
        sx_safe, sy_safe = np.clip(sx, 0, w - 1), np.clip(sy, 0, h - 1)
        sample_valid = inside & valid[sy_safe, sx_safe]
        accepted &= (~needed) | sample_valid
        out += np.where(sample_valid, image[sy_safe, sx_safe], 0.0) * weight.astype(np.float32)
    out[~accepted] = np.nan
    return out


def validate_mapping(camera, depth_map, logger):
    source, target = camera.calibration, depth_map.calibration
    width, height = int(source.width), int(source.height)
    positions = [
        (0.5, 0.5), (width * 0.25, height * 0.25), (width * 0.5, height * 0.5),
        (width * 0.75, height * 0.75), (width - 0.5, height - 0.5),
    ]
    errors = []
    for u, v in positions:
        x, y = unproject_frame_pixels(source, np.asarray([u]), np.asarray([v]))
        estimated = project_frame_rays(target, x, y)
        exact = target.project(source.unproject(Metashape.Vector([u, v])))
        errors.append(math.hypot(float(estimated[0][0]) - float(exact.x), float(estimated[1][0]) - float(exact.y)))
    max_error = max(errors)
    logger.info("RGB-to-depth calibration mapping sample max error=%0.6f px", max_error)
    if max_error > 0.05:
        raise RuntimeError("RGB/深度の較正座標変換がMetashape APIと一致しません")
    return max_error


def map_depth_to_rgb_grid(raw_depth, camera, depth_map, logger):
    raw_cal, depth_cal = camera.calibration, depth_map.calibration
    if "frame" not in str(raw_cal.type).lower() or "frame" not in str(depth_cal.type).lower():
        raise RuntimeError("RGB画素への写像はFrameカメラモデルを想定しています")
    mapping_error = validate_mapping(camera, depth_map, logger)
    raw_width, raw_height = int(raw_cal.width), int(raw_cal.height)
    map_height, map_width = raw_depth.shape
    source_valid = np.isfinite(raw_depth) & (raw_depth > 0)
    aligned = np.full((raw_height, raw_width), np.nan, dtype=np.float32)
    columns = np.arange(raw_width, dtype=np.float64) + 0.5
    for y_start in range(0, raw_height, 128):
        y_end = min(raw_height, y_start + 128)
        rows = (np.arange(y_start, y_end, dtype=np.float64) + 0.5)[:, None]
        u = np.broadcast_to(columns[None, :], (y_end - y_start, raw_width))
        v = np.broadcast_to(rows, (y_end - y_start, raw_width))
        x, y = unproject_frame_pixels(raw_cal, u, v)
        depth_u, depth_v = project_frame_rays(depth_cal, x, y)
        aligned[y_start:y_end] = sample_bilinear_valid(raw_depth, depth_u, depth_v, source_valid)
    return aligned, mapping_error, (raw_width, raw_height), (map_width, map_height)


def depth_summary(array):
    valid = np.isfinite(array) & (array > 0)
    values = array[valid]
    if not values.size:
        return {"valid_pixels": 0, "valid_fraction": 0.0}
    return {
        "valid_pixels": int(values.size),
        "valid_fraction": float(values.size / array.size),
        "min_m": float(np.min(values)),
        "q01_m": float(np.percentile(values, 1)),
        "median_m": float(np.median(values)),
        "q99_m": float(np.percentile(values, 99)),
        "max_m": float(np.max(values)),
    }


def export_depths(chunk, cameras, output_root, scale, logger):
    native_dir = output_root / "depth_native_undistorted"
    rgb_dir = output_root / "depth_rgb_aligned"
    mask_dir = output_root / "valid_masks_rgb_aligned"
    native_dir.mkdir(parents=True, exist_ok=True)
    rgb_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, camera in enumerate(cameras, start=1):
        if camera not in chunk.depth_maps.keys():
            logger.warning("depth map missing: %s", camera.label)
            continue
        depth_map = chunk.depth_maps[camera]
        image = depth_map.image()
        width, height, channels = int(image.width), int(image.height), int(image.cn)
        if channels != 1:
            raise RuntimeError("深度マップが単一チャンネルではありません: " + camera.label)
        raw = np.frombuffer(image.tostring(), dtype=np.float32).reshape(height, width).copy()
        meters = raw * np.float32(scale)
        valid_native = np.isfinite(meters) & (meters > 0)
        if not np.any(valid_native):
            raise RuntimeError("深度マップに有効画素がありません: " + camera.label)
        np.save(native_dir / (camera.label + "_depth_z_m.npy"), meters, allow_pickle=False)
        np.save(native_dir / (camera.label + "_valid_mask.npy"), valid_native.astype(np.uint8), allow_pickle=False)
        (image * float(scale)).save(str(native_dir / (camera.label + "_depth_z_m.tif")))

        rgb_aligned, map_error, rgb_size, map_size = map_depth_to_rgb_grid(meters, camera, depth_map, logger)
        mask_rgb = (np.isfinite(rgb_aligned) & (rgb_aligned > 0)).astype(np.uint8)
        np.save(rgb_dir / (camera.label + "_depth_z_m.npy"), rgb_aligned, allow_pickle=False)
        np.save(mask_dir / (camera.label + "_valid_mask.npy"), mask_rgb, allow_pickle=False)
        item = {
            "image": camera.label,
            "depth_map_size_px": list(map_size),
            "rgb_size_px": list(rgb_size),
            "metashape_scale_applied_once": float(scale),
            "calibration_mapping_max_sample_error_px": map_error,
            "native_undistorted": depth_summary(meters),
            "rgb_aligned": depth_summary(rgb_aligned),
        }
        rows.append(item)
        logger.info(
            "exported %d/%d %s map=%dx%d RGB=%dx%d native_valid=%0.3f rgb_valid=%0.3f",
            index, len(cameras), camera.label, width, height, rgb_size[0], rgb_size[1],
            item["native_undistorted"]["valid_fraction"], item["rgb_aligned"]["valid_fraction"],
        )
    if len(rows) != len(cameras):
        raise RuntimeError("深度マップ数が想定と一致しません: %d/%d" % (len(rows), len(cameras)))
    return rows


def export_camera_metadata(chunk, cameras, output_root, scale, logger):
    """Save private per-image RGB copies and the calibrations/poses needed to interpret depth."""
    rgb_dir = output_root / "rgb_aligned"
    metadata_dir = output_root / "camera_metadata_private"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    chunk_transform = matrix_rows(chunk.transform.matrix)
    exported = 0
    for camera in cameras:
        source_rgb = Path(camera.photo.path)
        target_rgb = rgb_dir / camera.label
        source_sha256 = file_sha256(source_rgb)
        if target_rgb.exists():
            if source_sha256 != file_sha256(target_rgb):
                raise RuntimeError("既存RGB書き出しと原画像のSHA256が異なります: " + camera.label)
        else:
            shutil.copy2(source_rgb, target_rgb)
            if source_sha256 != file_sha256(target_rgb):
                raise RuntimeError("RGB書き出し後のSHA256が一致しません: " + camera.label)

        depth_map = chunk.depth_maps.get(camera)
        if depth_map is None:
            raise RuntimeError("カメラメタデータに対応する深度マップがありません: " + camera.label)
        depth_image = depth_map.image()
        metadata = {
            "image": camera.label,
            "rgb_copy": target_rgb.name,
            "rgb_sha256_private": source_sha256,
            "rgb_resolution_px": [int(camera.calibration.width), int(camera.calibration.height)],
            "depth_map_resolution_px": [int(depth_image.width), int(depth_image.height)],
            "rgb_calibration": calibration_params(camera.calibration),
            "depth_map_calibration": calibration_params(depth_map.calibration),
            "camera_to_chunk_local_matrix": matrix_rows(camera.transform),
            "chunk_to_project_matrix_private": chunk_transform,
            "project_crs_wkt_private": chunk.crs.wkt,
            "metric_scale_applied_to_depth_once": float(scale),
            "depth_definition": "camera optical-axis Z depth in meters",
            "confidence_layer": "not exposed by the Metashape 2.3.0 DepthMap Python API",
        }
        path = metadata_dir / (camera.label + "_metadata_private.json")
        path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        exported += 1
    logger.info("private RGB and camera metadata exported=%d/%d", exported, len(cameras))
    return exported


def run_sfm():
    image_dir, csv_path, work = (
        env_path("RICE_METASHAPE_IMAGES"), env_path("RICE_METASHAPE_CSV"), env_path("RICE_METASHAPE_WORK")
    )
    work.mkdir(parents=True, exist_ok=True)
    logger = make_logger(work, "sfm")
    set_gpu(logger)
    project_dir = work / "projects"
    project_dir.mkdir(parents=True, exist_ok=True)
    project_path = project_dir / "sfm_base.psx"
    if project_path.exists():
        raise RuntimeError("基準PSXが既にあります。既存データを保持し、別の作業先を指定してください")
    images = primary_images(image_dir)
    refs, input_audit = read_references(csv_path, images)
    target_crs, epsg = utm_crs_for(refs)
    logger.info("input image count=%d; first=%s; last=%s", len(images), images[0].name, images[-1].name)
    logger.info("CSV references=%d; projected metric CRS selected automatically", len(refs))

    doc = Metashape.Document()
    chunk = doc.addChunk()
    chunk.label = "2023-09-14 independent Metashape SfM"
    chunk.addPhotos([str(path) for path in images])
    if len(camera_list(chunk)) != EXPECTED_IMAGES:
        raise RuntimeError("Metashapeに読み込まれた画像数が105枚ではありません")
    chunk.camera_crs = Metashape.CoordinateSystem("EPSG::4326")
    chunk.crs = target_crs
    for camera in camera_list(chunk):
        camera.reference.location = Metashape.Vector(refs[camera.label])
        camera.reference.location_enabled = False
        camera.reference.rotation_enabled = False
    doc.saveAs(str(project_path))
    logger.info("photos added; camera location priors disabled during SfM bundle adjustment")

    started = time.time()
    chunk.matchPhotos(
        downscale=1,
        generic_preselection=True,
        reference_preselection=True,
        reference_preselection_mode=Metashape.ReferencePreselectionSource,
        keypoint_limit=40000,
        tiepoint_limit=4000,
        keep_keypoints=True,
        filter_mask=False,
        progress=progress_logger(logger, "matchPhotos-source-gps"),
    )
    doc.save()
    logger.info("photo matching finished in %.1f seconds", time.time() - started)
    started = time.time()
    chunk.alignCameras(progress=progress_logger(logger, "alignCameras"))
    doc.save()
    registered = registered_cameras(chunk)
    logger.info("initial alignment registered=%d/%d in %.1f seconds", len(registered), len(images), time.time() - started)

    if len(registered) < len(images):
        logger.warning("trying generic preselection reconnect for unmatched images")
        chunk.matchPhotos(
            downscale=1,
            generic_preselection=True,
            reference_preselection=False,
            keypoint_limit=40000,
            tiepoint_limit=4000,
            keep_keypoints=True,
            reset_matches=False,
            filter_mask=False,
            progress=progress_logger(logger, "matchPhotos-generic-reconnect"),
        )
        chunk.alignCameras(progress=progress_logger(logger, "alignCameras-reconnect"))
        doc.save()
        registered = registered_cameras(chunk)
        logger.info("reconnection alignment registered=%d/%d", len(registered), len(images))
    if len(registered) < 100:
        raise RuntimeError("登録画像が100枚未満です。密再構成へ進めずSfMを再検討してください")

    alignment = alignment_metrics(chunk, registered)
    scale, residuals = fit_metric_transform(chunk, registered, logger)
    doc.save()
    report = {
        "dataset": "2023-09-14 low-altitude sequence DJI_0377.JPG through DJI_0481.JPG",
        "software_version": str(Metashape.app.version),
        "metric_crs_epsg_private": epsg,
        "metric_scale": scale,
        "gps_reference_weight_m": [3.0, 3.0, 5.0],
        "gps_weight_note": "working weights for consumer GNSS similarity alignment, not measured accuracy or ground truth",
        "camera_reference_residual_m": {
            "count": len(residuals), "mean": statistics.mean(residuals), "median": statistics.median(residuals),
            "p90": float(np.percentile(residuals, 90)), "max": max(residuals),
        },
        "alignment": alignment,
        "matching": {
            "downscale": 1, "generic_preselection": True, "reference_preselection": "Source GPS",
            "keypoint_limit": 40000, "tiepoint_limit": 4000,
            "camera_reference_priors_in_bundle_adjustment": False,
        },
    }
    report_dir = work / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "input_audit_private.json").write_text(
        json.dumps(input_audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (report_dir / "sfm_metrics_private.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("SfM base project saved")


def open_base_project(work, output_root, project_name):
    source = work / "projects" / "sfm_base.psx"
    if not source.is_file():
        raise RuntimeError("SfM基準PSXがありません")
    output_root.mkdir(parents=True, exist_ok=False)
    project = output_root / project_name
    doc = Metashape.Document()
    doc.open(str(source))
    doc.saveAs(str(project))
    chunk = doc.chunk
    if chunk is None:
        raise RuntimeError("基準PSXにチャンクがありません")
    cameras = registered_cameras(chunk)
    if len(cameras) < 100:
        raise RuntimeError("基準PSXの登録画像が100枚未満です")
    scale = float(chunk.transform.scale)
    if not math.isfinite(scale) or scale <= 0:
        raise RuntimeError("基準PSXのメートル尺度が不正です")
    return doc, chunk, cameras, scale, project


def run_depth_phase(mode, variant):
    work = env_path("RICE_METASHAPE_WORK")
    pilot_tag = os.environ.get("RICE_METASHAPE_PILOT_TAG", "").strip() if mode == "pilot" else ""
    if pilot_tag and not re.fullmatch(r"[A-Za-z0-9_-]+", pilot_tag):
        raise RuntimeError("RICE_METASHAPE_PILOT_TAGに使えない文字があります")
    run_name = mode + "_" + variant + ("_" + pilot_tag if pilot_tag else "")
    logger = make_logger(work, run_name)
    set_gpu(logger)
    if variant not in MATRIX:
        raise RuntimeError("不明なMVS条件です: " + variant)
    config = MATRIX[variant]
    if mode == "pilot":
        output_root = work / "pilot" / (variant + ("_" + pilot_tag if pilot_tag else ""))
        project_name = "pilot" + ("_" + pilot_tag if pilot_tag else "") + ".psx"
    else:
        output_root, project_name = work / "runs" / variant, "metashape.psx"
    doc, chunk, cameras, scale, project = open_base_project(work, output_root, project_name)
    by_label = {camera.label: camera for camera in cameras}
    if mode == "pilot":
        camera = by_label.get(PILOT_CAMERA, cameras[len(cameras) // 2])
        center_index = cameras.index(camera)
        radius = int(os.environ.get("RICE_METASHAPE_PILOT_RADIUS", "2"))
        if radius < 1 or radius > 20:
            raise RuntimeError("RICE_METASHAPE_PILOT_RADIUSは1〜20で指定してください")
        processing_cameras = cameras[max(0, center_index - radius):min(len(cameras), center_index + radius + 1)]
        logger.info("pilot center=%s radius=%d; processing %d adjacent cameras: %s", camera.label, radius, len(processing_cameras), [item.label for item in processing_cameras])
    else:
        processing_cameras = cameras
        logger.info("full MVS image count=%d", len(processing_cameras))
    filter_mode = getattr(Metashape.FilterMode, config["filter_mode"])
    logger.info("variant=%s downscale=%d filter=%s metric scale=%0.9f", variant, config["downscale"], config["filter_mode"], scale)
    started = time.time()
    chunk.buildDepthMaps(
        downscale=int(config["downscale"]), filter_mode=filter_mode,
        cameras=[camera.key for camera in processing_cameras], reuse_depth=False, max_neighbors=16,
        subdivide_task=True,
        workitem_size_cameras=min(4, max(1, len(processing_cameras))),
        max_workgroup_size=100,
        progress=progress_logger(logger, "buildDepthMaps-" + variant),
    )
    doc.save()
    elapsed = time.time() - started
    logger.info("depth maps completed in %.1f seconds", elapsed)
    rows = export_depths(chunk, processing_cameras, output_root, scale, logger)
    metadata_count = export_camera_metadata(chunk, processing_cameras, output_root, scale, logger)
    summary = {
        "variant": variant, "description": config["description"],
        "software_version": str(Metashape.app.version),
        "downscale": int(config["downscale"]), "filter_mode": config["filter_mode"], "max_neighbors": 16,
        "metric_scale_applied_once": scale, "registered_images_in_base": len(cameras),
        "depth_maps_exported": len(rows), "build_depth_maps_runtime_seconds": elapsed,
        "private_rgb_and_camera_metadata_exported": metadata_count,
        "depth_maps": rows,
        "interpretation": "camera optical-axis Z depth in meters; not elevation above ground or crop height",
    }
    report_dir = output_root / "reports"
    report_dir.mkdir(exist_ok=True)
    (report_dir / "depth_metrics_private.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    doc.save()
    logger.info("depth export complete; project saved")


def run_metadata_phase(variant):
    work = env_path("RICE_METASHAPE_WORK")
    output_root = work / "runs" / variant
    project_path = output_root / "metashape.psx"
    if not project_path.is_file():
        raise RuntimeError("メタデータ書き出し対象のMetashapeプロジェクトがありません")
    logger = make_logger(work, "metadata_" + variant)
    set_gpu(logger)
    doc = Metashape.Document()
    doc.open(str(project_path))
    chunk = doc.chunk
    if chunk is None:
        raise RuntimeError("保存済みプロジェクトにチャンクがありません")
    cameras = registered_cameras(chunk)
    if len(cameras) != EXPECTED_IMAGES or len(chunk.depth_maps.keys()) != EXPECTED_IMAGES:
        raise RuntimeError("保存済みプロジェクトの登録画像・深度マップ数が105枚ではありません")
    scale = float(chunk.transform.scale)
    exported = export_camera_metadata(chunk, cameras, output_root, scale, logger)
    logger.info("private metadata backfill complete=%d", exported)


def main():
    mode = os.environ.get("RICE_METASHAPE_MODE", "").strip().lower()
    if mode == "sfm":
        run_sfm()
    elif mode in ("pilot", "mvs"):
        variant = os.environ.get("RICE_METASHAPE_VARIANT", "M1").strip().upper()
        run_depth_phase(mode, variant)
    elif mode == "metadata":
        variant = os.environ.get("RICE_METASHAPE_VARIANT", "M1").strip().upper()
        run_metadata_phase(variant)
    else:
        raise RuntimeError("RICE_METASHAPE_MODE must be sfm, pilot, mvs, or metadata")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        traceback.print_exc()
        print("FAILED:", type(exc).__name__, str(exc), flush=True)
        sys.exit(1)
