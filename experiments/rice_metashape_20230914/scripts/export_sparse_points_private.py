#!/usr/bin/env python3
"""Export a centered, private sparse-point sample for visual QA only."""

import os
from pathlib import Path

import Metashape
import numpy as np


work_root = Path(os.environ["RICE_METASHAPE_WORK"]).expanduser().resolve()
project_path = work_root / "projects" / "sfm_base.psx"
output_dir = work_root / "private_visualizations"
output_dir.mkdir(parents=True, exist_ok=True)

doc = Metashape.Document()
doc.open(str(project_path))
chunk = doc.chunk
if chunk is None or chunk.tie_points is None:
    raise RuntimeError("Sparse tie points are unavailable")

matrix = chunk.transform.matrix
points = []
for point in chunk.tie_points.points:
    if not point.valid:
        continue
    metric = matrix.mulp(point.coord)
    points.append((float(metric.x), float(metric.y), float(metric.z)))
if len(points) < 100:
    raise RuntimeError("Too few valid sparse points for a QA view")

points = np.asarray(points, dtype=np.float64)
center = np.median(points, axis=0)
centered_m = (points - center).astype(np.float32)
np.save(output_dir / "sparse_points_centered_m_private.npy", centered_m, allow_pickle=False)
print("SPARSE_POINTS_QA", centered_m.shape[0], "centered in meters; absolute coordinates omitted", flush=True)
