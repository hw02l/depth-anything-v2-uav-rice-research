from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path


HEADER_FORMAT = "<HBBIIIIff"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
HAS_DEPTH = 1 << 0
HAS_NORMAL = 1 << 1
HAS_CONF = 1 << 2
HAS_VIEWS = 1 << 3


def npy_header(shape: tuple[int, ...], descr: str) -> bytes:
    shape_text = ", ".join(str(x) for x in shape)
    if len(shape) == 1:
        shape_text += ","
    header = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': ({shape_text}), }}"
    header_bytes = header.encode("latin1")
    pad = (16 - ((10 + len(header_bytes) + 1) % 16)) % 16
    header_bytes += b" " * pad + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header_bytes)) + header_bytes


def write_npy(path: Path, shape: tuple[int, ...], descr: str, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(npy_header(shape, descr))
        stream.write(payload)


def read_dmap(path: Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"Truncated header: {path}")
    (
        magic,
        content_type,
        _padding,
        image_width,
        image_height,
        depth_width,
        depth_height,
        d_min,
        d_max,
    ) = struct.unpack_from(HEADER_FORMAT, raw, 0)
    if magic != struct.unpack("<H", b"DR")[0]:
        raise ValueError(f"Unexpected DMAP magic in {path}")
    if not (content_type & HAS_DEPTH):
        raise ValueError(f"No depth map in {path}")
    if (image_width, image_height) != (depth_width, depth_height):
        raise ValueError(f"Unsupported image/depth resolution mismatch in {path}")
    offset = HEADER_SIZE
    name_len = struct.unpack_from("<H", raw, offset)[0]
    offset += 2
    image_name = raw[offset : offset + name_len].decode("utf-8", errors="replace")
    offset += name_len
    id_count = struct.unpack_from("<I", raw, offset)[0]
    offset += 4 + 4 * id_count
    offset += 9 * 8 + 9 * 8 + 3 * 8  # K, R, C: row-major doubles
    pixel_count = depth_width * depth_height
    depth_bytes_len = pixel_count * 4
    depth_bytes = raw[offset : offset + depth_bytes_len]
    if len(depth_bytes) != depth_bytes_len:
        raise ValueError(f"Truncated depth payload in {path}")
    depth_offset = offset
    offset += depth_bytes_len
    normal_bytes_len = pixel_count * 3 * 4 if content_type & HAS_NORMAL else 0
    offset += normal_bytes_len
    confidence_bytes = b""
    if content_type & HAS_CONF:
        confidence_bytes = raw[offset : offset + pixel_count * 4]
        if len(confidence_bytes) != pixel_count * 4:
            raise ValueError(f"Truncated confidence payload in {path}")
        offset += pixel_count * 4
    if content_type & HAS_VIEWS:
        offset += pixel_count * 4
    if offset != len(raw):
        raise ValueError(f"Unexpected trailing payload ({len(raw) - offset} bytes) in {path}")

    valid_count = 0
    minimum = math.inf
    maximum = -math.inf
    for (value,) in struct.iter_unpack("<f", depth_bytes):
        if math.isfinite(value) and value > 0:
            valid_count += 1
            minimum = min(minimum, value)
            maximum = max(maximum, value)

    return {
        "path": path,
        "image_name": image_name,
        "width": depth_width,
        "height": depth_height,
        "content_type": content_type,
        "d_min_header": d_min,
        "d_max_header": d_max,
        "valid_count": valid_count,
        "valid_fraction": valid_count / pixel_count,
        "depth_min_valid": minimum if valid_count else None,
        "depth_max_valid": maximum if valid_count else None,
        "depth_payload": depth_bytes,
        "confidence_payload": confidence_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(p for p in args.input_dir.glob("depth*.dmap") if not p.name.endswith(".geo.dmap"))
    if not files:
        raise SystemExit(f"No depth*.dmap files in {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for path in files:
        record = read_dmap(path)
        stem = Path(record["image_name"]).stem
        write_npy(
            args.output_dir / f"{stem}_depth_z_m.npy",
            (record["height"], record["width"]),
            "<f4",
            record["depth_payload"],
        )
        if record["confidence_payload"]:
            write_npy(
                args.output_dir / f"{stem}_confidence.npy",
                (record["height"], record["width"]),
                "<f4",
                record["confidence_payload"],
            )
        summaries.append({
            key: value
            for key, value in record.items()
            if key not in {"path", "depth_payload", "confidence_payload"}
        })
    summary = {
        "source": "OpenMVS DMAP v2.4 raw interface format",
        "depth_semantics": "camera-frame Z depth in the metric-aligned reconstruction",
        "map_count": len(summaries),
        "valid_pixels_total": sum(x["valid_count"] for x in summaries),
        "maps": summaries,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "map_count": len(summaries),
        "valid_pixels_total": summary["valid_pixels_total"],
        "output_dir": str(args.output_dir),
        "per_image": [
            {
                "image": x["image_name"].split("/")[-1],
                "valid_fraction": round(x["valid_fraction"], 6),
                "depth_min_valid": x["depth_min_valid"],
                "depth_max_valid": x["depth_max_valid"],
            }
            for x in summaries
        ],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
