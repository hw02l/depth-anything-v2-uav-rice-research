#!/usr/bin/env python3
"""Export RGB-grid float32 depth NPY files as IEEE-float TIFFs without overwrite."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="Directory of *_depth_z_m.npy arrays")
    parser.add_argument("--output", type=Path, required=True, help="New or empty output directory")
    parser.add_argument("--expected-count", type=int, default=105)
    args = parser.parse_args()

    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    arrays = sorted(source.glob("*_depth_z_m.npy"))
    if len(arrays) != args.expected_count:
        raise SystemExit(f"Expected {args.expected_count} depth arrays; found {len(arrays)}")
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    for index, array_path in enumerate(arrays, start=1):
        array = np.load(array_path, allow_pickle=False)
        if array.ndim != 2 or array.dtype != np.float32:
            raise SystemExit(f"Expected 2-D float32 depth: {array_path.name}, got {array.shape} {array.dtype}")
        if np.isinf(array).any():
            raise SystemExit(f"Infinite depth values found: {array_path.name}")
        output_path = output / (array_path.stem + ".tif")
        Image.fromarray(array, mode="F").save(output_path, compression="tiff_lzw")

        with Image.open(output_path) as image:
            bits = image.tag_v2.get(258)
            sample_format = image.tag_v2.get(339)
            bits = int(bits[0] if isinstance(bits, tuple) else bits)
            sample_format = int(sample_format[0] if isinstance(sample_format, tuple) else sample_format)
            if image.mode != "F" or bits != 32 or sample_format != 3:
                raise SystemExit(f"TIFF is not IEEE float32: {output_path.name}")
        if index % 20 == 0 or index == len(arrays):
            print(f"Exported {index}/{len(arrays)} float32 TIFF files", flush=True)

    print(f"Complete: {len(arrays)} float32 TIFF files in {output}")


if __name__ == "__main__":
    main()
