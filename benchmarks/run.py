"""Run the WLLIC benchmark and write JSON results plus SVG charts.

    uv run python benchmarks/run.py

PNG comparison and JPEG photo loading need Pillow:
    uv sync --extra pillow
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import warp as wp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.report import write_reports
from benchmarks.images import RAW_BYTES, load_images
from benchmarks.support import (
    GPU_ITERS,
    WALL_ITERS,
    ReferenceQoi,
    build_qoi_dll,
    decode_png,
    encode_png,
    median_ms,
    pillow_available,
    time_gpu,
    time_wall,
)
from wllic.codec import (
    HEADER_BYTES,
    compact_tiles,
    decode_kernel,
    encode_kernel,
    scratch_bytes,
    tile_grid,
)
from wllic.runtime import TILE_H, TILE_W, decode, encode, kernels

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
DEVICE = "cuda:0"
SHAPES = [
    (4, 4),
    (8, 4),
    (4, 8),
    (8, 8),
    (16, 8),
    (8, 16),
    (16, 16),
    (32, 8),
    (16, 32),
    (32, 16),
    (32, 32),
    (64, 16),
]


def time_kernels(image: np.ndarray, tile_w: int, tile_h: int, start: wp.Event, end: wp.Event) -> dict:
    encode_tiles = kernels(encode_kernel, tile_w, tile_h)
    decode_tiles = kernels(decode_kernel, tile_w, tile_h)
    scratch = scratch_bytes(tile_w, tile_h)
    height, width = int(image.shape[0]), int(image.shape[1])
    tiles_x, _tiles_y, count = tile_grid(width, height, tile_w, tile_h)
    pixels = wp.array(image, dtype=wp.uint8, device=DEVICE)
    scratch_buf = wp.empty(count * scratch, dtype=wp.uint8, device=DEVICE)
    lengths_buf = wp.empty(count, dtype=wp.int32, device=DEVICE)

    def encode_once():
        wp.launch(
            encode_tiles,
            dim=count,
            inputs=[pixels, width, height, tiles_x, count, scratch_buf, lengths_buf],
            block_dim=128,
            device=DEVICE,
        )

    for _ in range(3):
        encode_once()
    wp.synchronize_device(DEVICE)
    encode_ms = time_gpu(start, end, encode_once)

    lengths = lengths_buf.numpy()
    offsets = np.zeros(count, dtype=np.int32)
    if count > 1:
        offsets[1:] = np.cumsum(lengths[:-1], dtype=np.int64)
    total = int(lengths.sum())
    payload = wp.empty(total, dtype=wp.uint8, device=DEVICE)
    offset_buf = wp.array(offsets, dtype=wp.int32, device=DEVICE)

    def compact_once():
        wp.launch_tiled(
            compact_tiles,
            dim=count,
            inputs=[scratch_buf, lengths_buf, offset_buf, scratch, payload],
            block_dim=128,
            device=DEVICE,
        )

    for _ in range(3):
        compact_once()
    wp.synchronize_device(DEVICE)
    compact_ms = time_gpu(start, end, compact_once)

    blob = encode(image, tile_w=tile_w, tile_h=tile_h, device=DEVICE)
    restored = decode(blob, tile_w=tile_w, tile_h=tile_h, device=DEVICE)
    if not np.array_equal(restored, image):
        raise RuntimeError(f"round trip failed for {tile_w}x{tile_h}")

    src = wp.array(np.frombuffer(blob, dtype=np.uint8).copy(), dtype=wp.uint8, device=DEVICE)
    out = wp.empty((height, width, 3), dtype=wp.uint8, device=DEVICE)

    def decode_once():
        wp.launch(
            decode_tiles,
            dim=count,
            inputs=[src, width, height, tiles_x, count, out],
            block_dim=128,
            device=DEVICE,
        )

    for _ in range(3):
        decode_once()
    wp.synchronize_device(DEVICE)
    decode_ms = time_gpu(start, end, decode_once)

    return {
        "tiles": count,
        "bytes": len(blob),
        "bpp": len(blob) / (height * width),
        "kenc": encode_ms,
        "kcmp": compact_ms,
        "kdec": decode_ms,
        "ksum": encode_ms + compact_ms + decode_ms,
    }


def time_codec_wall(image: np.ndarray, tile_w: int, tile_h: int) -> dict:
    blob = encode(image, tile_w=tile_w, tile_h=tile_h, device=DEVICE)
    restored = decode(blob, tile_w=tile_w, tile_h=tile_h, device=DEVICE)
    if not np.array_equal(restored, image):
        raise RuntimeError(f"wall round trip failed for {tile_w}x{tile_h}")
    encode_ms = time_wall(lambda: encode(image, tile_w=tile_w, tile_h=tile_h, device=DEVICE))
    decode_ms = time_wall(lambda: decode(blob, tile_w=tile_w, tile_h=tile_h, device=DEVICE))
    return {
        "bytes": len(blob),
        "bpp": len(blob) / (image.shape[0] * image.shape[1]),
        "wenc": encode_ms,
        "wdec": decode_ms,
        "wall": encode_ms + decode_ms,
    }


def time_reference(name: str, image: np.ndarray, encode_fn, decode_fn) -> dict:
    blob = encode_fn(image)
    restored = decode_fn(blob)
    if not np.array_equal(restored, image):
        raise RuntimeError(f"{name} round trip failed")
    encode_ms = time_wall(lambda: encode_fn(image))
    decode_ms = time_wall(lambda: decode_fn(blob))
    pixels = image.shape[0] * image.shape[1]
    return {
        "image": name,
        "bytes": len(blob),
        "bpp": len(blob) / pixels,
        "encode_ms": encode_ms,
        "decode_ms": decode_ms,
        "wall_ms": encode_ms + decode_ms,
    }


def main() -> None:
    if wp.get_cuda_device_count() < 1:
        raise SystemExit("benchmarks need an NVIDIA GPU")
    gpu = wp.get_device(DEVICE)
    qoi = ReferenceQoi(build_qoi_dll())
    print(f"device {gpu.name}  kernel iters {GPU_ITERS}  wall iters {WALL_ITERS}", flush=True)

    images = load_images()
    tiny = np.zeros((32, 32, 3), np.uint8)
    print("compiling kernels...", flush=True)
    for tile_w, tile_h in SHAPES:
        decode(encode(tiny, tile_w=tile_w, tile_h=tile_h), tile_w=tile_w, tile_h=tile_h)
        print(" compiled", f"{tile_w}x{tile_h}", flush=True)

    start = wp.Event(enable_timing=True, device=DEVICE)
    end = wp.Event(enable_timing=True, device=DEVICE)
    tile_rows = []
    for tile_w, tile_h in SHAPES:
        tile = f"{tile_w}x{tile_h}"
        print(f"\nshape {tile}", flush=True)
        for label, image in images:
            kernel = time_kernels(image, tile_w, tile_h, start, end)
            wall = time_codec_wall(image, tile_w, tile_h)
            row = {
                "image": label,
                "tile": tile,
                "tile_w": tile_w,
                "tile_h": tile_h,
                **kernel,
                **wall,
            }
            tile_rows.append(row)
            print(
                f"  {label:12} {row['bpp']:.3f} B/px  "
                f"k {row['ksum']:.3f} ms  wall {row['wall']:.3f} ms",
                flush=True,
            )

    have_png = pillow_available()
    print("\nPNG and QOI" if have_png else "\nQOI", flush=True)
    if not have_png:
        print("  pillow not installed; skipping PNG", flush=True)
    png_rows = []
    qoi_rows = []
    for label, image in images:
        qoi_row = time_reference(label, image, qoi.encode, qoi.decode)
        qoi_rows.append(qoi_row)
        if have_png:
            png_row = time_reference(label, image, encode_png, decode_png)
            png_rows.append(png_row)
            print(
                f"  {label:12} png {png_row['bytes']:8d} B  "
                f"{png_row['encode_ms']:.1f}/{png_row['decode_ms']:.1f} ms  "
                f"qoi {qoi_row['bytes']:8d} B  "
                f"{qoi_row['encode_ms']:.1f}/{qoi_row['decode_ms']:.1f} ms",
                flush=True,
            )
        else:
            print(
                f"  {label:12} qoi {qoi_row['bytes']:8d} B  "
                f"{qoi_row['encode_ms']:.1f}/{qoi_row['decode_ms']:.1f} ms",
                flush=True,
            )

    results = {
        "device": gpu.name,
        "width": 1920,
        "height": 1080,
        "raw_bytes": RAW_BYTES,
        "header": HEADER_BYTES,
        "default_tile": f"{TILE_W}x{TILE_H}",
        "gpu_iters": GPU_ITERS,
        "wall_iters": WALL_ITERS,
        "images": [label for label, _image in images],
        "shapes": [f"{w}x{h}" for w, h in SHAPES],
        "tiles": tile_rows,
        "png": png_rows,
        "qoi": qoi_rows,
    }
    ARTIFACTS.mkdir(exist_ok=True)
    results_path = ARTIFACTS / "results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    report_paths = write_reports(results)
    print(f"\nwrote {results_path}", flush=True)
    for path in report_paths.values():
        print(f"wrote {path}", flush=True)

    default_rows = [row for row in tile_rows if row["tile"] == results["default_tile"]]
    print(
        f"median {results['default_tile']} wall "
        f"{median_ms([row['wall'] for row in default_rows]):.3f} ms  "
        f"{median_ms([row['bpp'] for row in default_rows]):.3f} B/px",
        flush=True,
    )


if __name__ == "__main__":
    main()
