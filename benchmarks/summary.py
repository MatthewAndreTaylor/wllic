"""Shared median summaries for the SVG charts and README."""

from __future__ import annotations

import statistics

from wllic.runtime import TILE_H, TILE_W


def active_default(results: dict) -> str:
    current = f"{TILE_W}x{TILE_H}"
    if current in results["shapes"]:
        return current
    return results["default_tile"]


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def shape_rows(results: dict) -> list[dict]:
    rows = []
    for tile in results["shapes"]:
        group = [row for row in results["tiles"] if row["tile"] == tile]
        rows.append(
            {
                "tile": tile,
                "tiles": int(group[0]["tiles"]),
                "kenc": median([row["kenc"] for row in group]),
                "kcmp": median([row["kcmp"] for row in group]),
                "kdec": median([row["kdec"] for row in group]),
                "ksum": median([row["ksum"] for row in group]),
                "wenc": median([row["wenc"] for row in group]),
                "wdec": median([row["wdec"] for row in group]),
                "wall": median([row["wall"] for row in group]),
                "bpp": median([row["bpp"] for row in group]),
                "bytes": int(round(median([row["bytes"] for row in group]))),
            }
        )
    return rows


def image_sizes(results: dict) -> list[dict]:
    png = {row["image"]: row for row in results["png"]}
    qoi = {row["image"]: row for row in results["qoi"]}
    default_tile = active_default(results)
    rows = []
    for image in results["images"]:
        by_tile = {
            row["tile"]: row
            for row in results["tiles"]
            if row["image"] == image
        }
        png_row = png.get(image)
        rows.append(
            {
                "image": image,
                "png": png_row["bytes"] if png_row else 0,
                "qoi": qoi[image]["bytes"],
                "pngEnc": png_row["encode_ms"] if png_row else 0.0,
                "pngDec": png_row["decode_ms"] if png_row else 0.0,
                "qoiEnc": qoi[image]["encode_ms"],
                "qoiDec": qoi[image]["decode_ms"],
                "codec": by_tile[default_tile]["bytes"],
                "codecEnc": by_tile[default_tile]["wenc"],
                "codecDec": by_tile[default_tile]["wdec"],
                "rice816": by_tile["8x16"]["bytes"],
                "rice3216": by_tile["32x16"]["bytes"],
                "rice88": by_tile["8x8"]["bytes"],
            }
        )
    return rows


def image_blurb(results: dict) -> str:
    labels = results["images"]
    photos = sum(1 for name in labels if name != "synthetic")
    parts = []
    if photos:
        noun = "photo" if photos == 1 else "photos"
        parts.append(f"{photos} Wikimedia {noun}")
    if "synthetic" in labels:
        parts.append("one synthetic photo")
    count = len(labels)
    noun = "image" if count == 1 else "images"
    if not parts:
        return f"{count} 1920x1080 {noun}"
    return f"{count} 1920x1080 {noun}: " + " plus ".join(parts)


def headline(results: dict) -> dict:
    shapes = shape_rows(results)
    images = image_sizes(results)
    has_png = bool(results["png"])
    by_wall = sorted(shapes, key=lambda row: row["wall"])
    fastest = by_wall[0]
    fastest_kernel = min(shapes, key=lambda row: row["ksum"])
    default_tile = active_default(results)
    default = next(row for row in shapes if row["tile"] == default_tile)
    codec_median = int(round(median([row["codec"] for row in images])))
    qoi_median = int(round(median([row["qoi"] for row in images])))
    png_median = int(round(median([row["png"] for row in images]))) if has_png else 0
    return {
        "shapes": shapes,
        "images": images,
        "has_png": has_png,
        "n_images": len(images),
        "by_wall": by_wall,
        "fastest": fastest,
        "fastest_kernel": fastest_kernel,
        "default": default,
        "default_tile": default_tile,
        "codec_median": codec_median,
        "qoi_median": qoi_median,
        "png_median": png_median,
        "png_enc": median([row["pngEnc"] for row in images]) if has_png else 0.0,
        "png_dec": median([row["pngDec"] for row in images]) if has_png else 0.0,
        "qoi_enc": median([row["qoiEnc"] for row in images]),
        "qoi_dec": median([row["qoiDec"] for row in images]),
        "codec_enc": median([row["codecEnc"] for row in images]),
        "codec_dec": median([row["codecDec"] for row in images]),
        "beats_png": sum(1 for row in images if row["codec"] < row["png"]) if has_png else 0,
        "beats_qoi": sum(1 for row in images if row["codec"] < row["qoi"]),
        "speedup": default["wall"] / fastest["wall"] if fastest["wall"] else 0.0,
        "image_blurb": image_blurb(results),
    }
