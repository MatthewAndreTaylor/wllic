"""Write SVG charts from benchmark JSON and refresh the README."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.summary import headline

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
README = ROOT / "README.md"
MARK_START = "<!-- benchmarks:start -->"
MARK_END = "<!-- benchmarks:end -->"
SIZE_SVG = "size-by-image.svg"
SIZE_TILE_SVG = "size-by-tile.svg"
TIME_SVG = "time-by-codec.svg"
WALL_SVG = "wall-by-tile.svg"

INK = "#1f2328"
MUTED = "#656d76"
LINE = "#d0d7de"
BG = "#ffffff"
WLLIC = "#1a7f37"
QOI = "#656d76"
PNG = "#9a6700"
ENC = "#0969da"
DEC = "#656d76"


def render_readme(image_prefix: str = "benchmarks/artifacts") -> str:
    return "\n".join(
        [
            f"![Median encode and decode time]({image_prefix}/{TIME_SVG})",
            "",
            f"![Encoded file size by image]({image_prefix}/{SIZE_SVG})",
            "",
            f"![End-to-end wall time by tile shape]({image_prefix}/{WALL_SVG})",
            "",
            f"![Total encoded file size by tile shape]({image_prefix}/{SIZE_TILE_SVG})",
            "",
        ]
    )


def _svg_text(x: float, y: float, text: str, *, anchor: str = "start", size: int = 12, fill: str = INK, weight: str = "400") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
        f'font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}">{html.escape(text)}</text>'
    )


def _svg_wrap(width: int, height: int, body: str, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">'
        f'<rect width="{width}" height="{height}" fill="{BG}"/>'
        f"{body}</svg>\n"
    )


def _legend(items: list[tuple[str, str]], x: float, y: float) -> str:
    parts = []
    cursor = x
    for label, color in items:
        parts.append(f'<rect x="{cursor:.1f}" y="{y - 9:.1f}" width="10" height="10" fill="{color}"/>')
        parts.append(_svg_text(cursor + 14, y, label, size=11, fill=MUTED))
        cursor += 14 + 7 * len(label) + 18
    return "".join(parts)


def render_time_svg(results: dict) -> str:
    summary = headline(results)
    categories = [f"WLLIC {summary['default_tile']}", "QOI"]
    encode = [summary["codec_enc"], summary["qoi_enc"]]
    decode = [summary["codec_dec"], summary["qoi_dec"]]
    colors_note = [("Encode", ENC), ("Decode", DEC)]
    if summary["has_png"]:
        categories.append("PNG")
        encode.append(summary["png_enc"])
        decode.append(summary["png_dec"])
    width, height = 720, 336
    left, right, top, bottom = 64, 24, 64, 56
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_val = max(encode + decode) * 1.12
    group_w = plot_w / len(categories)
    bar_w = min(36, group_w * 0.28)
    parts = [
        _svg_text(24, 28, "Median encode and decode time", size=16, weight="600"),
        _legend(colors_note, 24, 50),
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="{LINE}"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="{LINE}"/>',
    ]
    for tick in range(5):
        value = max_val * tick / 4
        y = top + plot_h - (value / max_val) * plot_h
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="{LINE}" stroke-dasharray="3 4"/>')
        parts.append(_svg_text(left - 8, y + 4, f"{value:.0f}", anchor="end", size=11, fill=MUTED))
    for index, name in enumerate(categories):
        cx = left + group_w * index + group_w / 2
        for offset, value, color in ((-bar_w - 3, encode[index], ENC), (3, decode[index], DEC)):
            bar_h = (value / max_val) * plot_h
            x = cx + offset
            y = top + plot_h - bar_h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="{color}"/>')
            label = f"{value:.1f}" if value >= 10 else f"{value:.2f}"
            parts.append(_svg_text(x + bar_w / 2, y - 6, label, anchor="middle", size=10, fill=MUTED))
        parts.append(_svg_text(cx, top + plot_h + 20, name, anchor="middle", size=12))
    parts.append(_svg_text(width / 2, height - 14, "Codec", anchor="middle", size=12, fill=MUTED))
    parts.append(
        f'<text transform="translate(16 {top + plot_h / 2:.1f}) rotate(-90)" text-anchor="middle" '
        f'font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="12" fill="{MUTED}">'
        "Median wall-clock time (ms)</text>"
    )
    parts.append(
        _svg_text(
            width - 24,
            height - 14,
            f"{summary['n_images']}x 1080p, {results['wall_iters']} wall iterations",
            anchor="end",
            size=11,
            fill=MUTED,
        )
    )
    return _svg_wrap(width, height, "".join(parts), "Median encode and decode time")


def render_size_svg(results: dict) -> str:
    summary = headline(results)
    images = summary["images"]
    series = [("QOI", "qoi", QOI), (f"WLLIC {summary['default_tile']}", "codec", WLLIC)]
    if summary["has_png"]:
        series.insert(0, ("PNG", "png", PNG))
    width, height = 760, 356
    left, right, top, bottom = 56, 20, 64, 64
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_val = max(row[key] for row in images for _label, key, _color in series) / 1_000_000 * 1.15
    group_w = plot_w / len(images)
    bar_w = min(16, group_w / (len(series) + 1.4))
    parts = [
        _svg_text(24, 28, "Encoded file size by image", size=16, weight="600"),
        _legend([(label, color) for label, _key, color in series], 24, 50),
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="{LINE}"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="{LINE}"/>',
    ]
    for tick in range(5):
        value = max_val * tick / 4
        y = top + plot_h - (value / max_val) * plot_h
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="{LINE}" stroke-dasharray="3 4"/>')
        parts.append(_svg_text(left - 8, y + 4, f"{value:.1f}", anchor="end", size=11, fill=MUTED))
    span = bar_w * len(series) + 4 * (len(series) - 1)
    for index, row in enumerate(images):
        cx = left + group_w * index + group_w / 2
        start = cx - span / 2
        for series_index, (_label, key, color) in enumerate(series):
            value = row[key] / 1_000_000
            bar_h = (value / max_val) * plot_h
            x = start + series_index * (bar_w + 4)
            y = top + plot_h - bar_h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="{color}"/>')
        parts.append(_svg_text(cx, top + plot_h + 20, row["image"], anchor="middle", size=11))
    parts.append(_svg_text(width / 2, height - 16, "Image", anchor="middle", size=12, fill=MUTED))
    parts.append(
        f'<text transform="translate(16 {top + plot_h / 2:.1f}) rotate(-90)" text-anchor="middle" '
        f'font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="12" fill="{MUTED}">'
        "Encoded file size (MB)</text>"
    )
    return _svg_wrap(width, height, "".join(parts), "Encoded file size by image")


def render_wall_svg(results: dict) -> str:
    summary = headline(results)
    rows = summary["by_wall"]
    width = 720
    row_h = 26
    top, bottom, left, right = 64, 48, 72, 36
    height = top + bottom + row_h * len(rows)
    plot_w = width - left - right
    max_val = max(row["wall"] for row in rows) * 1.12
    parts = [
        _svg_text(24, 28, "End-to-end wall time by tile shape", size=16, weight="600"),
        _legend([("Encode wall", ENC), ("Decode wall", DEC)], 24, 50),
    ]
    for tick in range(5):
        value = max_val * tick / 4
        x = left + (value / max_val) * plot_w
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + row_h * len(rows)}" stroke="{LINE}" stroke-dasharray="3 4"/>')
        parts.append(_svg_text(x, height - 22, f"{value:.0f}", anchor="middle", size=11, fill=MUTED))
    for index, row in enumerate(rows):
        y = top + index * row_h + 5
        enc_w = (row["wenc"] / max_val) * plot_w
        dec_w = (row["wdec"] / max_val) * plot_w
        fill_tile = WLLIC if row["tile"] == summary["default_tile"] else INK
        parts.append(_svg_text(left - 8, y + 12, row["tile"], anchor="end", size=12, fill=fill_tile, weight="600" if row["tile"] == summary["default_tile"] else "400"))
        parts.append(f'<rect x="{left}" y="{y:.1f}" width="{enc_w:.1f}" height="16" fill="{ENC}"/>')
        parts.append(f'<rect x="{left + enc_w:.1f}" y="{y:.1f}" width="{dec_w:.1f}" height="16" fill="{DEC}"/>')
        parts.append(_svg_text(left + enc_w + dec_w + 6, y + 12, f"{row['wall']:.2f}", size=11, fill=MUTED))
    parts.append(_svg_text(width / 2, height - 8, "Wall-clock time (ms)", anchor="middle", size=12, fill=MUTED))
    parts.append(
        f'<text transform="translate(16 {top + row_h * len(rows) / 2:.1f}) rotate(-90)" text-anchor="middle" '
        f'font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="12" fill="{MUTED}">'
        "Tile width x height</text>"
    )
    return _svg_wrap(width, height, "".join(parts), "End-to-end wall time by tile shape")


def render_size_by_tile_svg(results: dict) -> str:
    summary = headline(results)
    rows = sorted(summary["shapes"], key=lambda row: row["bytes"])
    width = 720
    row_h = 26
    top, bottom, left, right = 64, 48, 72, 56
    height = top + bottom + row_h * len(rows)
    plot_w = width - left - right
    sizes_mb = [row["bytes"] / 1_000_000 for row in rows]
    png_mb = summary["png_median"] / 1_000_000 if summary["has_png"] else 0.0
    max_val = max(sizes_mb + ([png_mb] if summary["has_png"] else [])) * 1.18
    legend = [("WLLIC", WLLIC)]
    if summary["has_png"]:
        legend.append(("PNG median", PNG))
    parts = [
        _svg_text(24, 28, "Total encoded file size by tile shape", size=16, weight="600"),
        _legend(legend, 24, 50),
    ]
    for tick in range(5):
        value = max_val * tick / 4
        x = left + (value / max_val) * plot_w
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + row_h * len(rows)}" stroke="{LINE}" stroke-dasharray="3 4"/>')
        parts.append(_svg_text(x, height - 22, f"{value:.1f}", anchor="middle", size=11, fill=MUTED))
    if summary["has_png"]:
        png_x = left + (png_mb / max_val) * plot_w
        parts.append(
            f'<line x1="{png_x:.1f}" y1="{top}" x2="{png_x:.1f}" y2="{top + row_h * len(rows)}" '
            f'stroke="{PNG}" stroke-dasharray="4 3"/>'
        )
    for index, row in enumerate(rows):
        y = top + index * row_h + 5
        size_mb = row["bytes"] / 1_000_000
        bar_w = (size_mb / max_val) * plot_w
        is_default = row["tile"] == summary["default_tile"]
        fill_tile = WLLIC if is_default else INK
        parts.append(_svg_text(left - 8, y + 12, row["tile"], anchor="end", size=12, fill=fill_tile, weight="600" if is_default else "400"))
        parts.append(f'<rect x="{left}" y="{y:.1f}" width="{bar_w:.1f}" height="16" fill="{WLLIC}"/>')
        label_x = left + bar_w + 6
        if summary["has_png"] and left + bar_w < png_x < label_x + 32:
            label_x = png_x + 6
        parts.append(_svg_text(label_x, y + 12, f"{size_mb:.3f}", size=11, fill=MUTED))
    parts.append(_svg_text(width / 2, height - 8, "Encoded file size (MB)", anchor="middle", size=12, fill=MUTED))
    parts.append(
        f'<text transform="translate(16 {top + row_h * len(rows) / 2:.1f}) rotate(-90)" text-anchor="middle" '
        f'font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="12" fill="{MUTED}">'
        "Tile width x height</text>"
    )
    return _svg_wrap(width, height, "".join(parts), "Total encoded file size by tile shape")


def splice_readme(markdown: str, path: Path | None = None) -> Path:
    target = path or README
    text = target.read_text(encoding="utf-8") if target.exists() else "# WLLIC\n"
    block = f"{MARK_START}\n{markdown.rstrip()}\n{MARK_END}"
    if MARK_START in text and MARK_END in text:
        before, rest = text.split(MARK_START, 1)
        _old, after = rest.split(MARK_END, 1)
        text = before.rstrip() + "\n\n" + block + after
    elif "\n## Citations" in text:
        before, after = text.split("\n## Citations", 1)
        text = before.rstrip() + "\n\n" + block + "\n\n## Citations" + after
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    if not text.endswith("\n"):
        text += "\n"
    target.write_text(text, encoding="utf-8")
    return target


def write_reports(results: dict, update_readme: bool = True) -> dict[str, Path]:
    ARTIFACTS.mkdir(exist_ok=True)
    paths = {
        "time_svg": ARTIFACTS / TIME_SVG,
        "size_svg": ARTIFACTS / SIZE_SVG,
        "wall_svg": ARTIFACTS / WALL_SVG,
        "size_tile_svg": ARTIFACTS / SIZE_TILE_SVG,
    }
    paths["time_svg"].write_text(render_time_svg(results), encoding="utf-8")
    paths["size_svg"].write_text(render_size_svg(results), encoding="utf-8")
    paths["wall_svg"].write_text(render_wall_svg(results), encoding="utf-8")
    paths["size_tile_svg"].write_text(render_size_by_tile_svg(results), encoding="utf-8")
    if update_readme:
        paths["readme"] = splice_readme(render_readme())
    return paths


def main() -> None:
    results = json.loads((ARTIFACTS / "results.json").read_text(encoding="utf-8"))
    paths = write_reports(results)
    for path in paths.values():
        print(path)


if __name__ == "__main__":
    main()
