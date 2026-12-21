"""Write the benchmark canvas from results.json."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
CANVAS_NAME = "dashboard.canvas.tsx"


def _median(values: list[float]) -> float:
    return float(statistics.median(values))


def _js(value) -> str:
    return json.dumps(value, ensure_ascii=True)


def _shape_rows(results: dict) -> list[dict]:
    rows = []
    for tile in results["shapes"]:
        group = [row for row in results["tiles"] if row["tile"] == tile]
        rows.append(
            {
                "tile": tile,
                "tiles": int(group[0]["tiles"]),
                "kenc": _median([row["kenc"] for row in group]),
                "kcmp": _median([row["kcmp"] for row in group]),
                "kdec": _median([row["kdec"] for row in group]),
                "ksum": _median([row["ksum"] for row in group]),
                "wenc": _median([row["wenc"] for row in group]),
                "wdec": _median([row["wdec"] for row in group]),
                "wall": _median([row["wall"] for row in group]),
                "bpp": _median([row["bpp"] for row in group]),
                "bytes": int(round(_median([row["bytes"] for row in group]))),
            }
        )
    return rows


def _image_sizes(results: dict) -> list[dict]:
    png = {row["image"]: row for row in results["png"]}
    qoi = {row["image"]: row for row in results["qoi"]}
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
                "codec": by_tile[results["default_tile"]]["bytes"],
                "codecEnc": by_tile[results["default_tile"]]["wenc"],
                "codecDec": by_tile[results["default_tile"]]["wdec"],
                "rice816": by_tile["8x16"]["bytes"],
                "rice3216": by_tile["32x16"]["bytes"],
                "rice88": by_tile["8x8"]["bytes"],
            }
        )
    return rows


def _image_blurb(results: dict) -> str:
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
        return f"{count} 1920×1080 {noun}"
    return f"{count} 1920×1080 {noun}: " + " plus ".join(parts)


def render(results: dict) -> str:
    shapes = _shape_rows(results)
    images = _image_sizes(results)
    has_png = bool(results["png"])
    n_images = len(images)
    png_median = int(round(_median([row["png"] for row in images]))) if has_png else 0
    qoi_median = int(round(_median([row["qoi"] for row in images])))
    codec_median = int(round(_median([row["codec"] for row in images])))
    png_enc = _median([row["pngEnc"] for row in images]) if has_png else 0.0
    png_dec = _median([row["pngDec"] for row in images]) if has_png else 0.0
    qoi_enc = _median([row["qoiEnc"] for row in images])
    qoi_dec = _median([row["qoiDec"] for row in images])
    codec_enc = _median([row["codecEnc"] for row in images])
    codec_dec = _median([row["codecDec"] for row in images])
    by_wall = sorted(shapes, key=lambda row: row["wall"])
    fastest = by_wall[0]
    fastest_kernel = min(shapes, key=lambda row: row["ksum"])
    default = next(row for row in shapes if row["tile"] == results["default_tile"])
    beats_png = sum(1 for row in images if row["codec"] < row["png"]) if has_png else 0
    beats_qoi = sum(1 for row in images if row["codec"] < row["qoi"])
    speedup = default["wall"] / fastest["wall"] if fastest["wall"] else 0.0
    device = results["device"]
    raw_bytes = results["raw_bytes"]
    image_blurb = _image_blurb(results)
    png_note = " PNG is Pillow with the default compress_level 6." if has_png else ""
    versus_title = "Codec versus PNG and QOI" if has_png else "Codec versus QOI"
    versus_blurb = (
        "Default 32x16 WLLIC against Pillow PNG and reference QOI."
        if has_png
        else "Default 32x16 WLLIC against reference QOI."
    )
    png_size_stats = (
        f"""          <Stat value={{`${{(PNG_MEDIAN / 1_000_000).toFixed(3)}} MB`}} label="Median PNG size" />
"""
        if has_png
        else ""
    )
    png_ratio_stat = (
        f"""          <Stat value={{`${{({codec_median} / PNG_MEDIAN).toFixed(2)}}×`}} label="32x16 size versus PNG" />
"""
        if has_png
        else ""
    )
    png_time_stat = (
        f"""          <Stat value={{`${{fmt({png_enc}, 1)}} / ${{fmt({png_dec}, 1)}} ms`}} label="PNG encode / decode" />
          <Stat value="{beats_png} of {n_images}" label="Images where 32x16 beats PNG on size" />
"""
        if has_png
        else ""
    )
    time_categories = '["WLLIC 32x16", "QOI", "PNG"]' if has_png else '["WLLIC 32x16", "QOI"]'
    encode_series = (
        f"[{codec_enc:.6f}, {qoi_enc:.6f}, {png_enc:.6f}]"
        if has_png
        else f"[{codec_enc:.6f}, {qoi_enc:.6f}]"
    )
    decode_series = (
        f"[{codec_dec:.6f}, {qoi_dec:.6f}, {png_dec:.6f}]"
        if has_png
        else f"[{codec_dec:.6f}, {qoi_dec:.6f}]"
    )
    png_size_series = (
        """            { name: "PNG", data: IMAGE_SIZES.map((row) => Number((row.png / 1_000_000).toFixed(3))), tone: "warning" },
"""
        if has_png
        else ""
    )
    if has_png:
        table_headers = '["Image", "WLLIC 32x16", "PNG", "QOI", "WLLIC / PNG", "WLLIC / QOI", "WLLIC enc", "PNG enc", "QOI enc", "WLLIC dec", "PNG dec", "QOI dec"]'
        table_align = '["left", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right"]'
        table_rows = """IMAGE_SIZES.map((row) => [
            row.image,
            `${row.codec.toLocaleString()} B`,
            `${row.png.toLocaleString()} B`,
            `${row.qoi.toLocaleString()} B`,
            `${(row.codec / row.png).toFixed(3)}×`,
            `${(row.codec / row.qoi).toFixed(3)}×`,
            `${fmt(row.codecEnc)} ms`,
            `${fmt(row.pngEnc, 1)} ms`,
            `${fmt(row.qoiEnc, 1)} ms`,
            `${fmt(row.codecDec)} ms`,
            `${fmt(row.pngDec, 1)} ms`,
            `${fmt(row.qoiDec, 1)} ms`,
          ])"""
    else:
        table_headers = '["Image", "WLLIC 32x16", "QOI", "WLLIC / QOI", "WLLIC enc", "QOI enc", "WLLIC dec", "QOI dec"]'
        table_align = '["left", "right", "right", "right", "right", "right", "right", "right"]'
        table_rows = """IMAGE_SIZES.map((row) => [
            row.image,
            `${row.codec.toLocaleString()} B`,
            `${row.qoi.toLocaleString()} B`,
            `${(row.codec / row.qoi).toFixed(3)}×`,
            `${fmt(row.codecEnc)} ms`,
            `${fmt(row.qoiEnc, 1)} ms`,
            `${fmt(row.codecDec)} ms`,
            `${fmt(row.qoiDec, 1)} ms`,
          ])"""
    png_reference = (
        """            { value: PNG_MEDIAN / 1_000_000, label: "PNG median", tone: "warning" },
"""
        if has_png
        else ""
    )
    size_note = (
        "Dashed lines are the median Pillow PNG and reference QOI sizes for the same images."
        if has_png
        else "The dashed line is the median reference QOI size for the same images."
    )
    vs_png_header = '\n            "vs PNG",' if has_png else ""
    vs_png_cell = '\n            `${(row.bytes / PNG_MEDIAN).toFixed(3)}×`,' if has_png else ""
    vs_note = (
        "vs PNG and vs QOI divide that median size by the matching reference median."
        if has_png
        else "vs QOI divides that median size by the matching reference median."
    )
    shape_align = (
        '["left", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right"]'
        if has_png
        else '["left", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right"]'
    )

    return f"""import {{
  BarChart,
  Callout,
  Grid,
  H1,
  H2,
  H3,
  Row,
  Stack,
  Stat,
  Table,
  Text,
}} from "cursor/canvas";

type ShapeRow = {{
  tile: string;
  tiles: number;
  kenc: number;
  kcmp: number;
  kdec: number;
  ksum: number;
  wenc: number;
  wdec: number;
  wall: number;
  bpp: number;
  bytes: number;
}};

const SHAPES: ShapeRow[] = {_js(shapes)};

const PNG_MEDIAN = {png_median};
const QOI_MEDIAN = {qoi_median};
const RAW_BYTES = {raw_bytes};

type ImageSizeRow = {{
  image: string;
  png: number;
  qoi: number;
  pngEnc: number;
  pngDec: number;
  qoiEnc: number;
  qoiDec: number;
  codec: number;
  codecEnc: number;
  codecDec: number;
  rice816: number;
  rice3216: number;
  rice88: number;
}};

const IMAGE_SIZES: ImageSizeRow[] = {_js(images)};

const BY_WALL = [...SHAPES].sort((a, b) => a.wall - b.wall);
const CATEGORIES = BY_WALL.map((row) => row.tile);

function fmt(value: number, digits = 3): string {{
  return value.toFixed(digits);
}}

function rowTone(tile: string): "success" | "info" | undefined {{
  if (tile === {json.dumps(fastest["tile"])} || tile === {json.dumps(fastest_kernel["tile"])}) return "success";
  if (tile === {json.dumps(results["default_tile"])}) return "info";
  return undefined;
}}

export default function WllicBenchmark() {{
  return (
    <Stack gap={{24}}>
      <Stack gap={{8}}>
        <H1>WLLIC tile shapes on 1080p</H1>
        <Text tone="secondary">
          Median over {image_blurb}. {device}, Warp kernels timed with CUDA events over
          {results["gpu_iters"]} iterations after warmup. Wall times are host
          encode/decode over {results["wall_iters"]} iterations, including copies
          and packing.{png_note} QOI is
          the reference qoi.h encoder compiled with /O2.
        </Text>
      </Stack>

      <Row gap={{24}} wrap>
        <Stat value={json.dumps(fastest["tile"])} label={{`Fastest wall clock, ${{fmt({fastest["wall"]})}} ms`}} tone="success" />
        <Stat value={json.dumps(fastest_kernel["tile"])} label={{`Fastest kernels, ${{fmt({fastest_kernel["ksum"]})}} ms`}} tone="success" />
        <Stat value={json.dumps(results["default_tile"])} label={{`Default tile, ${{fmt({default["wall"]})}} ms`}} />
        <Stat value={{`${{fmt({speedup}, 2)}}×`}} label={json.dumps(f"{fastest['tile']} vs {results['default_tile']} wall speedup")} />
      </Row>

      <Callout tone="info" title="Default stays 32x16">
        Encode and decode take tile_w and tile_h. The 10-byte header does not
        store tile size, so decode must use the same shape. Default is 32x16.
        Smaller tiles are faster and larger.
      </Callout>

      <Stack gap={{8}}>
        <H2>{versus_title}</H2>
        <Text tone="secondary">
          {versus_blurb} Uncompressed
          1920×1080 RGB is {{RAW_BYTES.toLocaleString()}} bytes. Times are median
          end-to-end wall clocks.
        </Text>
        <Row gap={{24}} wrap>
{png_size_stats}          <Stat value={{`${{(QOI_MEDIAN / 1_000_000).toFixed(3)}} MB`}} label="Median QOI size" />
          <Stat value={{`${{({codec_median} / 1_000_000).toFixed(3)}} MB`}} label="Median 32x16 WLLIC" tone="success" />
{png_ratio_stat}          <Stat value={{`${{({codec_median} / QOI_MEDIAN).toFixed(2)}}×`}} label="32x16 size versus QOI" />
        </Row>
        <Row gap={{24}} wrap>
          <Stat value={{`${{fmt({codec_enc})}} / ${{fmt({codec_dec})}} ms`}} label="WLLIC 32x16 encode / decode" tone="success" />
          <Stat value={{`${{fmt({qoi_enc}, 1)}} / ${{fmt({qoi_dec}, 1)}} ms`}} label="QOI encode / decode" />
{png_time_stat}          <Stat value="{beats_qoi} of {n_images}" label="Images where 32x16 beats QOI on size" />
        </Row>
        <H3>Median encode and decode time</H3>
        <BarChart
          categories={{{time_categories}}}
          series={{[
            {{ name: "Encode", data: {encode_series}, tone: "info" }},
            {{ name: "Decode", data: {decode_series}, tone: "neutral" }},
          ]}}
          height={{280}}
          valueSuffix=" ms"
        />
        <Text size="small" tone="tertiary">
          Horizontal axis: codec. Vertical axis: median wall-clock time (ms).
          Source: same {n_images}-image 1080p sweep, {results["wall_iters"]} iterations.
        </Text>
        <H3>Encoded file size by image</H3>
        <BarChart
          categories={{IMAGE_SIZES.map((row) => row.image)}}
          series={{[
{png_size_series}            {{ name: "QOI", data: IMAGE_SIZES.map((row) => Number((row.qoi / 1_000_000).toFixed(3))), tone: "neutral" }},
            {{ name: "WLLIC 8x16", data: IMAGE_SIZES.map((row) => Number((row.rice816 / 1_000_000).toFixed(3))), tone: "info" }},
            {{ name: "WLLIC 32x16", data: IMAGE_SIZES.map((row) => Number((row.rice3216 / 1_000_000).toFixed(3))), tone: "success" }},
          ]}}
          height={{320}}
          valueSuffix=" MB"
        />
        <Text size="small" tone="tertiary">
          Horizontal axis: image. Vertical axis: encoded file size (MB, 1 MB =
          1,000,000 bytes). Source: same 1920×1080 set.
        </Text>
        <Table
          headers={{{table_headers}}}
          columnAlign={{{table_align}}}
          striped
          rows={{{table_rows}}}
        />
        <Text size="small" tone="tertiary">
          Size ratios below 1 mean WLLIC is smaller. Times are end-to-end
          milliseconds for that image.
        </Text>
      </Stack>

      <Stack gap={{8}}>
        <H2>End-to-end wall time</H2>
        <H3>Encode plus decode, milliseconds</H3>
        <BarChart
          categories={{CATEGORIES}}
          series={{[
            {{ name: "Encode wall", data: BY_WALL.map((row) => row.wenc), tone: "info" }},
            {{ name: "Decode wall", data: BY_WALL.map((row) => row.wdec), tone: "neutral" }},
          ]}}
          stacked
          horizontal
          height={{420}}
          valueSuffix=" ms"
        />
        <Text size="small" tone="tertiary">
          Horizontal axis: wall-clock time (ms). Vertical axis: tile width ×
          height. Source: {device}, {results["wall_iters"]} wall iterations per image.
        </Text>
      </Stack>

      <Grid columns={{2}} gap={{20}}>
        <Stack gap={{8}}>
          <H2>GPU kernel time</H2>
          <H3>Encode, compact, and decode kernels</H3>
          <BarChart
            categories={{CATEGORIES}}
            series={{[
              {{ name: "Encode kernel", data: BY_WALL.map((row) => row.kenc), tone: "info" }},
              {{ name: "Compact kernel", data: BY_WALL.map((row) => row.kcmp), tone: "warning" }},
              {{ name: "Decode kernel", data: BY_WALL.map((row) => row.kdec), tone: "neutral" }},
            ]}}
            stacked
            horizontal
            height={{420}}
            valueSuffix=" ms"
          />
          <Text size="small" tone="tertiary">
            Horizontal axis: kernel time (ms). Vertical axis: tile shape.
            Compact cost grows with tile count.
          </Text>
        </Stack>
        <Stack gap={{8}}>
          <H2>Compressed size</H2>
          <H3>Median bytes per pixel</H3>
          <BarChart
            categories={{CATEGORIES}}
            series={{[{{ name: "Bytes per pixel", data: BY_WALL.map((row) => row.bpp), tone: "info" }}]}}
            horizontal
            height={{420}}
            valueSuffix=" B/px"
            showValues
          />
          <Text size="small" tone="tertiary">
            Horizontal axis: compressed size (bytes per pixel). Vertical axis:
            tile shape. Larger tiles keep more spatial context, so they
            compress better.
          </Text>
        </Stack>
      </Grid>

      <Stack gap={{8}}>
        <H2>Total encoded file size</H2>
        <H3>Median encoded bytes for one 1920×1080 image</H3>
        <BarChart
          categories={{CATEGORIES}}
          series={{[
            {{
              name: "Encoded file size",
              data: BY_WALL.map((row) => Number((row.bytes / 1_000_000).toFixed(3))),
              tone: "info",
            }},
          ]}}
          horizontal
          height={{420}}
          valueSuffix=" MB"
          showValues
          beginAtZero={{false}}
          referenceLines={{[
{png_reference}            {{ value: QOI_MEDIAN / 1_000_000, label: "QOI median", tone: "neutral" }},
          ]}}
        />
        <Text size="small" tone="tertiary">
          Horizontal axis: encoded file size (MB, 1 MB = 1,000,000 bytes).
          Vertical axis: tile shape. Size includes the 10-byte header, tile
          offset table, and Rice payload. {size_note} Axis starts above
          zero so the cluster stays readable.
        </Text>
      </Stack>

      <Stack gap={{8}}>
        <H2>Median results by tile shape</H2>
        <Text tone="secondary">
          Sorted by combined wall time. Green marks the fastest wall or kernel
          shape. Blue marks the current 32x16 default.
        </Text>
        <Table
          headers={{[
            "Tile",
            "Tiles",
            "Kernel encode",
            "Kernel decode",
            "Kernel total",
            "Wall encode",
            "Wall decode",
            "Wall total",
            "Encoded size",{vs_png_header}
            "vs QOI",
            "B/px",
          ]}}
          columnAlign={{{shape_align}}}
          rowTone={{BY_WALL.map((row) => rowTone(row.tile))}}
          striped
          rows={{BY_WALL.map((row) => [
            row.tile,
            row.tiles.toLocaleString(),
            `${{fmt(row.kenc)}} ms`,
            `${{fmt(row.kdec)}} ms`,
            `${{fmt(row.ksum)}} ms`,
            `${{fmt(row.wenc)}} ms`,
            `${{fmt(row.wdec)}} ms`,
            `${{fmt(row.wall)}} ms`,
            `${{row.bytes.toLocaleString()}} B`,{vs_png_cell}
            `${{(row.bytes / QOI_MEDIAN).toFixed(3)}}×`,
            fmt(row.bpp),
          ])}}
        />
        <Text size="small" tone="tertiary">
          Kernel total includes compact. Wall total is the median of per-image
          encode wall plus decode wall. Encoded size is the median complete
          file, including header and offset table. {vs_note} Tiles are for a
          1920×1080 frame, including partial edge tiles.
        </Text>
      </Stack>
    </Stack>
  );
}}
"""


def _cursor_canvas_path() -> Path | None:
    projects = Path.home() / ".cursor" / "projects"
    if not projects.exists():
        return None
    for name in ("c-Code-wllic", "C-Code-wllic"):
        folder = projects / name / "canvases"
        if folder.exists():
            return folder / "wllic-benchmark.canvas.tsx"
    folder = projects / "c-Code-wllic" / "canvases"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "wllic-benchmark.canvas.tsx"


def write_dashboard(results: dict, path: Path | None = None) -> Path:
    ARTIFACTS.mkdir(exist_ok=True)
    target = path or (ARTIFACTS / CANVAS_NAME)
    text = render(results)
    target.write_text(text, encoding="utf-8")
    cursor_path = _cursor_canvas_path()
    if cursor_path is not None:
        cursor_path.write_text(text, encoding="utf-8")
    return target


def main() -> None:
    results = json.loads((ARTIFACTS / "results.json").read_text(encoding="utf-8"))
    print(write_dashboard(results))


if __name__ == "__main__":
    main()
