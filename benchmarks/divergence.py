"""Profile warp divergence with Nsight Compute and write a chart.

    uv run python benchmarks/divergence.py

Needs an NVIDIA GPU and Nsight Compute (`ncu`). GPU performance counters
must be readable: enable them in NVIDIA Control Panel, or run this
command from an elevated prompt.

The chart reports average active threads per issued warp instruction,
out of 32, for 16x16 encode and decode against a 3x3 convolution
baseline. Inputs are the 1080p benchmark photos plus zeros, noise, and
checkerboard tiles.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import warp as wp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.images import HEIGHT, WIDTH, load_images, make_photo
from benchmarks.support import pillow_available
from wllic.codec import decode_kernel, encode_kernel, scratch_bytes, tile_grid
from wllic.runtime import TILE_H, TILE_W, encode, kernels

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
README = ROOT / "README.md"
RESULTS_JSON = ARTIFACTS / "divergence.json"
CHART_SVG = ARTIFACTS / "warp-divergence.svg"
NSIGHT_MARK_START = "<!-- nsight_benchmarks:start -->"
NSIGHT_MARK_END = "<!-- nsight_benchmarks:end -->"
DEVICE = "cuda:0"
WARP_SIZE = 32
WARMUP = 3
METRICS = [
    "gpu__time_duration.sum",
    "smsp__average_thread_inst_executed_per_inst_executed.ratio",
    "smsp__average_thread_inst_executed_per_inst_executed.pct",
    "smsp__average_thread_inst_executed_pred_on_per_inst_executed.ratio",
    "smsp__sass_average_branch_targets_threads_uniform.pct",
    "smsp__sass_branch_targets_threads_divergent.sum",
    "smsp__sass_branch_targets_threads_uniform.sum",
    "launch__registers_per_thread",
]
CONTROL_INPUTS = ("zeros", "noise", "checker")
PHOTO_INPUTS = ("night", "landscape", "forest", "portrait", "harbor", "moraine", "synthetic")
INPUT_LABELS = {
    "zeros": "zeros",
    "noise": "noise",
    "checker": "checkerboard",
    "night": "night",
    "landscape": "landscape",
    "forest": "forest",
    "portrait": "portrait",
    "harbor": "harbor",
    "moraine": "moraine",
    "synthetic": "synthetic",
}

INK = "#1f2328"
MUTED = "#656d76"
LINE = "#d0d7de"
BG = "#ffffff"
ENC = "#0969da"
DEC = "#656d76"
CONV = "#1a7f37"
FULL = "#1a7f37"

Pix = wp.array3d[wp.uint8]


def conv_kernel(m: int):
    radius = m // 2

    @wp.kernel(enable_backward=False)
    def conv(src: Pix, dst: Pix, weight: wp.array2d[wp.float32], h: int, w: int):
        y, x = wp.tid()
        for c in range(3):
            acc = float(0.0)
            for ky in range(m):
                yy = wp.clamp(y + ky - radius, 0, h - 1)
                for kx in range(m):
                    xx = wp.clamp(x + kx - radius, 0, w - 1)
                    acc += float(src[yy, xx, c]) * weight[ky, kx]
            dst[y, x, c] = wp.uint8(wp.clamp(acc, 0.0, 255.0))

    return conv


def gaussian_weights(m: int) -> np.ndarray:
    ax = np.arange(m) - m // 2
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx * xx + yy * yy) / (2.0 * (0.3 * ((m - 1) * 0.5 - 1) + 0.8) ** 2))
    return (kernel / kernel.sum()).astype(np.float32)


def checkerboard(tile_w: int, tile_h: int, noise: np.ndarray) -> np.ndarray:
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    tiles_x = (WIDTH + tile_w - 1) // tile_w
    tiles_y = (HEIGHT + tile_h - 1) // tile_h
    for tile in range(tiles_x * tiles_y):
        if tile % 2 == 0:
            continue
        x0 = (tile % tiles_x) * tile_w
        y0 = (tile // tiles_x) * tile_h
        tw = min(tile_w, WIDTH - x0)
        th = min(tile_h, HEIGHT - y0)
        image[y0 : y0 + th, x0 : x0 + tw] = noise[y0 : y0 + th, x0 : x0 + tw]
    return image


def input_names() -> list[str]:
    names = list(CONTROL_INPUTS)
    if pillow_available():
        names.extend(name for name in PHOTO_INPUTS if name != "synthetic")
    names.append("synthetic")
    return names


def build_inputs() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, size=(HEIGHT, WIDTH, 3), dtype=np.uint8)
    images = {
        "zeros": np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8),
        "noise": noise,
        "checker": checkerboard(TILE_W, TILE_H, noise),
        "synthetic": make_photo(HEIGHT, WIDTH),
    }
    if pillow_available():
        images.update(dict(load_images()))
    return images


def _ncu_exe(path: Path) -> Path:
    if path.suffix.lower() == ".exe":
        return path
    nested = sorted(path.parent.glob("target/*/ncu.exe"))
    if nested:
        return nested[-1]
    sibling = path.with_suffix(".exe")
    if sibling.exists():
        return sibling
    return path


def find_ncu() -> Path:
    for name in ("ncu.exe", "ncu"):
        found = shutil.which(name)
        if found:
            return _ncu_exe(Path(found))
    search_roots = []
    program_files = os.environ.get("ProgramFiles")
    if program_files:
        search_roots.append(Path(program_files) / "NVIDIA Corporation")
    search_roots.extend(
        [
            Path("/usr/local/cuda"),
            Path("/opt/nvidia/nsight-compute"),
            Path("/usr/local/NVIDIA-Nsight-Compute"),
        ]
    )
    candidates: list[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        candidates.extend(root.glob("Nsight Compute */target/*/ncu.exe"))
        candidates.extend(root.glob("Nsight Compute */ncu"))
        candidates.extend(root.glob("**/ncu.exe"))
        candidates.extend(root.glob("**/ncu"))
    files = [_ncu_exe(path) for path in candidates if path.is_file()]
    files = [path for path in files if path.is_file()]
    if not files:
        raise SystemExit("Nsight Compute ncu was not found on PATH or in the default install folders")
    files.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return files[0]


def ncu_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def ncu_text(ncu: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(ncu), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=ncu_env(),
    )


def counters_blocked(blob: str) -> bool:
    return "ERR_NVGPUCTRPERM" in blob


def require_counters(ncu: Path) -> bool:
    probe = ncu_text(ncu, ["--query-metrics", "--devices", "0"])
    blob = f"{probe.stdout}\n{probe.stderr}"
    if counters_blocked(blob):
        return False
    if probe.returncode != 0 and "Device" not in blob:
        raise SystemExit(f"ncu --query-metrics failed:\n{blob.strip()}")
    return True


def parse_number(value: str) -> float:
    text = value.strip().replace(",", "")
    if not text:
        return 0.0
    return float(text)


def parse_ncu_csv(text: str) -> list[dict]:
    lines = [line for line in text.splitlines() if line.strip()]
    start = next((i for i, line in enumerate(lines) if line.startswith('"ID"') or line.startswith("ID,")), None)
    if start is None:
        raise RuntimeError("ncu CSV output did not contain a header row")
    rows = list(csv.reader(lines[start:]))
    if len(rows) < 3:
        raise RuntimeError("ncu CSV output did not contain kernel rows")
    header = rows[0]
    data_rows = rows[2:]
    parsed = []
    for raw in data_rows:
        if len(raw) < len(header):
            continue
        record = dict(zip(header, raw))
        if not record.get("Kernel Name"):
            continue
        parsed.append(record)
    if not parsed:
        raise RuntimeError("ncu CSV output did not contain kernel rows")
    return parsed


def metric(record: dict, name: str) -> float:
    if name not in record:
        raise RuntimeError(f"ncu CSV is missing metric {name}")
    return parse_number(record[name])


def kernel_row(kind: str, input_name: str, record: dict) -> dict:
    active = metric(record, "smsp__average_thread_inst_executed_per_inst_executed.ratio")
    return {
        "kernel": kind,
        "input": input_name,
        "label": chart_label(kind, input_name),
        "kernel_name": record.get("Kernel Name", ""),
        "active_threads": active,
        "efficiency_pct": metric(record, "smsp__average_thread_inst_executed_per_inst_executed.pct"),
        "predicated_on": metric(record, "smsp__average_thread_inst_executed_pred_on_per_inst_executed.ratio"),
        "uniform_branch_pct": metric(record, "smsp__sass_average_branch_targets_threads_uniform.pct"),
        "divergent_branches": int(round(metric(record, "smsp__sass_branch_targets_threads_divergent.sum"))),
        "uniform_branches": int(round(metric(record, "smsp__sass_branch_targets_threads_uniform.sum"))),
        "registers": int(round(metric(record, "launch__registers_per_thread"))),
        "ncu_us": metric(record, "gpu__time_duration.sum"),
    }


def chart_label(kind: str, input_name: str) -> str:
    if kind == "conv3":
        return "3x3 convolution"
    action = "Encode" if kind.startswith("encode") else "Decode"
    return f"{action} {INPUT_LABELS.get(input_name, input_name)}"


def planned_cases(names: list[str]) -> list[tuple[str, str]]:
    cases = [("conv3", "moraine" if "moraine" in names else names[-1])]
    for name in names:
        cases.append(("encode16", name))
        cases.append(("decode16", name))
    return cases


def prepare_work(work: Path) -> list[str]:
    work.mkdir(parents=True, exist_ok=True)
    images = build_inputs()
    names = [name for name in input_names() if name in images]
    print("compiling kernels and writing decode inputs...", flush=True)
    tiny = np.zeros((32, 32, 3), np.uint8)
    encode(tiny, tile_w=TILE_W, tile_h=TILE_H, device=DEVICE)
    kernels(encode_kernel, TILE_W, TILE_H)
    kernels(decode_kernel, TILE_W, TILE_H)
    conv_kernel(3)
    for name in names:
        image = images[name]
        np.save(work / f"{name}.npy", image)
        blob = encode(image, tile_w=TILE_W, tile_h=TILE_H, device=DEVICE)
        (work / f"{name}.wlli").write_bytes(blob)
        print(f"  prepared {name}", flush=True)
    (work / "inputs.json").write_text(json.dumps(names), encoding="utf-8")
    return names


def load_work_image(work: Path, name: str) -> np.ndarray:
    path = work / f"{name}.npy"
    if not path.exists():
        raise SystemExit(f"missing prepared input {path}")
    return np.load(path)


def profile_main(work: Path) -> None:
    names = json.loads((work / "inputs.json").read_text(encoding="utf-8"))
    wp.init()
    encode_tiles = kernels(encode_kernel, TILE_W, TILE_H)
    decode_tiles = kernels(decode_kernel, TILE_W, TILE_H)
    scratch = scratch_bytes(TILE_W, TILE_H)
    tiles_x, _tiles_y, count = tile_grid(WIDTH, HEIGHT, TILE_W, TILE_H)
    conv = conv_kernel(3)
    conv_name = "moraine" if "moraine" in names else names[-1]
    conv_src = wp.array(load_work_image(work, conv_name), dtype=wp.uint8, device=DEVICE)
    conv_dst = wp.empty((HEIGHT, WIDTH, 3), dtype=wp.uint8, device=DEVICE)
    conv_w = wp.array(gaussian_weights(3), dtype=wp.float32, device=DEVICE)

    launches = []

    def launch_conv():
        wp.launch(
            conv,
            dim=(HEIGHT, WIDTH),
            inputs=[conv_src, conv_dst, conv_w, HEIGHT, WIDTH],
            device=DEVICE,
        )

    launches.append(("conv3", conv_name, launch_conv))

    for name in names:
        image = load_work_image(work, name)
        pix = wp.array(image, dtype=wp.uint8, device=DEVICE)
        scratch_buf = wp.empty(count * scratch, dtype=wp.uint8, device=DEVICE)
        lengths_buf = wp.empty(count, dtype=wp.int32, device=DEVICE)

        def launch_encode(
            pix=pix,
            scratch_buf=scratch_buf,
            lengths_buf=lengths_buf,
        ):
            wp.launch(
                encode_tiles,
                dim=count,
                inputs=[pix, WIDTH, HEIGHT, tiles_x, count, scratch_buf, lengths_buf],
                block_dim=128,
                device=DEVICE,
            )

        blob = (work / f"{name}.wlli").read_bytes()
        src = wp.array(np.frombuffer(blob, dtype=np.uint8).copy(), dtype=wp.uint8, device=DEVICE)
        out = wp.empty((HEIGHT, WIDTH, 3), dtype=wp.uint8, device=DEVICE)

        def launch_decode(src=src, out=out):
            wp.launch(
                decode_tiles,
                dim=count,
                inputs=[src, WIDTH, HEIGHT, tiles_x, count, out],
                block_dim=128,
                device=DEVICE,
            )

        launches.append(("encode16", name, launch_encode))
        launches.append(("decode16", name, launch_decode))

    print("warmup", flush=True)
    for _ in range(WARMUP):
        for _kind, _name, launch in launches:
            launch()
    wp.synchronize_device(DEVICE)

    for kind, name, launch in launches:
        print(f"measure {kind} {name}", flush=True)
        launch()
        wp.synchronize_device(DEVICE)
    print("done", flush=True)


def ncu_command(ncu: Path, work: Path, skip: int, count: int) -> list[str]:
    return [
        str(ncu),
        "--csv",
        "--page",
        "raw",
        "--metrics",
        ",".join(METRICS),
        "--launch-skip",
        str(skip),
        "--launch-count",
        str(count),
        "--kernel-name-base",
        "demangled",
        sys.executable,
        str(Path(__file__).resolve()),
        "--profile",
        "--work",
        str(work),
    ]


def run_ncu_elevated(command: list[str], csv_path: Path, log_path: Path) -> subprocess.CompletedProcess[str]:
    if os.name != "nt":
        raise SystemExit(
            "Nsight Compute cannot read GPU performance counters (ERR_NVGPUCTRPERM). "
            "Enable GPU performance counters for all users, or rerun this command as root."
        )
    script = csv_path.with_suffix(".cmd")
    quoted = " ".join(f'"{part}"' for part in command)
    user = os.environ.get("USERNAME", "")
    grant = ""
    if user:
        grant = (
            f'if exist "{csv_path}" icacls "{csv_path}" /grant "{user}:(R)" >nul\r\n'
            f'if exist "{log_path}" icacls "{log_path}" /grant "{user}:(R)" >nul\r\n'
        )
    script.write_text(
        "@echo off\r\n"
        f'{quoted} > "{csv_path}" 2> "{log_path}"\r\n'
        "set ERR=%ERRORLEVEL%\r\n"
        f"{grant}"
        "exit /b %ERR%\r\n",
        encoding="ascii",
    )
    print("GPU counters need an elevated Nsight Compute process; approve the prompt if Windows asks.", flush=True)
    elevate = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            (
                f"$p = Start-Process -FilePath '{script}' -Verb RunAs -Wait -PassThru; "
                "if ($p) { exit $p.ExitCode } else { exit 1 }"
            ),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    stdout = csv_path.read_text(encoding="utf-8", errors="replace") if csv_path.exists() else ""
    stderr = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else elevate.stderr
    return subprocess.CompletedProcess(command, elevate.returncode, stdout, stderr)


def run_ncu(ncu: Path, work: Path, csv_path: Path, elevate: bool) -> list[dict]:
    names = json.loads((work / "inputs.json").read_text(encoding="utf-8"))
    cases = planned_cases(names)
    skip = WARMUP * len(cases)
    command = ncu_command(ncu, work, skip, len(cases))
    print("running", " ".join(command), flush=True)
    log_path = csv_path.with_suffix(".log")
    if elevate:
        proc = run_ncu_elevated(command, csv_path, log_path)
    else:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=ncu_env(),
        )
        csv_path.write_text(proc.stdout, encoding="utf-8")
        log_path.write_text(proc.stderr, encoding="utf-8")
    blob = f"{proc.stdout}\n{proc.stderr}"
    if counters_blocked(blob):
        raise SystemExit(
            "Nsight Compute cannot read GPU performance counters (ERR_NVGPUCTRPERM). "
            "Enable GPU performance counters for all users, or rerun this command "
            "from an elevated prompt."
        )
    if proc.returncode != 0:
        raise SystemExit(f"ncu failed with exit {proc.returncode}:\n{proc.stderr.strip() or proc.stdout.strip()}")
    records = parse_ncu_csv(proc.stdout)
    if len(records) != len(cases):
        raise SystemExit(f"ncu returned {len(records)} kernels, expected {len(cases)}")
    rows = []
    for (kind, input_name), record in zip(cases, records):
        rows.append(kernel_row(kind, input_name, record))
        print(
            f"  {chart_label(kind, input_name):22} "
            f"{rows[-1]['active_threads']:.2f} / {WARP_SIZE}  "
            f"{rows[-1]['efficiency_pct']:.1f}%",
            flush=True,
        )
    return rows


def _svg_text(
    x: float,
    y: float,
    text: str,
    *,
    anchor: str = "start",
    size: int = 12,
    fill: str = INK,
    weight: str = "400",
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
        f'font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}">{html.escape(text)}</text>'
    )


def render_chart(results: dict) -> str:
    rows = results["rows"]
    conv = next(row for row in rows if row["kernel"] == "conv3")
    inputs = results["inputs"]
    by_key = {(row["kernel"], row["input"]): row for row in rows}
    categories = ["3x3 convolution"] + [INPUT_LABELS.get(name, name) for name in inputs]
    encode = [conv["active_threads"]] + [by_key[("encode16", name)]["active_threads"] for name in inputs]
    decode = [conv["active_threads"]] + [by_key[("decode16", name)]["active_threads"] for name in inputs]
    width, height = 1120, 460
    left, right, top, bottom = 72, 28, 88, 78
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_val = float(WARP_SIZE)
    group_w = plot_w / len(categories)
    bar_w = min(20, group_w * 0.30)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Active threads per issued warp instruction">',
        f'<rect width="{width}" height="{height}" fill="{BG}"/>',
        _svg_text(24, 28, "Active threads per issued warp instruction", size=16, weight="600"),
        f'<rect x="24.0" y="41.0" width="10" height="10" fill="{ENC}"/>',
        _svg_text(38, 50, "Encode 16x16", size=11, fill=MUTED),
        f'<rect x="138.0" y="41.0" width="10" height="10" fill="{DEC}"/>',
        _svg_text(152, 50, "Decode 16x16", size=11, fill=MUTED),
        f'<rect x="252.0" y="41.0" width="10" height="10" fill="{CONV}"/>',
        _svg_text(266, 50, "3x3 convolution", size=11, fill=MUTED),
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="{LINE}"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="{LINE}"/>',
    ]
    for tick in range(5):
        value = max_val * tick / 4
        y = top + plot_h - (value / max_val) * plot_h
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" '
            f'stroke="{LINE}" stroke-dasharray="3 4"/>'
        )
        parts.append(_svg_text(left - 8, y + 4, f"{value:.0f}", anchor="end", size=11, fill=MUTED))
    full_y = top
    parts.append(
        f'<line x1="{left}" y1="{full_y:.1f}" x2="{left + plot_w}" y2="{full_y:.1f}" '
        f'stroke="{FULL}" stroke-dasharray="4 3"/>'
    )
    parts.append(_svg_text(left + plot_w - 4, full_y + 14, "Full warp", anchor="end", size=11, fill=FULL))
    for index, name in enumerate(categories):
        cx = left + group_w * index + group_w / 2
        if index == 0:
            value = encode[index]
            bar_h = (value / max_val) * plot_h
            x = cx - bar_w / 2
            y = top + plot_h - bar_h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="{CONV}"/>')
            parts.append(_svg_text(cx, y - 8, f"{value:.2f}", anchor="middle", size=10, fill=MUTED))
        else:
            for offset, value, color in ((-bar_w - 3, encode[index], ENC), (3, decode[index], DEC)):
                bar_h = (min(value, max_val) / max_val) * plot_h
                x = cx + offset
                y = top + plot_h - bar_h
                parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="{color}"/>')
                parts.append(_svg_text(x + bar_w / 2, y - 8, f"{value:.2f}", anchor="middle", size=10, fill=MUTED))
        label_y = top + plot_h + 20
        if name == "3x3 convolution":
            parts.append(_svg_text(cx, label_y, "3x3", anchor="middle", size=11))
            parts.append(_svg_text(cx, label_y + 14, "convolution", anchor="middle", size=11))
        else:
            parts.append(_svg_text(cx, label_y, name, anchor="middle", size=11))
    parts.append(_svg_text(width / 2, height - 18, "Input", anchor="middle", size=12, fill=MUTED))
    parts.append(
        f'<text transform="translate(18 {top + plot_h / 2:.1f}) rotate(-90)" text-anchor="middle" '
        f'font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="12" fill="{MUTED}">'
        "Active threads per issued instruction</text>"
    )
    parts.append(
        _svg_text(
            width - 24,
            height - 18,
            "RTX 3090, Nsight Compute 2025.4.1",
            anchor="end",
            size=11,
            fill=MUTED,
        )
    )
    parts.append("</svg>\n")
    return "".join(parts)


def render_nsight_readme(image_prefix: str = "benchmarks/artifacts") -> str:
    return f"![Active threads per issued warp instruction]({image_prefix}/warp-divergence.svg)\n"


def splice_nsight_readme(markdown: str, path: Path | None = None) -> Path:
    target = path or README
    text = target.read_text(encoding="utf-8") if target.exists() else "# WLLIC\n"
    block = f"{NSIGHT_MARK_START}\n{markdown.rstrip()}\n{NSIGHT_MARK_END}"
    if NSIGHT_MARK_START in text and NSIGHT_MARK_END in text:
        before, rest = text.split(NSIGHT_MARK_START, 1)
        _old, after = rest.split(NSIGHT_MARK_END, 1)
        text = before.rstrip() + "\n\n" + block + after
    elif "\n## License" in text:
        before, after = text.split("\n## License", 1)
        text = before.rstrip() + "\n\n" + block + "\n\n## License" + after
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    if not text.endswith("\n"):
        text += "\n"
    target.write_text(text, encoding="utf-8")
    return target


def write_outputs(results: dict) -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    CHART_SVG.write_text(render_chart(results), encoding="utf-8")
    splice_nsight_readme(render_nsight_readme())
    print(f"wrote {RESULTS_JSON}", flush=True)
    print(f"wrote {CHART_SVG}", flush=True)
    print(f"wrote {README}", flush=True)


def ncu_version(ncu: Path) -> str:
    proc = ncu_text(ncu, ["--version"])
    for line in (proc.stdout + "\n" + proc.stderr).splitlines():
        if "Version" in line:
            return line.strip()
    return ncu.name


def collect() -> dict:
    if wp.get_cuda_device_count() < 1:
        raise SystemExit("warp divergence benchmark needs an NVIDIA GPU")
    gpu = wp.get_device(DEVICE)
    ncu = find_ncu()
    print(f"device {gpu.name}", flush=True)
    print(f"ncu {ncu}", flush=True)
    elevate = not require_counters(ncu)
    work = ARTIFACTS / "divergence-work"
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    names = prepare_work(work)
    csv_path = work / "ncu.csv"
    rows = run_ncu(ncu, work, csv_path, elevate)
    return {
        "device": gpu.name,
        "tool": ncu_version(ncu),
        "width": WIDTH,
        "height": HEIGHT,
        "tile": f"{TILE_W}x{TILE_H}",
        "warp_size": WARP_SIZE,
        "metric": "smsp__average_thread_inst_executed_per_inst_executed.ratio",
        "inputs": names,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark warp divergence with Nsight Compute")
    parser.add_argument("--profile", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--chart-only", action="store_true", help="rebuild the SVG from divergence.json")
    args = parser.parse_args()
    if args.profile:
        if args.work is None:
            raise SystemExit("--profile needs --work")
        profile_main(args.work)
        return
    if args.chart_only:
        results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        ARTIFACTS.mkdir(exist_ok=True)
        CHART_SVG.write_text(render_chart(results), encoding="utf-8")
        splice_nsight_readme(render_nsight_readme())
        print(f"wrote {CHART_SVG}", flush=True)
        print(f"wrote {README}", flush=True)
        return
    write_outputs(collect())


if __name__ == "__main__":
    main()
