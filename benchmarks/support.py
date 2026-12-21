"""Timing helpers and the QOI / PNG reference codecs."""

from __future__ import annotations

import ctypes
import subprocess
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import warp as wp

QOI_DIR = Path(__file__).resolve().parents[1] / "third_party" / "qoi"
GPU_ITERS = 30
WALL_ITERS = 20


def median_ms(samples: list[float]) -> float:
    ordered = sorted(samples)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def time_gpu(start: wp.Event, end: wp.Event, launch, iters: int = GPU_ITERS) -> float:
    samples = []
    for _ in range(iters):
        wp.record_event(start)
        launch()
        wp.record_event(end)
        samples.append(wp.get_event_elapsed_time(start, end))
    return median_ms(samples)


def time_wall(fn, iters: int = WALL_ITERS, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return median_ms(samples)


def build_qoi_dll() -> Path:
    dll = QOI_DIR / "qoi_ref.dll"
    src = QOI_DIR / "qoi_ref.c"
    header = QOI_DIR / "qoi.h"
    if dll.exists() and dll.stat().st_mtime >= src.stat().st_mtime and dll.stat().st_mtime >= header.stat().st_mtime:
        return dll
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if not vswhere.exists():
        raise SystemExit("vswhere.exe not found; the reference QOI build needs Visual Studio C++")
    install = subprocess.check_output(
        [
            str(vswhere),
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ],
        text=True,
    ).strip()
    vcvars = Path(install) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    cmd = f'call "{vcvars}" && cl /nologo /O2 /LD /Fe:qoi_ref.dll qoi_ref.c'
    print("compiling reference qoi.h ...", flush=True)
    subprocess.check_call(cmd, cwd=QOI_DIR, shell=True)
    return dll


class ReferenceQoi:
    """phoboslab qoi.h, encode and decode, freed inside the DLL."""

    def __init__(self, dll: Path):
        self.lib = ctypes.CDLL(str(dll))
        self.lib.qoif_encode.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        self.lib.qoif_encode.restype = ctypes.c_void_p
        self.lib.qoif_decode.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        self.lib.qoif_decode.restype = ctypes.c_void_p
        self.lib.qoif_free.argtypes = [ctypes.c_void_p]
        self.lib.qoif_free.restype = None

    def encode(self, image: np.ndarray) -> bytes:
        image = np.ascontiguousarray(image)
        height, width, channels = image.shape
        out_len = ctypes.c_int()
        ptr = self.lib.qoif_encode(
            image.ctypes.data_as(ctypes.c_void_p),
            width,
            height,
            channels,
            0,
            ctypes.byref(out_len),
        )
        if not ptr:
            raise RuntimeError("qoi_encode failed")
        try:
            return ctypes.string_at(ptr, out_len.value)
        finally:
            self.lib.qoif_free(ptr)

    def decode(self, data: bytes) -> np.ndarray:
        width = ctypes.c_int()
        height = ctypes.c_int()
        channels = ctypes.c_int()
        colorspace = ctypes.c_int()
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        ptr = self.lib.qoif_decode(
            buf,
            len(data),
            ctypes.byref(width),
            ctypes.byref(height),
            ctypes.byref(channels),
            ctypes.byref(colorspace),
        )
        if not ptr:
            raise RuntimeError("qoi_decode failed")
        count = width.value * height.value * channels.value
        try:
            flat = np.ctypeslib.as_array(ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint8)), shape=(count,)).copy()
        finally:
            self.lib.qoif_free(ptr)
        return flat.reshape(height.value, width.value, channels.value)


def pillow_available() -> bool:
    try:
        import PIL  # noqa: F401
    except ImportError:
        return False
    return True


def _pil_image():
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("PNG benchmarks need Pillow: pip install 'wllic[pillow]'") from exc
    return Image


def encode_png(image: np.ndarray) -> bytes:
    Image = _pil_image()
    buffer = BytesIO()
    Image.fromarray(np.ascontiguousarray(image)).save(buffer, format="PNG")
    return buffer.getvalue()


def decode_png(data: bytes) -> np.ndarray:
    Image = _pil_image()
    with Image.open(BytesIO(data)) as handle:
        return np.asarray(handle.convert("RGB"), dtype=np.uint8)
