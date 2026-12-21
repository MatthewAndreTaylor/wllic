"""1080p benchmark images: six Wikimedia photos plus one synthetic photo."""

from __future__ import annotations

import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from benchmarks.support import pillow_available

ROOT = Path(__file__).resolve().parents[1] / ".bench-images"
UA = "wllic-bench/1.0 (local codec comparison)"
FILES = {
    "night": "Baku_city_at_night.jpg",
    "landscape": "Landscape_(01).jpg",
    "forest": "Poland_Common_Forest_Hd_Wallpaper_(30152045).jpeg",
    "portrait": "20211203 Park Seo-joon 박서준 Photoshoot for Marie Claire Korea (1).jpg",
    "harbor": "Porto_Alegre_-_Brazil_Landscape-Night.jpg",
    "moraine": "Moraine_Lake_17092005.jpg",
}
WIDTH = 1920
HEIGHT = 1080
RAW_BYTES = WIDTH * HEIGHT * 3


def make_photo(height: int, width: int, seed: int = 1) -> np.ndarray:
    """Smooth bilinear noise. Locally correlated, so runs and residuals both fire."""
    rng = np.random.default_rng(seed)
    cells = 24
    gh = max(2, height // cells)
    gw = max(2, width // cells)
    coarse = rng.random((gh, gw, 3), dtype=np.float32)
    ys = np.linspace(0, gh - 1, height, dtype=np.float32)
    xs = np.linspace(0, gw - 1, width, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, gh - 1)
    x1 = np.minimum(x0 + 1, gw - 1)
    fy = (ys - y0)[:, None, None]
    fx = (xs - x0)[None, :, None]
    top = coarse[y0][:, x0] * (1.0 - fx) + coarse[y0][:, x1] * fx
    bot = coarse[y1][:, x0] * (1.0 - fx) + coarse[y1][:, x1] * fx
    image = (top * (1.0 - fy) + bot * fy) * 255.0
    return np.ascontiguousarray(np.clip(image, 0, 255).astype(np.uint8))


def download(name: str) -> Path:
    ROOT.mkdir(exist_ok=True)
    path = ROOT / name.replace(" ", "_")
    if path.exists() and path.stat().st_size > 0:
        return path
    url = "https://commons.wikimedia.org/wiki/Special:FilePath/" + urllib.parse.quote(name)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    last_error = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=90) as response:
                path.write_bytes(response.read())
            return path
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            time.sleep(4 * (attempt + 1))
    raise RuntimeError(f"download failed for {name}: {last_error}")


def to_1080p(path: Path) -> np.ndarray:
    from PIL import Image

    image = Image.open(path).convert("RGB")
    width, height = image.size
    if width != WIDTH or height != HEIGHT:
        left = max(0, (width - WIDTH) // 2)
        top = max(0, (height - HEIGHT) // 2)
        image = image.crop((left, top, left + WIDTH, top + HEIGHT))
        if image.size != (WIDTH, HEIGHT):
            image = image.resize((WIDTH, HEIGHT), Image.Resampling.BICUBIC)
    return np.ascontiguousarray(np.asarray(image, dtype=np.uint8))


def load_images() -> list[tuple[str, np.ndarray]]:
    images = []
    if pillow_available():
        for label, name in FILES.items():
            print("fetch", label, flush=True)
            images.append((label, to_1080p(download(name))))
    else:
        print("pillow not installed; skipping Wikimedia JPEG photos", flush=True)
    images.append(("synthetic", make_photo(HEIGHT, WIDTH)))
    return images
