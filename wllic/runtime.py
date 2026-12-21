"""Cached kernels, pinned pack buffer, and the public encode/decode calls."""

from __future__ import annotations

from wllic.codec import decode_kernel, decode_tiles, encode_kernel, encode_tiles
from wllic.tile import require_tile

TILE_W = 16
TILE_H = 16

_kernels: dict[tuple[str, int, int], object] = {}
_pinned = None

@require_tile
def kernels(fn, tile_w: int = TILE_W, tile_h: int = TILE_H):
    key = (fn.__name__, tile_w, tile_h)
    compiled = _kernels.get(key)
    if compiled is None:
        compiled = fn(tile_w, tile_h)
        _kernels[key] = compiled
    return compiled


@require_tile
def encode(
    pixels,
    tile_w: int = TILE_W,
    tile_h: int = TILE_H,
    device: str = "cuda:0",
) -> bytes:
    global _pinned
    kernel = kernels(encode_kernel, tile_w, tile_h)
    blob, _pinned = encode_tiles(pixels, tile_w, tile_h, kernel, device=device, pinned=_pinned)
    return blob


@require_tile
def decode(
    data: bytes,
    tile_w: int = TILE_W,
    tile_h: int = TILE_H,
    device: str = "cuda:0",
):
    kernel = kernels(decode_kernel, tile_w, tile_h)
    return decode_tiles(data, tile_w, tile_h, kernel, device=device)
