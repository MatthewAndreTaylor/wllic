"""Cached codec instances and the public encode/decode calls."""

from __future__ import annotations

from wllic.codec import Codec

TILE_W = 16
TILE_H = 16

_codecs: dict[tuple[int, int, str], Codec] = {}


def _codec(tile_w: int, tile_h: int, device: str) -> Codec:
    key = (tile_w, tile_h, device)
    instance = _codecs.get(key)
    if instance is None:
        instance = Codec(tile_w, tile_h, device)
        _codecs[key] = instance
    return instance


def encode(
    pixels,
    tile_w: int = TILE_W,
    tile_h: int = TILE_H,
    device: str = "cuda:0",
) -> bytes:
    return _codec(tile_w, tile_h, device).encode(pixels)


def decode(
    data: bytes,
    tile_w: int = TILE_W,
    tile_h: int = TILE_H,
    device: str = "cuda:0",
):
    return _codec(tile_w, tile_h, device).decode(data)
