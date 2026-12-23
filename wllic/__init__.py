"""WLLIC: Warp lossless image coding."""

from wllic.codec import Codec
from wllic.runtime import decode, encode
from wllic.runtime import TILE_H, TILE_W

__all__ = [
    "TILE_H",
    "TILE_W",
    "Codec",
    "decode",
    "encode",
]
