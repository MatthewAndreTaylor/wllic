"""Tile defaults and the decorators that validate and specialize tile size."""

from __future__ import annotations

import inspect
from functools import wraps

import warp as wp


def tile_kernel(fn):
    """Supply the row buffer length, and compile a unique Warp module."""

    def factory(tile_w: int, tile_h: int):
        kernel = fn(tile_w, tile_h, tile_w * 3)
        return wp.kernel(enable_backward=False, grid_stride=False, module=f"{fn.__name__}_{tile_w}x{tile_h}")(kernel)

    signature = inspect.signature(factory)
    wrapped = wraps(fn)(factory)
    wrapped.__signature__ = signature
    return wrapped
