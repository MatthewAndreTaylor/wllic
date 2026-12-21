"""Tile defaults and the decorators that validate and specialize tile size."""

from __future__ import annotations

import inspect
from functools import wraps

import warp as wp


def require_tile(fn):
    """Coerce tile_w and tile_h to ints and reject non-positive sizes."""
    signature = inspect.signature(fn)

    @wraps(fn)
    def wrapped(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        tile_w = int(bound.arguments["tile_w"])
        tile_h = int(bound.arguments["tile_h"])
        if tile_w < 1 or tile_h < 1:
            raise ValueError("tile width and height must be positive")
        bound.arguments["tile_w"] = tile_w
        bound.arguments["tile_h"] = tile_h
        return fn(*bound.args, **bound.kwargs)

    return wrapped


def tile_kernel(fn):
    """Validate tile size, supply the row buffer length, and compile a unique Warp module."""

    @require_tile
    def factory(tile_w: int, tile_h: int):
        kernel = fn(tile_w, tile_h, tile_w * 3)
        return wp.kernel(enable_backward=False, grid_stride=False, module=f"{fn.__name__}_{tile_w}x{tile_h}")(kernel)

    signature = inspect.signature(factory)
    wrapped = wraps(fn)(factory)
    wrapped.__signature__ = signature
    return wrapped
