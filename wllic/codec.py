"""WLLIC Rice based codec. GPU only.

One thread owns one tile. The tile predicts green, red-green, and
blue-green with the JPEG-LS gradient, writes a gamma run for exact
hits, and Rice-codes every other residual. Neighboring tiles share
nothing. encode_kernel and decode_kernel compile a specialized kernel
for one tile size so the local row buffer has a compile-time length.
Decode must use the same tile size that encode used because the
12-byte header does not store it.
"""

from __future__ import annotations

import struct

import numpy as np
import warp as wp

from wllic.tile import require_tile, tile_kernel

MAGIC = b"wlli"
HEADER = 12
Arr = wp.array[wp.uint8]
Pix = wp.array3d[wp.uint8]


def scratch_bytes(tile_w: int, tile_h: int) -> int:
    return tile_w * tile_h * 8


def tile_grid(width: int, height: int, tile_w: int, tile_h: int) -> tuple[int, int, int]:
    tx = (width + tile_w - 1) // tile_w
    ty = (height + tile_h - 1) // tile_h
    return tx, ty, tx * ty


@wp.struct
class Bits:
    pos: int
    acc: int
    n: int
    bit: int
    value: int


@wp.struct
class Rice:
    k: int
    tot: int
    cnt: int


@wp.func
def predict(hl: int, hu: int, left: int, up: int, diag: int) -> int:
    if hl == 0 and hu == 0:
        return 0
    if hl == 0:
        return up
    if hu == 0:
        return left
    if diag >= left and diag >= up:
        return wp.min(left, up)
    if diag <= left and diag <= up:
        return wp.max(left, up)
    return left + up - diag


@wp.func
def zigzag(v: int) -> int:
    # Arithmetic >> 31 copies the 32-bit sign into every bit for the zigzag xor.
    return (v << 1) ^ (v >> 31)


@wp.func
def unzigzag(mapped: int) -> int:
    return (mapped >> 1) ^ -(mapped & 1)


@wp.func
def put_bits(dst: Arr, b: Bits, value: int, count: int) -> Bits:
    if count > 0:
        b.acc = b.acc | ((value & ((1 << count) - 1)) << b.n)
        b.n += count
        while b.n >= 8:
            dst[b.pos] = wp.uint8(b.acc & 255)
            b.pos += 1
            b.acc = b.acc >> 8
            b.n -= 8
    return b


@wp.func
def pull_bit(src: Arr, b: Bits) -> Bits:
    if b.n == 0:
        b.acc = int(src[b.pos])
        b.pos += 1
        b.n = 8
    b.bit = b.acc & 1
    b.acc = b.acc >> 1
    b.n -= 1
    return b


@wp.func
def pull_bits(src: Arr, b: Bits, count: int) -> Bits:
    while b.n < count:
        b.acc = b.acc | (int(src[b.pos]) << b.n)
        b.pos += 1
        b.n += 8
    b.value = b.acc & ((1 << count) - 1)
    b.acc = b.acc >> count
    b.n -= count
    return b


@wp.func
def put_gamma(dst: Arr, b: Bits, length: int) -> Bits:
    zeros = int(0)
    probe = length
    while probe > 1:
        probe = probe >> 1
        zeros += 1
    rev = int(0)
    width = zeros + 1
    for _ in range(width):
        rev = (rev << 1) | (length & 1)
        length = length >> 1
    if zeros > 0:
        b = put_bits(dst, b, 0, zeros)
    return put_bits(dst, b, rev, width)


@wp.func
def adapt(rice: Rice, mapped: int) -> Rice:
    rice.tot += mapped
    rice.cnt += 1
    # Halve the running total after 32 residuals so k tracks the mean without overflow.
    if rice.cnt >= 32:
        rice.tot = wp.max(rice.tot >> 1, 1)
        rice.cnt = rice.cnt >> 1
    while rice.k > 0 and rice.tot < (rice.cnt << rice.k):
        rice.k -= 1
    # Cap k at 8 so the Rice remainder fits in one byte.
    while rice.k < 8 and rice.tot >= (rice.cnt << (rice.k + 1)):
        rice.k += 1
    return rice


@wp.func
def put_rice(dst: Arr, b: Bits, rice: Rice, v: int) -> Bits:
    mapped = zigzag(v)
    quotient = mapped >> rice.k
    # Unary Rice for quotients 0..7; 8 ones plus a 12-bit mapped residual for the rest.
    if quotient < 8:
        b = put_bits(dst, b, (1 << quotient) - 1, quotient + 1)
        if rice.k > 0:
            b = put_bits(dst, b, mapped, rice.k)
    else:
        b = put_bits(dst, b, 255, 9)
        b = put_bits(dst, b, mapped, 12)
    return b


@wp.func
def read_gamma(src: Arr, b: Bits) -> Bits:
    zeros = int(0)
    b = pull_bit(src, b)
    bit = int(b.bit)
    # Stop after 16 leading zeros so a bad stream cannot loop.
    # k zeros encode runs in [2^k, 2^{k+1}-1], so 16 covers up to 131071 pixels.
    while bit == 0 and zeros < 16:
        zeros = zeros + 1
        b = pull_bit(src, b)
        bit = int(b.bit)
    value = int(1)
    for _ in range(zeros):
        b = pull_bit(src, b)
        value = (value << 1) | int(b.bit)
    b.value = value
    return b


@wp.func
def read_rice(src: Arr, b: Bits, rice: Rice) -> Bits:
    quotient = int(0)
    b = pull_bit(src, b)
    bit = int(b.bit)
    while quotient < 8 and bit == 1:
        quotient = quotient + 1
        if quotient < 8:
            b = pull_bit(src, b)
            bit = int(b.bit)
    mapped = int(0)
    if quotient < 8:
        mapped = quotient << rice.k
        if rice.k > 0:
            b = pull_bits(src, b, rice.k)
            mapped = mapped | b.value
    else:
        b = pull_bit(src, b)
        b = pull_bits(src, b, 12)
        mapped = b.value
    b.value = mapped
    return b


@wp.func
def load_u32(data: Arr, at: int) -> int:
    return (int(data[at]) << 24) | (int(data[at + 1]) << 16) | (int(data[at + 2]) << 8) | int(data[at + 3])


@wp.struct
class Cursor:
    bits: Bits
    rice_g: Rice
    rice_rg: Rice
    rice_bg: Rice
    remaining: int
    left_g: int
    left_rg: int
    left_bg: int
    diag_g: int
    diag_rg: int
    diag_bg: int


@tile_kernel
def encode_kernel(tile_w: int, tile_h: int, row_len: int):
    scratch = scratch_bytes(tile_w, tile_h)

    def encode_tiles(
        pix: Pix,
        w: int,
        h: int,
        tx: int,
        n: int,
        scratch_buf: Arr,
        lengths: wp.array[wp.int32],
    ):
        row = wp.zeros(shape=row_len, dtype=wp.int32)
        tile = wp.tid()
        if tile < n:
            x0 = (tile % tx) * tile_w
            y0 = (tile // tx) * tile_h
            tw = wp.min(tile_w, w - x0)
            th = wp.min(tile_h, h - y0)
            bits = Bits()
            bits.pos = tile * scratch
            rice_g = Rice(k=0, tot=1, cnt=1)
            rice_rg = Rice(k=0, tot=1, cnt=1)
            rice_bg = Rice(k=0, tot=1, cnt=1)
            run = int(0)
            for ly in range(tile_h):
                if ly < th:
                    left_g = int(0)
                    left_rg = int(0)
                    left_bg = int(0)
                    diag_g = int(0)
                    diag_rg = int(0)
                    diag_bg = int(0)
                    for lx in range(tile_w):
                        if lx < tw:
                            y = y0 + ly
                            x = x0 + lx
                            g = int(pix[y, x, 1])
                            rg = int(pix[y, x, 0]) - g
                            bg = int(pix[y, x, 2]) - g
                            up_g = row[lx]
                            up_rg = row[tile_w + lx]
                            up_bg = row[tile_w * 2 + lx]
                            hl = int(lx > 0)
                            hu = int(ly > 0)
                            res_g = g - predict(hl, hu, left_g, up_g, diag_g)
                            res_rg = rg - predict(hl, hu, left_rg, up_rg, diag_rg)
                            res_bg = bg - predict(hl, hu, left_bg, up_bg, diag_bg)
                            if res_g == 0 and res_rg == 0 and res_bg == 0:
                                run = run + 1
                            else:
                                if run > 0:
                                    bits = put_gamma(scratch_buf, put_bits(scratch_buf, bits, 0, 1), run)
                                    run = 0
                                bits = put_bits(scratch_buf, bits, 1, 1)
                                bits = put_rice(scratch_buf, bits, rice_g, res_g)
                                rice_g = adapt(rice_g, zigzag(res_g))
                                bits = put_rice(scratch_buf, bits, rice_rg, res_rg)
                                rice_rg = adapt(rice_rg, zigzag(res_rg))
                                bits = put_rice(scratch_buf, bits, rice_bg, res_bg)
                                rice_bg = adapt(rice_bg, zigzag(res_bg))
                            diag_g = up_g
                            diag_rg = up_rg
                            diag_bg = up_bg
                            left_g = g
                            left_rg = rg
                            left_bg = bg
                            row[lx] = g
                            row[tile_w + lx] = rg
                            row[tile_w * 2 + lx] = bg
            if run > 0:
                bits = put_gamma(scratch_buf, put_bits(scratch_buf, bits, 0, 1), run)
            if bits.n > 0:
                scratch_buf[bits.pos] = wp.uint8(bits.acc & 255)
                bits.pos = bits.pos + 1
            lengths[tile] = bits.pos - tile * scratch

    return encode_tiles

@wp.func
def decode_pixel(
    data: Arr,
    pix: Pix,
    row: wp.array[wp.int32],
    cur: Cursor,
    lx: int,
    ly: int,
    x0: int,
    y0: int,
    tile_w: int,
) -> Cursor:
    res_g = int(0)
    res_rg = int(0)
    res_bg = int(0)
    if cur.remaining > 0:
        cur.remaining = cur.remaining - 1
    else:
        cur.bits = pull_bit(data, cur.bits)
        if cur.bits.bit == 0:
            cur.bits = read_gamma(data, cur.bits)
            cur.remaining = cur.bits.value - 1
        else:
            cur.bits = read_rice(data, cur.bits, cur.rice_g)
            cur.rice_g = adapt(cur.rice_g, cur.bits.value)
            res_g = unzigzag(cur.bits.value)
            cur.bits = read_rice(data, cur.bits, cur.rice_rg)
            cur.rice_rg = adapt(cur.rice_rg, cur.bits.value)
            res_rg = unzigzag(cur.bits.value)
            cur.bits = read_rice(data, cur.bits, cur.rice_bg)
            cur.rice_bg = adapt(cur.rice_bg, cur.bits.value)
            res_bg = unzigzag(cur.bits.value)
    up_g = row[lx]
    up_rg = row[tile_w + lx]
    up_bg = row[tile_w * 2 + lx]
    hl = int(lx > 0)
    hu = int(ly > 0)
    cur.left_g = predict(hl, hu, cur.left_g, up_g, cur.diag_g) + res_g
    cur.left_rg = predict(hl, hu, cur.left_rg, up_rg, cur.diag_rg) + res_rg
    cur.left_bg = predict(hl, hu, cur.left_bg, up_bg, cur.diag_bg) + res_bg
    cur.diag_g = up_g
    cur.diag_rg = up_rg
    cur.diag_bg = up_bg
    row[lx] = cur.left_g
    row[tile_w + lx] = cur.left_rg
    row[tile_w * 2 + lx] = cur.left_bg
    y = y0 + ly
    x = x0 + lx
    pix[y, x, 0] = wp.uint8(cur.left_g + cur.left_rg)
    pix[y, x, 1] = wp.uint8(cur.left_g)
    pix[y, x, 2] = wp.uint8(cur.left_g + cur.left_bg)
    return cur

@tile_kernel
def decode_kernel(tile_w: int, tile_h: int, row_len: int):
    def decode_tiles(data: Arr, w: int, h: int, tx: int, n: int, pix: Pix):
        row = wp.zeros(shape=row_len, dtype=wp.int32)
        tile = wp.tid()
        if tile < n:
            x0 = (tile % tx) * tile_w
            y0 = (tile // tx) * tile_h
            tw = wp.min(tile_w, w - x0)
            th = wp.min(tile_h, h - y0)
            cur = Cursor()
            cur.bits.pos = load_u32(data, HEADER + tile * 4)
            cur.rice_g = Rice(k=0, tot=1, cnt=1)
            cur.rice_rg = Rice(k=0, tot=1, cnt=1)
            cur.rice_bg = Rice(k=0, tot=1, cnt=1)
            for ly in range(th):
                cur.left_g = 0
                cur.left_rg = 0
                cur.left_bg = 0
                cur.diag_g = 0
                cur.diag_rg = 0
                cur.diag_bg = 0
                for lx in range(tw):
                    cur = decode_pixel(data, pix, row, cur, lx, ly, x0, y0, tile_w)

    return decode_tiles


@wp.kernel(enable_backward=False)
def compact_tiles(
    scratch_buf: Arr,
    lengths: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    n: int,
    scratch: int,
    payload: Arr,
):
    tile, lane = wp.tid()
    if tile < n:
        src = tile * scratch
        dst = offsets[tile]
        length = lengths[tile]
        i = lane
        while i < length:
            payload[dst + i] = scratch_buf[src + i]
            i = i + wp.block_dim()


def _pack(w: int, h: int, payload, lengths, device: str, pinned):
    n = int(lengths.shape[0])
    total = int(payload.shape[0])
    data_start = HEADER + 4 * (n + 1)
    end = data_start + total
    header = struct.pack(">4sII", MAGIC, w, h)
    table = np.empty(n + 1, dtype=np.uint32)
    table[0] = data_start
    table[1:] = data_start + np.cumsum(lengths, dtype=np.int64)
    if pinned is None or int(pinned.shape[0]) < end:
        pinned = wp.empty(end, dtype=wp.uint8, device="cpu", pinned=True)
    file_np = pinned.numpy()
    file_np[:HEADER] = np.frombuffer(header, dtype=np.uint8)
    file_np[HEADER:data_start] = np.frombuffer(table.astype(">u4").tobytes(), dtype=np.uint8)
    if total > 0:
        tail = wp.array(
            ptr=int(pinned.ptr) + data_start,
            dtype=wp.uint8,
            shape=total,
            device="cpu",
            pinned=True,
            copy=False,
        )
        tail._ref = pinned
        wp.copy(tail, payload)
    wp.synchronize_device(device)
    return file_np[:end].tobytes(), pinned


def _require_rgb(pixels) -> np.ndarray:
    image = np.ascontiguousarray(pixels, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("codec takes an HxWx3 uint8 image")
    return image


@require_tile
def encode_tiles(
    pixels,
    tile_w: int,
    tile_h: int,
    kernel,
    device: str = "cuda:0",
    pinned=None,
):
    scratch = scratch_bytes(tile_w, tile_h)
    image = _require_rgb(pixels)
    h, w = int(image.shape[0]), int(image.shape[1])
    tx, _ty, n = tile_grid(w, h, tile_w, tile_h)
    buf = wp.array(image, dtype=wp.uint8, device=device)
    scratch_buf = wp.empty(n * scratch, dtype=wp.uint8, device=device)
    lengths_buf = wp.empty(n, dtype=wp.int32, device=device)
    wp.launch(
        kernel,
        dim=n,
        inputs=[buf, w, h, tx, n, scratch_buf, lengths_buf],
        block_dim=128,
        device=device,
    )
    lengths = lengths_buf.numpy()
    offsets = np.zeros(n, dtype=np.int32)
    if n > 1:
        offsets[1:] = np.cumsum(lengths[:-1], dtype=np.int64)
    total = int(lengths.sum())
    payload = wp.empty(total, dtype=wp.uint8, device=device)
    wp.launch_tiled(
        compact_tiles,
        dim=n,
        inputs=[scratch_buf, lengths_buf, wp.array(offsets, dtype=wp.int32, device=device), n, scratch, payload],
        block_dim=128,
        device=device,
    )
    return _pack(w, h, payload, lengths, device, pinned)


@require_tile
def decode_tiles(
    data: bytes,
    tile_w: int,
    tile_h: int,
    kernel,
    device: str = "cuda:0",
) -> np.ndarray:
    magic, w, h = struct.unpack_from(">4sII", data)
    if magic != MAGIC:
        raise ValueError(f"bad magic {magic} in header, expected {MAGIC}")
    tx, _ty, n = tile_grid(w, h, tile_w, tile_h)
    src = wp.array(np.frombuffer(data, dtype=np.uint8), device=device)
    out = wp.empty((h, w, 3), dtype=wp.uint8, device=device)
    wp.launch(
        kernel,
        dim=n,
        inputs=[src, w, h, tx, n, out],
        block_dim=128,
        device=device,
    )
    wp.synchronize_device(device)
    return out.numpy()
