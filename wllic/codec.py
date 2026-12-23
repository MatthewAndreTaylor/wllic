"""WLLIC Rice based codec. GPU only.

One thread owns one tile. The tile predicts green, red-green, and
blue-green with the JPEG-LS gradient, writes a gamma run for exact
hits, and Rice-codes every other residual. Neighboring tiles share
nothing. encode_kernel and decode_kernel compile a specialized kernel
for one tile size so the local row buffer has a compile-time length.
Decode must use the same tile size that encode used because the
header does not store it.
"""

from __future__ import annotations

import struct

import numpy as np
import warp as wp

from wllic.tile import tile_kernel

MAGIC = b"wlli"
HEADER_BYTES = 12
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
    # Median of left, up, and left+up-diag. Edges select the one neighbor that exists.
    base = left + up - diag
    med = wp.max(wp.min(left, up), wp.min(wp.max(left, up), base))
    return hl * hu * med + (1 - hl) * hu * up + hl * (1 - hu) * left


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
    # Cap k at 8 so the Rice remainder fits in one byte.
    # k is the largest value in 0..8 with tot >= cnt << k, matching the while-loop updates.
    k = int(0)
    for cand in range(8):
        k += int(rice.tot >= (rice.cnt << (cand + 1)))
    rice.k = k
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


@wp.func
def tile_bounds(tile: int, tx: int, tile_w: int, tile_h: int, w: int, h: int) -> tuple[int, int, int, int]:
    x0 = (tile % tx) * tile_w
    y0 = (tile // tx) * tile_h
    return x0, y0, wp.min(tile_w, w - x0), wp.min(tile_h, h - y0)


@tile_kernel
def encode_kernel(tile_w: int, tile_h: int, row_len: int):
    scratch = scratch_bytes(tile_w, tile_h)

    def encode_tiles(
        pix: Pix,
        w: int,
        h: int,
        tx: int,
        scratch_buf: Arr,
        lengths: wp.array[wp.int32],
    ):
        row = wp.zeros(shape=row_len, dtype=wp.int32)
        tile = wp.tid()
        x0, y0, tw, th = tile_bounds(tile, tx, tile_w, tile_h, w, h)
        bits = Bits()
        bits.pos = tile * scratch
        rice_g = Rice(k=0, tot=1, cnt=1)
        rice_rg = Rice(k=0, tot=1, cnt=1)
        rice_bg = Rice(k=0, tot=1, cnt=1)
        run = int(0)
        for ly in range(th):
            left_g = int(0)
            left_rg = int(0)
            left_bg = int(0)
            diag_g = int(0)
            diag_rg = int(0)
            diag_bg = int(0)
            for lx in range(tw):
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
    def decode_tiles(data: Arr, w: int, h: int, tx: int, pix: Pix):
        row = wp.zeros(shape=row_len, dtype=wp.int32)
        tile = wp.tid()
        x0, y0, tw, th = tile_bounds(tile, tx, tile_w, tile_h, w, h)
        cur = Cursor()
        cur.bits.pos = load_u32(data, HEADER_BYTES + tile * 4)
        cur.rice_g = Rice(k=0, tot=1, cnt=1)
        cur.rice_rg = Rice(k=0, tot=1, cnt=1)
        cur.rice_bg = Rice(k=0, tot=1, cnt=1)
        for ly in range(th):
            cur.left_g = int(0)
            cur.left_rg = int(0)
            cur.left_bg = int(0)
            cur.diag_g = int(0)
            cur.diag_rg = int(0)
            cur.diag_bg = int(0)
            for lx in range(tw):
                cur = decode_pixel(data, pix, row, cur, lx, ly, x0, y0, tile_w)

    return decode_tiles


@wp.kernel(enable_backward=False)
def compact_tiles(
    scratch_buf: Arr,
    lengths: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    scratch: int,
    payload: Arr,
):
    tile, lane = wp.tid()
    src = tile * scratch
    dst = offsets[tile]
    length = lengths[tile]
    i = lane
    while i < length:
        payload[dst + i] = scratch_buf[src + i]
        i = i + wp.block_dim()


def _require_rgb(pixels) -> np.ndarray:
    image = np.ascontiguousarray(pixels, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("codec takes an HxWx3 uint8 image")
    return image


class Codec:
    """Encode and decode RGB images, reusing pinned host buffers across calls."""

    def __init__(self, tile_w: int = 16, tile_h: int = 16, device: str = "cuda:0"):
        if not isinstance(tile_w, int) or not isinstance(tile_h, int):
            raise TypeError("tile width and height must be integers")
        if tile_w < 1 or tile_h < 1:
            raise ValueError("tile width and height must be positive")
        self.tile_w = tile_w
        self.tile_h = tile_h
        self.device = device
        self._pack_host = None
        self._encode_kernel = encode_kernel(self.tile_w, self.tile_h)
        self._decode_kernel = decode_kernel(self.tile_w, self.tile_h)

    def _ensure_pack(self, size: int):
        if self._pack_host is None or int(self._pack_host.size) < size:
            self._pack_host = wp.empty(size, dtype=wp.uint8, device="cpu", pinned=True)
        return self._pack_host

    def _pack(self, w: int, h: int, payload, offsets: np.ndarray, total: int) -> bytes:
        n = int(offsets.shape[0])
        data_start = HEADER_BYTES + 4 * n
        end = data_start + total
        host = self._ensure_pack(end)
        file_np = host.numpy()
        if total > 0:
            wp.copy(host[data_start:end], payload[:total])
        struct.pack_into(">4sII", file_np, 0, MAGIC, w, h)
        table = file_np[HEADER_BYTES:data_start].view(">u4")
        np.add(offsets.view(np.uint32), np.uint32(data_start), out=table)
        wp.synchronize_device(self.device)
        return file_np[:end].tobytes()

    def encode(self, pixels) -> bytes:
        image = _require_rgb(pixels)
        h, w = int(image.shape[0]), int(image.shape[1])
        tx, _ty, n = tile_grid(w, h, self.tile_w, self.tile_h)
        if n == 0:
            return struct.pack(">4sII", MAGIC, w, h)
        
        scratch = scratch_bytes(self.tile_w, self.tile_h)
        buf = wp.array(image, dtype=wp.uint8, device=self.device)
        scratch_buf = wp.empty(n * scratch, dtype=wp.uint8, device=self.device)
        lengths_buf = wp.empty(n, dtype=wp.int32, device=self.device)
        offsets_buf = wp.empty(n, dtype=wp.int32, device=self.device)
        payload = wp.empty(n * scratch, dtype=wp.uint8, device=self.device)
        wp.launch(
            self._encode_kernel,
            dim=n,
            inputs=[buf, w, h, tx, scratch_buf, lengths_buf],
            block_dim=128,
            device=self.device,
        )
        wp.utils.array_scan(lengths_buf, offsets_buf, inclusive=False)
        wp.launch_tiled(
            compact_tiles,
            dim=n,
            inputs=[scratch_buf, lengths_buf, offsets_buf, scratch, payload],
            block_dim=128,
            device=self.device,
        )
        offsets = offsets_buf.numpy()
        total = int(offsets[-1]) + int(lengths_buf[n - 1 : n].numpy()[0])
        return self._pack(w, h, payload, offsets, total)

    def decode(self, data: bytes) -> np.ndarray:
        magic, w, h = struct.unpack_from(">4sII", data)
        if magic != MAGIC:
            raise ValueError(f"bad magic {magic} in header, expected {MAGIC}")
        tx, _ty, n = tile_grid(w, h, self.tile_w, self.tile_h)
        src = wp.array(np.frombuffer(data, dtype=np.uint8), device=self.device)
        out = wp.empty((h, w, 3), dtype=wp.uint8, device=self.device)
        wp.launch(
            self._decode_kernel,
            dim=n,
            inputs=[src, w, h, tx, out],
            block_dim=128,
            device=self.device,
        )
        wp.synchronize_device(self.device)
        return out.numpy()
