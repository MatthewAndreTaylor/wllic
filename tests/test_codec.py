"""GPU round trips for the WLLIC codec."""

import unittest

import numpy as np

from wllic.codec import HEADER, MAGIC
from wllic.runtime import decode, encode
from wllic.tile import TILE_H, TILE_W


class CodecTest(unittest.TestCase):
    def test_roundtrip(self):
        rng = np.random.default_rng(0)
        flat = np.zeros((16, 32, 3), np.uint8)
        flat[..., 0] = 200
        ramp = np.zeros((17, 40, 3), np.uint8)
        ramp[..., 0] = np.arange(40, dtype=np.uint8)[None, :]
        ramp[..., 1] = np.arange(17, dtype=np.uint8)[:, None] * 4
        ramp[..., 2] = 30
        images = [
            np.zeros((1, 1, 3), np.uint8),
            flat,
            ramp,
            rng.integers(0, 256, size=(13, 17, 3), dtype=np.uint8),
            rng.integers(0, 256, size=(64, 40, 3), dtype=np.uint8),
        ]
        for image in images:
            blob = encode(image)
            self.assertEqual(blob[:2], MAGIC)
            self.assertEqual(HEADER, 10)
            self.assertEqual((TILE_W, TILE_H), (32, 16))
            self.assertTrue(np.array_equal(decode(blob), image))

    def test_generic_tile_roundtrip(self):
        rng = np.random.default_rng(1)
        image = rng.integers(0, 256, size=(37, 53, 3), dtype=np.uint8)
        for tile_w, tile_h in ((8, 8), (16, 16), (32, 8), (64, 32)):
            blob = encode(image, tile_w=tile_w, tile_h=tile_h)
            self.assertTrue(np.array_equal(decode(blob, tile_w=tile_w, tile_h=tile_h), image))


if __name__ == "__main__":
    unittest.main()
