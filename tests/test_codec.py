"""GPU round trips for the WLLIC codec."""

import unittest

import numpy as np

from wllic.codec import HEADER_BYTES, MAGIC, Codec, tile_grid
from wllic.runtime import TILE_H, TILE_W, decode, encode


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
            self.assertEqual(blob[:4], MAGIC)
            self.assertEqual(HEADER_BYTES, 12)
            self.assertEqual((TILE_W, TILE_H), (16, 16))
            _tx, _ty, n = tile_grid(image.shape[1], image.shape[0], TILE_W, TILE_H)
            data_start = HEADER_BYTES + 4 * n
            table = np.frombuffer(blob[HEADER_BYTES:data_start], dtype=">u4")
            self.assertEqual(table.shape, (n,))
            self.assertEqual(int(table[0]), data_start)
            self.assertGreaterEqual(len(blob), data_start)
            self.assertTrue(np.array_equal(decode(blob), image))

    def test_generic_tile_roundtrip(self):
        rng = np.random.default_rng(1)
        image = rng.integers(0, 256, size=(37, 53, 3), dtype=np.uint8)
        for tile_w, tile_h in ((8, 8), (16, 16), (32, 8), (64, 32)):
            blob = encode(image, tile_w=tile_w, tile_h=tile_h)
            self.assertTrue(np.array_equal(decode(blob, tile_w=tile_w, tile_h=tile_h), image))

    def test_empty_roundtrip(self):
        for shape in ((0, 10, 3), (10, 0, 3), (0, 0, 3)):
            image = np.zeros(shape, np.uint8)
            blob = encode(image)
            self.assertEqual(len(blob), HEADER_BYTES)
            restored = decode(blob)
            self.assertEqual(restored.shape, image.shape)
            self.assertTrue(np.array_equal(restored, image))

    def test_tile_size_validation(self):
        image = np.zeros((16, 16, 3), np.uint8)
        with self.assertRaises(TypeError):
            encode(image, tile_w="16", tile_h=16.0)
        with self.assertRaises(ValueError):
            encode(image, tile_w=0, tile_h=16)
        with self.assertRaises(ValueError):
            encode(image, tile_w=16, tile_h=-1)

    def test_decode_results_are_independent(self):
        rng = np.random.default_rng(2)
        first = rng.integers(0, 256, size=(40, 48, 3), dtype=np.uint8)
        second = rng.integers(0, 256, size=(40, 48, 3), dtype=np.uint8)
        restored_first = decode(encode(first))
        restored_second = decode(encode(second))
        self.assertFalse(np.shares_memory(restored_first, restored_second))
        self.assertTrue(np.array_equal(restored_first, first))
        self.assertTrue(np.array_equal(restored_second, second))
        restored_first[:] = 0
        self.assertTrue(np.array_equal(restored_second, second))

    def test_codec_instance_roundtrip(self):
        rng = np.random.default_rng(3)
        image = rng.integers(0, 256, size=(40, 48, 3), dtype=np.uint8)
        codec = Codec()
        blob = codec.encode(image)
        restored = codec.decode(blob)
        self.assertTrue(np.array_equal(restored, image))
        again = codec.decode(codec.encode(image))
        self.assertTrue(np.array_equal(again, image))
        with self.assertRaises(ValueError):
            Codec(tile_w=0, tile_h=16)


if __name__ == "__main__":
    unittest.main()
