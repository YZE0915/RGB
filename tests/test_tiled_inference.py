import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from tiled_inference import tile_layout, apply_lens, OFFSETS, portrait_frame, native_config, predict_tiles


class TileTests(unittest.TestCase):
    def test_coverage_and_batch(self):
        mask = np.zeros((4096, 3000), dtype=np.uint8)
        for x, y in OFFSETS:
            mask[y:y+1056, x:x+1056] += 1
        self.assertTrue(mask.all())
        frame = np.broadcast_to(mask[:, :, None], (4096, 3000, 3))
        results = [SimpleNamespace(boxes=None, names={}) for _ in range(48)]
        for i, x, score, cls in [(0, 1020, .8, 0), (1, 48, .9, 0),
                                 (12, 1020, .7, 0), (13, 48, .8, 1),
                                 (47, 1046, .9, 0)]:
            data = Mock()
            data.cpu.return_value.numpy.return_value = np.array(
                [[x, 1046, x+10, 1056, score, cls]])
            results[i].boxes = type('Boxes', (), {'data': data, '__len__': lambda s: 1})()
        model = Mock(return_value=results)
        out = list(predict_tiles(model, [frame]*4))
        model.assert_called_once()
        tiles = model.call_args.args[0]
        self.assertEqual(len(tiles), 48)
        self.assertTrue(all(t.shape == (1056, 1056, 3) for t in tiles))
        self.assertEqual(model.call_args.kwargs['imgsz'], 1056)
        self.assertEqual([len(b) for b, _ in out], [1, 2, 0, 1])
        self.assertAlmostEqual(out[0][0][0, 4], .9)
        np.testing.assert_equal(out[-1][0][0, :4], [2990, 4086, 3000, 4096])

    def test_sky_on_left(self):
        raw = np.zeros((3000, 4096, 3), dtype=np.uint8)
        raw[:, 0] = 255
        raw[0, -1] = 123
        upright = portrait_frame(raw)
        self.assertEqual(upright.shape, (4096, 3000, 3))
        self.assertTrue((upright[0] == 255).all())
        self.assertTrue((upright[-1, -1] == 123).all())
        self.assertIs(portrait_frame(upright), upright)

    def test_legacy_config(self):
        k = dict(cx=1280, cy=720)
        cfg = dict(detection=dict(width=2560, height=1440),
                   camera_identity=dict(roles=[dict(intrinsics=k)]))
        native_config(native_config(cfg))
        self.assertEqual((k['cx'], k['cy']), (1500, 2048))
        self.assertEqual(cfg['camera_settings']['decimation_horizontal'], 1)

    def test_custom_layout(self):
        size, offsets = tile_layout(dict(tile_cols=2, tile_rows=3, tile_size=1536))
        self.assertEqual(len(offsets), 6)
        self.assertEqual(offsets[-1], (3000-size, 4096-size))
        with self.assertRaises(ValueError):
            tile_layout(dict(tile_cols=2))
        with self.assertRaises(ValueError):
            tile_layout(dict(tile_rows=3.5))

    def test_fov_override(self):
        role = dict(lens=dict(hfov_deg=34.25))
        preset = dict(hfov_deg=35.6, vfov_deg=46.3)
        apply_lens(role, preset)
        self.assertEqual(role['lens'], dict(hfov_deg=34.25, vfov_deg=46.3))
        role['lens']['vfov_deg'] = 180
        with self.assertRaises(ValueError):
            apply_lens(role, preset)
