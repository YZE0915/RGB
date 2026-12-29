import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from tiled_inference import OFFSETS, native_config, predict_tiles


class TileTests(unittest.TestCase):
    def test_coverage_and_batch(self):
        mask = np.zeros((3000, 4096), dtype=np.uint8)
        for x, y in OFFSETS:
            mask[y:y+1056, x:x+1056] += 1
        self.assertTrue(mask.all())
        frame = np.broadcast_to(mask[:, :, None], (3000, 4096, 3))
        results = [SimpleNamespace(boxes=None, names={}) for _ in range(48)]
        for i, x, score, cls in [(0, 1020, .8, 0), (1, 7, .9, 0),
                                 (12, 1020, .7, 0), (13, 7, .8, 1),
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
        np.testing.assert_equal(out[-1][0][0, :4], [4086, 2990, 4096, 3000])

    def test_legacy_config(self):
        k = dict(cx=1280, cy=720)
        cfg = dict(detection=dict(width=2560, height=1440),
                   camera_identity=dict(roles=[dict(intrinsics=k)]))
        native_config(native_config(cfg))
        self.assertEqual((k['cx'], k['cy']), (2048, 1500))
        self.assertEqual(cfg['camera_settings']['decimation_horizontal'], 1)
