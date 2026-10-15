import unittest

from fixed_background_suppression import FixedBackgroundSuppressor


def detection(x, y, confidence=0.6, target_id=1):
    return {
        'target_id': target_id,
        'bbox': [x - 10, y - 10, x + 10, y + 10],
        'confidence': confidence,
    }


class FixedBackgroundSuppressorTests(unittest.TestCase):
    def make_suppressor(self, **overrides):
        values = {
            'match_radius_px': 20,
            'min_hits': 3,
            'min_duration_sec': 2,
            'hold_time_sec': 10,
            'forget_time_sec': 5,
            'suppress_confidence_below': 0.9,
        }
        values.update(overrides)
        return FixedBackgroundSuppressor(**values)

    def test_stationary_low_confidence_detection_is_suppressed(self):
        suppressor = self.make_suppressor()
        for now in (0, 1):
            kept, suppressed = suppressor.filter('c1', [detection(100, 100)], now)
            self.assertEqual(len(kept), 1)
            self.assertEqual(suppressed, [])
        kept, suppressed = suppressor.filter('c1', [detection(102, 99)], 2)
        self.assertEqual(kept, [])
        self.assertEqual(len(suppressed), 1)
        self.assertEqual(suppressed[0]['hits'], 3)

    def test_moving_detection_is_not_suppressed(self):
        suppressor = self.make_suppressor()
        for now, x in enumerate((50, 100, 150, 200, 250)):
            kept, suppressed = suppressor.filter('c1', [detection(x, 80)], now)
            self.assertEqual(len(kept), 1)
            self.assertEqual(suppressed, [])

    def test_high_confidence_detection_is_kept(self):
        suppressor = self.make_suppressor()
        suppressor.filter('c1', [detection(100, 100)], 0)
        suppressor.filter('c1', [detection(100, 100)], 1)
        kept, suppressed = suppressor.filter(
            'c1', [detection(100, 100, confidence=0.95)], 2)
        self.assertEqual(len(kept), 1)
        self.assertEqual(suppressed, [])

    def test_tracks_are_independent_per_camera_and_expire(self):
        suppressor = self.make_suppressor()
        for now in (0, 1, 2):
            suppressor.filter('c1', [detection(100, 100)], now)
        kept, suppressed = suppressor.filter('c2', [detection(100, 100)], 2)
        self.assertEqual(len(kept), 1)
        self.assertEqual(suppressed, [])
        kept, suppressed = suppressor.filter('c1', [detection(100, 100)], 8)
        self.assertEqual(len(kept), 1)
        self.assertEqual(suppressed, [])

    def test_disabled_suppressor_keeps_everything(self):
        suppressor = self.make_suppressor(enabled=False)
        item = detection(100, 100)
        kept, suppressed = suppressor.filter('c1', [item], 100)
        self.assertEqual(kept, [item])
        self.assertEqual(suppressed, [])


if __name__ == '__main__':
    unittest.main()
