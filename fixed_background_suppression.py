import math
import time


class FixedBackgroundSuppressor:
    """Suppress low-confidence detections that persist at a fixed image location."""

    def __init__(self, enabled=True, match_radius_px=55.0, min_hits=5,
                 min_duration_sec=6.0, hold_time_sec=120.0,
                 forget_time_sec=30.0, suppress_confidence_below=0.9):
        self.enabled = bool(enabled)
        self.match_radius_px = max(0.0, float(match_radius_px))
        self.min_hits = max(1, int(min_hits))
        self.min_duration_sec = max(0.0, float(min_duration_sec))
        self.hold_time_sec = max(0.0, float(hold_time_sec))
        self.forget_time_sec = max(0.0, float(forget_time_sec))
        self.suppress_confidence_below = float(suppress_confidence_below)
        self.tracks = {}

    @classmethod
    def from_config(cls, config):
        config = config if isinstance(config, dict) else {}
        return cls(
            enabled=config.get('enabled', True),
            match_radius_px=config.get('match_radius_px', 55.0),
            min_hits=config.get('min_hits', 5),
            min_duration_sec=config.get('min_duration_sec', 6.0),
            hold_time_sec=config.get('hold_time_sec', 120.0),
            forget_time_sec=config.get('forget_time_sec', 30.0),
            suppress_confidence_below=config.get(
                'suppress_confidence_below', 0.9),
        )

    @staticmethod
    def _center(detection):
        x1, y1, x2, y2 = [float(value) for value in detection['bbox']]
        return (x1 + x2) * 0.5, (y1 + y2) * 0.5

    def clear(self):
        self.tracks.clear()

    def filter(self, camera_key, detections, now=None):
        """Return (kept, suppressed) without modifying the input detections."""
        items = list(detections or [])
        if not self.enabled:
            return items, []

        now = time.monotonic() if now is None else float(now)
        camera_key = str(camera_key)
        tracks = self.tracks.setdefault(camera_key, [])
        tracks[:] = [
            track for track in tracks
            if now - float(track['last_seen']) <= self.forget_time_sec
        ]
        kept = []
        suppressed = []

        for detection in items:
            try:
                cx, cy = self._center(detection)
                confidence = float(detection.get('confidence', 0.0))
            except (KeyError, TypeError, ValueError):
                kept.append(detection)
                continue

            best_track = None
            best_distance = None
            for track in tracks:
                distance_px = math.hypot(cx - track['cx'], cy - track['cy'])
                if (distance_px <= self.match_radius_px
                        and (best_distance is None or distance_px < best_distance)):
                    best_track = track
                    best_distance = distance_px

            if best_track is None:
                best_track = {
                    'cx': cx, 'cy': cy, 'hits': 0,
                    'first_seen': now, 'last_seen': now,
                    'suppress_until': 0.0,
                }
                tracks.append(best_track)

            best_track['hits'] += 1
            best_track['cx'] = 0.75 * best_track['cx'] + 0.25 * cx
            best_track['cy'] = 0.75 * best_track['cy'] + 0.25 * cy
            best_track['last_seen'] = now

            if (best_track['hits'] >= self.min_hits
                    and now - best_track['first_seen'] >= self.min_duration_sec):
                best_track['suppress_until'] = max(
                    best_track['suppress_until'], now + self.hold_time_sec)

            if (best_track['suppress_until'] > 0.0
                    and confidence <= self.suppress_confidence_below
                    and now <= best_track['suppress_until']):
                suppressed.append({
                    'detection': detection,
                    'center_x': cx,
                    'center_y': cy,
                    'hits': best_track['hits'],
                    'duration_sec': now - best_track['first_seen'],
                    'suppress_until': best_track['suppress_until'],
                })
            else:
                kept.append(detection)

        return kept, suppressed
