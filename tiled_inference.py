"""Full sensor acquisition and batched, overlapping YOLO tiles."""
import numpy as np

WIDTH, HEIGHT, SIZE = 4096, 3000, 1056
OFFSETS = tuple((round(col * (WIDTH - SIZE) / 3), row * (HEIGHT - SIZE) // 2)
                for row in range(3) for col in range(4))


def native_config(data):
    """Migrate principal points from the old padded canvas, once."""
    det = data.setdefault('detection', {})
    w, h = int(det.get('width', 1920)), int(det.get('height', 1080))
    aw, ah = w, h
    if det.get('resize_mode', 'letterbox') != 'stretch':
        scale = min(w / WIDTH, h / HEIGHT)
        aw, ah = round(WIDTH * scale), round(HEIGHT * scale)
    for role in data.get('camera_identity', {}).get('roles', []):
        k = role.setdefault('intrinsics', {})
        k['cx'] = WIDTH / 2 + (float(k.get('cx', w / 2)) - w / 2) * WIDTH / aw
        k['cy'] = HEIGHT / 2 + (float(k.get('cy', h / 2)) - h / 2) * HEIGHT / ah
        k.update(width=WIDTH, height=HEIGHT)
    det.update(width=WIDTH, height=HEIGHT, resize_mode='letterbox')
    data.setdefault('camera_settings', {}).update(
        width=WIDTH, height=HEIGHT, decimation_horizontal=1, decimation_vertical=1)
    data.setdefault('model', {})['imgsz'] = SIZE
    return data


def merge(boxes):
    """Class-aware NMS on a single camera in sensor coordinates."""
    if not boxes:
        return np.empty((0, 6), dtype=np.float32)
    b = np.concatenate(boxes)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    order = b[:, 4].argsort()[::-1]
    keep = []
    while order.size:
        i, rest = order[0], order[1:]
        keep.append(i)
        wh = np.maximum(0, np.minimum(b[i, 2:4], b[rest, 2:4])
                        - np.maximum(b[i, :2], b[rest, :2]))
        intersection = wh[:, 0] * wh[:, 1]
        union = area[i] + area[rest] - intersection
        order = rest[(b[rest, 5] != b[i, 5]) | (intersection <= 0.5 * union)]
    return b[keep]


def predict_tiles(model, frames, **kwargs):
    tiles = []
    for frame in frames:
        if frame.shape[:2] != (HEIGHT, WIDTH):
            raise ValueError(f'Expected {WIDTH}x{HEIGHT}, got {frame.shape}')
        tiles.extend(frame[y:y+SIZE, x:x+SIZE] for x, y in OFFSETS)
    results = model(tiles, imgsz=SIZE, **kwargs)
    if len(results) != len(tiles):
        raise RuntimeError('Unexpected number of YOLO tile results')
    for start in range(0, len(tiles), len(OFFSETS)):
        boxes = []
        for (x, y), result in zip(OFFSETS, results[start:start+len(OFFSETS)]):
            if result.boxes is None or not len(result.boxes):
                continue
            b = result.boxes.data.cpu().numpy().astype(np.float32, copy=True)
            b[:, :4] += (x, y, x, y)
            boxes.append(b)
        yield merge(boxes), results[start].names
