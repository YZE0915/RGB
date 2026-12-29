"""Full sensor acquisition and batched, overlapping YOLO tiles."""
import numpy as np

import cv2

WIDTH, HEIGHT, SIZE = 3000, 4096, 1056


def tile_layout(det):
    cols = det.get('tile_cols', 3)
    rows = det.get('tile_rows', 4)
    size = det.get('tile_size', SIZE)
    if any(type(n) is not int or n <= 0 for n in (cols, rows, size)):
        raise ValueError('切片列数、行数和边长必须是正整数')
    if size % 32 or size > WIDTH:
        raise ValueError('切片边长必须是 32 的倍数且不超过 3000')
    if cols * size < WIDTH or rows * size < HEIGHT:
        raise ValueError(f'覆盖整幅竖图至少需要 {(WIDTH+size-1)//size} 列 × {(HEIGHT+size-1)//size} 行')
    if cols > WIDTH-size+1 or rows > HEIGHT-size+1 or cols * rows > 256:
        raise ValueError('切片位置重复或超过每帧 256 片的保护上限')
    offsets = tuple((round(col * (WIDTH-size)/(cols-1)), round(row * (HEIGHT-size)/(rows-1)))
                    for row in range(rows) for col in range(cols))
    return size, offsets


OFFSETS = tile_layout({})[1]


def apply_lens(role, preset):
    lens = role['lens']
    for key, value in preset.items():
        lens.setdefault(key, value)
    for key in ('hfov_deg', 'vfov_deg'):
        value = float(lens[key])
        if not 0.01 <= value < 179:
            raise ValueError('水平和垂直视场角需在 0.01° 至 179° 之间（不含 179°）')
        lens[key] = value
    for key in ('azimuth_deg', 'elevation_deg'):
        if not np.isfinite(float(role.get(key, 0))):
            raise ValueError('安装角必须是有效数字')


def portrait_frame(bgr):
    """MVS delivers landscape Bayer frames. Rotate only after demosaicing."""
    if bgr.shape[:2] == (HEIGHT, WIDTH):
        return bgr
    if bgr.shape[:2] != (WIDTH, HEIGHT):
        raise ValueError(f'Unexpected sensor dimensions: {bgr.shape}')
    return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)


def native_config(data):
    """Convert legacy landscape principal points to upright edge coordinates."""
    det = data.setdefault('detection', {})
    w, h = int(det.get('width', 1920)), int(det.get('height', 1080))
    if (w, h) != (WIDTH, HEIGHT):
        aw, ah = w, h
        if det.get('resize_mode', 'letterbox') != 'stretch':
            scale = min(w / HEIGHT, h / WIDTH)
            aw, ah = round(HEIGHT * scale), round(WIDTH * scale)
        for role in data.get('camera_identity', {}).get('roles', []):
            lens = role.get('lens', {})
            if 'hfov_deg' in lens and 'vfov_deg' in lens:
                lens['hfov_deg'], lens['vfov_deg'] = lens['vfov_deg'], lens['hfov_deg']
            k = role.setdefault('intrinsics', {})
            x, y = float(k.get('cx', w / 2)), float(k.get('cy', h / 2))
            k.update(cx=WIDTH / 2 - (y - h / 2) * WIDTH / ah,
                     cy=HEIGHT / 2 + (x - w / 2) * HEIGHT / aw,
                     width=WIDTH, height=HEIGHT)
    det.update(width=WIDTH, height=HEIGHT, resize_mode='letterbox')
    data.setdefault('camera_settings', {}).update(
        width=HEIGHT, height=WIDTH, decimation_horizontal=1, decimation_vertical=1)
    det.setdefault('tile_cols', 3)
    det.setdefault('tile_rows', 4)
    det.setdefault('tile_size', SIZE)
    data.setdefault('model', {})['imgsz'] = tile_layout(det)[0]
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


def predict_tiles(model, frames, layout=None, **kwargs):
    size, offsets = layout or tile_layout({})
    tiles = []
    for frame in frames:
        if frame.shape[:2] != (HEIGHT, WIDTH):
            raise ValueError(f'Expected {WIDTH}x{HEIGHT}, got {frame.shape}')
        tiles.extend(frame[y:y+size, x:x+size] for x, y in offsets)
    results = model(tiles, imgsz=size, **kwargs)
    if len(results) != len(tiles):
        raise RuntimeError('Unexpected number of YOLO tile results')
    for start in range(0, len(tiles), len(offsets)):
        boxes = []
        for (x, y), result in zip(offsets, results[start:start+len(offsets)]):
            if result.boxes is None or not len(result.boxes):
                continue
            b = result.boxes.data.cpu().numpy().astype(np.float32, copy=True)
            b[:, :4] += (x, y, x, y)
            boxes.append(b)
        yield merge(boxes), results[start].names
