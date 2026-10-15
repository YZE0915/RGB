
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import csv
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

VIDEO_EXTS = {'.avi', '.mp4', '.mov', '.mkv', '.m4v'}
DEFAULT_MODELS = [
    '/workspace/models/production/0811_best_mono.pt',
    '/workspace/models/production/best_14000_0730.pt',
    '/workspace/models/production/best_gray_three.pt',
    '/workspace/models/production/best_mono_one.pt',
    '/workspace/models/production/best_BIT.pt',
    '/workspace/models/production/best_20260702.onnx',
    '/workspace/models/production/best_20260702_imgsz832_b12.onnx',
    '/workspace/models/production/best_20260702_imgsz832_b12_fp16.engine',
]

def parse_args():
    ap = argparse.ArgumentParser(description='Evaluate YOLO models on RGB videos.')
    ap.add_argument('--videos-dir', default='/workspace/videos_RGB')
    ap.add_argument('--out-dir', default='/workspace/eval_results_RGB')
    ap.add_argument('--models', nargs='*', default=DEFAULT_MODELS)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--imgsz', type=int, default=832)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--stride', type=int, default=1, help='process every Nth frame')
    ap.add_argument('--max-frames', type=int, default=0, help='0 = all sampled frames')
    ap.add_argument('--save-video', action='store_true')
    ap.add_argument('--save-jsonl', action='store_true')
    ap.add_argument('--half', action='store_true')
    return ap.parse_args()

def list_videos(videos_dir):
    p = Path(videos_dir)
    return sorted([x for x in p.rglob('*') if x.suffix.lower() in VIDEO_EXTS])

def color_for(cls):
    rng = np.random.default_rng(int(cls) + 123)
    return tuple(int(x) for x in rng.integers(64, 255, size=3))

def draw_boxes(frame, boxes):
    out = frame.copy()
    for det in boxes:
        x1, y1, x2, y2 = [int(v) for v in det['bbox']]
        conf = det['conf']
        cls = det['cls']
        color = color_for(cls)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f'{cls}:{conf:.2f}', (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return out

def model_tag(path):
    p = Path(path)
    return p.stem.replace('.', '_')

def infer_model_input_channels(model, model_path):
    # PT models expose the first conv weight; ONNX/engine are left as 3ch unless known otherwise.
    try:
        inner = getattr(model, 'model', None)
        layers = getattr(inner, 'model', None)
        first = layers[0]
        conv = getattr(first, 'conv', None)
        weight = getattr(conv, 'weight', None)
        if weight is not None and len(weight.shape) >= 2:
            return int(weight.shape[1])
    except Exception:
        pass
    name = Path(model_path).name.lower()
    if 'mono' in name and name.endswith('.pt'):
        return 1
    return 3

def eval_one(model_path, videos, args, out_dir):
    tag = model_tag(model_path)
    print(f'\n[MODEL] {model_path}', flush=True)
    t_load = time.perf_counter()
    model = YOLO(model_path)
    input_channels = infer_model_input_channels(model, model_path)
    print(f'[MODEL_INFO] input_channels={input_channels}', flush=True)
    load_s = time.perf_counter() - t_load
    model_dir = out_dir / tag
    model_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    jsonl_f = None
    if args.save_jsonl:
        jsonl_f = open(model_dir / 'detections.jsonl', 'w', encoding='utf-8')
    total_frames = 0
    total_dets = 0
    total_inf_s = 0.0
    total_video_s = 0.0
    try:
        for video in videos:
            cap = cv2.VideoCapture(str(video))
            if not cap.isOpened():
                print(f'[WARN] cannot open {video}', flush=True)
                continue
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            writer = None
            if args.save_video:
                out_video = model_dir / f'{video.stem}_{tag}_det.mp4'
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(str(out_video), fourcc, max(1.0, src_fps / max(1, args.stride)), (w, h))
            frame_i = -1
            used = 0
            det_count = 0
            conf_sum = 0.0
            inf_s = 0.0
            start = time.perf_counter()
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_i += 1
                if args.stride > 1 and frame_i % args.stride != 0:
                    continue
                if args.max_frames and used >= args.max_frames:
                    break
                infer_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if input_channels == 1 and frame.ndim == 3 else frame
                t0 = time.perf_counter()
                try:
                    res = model(infer_frame, conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False, half=args.half)[0]
                except TypeError:
                    res = model(frame, conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)[0]
                dt = time.perf_counter() - t0
                inf_s += dt
                dets = []
                if res.boxes is not None and len(res.boxes) > 0:
                    xyxy = res.boxes.xyxy.cpu().numpy()
                    confs = res.boxes.conf.cpu().numpy()
                    clss = res.boxes.cls.cpu().numpy().astype(int)
                    for b, c, cls in zip(xyxy, confs, clss):
                        det = {'bbox': [float(x) for x in b], 'conf': float(c), 'cls': int(cls)}
                        dets.append(det)
                        conf_sum += float(c)
                det_count += len(dets)
                used += 1
                if jsonl_f:
                    jsonl_f.write(json.dumps({
                        'model': tag, 'video': str(video), 'frame_index': frame_i,
                        'time_sec': frame_i / src_fps if src_fps > 0 else None,
                        'detections': dets,
                    }, ensure_ascii=False) + '\n')
                if writer:
                    writer.write(draw_boxes(frame, dets))
                if used % 100 == 0:
                    print(f'  {video.name}: used={used} dets={det_count} infer_fps={used/max(1e-9,inf_s):.2f}', flush=True)
            wall_s = time.perf_counter() - start
            cap.release()
            if writer:
                writer.release()
            avg_conf = conf_sum / det_count if det_count else 0.0
            rows.append({
                'model': tag, 'model_path': model_path, 'video': str(video), 'src_fps': src_fps,
                'width': w, 'height': h, 'source_frames': n_total, 'processed_frames': used,
                'detections': det_count, 'detections_per_frame': det_count / used if used else 0.0,
                'avg_conf': avg_conf, 'infer_seconds': inf_s, 'wall_seconds': wall_s,
                'infer_fps': used / inf_s if inf_s > 0 else 0.0,
                'wall_fps': used / wall_s if wall_s > 0 else 0.0,
                'load_seconds': load_s,
            })
            total_frames += used
            total_dets += det_count
            total_inf_s += inf_s
            total_video_s += wall_s
            print(f'  done {video.name}: frames={used} dets={det_count} infer_fps={used/max(1e-9,inf_s):.2f}', flush=True)
    finally:
        if jsonl_f:
            jsonl_f.close()
    summary = {
        'model': tag,
        'model_path': model_path,
        'processed_frames': total_frames,
        'detections': total_dets,
        'infer_seconds': total_inf_s,
        'wall_seconds': total_video_s,
        'infer_fps': total_frames / total_inf_s if total_inf_s > 0 else 0.0,
        'wall_fps': total_frames / total_video_s if total_video_s > 0 else 0.0,
        'load_seconds': load_s,
        'input_channels': input_channels,
    }
    return rows, summary

def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    videos = list_videos(args.videos_dir)
    if not videos:
        raise SystemExit(f'No videos found in {args.videos_dir}')
    print('[VIDEOS]')
    for v in videos:
        print(' ', v)
    all_rows = []
    summaries = []
    for m in args.models:
        if not Path(m).exists():
            print(f'[SKIP] model not found: {m}', flush=True)
            continue
        try:
            rows, summary = eval_one(m, videos, args, out_dir)
            all_rows.extend(rows)
            summaries.append(summary)
        except Exception as exc:
            print(f'[ERROR] model failed {m}: {exc}', flush=True)
            summaries.append({'model': model_tag(m), 'model_path': m, 'error': str(exc)})
    csv_path = out_dir / 'summary_by_video.csv'
    if all_rows:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader(); writer.writerows(all_rows)
    summary_path = out_dir / 'summary_models.json'
    summary_path.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding='utf-8')
    md_path = out_dir / 'summary.md'
    lines = ['# RGB video model evaluation', '', f'videos_dir: `{args.videos_dir}`', f'conf: `{args.conf}` imgsz: `{args.imgsz}` stride: `{args.stride}`', '', '| model | frames | detections | infer_fps | wall_fps | error |', '|---|---:|---:|---:|---:|---|']
    for s in summaries:
        lines.append(f"| {s.get('model')} | {s.get('processed_frames','')} | {s.get('detections','')} | {s.get('infer_fps',0):.2f} | {s.get('wall_fps',0):.2f} | {s.get('error','')} |")
    md_path.write_text('\n'.join(lines), encoding='utf-8')
    print('\n[OUTPUT]')
    print(csv_path)
    print(summary_path)
    print(md_path)

if __name__ == '__main__':
    main()
