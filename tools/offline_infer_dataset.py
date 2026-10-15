#!/usr/bin/env python3
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Run YOLO inference on a captured image dataset.")
    parser.add_argument("--source", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--channels", type=int, choices=(1, 3), default=1)
    return parser.parse_args()


def draw_detection(canvas, xyxy, label, score):
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 2)
    text = f"{label} {score:.2f}"
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    y_text = max(0, y1 - th - baseline - 4)
    cv2.rectangle(canvas, (x1, y_text), (x1 + tw + 6, y_text + th + baseline + 6), (0, 0, 255), -1)
    cv2.putText(canvas, text, (x1 + 3, y_text + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)


def make_contact_sheet(boxed_dir, records, output_path, source_root):
    thumbs = []
    for rec in records[:24]:
        image_path = boxed_dir / rec["image"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        thumb_w = 420
        scale = thumb_w / image.shape[1]
        thumb_h = max(1, int(image.shape[0] * scale))
        image = cv2.resize(image, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        label = f'{rec["image"]} ({rec["count"]})'
        cv2.putText(image, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
        thumbs.append(image)
    if not thumbs:
        return

    cols = 3
    rows = math.ceil(len(thumbs) / cols)
    height = max(thumb.shape[0] for thumb in thumbs)
    width = max(thumb.shape[1] for thumb in thumbs)
    sheet = np.zeros((rows * height, cols * width, 3), dtype=np.uint8)
    for idx, image in enumerate(thumbs):
        row, col = divmod(idx, cols)
        sheet[row * height:row * height + image.shape[0], col * width:col * width + image.shape[1]] = image
    cv2.imwrite(str(output_path), sheet)


def main():
    args = parse_args()
    source = Path(args.source)
    output = Path(args.output)
    boxed_dir = output / "boxed"
    boxed_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)

    paths = sorted(source.rglob("*.png"))
    model = YOLO(args.model)
    summary = {
        "source": str(source),
        "model": args.model,
        "conf": args.conf,
        "imgsz": args.imgsz,
        "channels": args.channels,
        "total_images": len(paths),
        "images_with_detections": 0,
        "total_detections": 0,
        "max_confidence": 0.0,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    detected_records = []
    start = time.time()

    with (output / "detections.jsonl").open("w", encoding="utf-8") as jsonl:
        for offset in range(0, len(paths), args.batch):
            batch_paths = paths[offset:offset + args.batch]
            read_flag = cv2.IMREAD_GRAYSCALE if args.channels == 1 else cv2.IMREAD_COLOR
            images = [cv2.imread(str(path), read_flag) for path in batch_paths]
            valid = [(path, image) for path, image in zip(batch_paths, images) if image is not None]
            if not valid:
                continue

            valid_paths, valid_images = zip(*valid)
            results = model(list(valid_images), conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)
            for path, image, result in zip(valid_paths, valid_images, results):
                detections = []
                boxes = result.boxes
                if boxes is not None and len(boxes) > 0:
                    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
                    for box in boxes:
                        xyxy = [float(v) for v in box.xyxy[0].detach().cpu().tolist()]
                        score = float(box.conf[0].detach().cpu().item())
                        cls = int(box.cls[0].detach().cpu().item()) if box.cls is not None else 0
                        label = result.names.get(cls, str(cls)) if hasattr(result, "names") else str(cls)
                        draw_detection(canvas, xyxy, label, score)
                        detections.append({
                            "bbox": [round(v, 2) for v in xyxy],
                            "confidence": round(score, 4),
                            "class_id": cls,
                            "class_name": label,
                        })
                        summary["max_confidence"] = max(summary["max_confidence"], score)

                    relative = path.relative_to(source)
                    save_path = boxed_dir / relative
                    save_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(save_path), canvas)
                    summary["images_with_detections"] += 1
                    summary["total_detections"] += len(detections)

                record = {
                    "image": str(path.relative_to(source)),
                    "count": len(detections),
                    "detections": detections,
                }
                jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")
                if detections:
                    detected_records.append(record)

            processed = min(offset + args.batch, len(paths))
            print(
                f"processed {processed}/{len(paths)} "
                f"det_images={summary['images_with_detections']} "
                f"det_total={summary['total_detections']}",
                flush=True,
            )

    summary["elapsed_sec"] = round(time.time() - start, 2)
    summary["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    make_contact_sheet(boxed_dir, detected_records, output / "contact_sheet.jpg", source)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
