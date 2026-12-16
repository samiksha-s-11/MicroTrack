"""Sample a clip at evenly spaced frame indices and save detector evidence."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .detector import Detector


def preview(frame, detections, path):
    image = frame.copy()
    for d in detections:
        x, y, right, bottom = map(round, d.xyxy)
        color = (40, 240, 255) if d.class_name == "bicycle" else (110, 255, 70)
        cv2.rectangle(image, (x, y), (right, bottom), color, 2)
        text = f"{d.class_name[0].upper()} {d.confidence:.2f}"
        pos = (min(x, image.shape[1] - 70), max(15, y - 5))
        for ink, thickness in [((0, 0, 0), 3), (color, 1)]:
            cv2.putText(image, text, pos, cv2.FONT_HERSHEY_SIMPLEX, .46, ink, thickness, cv2.LINE_AA)
    if not cv2.imwrite(str(path), image):
        raise OSError(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="input/traffic_video.mp4")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--samples", type=int, default=25)
    parser.add_argument("--output", default="output/detector")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    detector = Detector(args.model, args.confidence, args.image_size)
    video = cv2.VideoCapture(args.input)
    records = []
    try:
        if not video.isOpened():
            raise OSError(args.input)
        total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if not 2 <= args.samples <= total:
            parser.error(f"Choose 2 to {total} samples")
        for index in np.linspace(0, total - 1, args.samples).round().astype(int).tolist():
            if not video.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise OSError(f"Cannot seek to {index}")
            ok, frame = video.read()
            if not ok:
                raise OSError(f"Cannot read frame {index}")
            if not records:
                for _ in range(3):
                    detector.detect(frame, index)
            start = perf_counter()
            boxes = detector.detect(frame, index)
            elapsed = (perf_counter() - start) * 1000
            records.append(dict(frame=index, ms=elapsed, inference_ms=detector.last_inference_ms,
                                detections=list(map(asdict, boxes))))
            preview(frame, boxes, out / f"{index:04}.jpg")
    finally:
        video.release()
    times = [r["ms"] for r in records]
    forward = [r["inference_ms"] for r in records]
    print(f"Model forward mean {np.mean(forward):.2f} ms")
    print(f"Detector mean {np.mean(times):.2f} ms, median {np.median(times):.2f} ms, "
          f"p95 {np.percentile(times, 95):.2f} ms, {1000 / np.mean(times):.2f} frames/s")
    (out / "results.json").write_text(json.dumps(dict(settings=vars(args), frames=records),
                                                indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
