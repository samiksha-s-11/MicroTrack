"""Reproduce the Phase 4 comparison from the repository root."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .benchmark_detector import preview
from .detector import Detection, Detector
from .tiling import TiledDetector, iou, suppress


def in_region(box, distant=False):
    x = (box[0] + box[2]) / 2
    if distant:
        return 300 <= box[3] < 350 and 300 <= x < 1000
    return box[3] >= 350 and x < 1200


def small(box):
    return box[2] - box[0] < 40 and box[3] - box[1] < 40


def score(boxes, detections, threshold=.5, distant=False):
    """Confidence-ordered detection evaluation. Each label can be used once."""
    remaining = set(range(len(boxes)))
    hits, false, excluded = [], [], []
    for j in sorted(range(len(detections)), key=lambda k: -detections[k].confidence):
        d = detections[j]
        if d.class_name not in ("motorcycle", "motorbike") or not in_region(d.xyxy, distant):
            excluded.append(j)
            continue
        overlap, index = max(((iou(d.xyxy, boxes[i]), i) for i in remaining),
                             default=(0, None))
        if overlap >= threshold:
            hits.append([j, index])
            remaining.remove(index)
        else:
            false.append(j)
    return dict(matches=hits, fp=false, fn=sorted(remaining), excluded=excluded)


def summarize(rows, labels):
    tp = sum(len(r["matches"]) for r in rows)
    fp = sum(len(r["fp"]) for r in rows)
    fn = sum(len(r["fn"]) for r in rows)
    n_small = sum(small(b) for boxes in labels.values() for b in boxes)
    found = sum(small(labels[r["frame"]][i]) for r in rows for _, i in r["matches"])
    times = [r["ms"] for r in rows]
    return dict(tp=tp, fp=fp, fn=fn, precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn),
                small_hits=found, small_total=n_small, small_recall=found / n_small,
                forward_ms=float(np.mean([r["forward_ms"] for r in rows])),
                mean_ms=float(np.mean(times)), fps=float(1000 / np.mean(times)),
                p95_ms=float(np.percentile(times, 95)))


def read_samples(path, labels):
    video = cv2.VideoCapture(path)
    frames = {}
    try:
        for i in labels:
            if not video.set(cv2.CAP_PROP_POS_FRAMES, i):
                raise OSError(f"Seek failed at {i}")
            ok, frame = video.read()
            if not ok or frame.shape != (720, 1280, 3):
                raise OSError(f"Bad frame {i}")
            frames[i] = frame
    finally:
        video.release()
    return frames


def audit(rows, labels):
    """Rescore saved predictions without running the model again."""
    far = {r["frame"]: r["boxes"] for r in json.loads(Path("reports/distant.json").read_text())}
    if list(far) != list(labels):
        raise ValueError("Distant labels must cover the same frames")
    output = {}
    for name, records in rows.items():
        checks = {}
        for test, truth, threshold in [("primary", labels, .5), ("distant", far, .5),
                                       ("loose", labels, .3), ("before_nms", labels, .5),
                                       ("same_nms", labels, .5)]:
            if test == "before_nms" and name != "tiles":
                continue
            key = "before_nms" if test == "before_nms" else "detections"
            scored = []
            for r in records:
                boxes = [Detection(**d) for d in r[key]]
                if test == "same_nms":
                    boxes = suppress(boxes, .45)
                metrics = score(truth[r["frame"]], boxes, threshold, test == "distant")
                scored.append({**r, **metrics})
            checks[test] = summarize(scored, truth)
        near, distant = checks["primary"], checks["distant"]
        tp, fp, fn = (near[k] + distant[k] for k in ("tp", "fp", "fn"))
        checks["pooled"] = dict(tp=tp, fp=fp, fn=fn,
                                precision=tp / (tp + fp) if tp + fp else None,
                                recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn),
                                small_recall=(near["small_hits"] + distant["small_hits"])
                                / (near["small_total"] + distant["small_total"]))
        output[name] = checks
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile-size", type=int, default=720)
    parser.add_argument("--overlap", type=int, default=160)
    parser.add_argument("--nms", type=float, default=.45)
    parser.add_argument("--rescore", type=Path, help="Replay saved results JSON offline")
    args = parser.parse_args()
    out = Path("output/comparison")
    out.mkdir(parents=True, exist_ok=True)
    annotations = json.loads(Path("reports/annotations.json").read_text())
    labels = {r["frame"]: r["boxes"] for r in annotations}
    baseline = json.loads(Path("reports/baseline.json").read_text())
    if list(labels) != [r["frame"] for r in baseline["frames"]]:
        raise ValueError("Annotation frame indices differ from Phase 3")
    if args.rescore:
        rows = json.loads(args.rescore.read_text())["results"]
        for records in rows.values():
            if [r["frame"] for r in records] != list(labels):
                raise ValueError("Prediction frame indices differ from Phase 3")
        print(json.dumps(audit(rows, labels), indent=2))
        return
    frames = read_samples("input/traffic_video.mp4", labels)
    methods = {"full640": Detector(), "full960": Detector(image_size=960),
               "tiles": TiledDetector(Detector(), args.tile_size, args.overlap, args.nms)}
    rows = {name: [] for name in methods}
    for detector in methods.values():
        for _ in range(3):
            detector.detect(frames[0], 0)
    names = list(methods)
    for i, frame in frames.items():
        # Rotate the order to distribute CPU warming across methods.
        for name in names:
            detector = methods[name]
            start = perf_counter()
            predictions = detector.detect(frame, i)
            elapsed = 1000 * (perf_counter() - start)
            row = dict(frame=i, ms=elapsed, forward_ms=detector.last_inference_ms,
                       detections=list(map(asdict, predictions)), **score(labels[i], predictions))
            if name == "tiles":
                row["before_nms"] = list(map(asdict, detector.last_candidates))
            rows[name].append(row)
            preview(frame, predictions, out / f"{name}_{i:04}.jpg")
        names = names[1:] + names[:1]
    summary = {name: summarize(data, labels) for name, data in rows.items()}
    result = dict(tiles=dict(tile_size=args.tile_size, overlap=args.overlap, nms=args.nms),
                  summary=summary, results=rows)
    (out / "results.json").write_text(json.dumps(result), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
