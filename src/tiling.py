"""Overlapping crops and global suppression for a single frame."""

from dataclasses import replace

import numpy as np

from .detector import Detection


def starts(length: int, size: int, overlap: int) -> list[int]:
    """Anchor the last tile to the edge, avoiding a tiny trailing crop."""
    if length <= 0 or not 0 <= overlap < size:
        raise ValueError("Require positive length and 0 <= overlap < tile size")
    end = max(0, length - size)
    return [*range(0, end, size - overlap), end]


def project(detection: Detection, x: int, y: int, width: int, height: int):
    """Detector has already undone resizing. Only the tile offset remains."""
    left, top, right, bottom = detection.xyxy
    box = (max(0, left + x), max(0, top + y),
           min(width, right + x), min(height, bottom + y))
    if box[0] >= box[2] or box[1] >= box[3]:
        return None
    return replace(detection, xyxy=box)


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - intersection)
    return intersection / union if union > 0 else 0.


def suppress(detections, threshold=0.45):
    """Greedy per-class NMS on original-frame coordinates."""
    if not 0 < threshold <= 1:
        raise ValueError("NMS threshold must be in (0, 1]")
    kept = []
    for box in sorted(detections, key=lambda d: d.confidence, reverse=True):
        if not any(box.class_id == other.class_id and
                   iou(box.xyxy, other.xyxy) >= threshold for other in kept):
            kept.append(box)
    return kept


class TiledDetector:
    def __init__(self, detector, size=720, overlap=160, nms=0.45):
        self.detector = detector
        self.size = size
        self.overlap = overlap
        self.nms = nms

    def detect(self, frame: np.ndarray, frame_index: int) -> list[Detection]:
        height, width = frame.shape[:2]
        candidates = []
        self.last_inference_ms = 0.
        for y in starts(height, self.size, self.overlap):
            for x in starts(width, self.size, self.overlap):
                crop = frame[y:y + self.size, x:x + self.size]
                for local in self.detector.detect(crop, frame_index):
                    box = project(local, x, y, width, height)
                    if box is not None:
                        candidates.append(box)
                self.last_inference_ms += self.detector.last_inference_ms
        self.last_candidates = candidates
        return suppress(candidates, self.nms)
