"""Shared original-frame box format and geometry."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    frame_index: int
    xyxy: tuple[float, float, float, float]  # original pixels, left/top/right/bottom
    class_id: int
    class_name: str
    confidence: float


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - intersection)
    return intersection / union if union > 0 else 0.
