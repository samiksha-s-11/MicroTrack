"""Full-frame inference on OpenCV BGR images. No temporal state."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Detection:
    frame_index: int
    xyxy: tuple[float, float, float, float]  # original pixels, left/top/right/bottom
    class_id: int
    class_name: str
    confidence: float


class Detector:
    def __init__(self, model="yolo11n.pt", confidence=0.25, image_size=640):
        if not 0 <= confidence <= 1 or image_size <= 0 or image_size % 32:
            raise ValueError("Expected confidence in [0,1] and positive image size divisible by 32")
        if not Path(model).is_file():
            raise FileNotFoundError(f"Missing weights: {model}. See README for download.")
        from ultralytics import YOLO

        self.model = YOLO(str(model))
        self.targets = {i: name for i, name in self.model.names.items()
                        if name in {"motorcycle", "motorbike", "bicycle"}}
        if not self.targets:
            raise ValueError("Model has no two-wheeler classes")
        self.confidence = confidence
        self.image_size = image_size
        self.last_inference_ms = None

    def detect(self, frame: np.ndarray, frame_index: int) -> list[Detection]:
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size):
            raise ValueError("Expected a non-empty uint8 BGR frame")
        result = self.model.predict(
            frame, device="cpu", imgsz=self.image_size, conf=self.confidence,
            classes=list(self.targets), iou=0.7, rect=True, verbose=False,
        )[0]
        self.last_inference_ms = result.speed["inference"]
        height, width = frame.shape[:2]
        detections = []
        # predict() already reverses letterboxing. Keep subpixel precision.
        for row in result.boxes.data.tolist():
            if not np.isfinite(row).all():
                continue
            x1, y1, x2, y2, score, label = row
            label = int(label)
            if label not in self.targets or not self.confidence <= score <= 1:
                continue
            box = max(0., x1), max(0., y1), min(float(width), x2), min(float(height), y2)
            if box[2] > box[0] and box[3] > box[1]:
                detections.append(Detection(frame_index, box, label, self.targets[label], score))
        return detections
