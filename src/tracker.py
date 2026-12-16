"""One tracker per sequence. Call step once per frame, even with no detections."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .association import AssociationConfig, associate
from .boxes import Detection, iou
from .kalman_filter import measurement
from .track import State, Track


@dataclass(frozen=True)
class TrackerConfig:
    confirm_hits: int = 3
    tentative_misses: int = 1
    max_misses: int = 8
    fragment_iou: float | None = .2
    association: AssociationConfig = AssociationConfig()

    def __post_init__(self):
        counts = (self.confirm_hits, self.tentative_misses, self.max_misses)
        if any(type(n) is not int or n < 0 for n in counts) or not self.confirm_hits:
            raise ValueError("Require positive confirmation count and nonnegative miss limits")
        if self.fragment_iou is not None and not 0 < self.fragment_iou <= 1:
            raise ValueError("Expected fragment IoU in (0, 1] or None")


def is_fragment(a, b, threshold):
    """A narrow seam fragment can overlap the full bike below the NMS threshold."""
    if a.class_id != b.class_id:
        return False
    x1, y1, x2, y2 = a.xyxy
    left, top, right, bottom = b.xyxy
    w, h = x2 - x1, y2 - y1
    width, height = right - left, bottom - top
    # Either observation can be the narrow fragment. Require aligned wheel
    # positions and substantial horizontal containment, not just overlap.
    return (min(x2, right) - max(x1, left) >= .75 * min(w, width)
            and ((w <= .9 * width and h >= height) or (width <= .9 * w and height >= h))
            and abs(y2 - bottom) <= .3 * min(h, height)
            and iou(a.xyxy, b.xyxy) >= threshold)


class Tracker:
    def __init__(self, config=TrackerConfig()):
        self.config = config
        self.tracks: list[Track] = []
        self._next_id = 1
        self._time = None

    def step(self, detections: Sequence[Detection], timestamp_s: float) -> list[Track]:
        """Return live references to confirmed tracks observed in this frame."""
        if not np.isfinite(timestamp_s) or (self._time is not None and timestamp_s <= self._time):
            raise ValueError("Supply strictly increasing timestamps in seconds")
        for detection in detections:
            measurement(detection.xyxy)  # validate before mutating any state
        if self._time is not None:
            for track in self.tracks:
                track.predict(timestamp_s - self._time)
        self._time = timestamp_s
        matches, missed, new = associate(
            self.tracks, detections, timestamp_s, self.config.association)
        for i, j in matches:
            self.tracks[i].observe(detections[j], timestamp_s)
        for i in missed:
            self.tracks[i].miss()
        self.tracks = [t for t in self.tracks if t.state != State.DELETED]
        # Only veto duplicate births. Never merge existing IDs during a crossing.
        observed = [t.last for t in self.tracks if t.state == State.CONFIRMED]
        for j in new:
            threshold = self.config.fragment_iou
            if threshold is not None and any(is_fragment(detections[j], b, threshold)
                                             for b in observed):
                continue
            self.tracks.append(Track(self._next_id, detections[j], timestamp_s, self.config))
            self._next_id += 1
        return [t for t in self.tracks if t.state == State.CONFIRMED]
