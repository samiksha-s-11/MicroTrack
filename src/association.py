"""Gated frame-to-frame association. SciPy solves only the final assignment."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .boxes import iou
from .kalman_filter import measurement
from .track import State


@dataclass(frozen=True)
class AssociationConfig:
    # Centre, overlap loss, direction, size. Normalize weights before use.
    weights: tuple[float, float, float, float] = (.45, .30, .15, .10)
    max_cost: float = .78
    recovery_cost: float = .65
    max_size_ratio: float = 2.5
    max_displacement_rate: float = 400.  # pixels per second
    gate_sigma: float = 3.
    jitter: float = 6.  # pixels of allowance on observed displacement

    def __post_init__(self):
        if (len(self.weights) != 4 or not np.isfinite(self.weights).all()
                or min(self.weights) < 0 or sum(self.weights) <= 0):
            raise ValueError("Expected four finite nonnegative weights with positive sum")
        limits = (self.max_size_ratio, self.gate_sigma, self.max_displacement_rate, self.jitter)
        if (not np.isfinite(limits).all() or self.max_size_ratio <= 1
                or self.gate_sigma <= 0 or self.max_displacement_rate <= 0 or self.jitter < 0
                or not 0 < self.max_cost <= 1 or not 0 < self.recovery_cost <= 1):
            raise ValueError("Invalid association limits")


def pair_cost(track, detection, now, cfg):
    if track.last.class_id != detection.class_id:
        return np.inf
    kf = track.filter
    z = measurement(detection.xyxy)
    delta = z[:2] - measurement(track.last.xyxy)[:2]
    travel = np.linalg.norm(delta)
    if travel > cfg.max_displacement_rate * (now - track.last_seen) + cfg.jitter:
        return np.inf

    ratio = np.max(np.maximum(z[2:] / kf.x[4:], kf.x[4:] / z[2:]))
    if ratio > cfg.max_size_ratio:
        return np.inf
    # Both axes have equal, independent centre variance in this filter.
    radius = cfg.gate_sigma * np.sqrt(kf.P[0, 0] + kf.R[0, 0])
    distance = np.linalg.norm(z[:2] - kf.x[:2]) / radius
    if distance > 1:
        return np.inf

    # Direction is unreliable for displacements comparable to pixel jitter.
    velocity = kf.x[2:4]
    norm = np.linalg.norm(velocity)
    direction = 0.
    if travel > cfg.jitter and norm > 0:
        cosine = np.clip(delta @ velocity / (travel * norm), -1., 1.)
        direction = (1 - cosine) / 2
    terms = (distance, 1 - iou(track.predicted_box, detection.xyxy),
             direction, np.log(ratio) / np.log(cfg.max_size_ratio))
    return float(np.average(terms, weights=cfg.weights))


def associate(tracks, detections, now, cfg):
    """Return matched index pairs, unmatched track indices and unused detections."""
    n, m = len(tracks), len(detections)
    if not n or not m:
        return [], list(range(n)), list(range(m))
    # Each row can independently choose its own miss. Invalid edges cannot
    # steal a column from a valid match and then get rejected after solving.
    costs = np.full((n, m + n), np.inf)
    for i, track in enumerate(tracks):
        limit = cfg.recovery_cost if track.state == State.LOST else cfg.max_cost
        costs[i, m + i] = limit
        for j, detection in enumerate(detections):
            cost = pair_cost(track, detection, now, cfg)
            if cost < limit:
                costs[i, j] = cost
    rows, columns = linear_sum_assignment(costs)
    matches = [(i, j) for i, j in zip(rows.tolist(), columns.tolist()) if j < m]
    used = {j for _, j in matches}
    return matches, rows[columns >= m].tolist(), [j for j in range(m) if j not in used]
