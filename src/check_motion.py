"""Replay saved Phase 5 observations and drift measurements without video I/O."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .boxes import Detection
from .motion_filter import Motion, MotionVerifier
from .tracker import Tracker


def replay(samples):
    tracker, verifier = Tracker(), MotionVerifier()
    results = []
    for timestamp, detections, shift in samples:
        tracker.step(detections, timestamp)
        results.append(verifier.update(tracker.tracks, timestamp, shift))
    counts = Counter(state.value for row in results for state in row.values())
    ids = {i for row in results for i, state in row.items() if state == Motion.MOVING}
    print(len(results), "frames", dict(counts), len(ids), "IDs ever moving")
    return results


def control_samples(offsets, shifts):
    """Synthetic bike-sized boxes following measured held-out landmark motion."""
    for i, (point, shift) in enumerate(zip(offsets, shifts)):
        detections = []
        if np.isfinite(point).all():
            x, y = point + 100
            detections.append(Detection(i, (x, y, x+20, y+30), 3, "motorcycle", .6))
        yield i / 10, detections, shift


def main():
    data = np.loadtxt("reports/drift.csv", delimiter=",", skiprows=1)
    shifts = data[:, 1:3]
    for name, points in (("sign", data[:, 3:5]), ("curb", data[:, 5:7])):
        residual = np.linalg.norm(points - shifts, axis=1)
        print(name, "residual p50/p95/max:", np.nanpercentile(residual, [50, 95, 100]))
        replay(control_samples(points, shifts))
    rows = json.loads(Path("output/tracker_check.json").read_text())
    decisions = replay((row["seconds"], [Detection(**d) for d in row["detections"]],
                        shifts[row["frame"]]) for row in rows)
    if any(set(map(str, result)) != set(row["observed"])
           for row, result in zip(rows, decisions)):
        raise ValueError("Phase 5 observed IDs changed during replay")
    print("Observed IDs match the Phase 5 diagnostic on every frame.")


if __name__ == "__main__":
    main()
