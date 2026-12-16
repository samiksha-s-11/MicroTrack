"""Short real-video diagnostic. No motion classification or video export."""

import json
from dataclasses import asdict
from pathlib import Path

import cv2

from .detector import Detector
from .tiling import TiledDetector
from .tracker import State, Tracker, TrackerConfig


def main():
    detector = TiledDetector(Detector())
    tracker = Tracker()
    control = Tracker(TrackerConfig(fragment_iou=None))
    video = cv2.VideoCapture("input/traffic_video.mp4")
    rows = []
    ids, confirmed = set(), set()
    try:
        for i in range(60):
            ok, frame = video.read()
            if not ok:
                raise OSError(f"Could not read frame {i}")
            now = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            detections = detector.detect(frame, i)
            lost = {t.id: t.misses for t in tracker.tracks if t.state == State.LOST}
            live = tracker.step(detections, now)
            baseline = control.step(detections, now)
            ids.update(t.id for t in tracker.tracks)
            confirmed.update(t.id for t in live)
            rows.append(dict(
                frame=i, seconds=now, detections=list(map(asdict, detections)),
                observed={t.id: t.last.xyxy for t in live},
                without_veto={t.id: t.last.xyxy for t in baseline},
                recovered_after={t.id: lost[t.id] for t in live if t.id in lost},
            ))
    finally:
        video.release()
    path = Path("output/tracker_check.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"{len(rows)} frames, {sum(len(r['detections']) for r in rows)} detections")
    print(f"{len(ids)} IDs created, {len(confirmed)} ever confirmed")
    print(f"{sum(len(r['observed']) for r in rows)} confirmed observations")
    print("Recovery events (frame, ID, prior misses):", [
        (r["frame"], key, gap) for r in rows for key, gap in r["recovered_after"].items()
    ])


if __name__ == "__main__":
    main()
