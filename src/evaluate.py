"""Phase 8 fixed experiments. Does not change any production defaults."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .association import AssociationConfig
from .boxes import Detection, iou
from .check_motion import control_samples
from .compare_detection import score, small
from .motion_filter import Motion, MotionConfig, MotionVerifier
from .tracker import Tracker, TrackerConfig


def detection_scores():
    def labels(file):
        return {r["frame"]: r["boxes"] for r in json.loads(Path(file).read_text())}

    bands = [labels("reports/annotations.json"), labels("reports/distant.json")]
    saved = json.loads(Path("reports/comparison.json").read_text())["results"]
    reference = [r["frame"] for r in json.loads(Path("reports/baseline.json").read_text())["frames"]]
    if len(reference) != 25 or any(list(band) != reference for band in bands):
        raise ValueError("Frame mismatch in annotation files")
    output = {}
    for name, rows in saved.items():
        if [r["frame"] for r in rows] != reference:
            raise ValueError("Prediction frame mismatch")
        for confidence in (.25, .35):
            counts = Counter()
            for row in rows:
                ds = [Detection(**d) for d in row["detections"] if d["confidence"] >= confidence]
                for distant, band in enumerate(bands):
                    truth = band[row["frame"]]
                    result = score(truth, ds, threshold=.5, distant=bool(distant))
                    counts["tp"] += len(result["matches"])
                    counts["fn"] += len(result["fn"])
                    counts["small_hits"] += sum(small(truth[i]) for _, i in result["matches"])
                    counts["small_total"] += sum(map(small, truth))
                    counts["distant_hits"] += distant * len(result["matches"])
                    for j in result["fp"]:
                        counts["fp"] += 1
                        best = max((iou(ds[j].xyxy, b) for b in truth), default=0)
                        if best >= .5:
                            counts["duplicate"] += 1
                        elif best > 0:
                            counts["partial_overlap"] += 1
                        else:
                            counts["no_overlap"] += 1
            tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
            output[f"{name}_{confidence}"] = dict(counts, precision=tp/(tp+fp),
                                                   recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn))
    return output


def audit_events(path):
    """Count lifecycle transitions only. Track numbers are not identity labels."""
    previous = {}
    created, confirmed, visible = set(), set(), set()
    gaps, decisions = Counter(), Counter()
    with path.open(encoding="utf-8") as log:
        n = 0
        for line in log:
            row = json.loads(line)
            if row["frame"] != n:
                raise ValueError("Nonsequential audit")
            created.update(row["states"])
            visible.update(row["drawn"])
            for key, (state, seen, _, motion) in row["states"].items():
                if state == "confirmed":
                    confirmed.add(key)
                    decisions[motion] += 1
                    if key in previous and previous[key][0] == "lost":
                        gaps[seen - previous[key][1] - 1] += 1
            previous = row["states"]
            n += 1
    if n != 1200:
        raise ValueError("Expected the entire clip")
    return dict(created=len(created), confirmed=len(confirmed), drawn_ids=len(visible),
                recovered=sum(gaps.values()), missed_frames=dict(sorted(gaps.items())),
                decisions=decisions)


def bike(i, x, y):
    return Detection(i, (x, y, x+16, y+24), 3, "motorcycle", .8)


def crossing(config, speed, gap, seed):
    """Two visible synthetic identities with shuffled input and ±2 px noise."""
    rng = np.random.default_rng(seed)
    tracker = Tracker(config)
    last_id = {}
    seen = switches = available = 0
    pre_gap = post_gap = None
    for i in range(32):
        truth = {}
        for label in rng.permutation(2):
            if label == 0 and 14 <= i < 14 + gap:
                continue
            dx, dy = rng.uniform(-2, 2, 2)
            x = 500 + (1-2*label)*speed*(i-15.5)
            truth[bike(i, x+dx, 300+dy)] = label
        available += len(truth)
        for track in tracker.step(list(truth), i/10):
            label = truth[track.last]
            if label == 0 and gap:
                if i == 13:
                    pre_gap = track.id
                if i == 14 + gap:
                    post_gap = track.id
            if label in last_id and track.id != last_id[label]:
                switches += 1
            last_id[label] = track.id
            seen += 1
    return Counter(available=available, confirmed=seen, id_changes=switches,
                   both_seen=int(len(last_id) == 2),
                   gap_restored=int(pre_gap is not None and pre_gap == post_gap))


def tracking_trials():
    configs = {
        "default": TrackerConfig(),
        "iou_cost": TrackerConfig(association=AssociationConfig(weights=(0, 1, 0, 0))),
        "hits5": TrackerConfig(confirm_hits=5),
        "miss4": TrackerConfig(max_misses=4),
    }
    trials = {}
    for name, cfg in configs.items():
        trials[name] = {}
        for speed, gap in [(5, 0), (15, 0), (5, 6), (5, 10)]:
            totals = Counter()
            for seed in range(20):
                totals.update(crossing(cfg, speed, gap, seed))
            trials[name][f"speed{speed}_gap{gap}"] = dict(totals)
    return trials


def movement(samples, config=MotionConfig()):
    tracker, verifier = Tracker(), MotionVerifier(config)
    counts = Counter()
    first = None
    ids = set()
    changes = []
    previous = None
    for t, ds, shift in samples:
        tracker.step(ds, t)
        row = verifier.update(tracker.tracks, t, shift)
        ids.update(row)
        current = next(iter(row.values()), "absent")
        if current != previous:
            changes.append((t, current))
            previous = current
        if not row:
            counts["no_decision"] += 1
        for state in row.values():
            counts[state.value] += 1
            if state == Motion.MOVING and first is None:
                first = t
    return dict(counts, first_moving_s=first, confirmed_ids=len(ids), transitions=changes)


def movement_trials():
    drift = np.loadtxt("reports/drift.csv", delimiter=",", skiprows=1)
    if len(drift) != 1200:
        raise ValueError("Expected 1200 reference offsets")
    trial = {}
    for name, points in (("sign", drift[:, 3:5]), ("curb", drift[:, 5:7])):
        trial[name] = movement(control_samples(points, drift[:, 1:3]))
    i = np.arange(100)
    zero = np.zeros((100, 2))
    shifts = np.round(np.column_stack((3*np.sin(i/8), 8*np.sin(i/12))))
    jitter = np.random.default_rng(42).uniform(-2, 2, (100, 2))
    for name, x, noise, correction in [
        ("jitter", 0*i, jitter, zero), ("slow", .1*i, zero, zero),
        ("slow_jitter", .2*i, jitter, zero), ("normal", 3*i, zero, zero),
        ("stop", 3*(np.minimum(i, 30)+np.maximum(i-45, 0)), zero, zero),
        ("gap", 3*i, zero, zero), ("drift_raw", 0*i, shifts, zero),
        ("drift_corrected", 0*i, shifts, shifts),
    ]:
        samples = []
        for j, (dx, dy) in enumerate(noise):
            ds = [] if name == "gap" and 30 <= j < 35 else [bike(j, 50+x[j]+dx, 50+dy)]
            samples.append((j/10, ds, correction[j]))
        trial[name] = movement(samples)
        if name in ("jitter", "slow_jitter", "normal"):
            trial[name+"_9px"] = movement(samples, MotionConfig(displacement=9))
    return trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=Path("output/annotated_video.audit.jsonl"))
    args = parser.parse_args()
    results = dict(detection=detection_scores(), real=audit_events(args.audit),
                   synthetic_tracking=tracking_trials(), movement=movement_trials())
    target = Path("output/phase8/evaluation.json")
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
