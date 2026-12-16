"""Check experiment accounting independently of detector weights and video."""

from src.evaluate import audit_events, bike, crossing, movement
from src.tracker import TrackerConfig

import json


def test_synthetic_occlusion_denominator_and_recovery():
    short = crossing(TrackerConfig(), 5, 6, seed=0)
    assert short["available"] == 58
    assert short["confirmed"] <= short["available"]
    assert short["gap_restored"] == 1
    long = crossing(TrackerConfig(), 5, 10, seed=0)
    assert long["gap_restored"] == 0 and long["id_changes"] >= 1


def test_audit_counts_gap_once_and_separates_display(tmp_path):
    log = tmp_path / "audit.jsonl"
    with log.open("w") as out:
        for i in range(1200):
            states = {}
            if i in (0, 3):
                states["9"] = ["confirmed", i, [0, 0, 5, 5], "uncertain"]
            if i in (1, 2):
                states["9"] = ["lost", 0, [0, 0, 5, 5], None]
            out.write(json.dumps(dict(frame=i, states=states, drawn={})) + "\n")
    result = audit_events(log)
    assert result["missed_frames"] == {2: 1}
    assert result["confirmed"] == 1 and result["drawn_ids"] == 0


def test_movement_counts_missing_separately():
    trial = movement((i/10, [bike(i, 10, 20)], (0, 0)) for i in range(10))
    assert trial["no_decision"] == 2
    assert trial["uncertain"] == 8
    assert trial["first_moving_s"] is None
