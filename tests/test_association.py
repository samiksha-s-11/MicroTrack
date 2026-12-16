import pytest

from src.association import AssociationConfig, associate, pair_cost
from src.boxes import Detection
from src.tracker import Tracker, TrackerConfig


def box(x, width=20, label=3):
    return Detection(0, (x, 10, x+width, 50), label, "motorcycle", .7)


def test_gates_and_explicit_unmatched():
    tracker = Tracker()
    tracker.step([box(0), box(100)], 0)
    for t in tracker.tracks:
        t.predict(.1)
    cfg = AssociationConfig()
    observations = [box(105), box(300), box(1, label=1), box(0, width=55)]
    assert associate(tracker.tracks, observations, .1, cfg) == ([(1, 0)], [0], [1, 2, 3])
    assert associate([], observations, .1, cfg) == ([], [], [0, 1, 2, 3])
    assert associate(tracker.tracks, [], .1, cfg) == ([], [0, 1], [])


def test_global_assignment_avoids_greedy_conflict():
    tracker = Tracker()
    tracker.step([box(50), box(65)], 0)
    for t in tracker.tracks:
        t.predict(.1)
    matches, _, _ = associate(tracker.tracks, [box(56), box(42)], .1, AssociationConfig())
    assert matches == [(0, 1), (1, 0)]


def test_direction_cost_and_recovery_limit():
    tracker = Tracker(TrackerConfig(confirm_hits=1))
    t = tracker.step([box(50)], 0)[0]
    t.filter.x[2] = 10
    t.predict(.1)
    direction = AssociationConfig(weights=(0, 0, 1, 0))
    assert pair_cost(t, box(60), .1, direction) == pytest.approx(0)
    assert pair_cost(t, box(40), .1, direction) == pytest.approx(1)
    cfg = AssociationConfig(recovery_cost=.01)
    assert associate([t], [box(60)], .1, cfg)[0] == [(0, 0)]
    t.miss()
    assert associate([t], [box(60)], .1, cfg) == ([], [0], [0])


def test_invalid_settings():
    with pytest.raises(ValueError):
        AssociationConfig(weights=(0, 0, 0, 0))
    with pytest.raises(ValueError):
        TrackerConfig(confirm_hits=0)
