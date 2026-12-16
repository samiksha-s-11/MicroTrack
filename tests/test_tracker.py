import pytest

from src.boxes import Detection
from src.tracker import State, Tracker, TrackerConfig


def bike(i, x, y=20):
    return Detection(i, (x, y, x+16, y+24), 3, "motorcycle", .8)


def test_confirmation_streak_and_new_id():
    tracker = Tracker()
    assert tracker.step([bike(0, 10)], 0) == []
    t = tracker.tracks[0]
    assert t.state == State.TENTATIVE
    tracker.step([], .1)
    for i in range(2, 5):
        live = tracker.step([bike(i, 10+i)], i/10)
        assert live == ([t] if i == 4 else [])
    tracker.step([bike(5, 15), bike(5, 200)], .5)
    assert [v.id for v in tracker.tracks] == [1, 2]
    assert t.hits == 5 and t.age == 6


def test_crossing_opposite_directions_with_shuffled_input():
    tracker = Tracker()
    for i in range(16):
        a, b = bike(i, 5+9*i), bike(i, 140-9*i)
        live = tracker.step([b, a] if i % 2 else [a, b], i/10)
        if i >= 2:
            assert {t.id: t.last for t in live} == {1: a, 2: b}


def test_recovery_at_miss_limit_and_permanent_retirement():
    tracker = Tracker(TrackerConfig(max_misses=2))
    for i in range(3):
        live = tracker.step([bike(i, 8*i)], .1*i)
    t = live[0]
    for i in (3, 4):
        assert tracker.step([], i/10) == []
        assert t.state == State.LOST and t.misses == i-2
    assert t.xyxy[0] > 25 and len(t.history) == 3
    assert tracker.step([bike(5, 40)], .5) == [t]
    assert t.state == State.CONFIRMED and t.misses == 0
    for i in (6, 7, 8):
        tracker.step([], i/10)
    assert t.state == State.DELETED and tracker.tracks == []
    tracker.step([bike(9, 72)], .9)
    assert tracker.tracks[0].id == 2


def test_variable_timestamps_and_invalid_input_are_atomic():
    tracker = Tracker(TrackerConfig(confirm_hits=1))
    for i, ts in enumerate([0., .1, .25, .32, .57]):
        assert tracker.step([bike(i, 100*ts)], ts)[0].id == 1
    with pytest.raises(ValueError):
        tracker.step([], .57)
    with pytest.raises(ValueError):
        tracker.step([bike(5, float("nan"))], .6)
    assert tracker.tracks[0].age == 5


def test_single_hit_expires_and_unrelated_detection_starts_new_track():
    tracker = Tracker(TrackerConfig(tentative_misses=0))
    tracker.step([bike(0, 5)], 0)
    t = tracker.tracks[0]
    tracker.step([bike(1, 300)], .1)
    assert t.state == State.DELETED
    assert [v.id for v in tracker.tracks] == [2]


@pytest.mark.parametrize("threshold,count", [(.2, 2), (None, 3)])
def test_fragment_veto_does_not_block_adjacent_bike(threshold, count):
    tracker = Tracker(TrackerConfig(fragment_iou=threshold))
    for i in range(3):
        tracker.step([bike(i, 30)], i/10)
    fragment = Detection(3, (30, 10, 40, 44), 3, "motorcycle", .6)
    tracker.step([bike(3, 30), fragment, bike(3, 44)], .3)
    assert len(tracker.tracks) == count
    assert tracker.tracks[-1].last == bike(3, 44)
