import cv2
import numpy as np
import pytest

from src.boxes import Detection
from src.camera_drift import CameraDrift
from src.motion_filter import Motion, MotionConfig, MotionVerifier
from src.tracker import State, Tracker


def simulate(positions, offsets=None, confidence=.7, config=MotionConfig(), times=None):
    tracker = Tracker()
    verifier = MotionVerifier(config)
    results = []
    for i, point in enumerate(positions):
        ts = i / 10 if times is None else times[i]
        detections = []
        if point is not None:
            x, y = point
            detections.append(Detection(i, (x, y, x+18, y+26), 3, "motorcycle", confidence))
        tracker.step(detections, ts)
        shift = (0, 0) if offsets is None else offsets[i]
        results.append(verifier.update(tracker.tracks, ts, shift))
    return results


def test_stationary_jitter_and_isolated_outlier():
    points = np.random.default_rng(42).uniform(-2, 2, size=(100, 2)) + 50
    points[54] += 8
    states = simulate(points)
    assert all(Motion.MOVING not in row.values() for row in states)
    assert states[-1] == {1: Motion.STATIONARY}


def test_single_displacement_is_not_motion():
    states = simulate([(50, 50)] * 12 + [(60, 50)] * 60)
    assert all(Motion.MOVING not in row.values() for row in states)


def test_slow_movement_accumulates_despite_jitter():
    points = [(50 + .2*i + .25*(-1)**i, 40) for i in range(61)]
    states = simulate(points)
    assert states[10] == {1: Motion.UNCERTAIN}
    assert all(row == {1: Motion.MOVING} for row in states[-8:])


def test_one_pixel_per_second_requires_persistent_evidence():
    states = simulate([(40 + i/10, 60) for i in range(56)])
    assert states[30] == {1: Motion.UNCERTAIN}
    assert states[-1] == {1: Motion.MOVING}


def test_normal_motion_and_irregular_timestamps():
    times = [0, .04, .12, .18, .24, .29, .4, .55, .68]
    states = simulate([(20+40*t, 30+10*t) for t in times], times=times)
    assert states[5] == {1: Motion.UNCERTAIN}
    assert states[-1] == {1: Motion.MOVING}


def test_stop_and_restart_preserve_identity():
    positions = [(50 + 3*min(i, 20) + 3*max(0, i-35), 50) for i in range(50)]
    states = simulate(positions)
    assert states[20] == states[-1] == {1: Motion.MOVING}
    assert states[34] == {1: Motion.PAUSED}
    assert all(list(row) == [1] for row in states[2:])


def test_prolonged_stop_expires_without_deletion():
    states = simulate([(50+2*min(i, 15), 60) for i in range(90)])
    assert states[15] == {1: Motion.MOVING}
    assert states[-1] == {1: Motion.STATIONARY}


def test_occlusion_uses_observations_and_preserves_id():
    points = [None if 12 <= i <= 16 else (30+3*i, 40) for i in range(28)]
    states = simulate(points)
    assert states[11] == states[-1] == {1: Motion.MOVING}
    assert states[12:17] == [{}]*5


def test_uncertain_if_sparse_low_confidence_or_camera_unknown():
    points = [(20+4*i, 50) for i in range(15)]
    assert simulate(points[:5])[-1] == {1: Motion.UNCERTAIN}
    assert simulate(points, confidence=.2)[-1] == {1: Motion.UNCERTAIN}
    assert simulate(points, [(0, 0)]*14 + [None])[-1] == {1: Motion.UNCERTAIN}
    assert simulate(points, config=MotionConfig(displacement=100))[-1] == {1: Motion.UNCERTAIN}


def test_camera_drift_reversal_with_one_obscured_landmark():
    ref = np.random.default_rng(3).integers(0, 256, (100, 180, 3), dtype=np.uint8)
    camera = CameraDrift(ref, [(14, 20, 42, 50), (70, 20, 100, 50), (125, 20, 158, 50)])
    offsets, positions = [], []
    for i in range(75):
        dx, dy = round(3*np.sin(i/8)), round(8*np.sin(i/12))
        frame = cv2.warpAffine(ref, np.float32([[1, 0, dx], [0, 1, dy]]), (180, 100))
        frame[:, 115:] = 0
        offsets.append(camera.estimate(frame))
        np.testing.assert_array_equal(offsets[-1], [dx, dy])
        positions.append((60+dx, 60+dy))
    assert camera.estimate(np.zeros_like(ref)) is None
    assert any(row.get(1) == Motion.MOVING for row in simulate(positions))
    fixed = simulate(positions, offsets)
    assert all(Motion.MOVING not in row.values() for row in fixed)
    assert fixed[-1] == {1: Motion.STATIONARY}
    moving = [(x+.3*i, y) for i, (x, y) in enumerate(positions)]
    assert simulate(moving, offsets)[-1] == {1: Motion.MOVING}


def test_verifier_preserves_tracker_states():
    tr, verifier = Tracker(), MotionVerifier()
    for i in range(20):
        ds = [Detection(i, (5*i, 0, 5*i+12, 20), 3, "motorcycle", .8)] if i < 10 else []
        tr.step(ds, i/10)
        if i == 0:
            track = tr.tracks[0]
        before = track.state
        result = verifier.update(tr.tracks, i/10, (0, 0))
        assert track.state == before
        if i < 2 or i >= 10:
            assert result == {}
    assert track.state == State.DELETED
    assert not verifier._last_motion


def test_settings_validation():
    with pytest.raises(ValueError):
        MotionConfig(min_samples=2)
    with pytest.raises(ValueError):
        MotionConfig(min_confidence=1.1)
