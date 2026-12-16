"""Exercise the detector contract without downloading a checkpoint."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.detector import Detection, Detector


def make_detector(tmp_path, monkeypatch, rows, target="motorcycle"):
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    import ultralytics

    model = Mock()
    model.names = {0: "person", 1: "bicycle", 2: "car", 3: target, 5: "bus", 7: "truck"}
    model.predict.return_value = [SimpleNamespace(
        boxes=SimpleNamespace(data=np.array(rows)), speed={"inference": 12.5}
    )]
    monkeypatch.setattr(ultralytics, "YOLO", lambda path: model)
    weights = tmp_path / "test.pt"
    weights.touch()
    return Detector(weights)


@pytest.mark.parametrize("target", ["motorcycle", "motorbike"])
def test_original_coordinates_and_filtering(tmp_path, monkeypatch, target):
    detector = make_detector(tmp_path, monkeypatch, [
        [-4, 2.5, 10, 35, .8, 3],
        [5, 6, 50, 15, .7, 3],
        # Simulate a backend returning excluded classes despite the inference filter.
        *[[0, 0, 8, 9, .99, label] for label in (0, 1, 2, 5, 7)],
        [0, 0, 8, 9, .1, 3],
        [55, 0, 65, 10, .6, 3],
        [np.nan, 0, 5, 10, .6, 3],
    ], target)
    assert detector.detect(np.zeros((30, 40, 3), np.uint8), 42) == [
        Detection(42, (0, 2.5, 10, 30), 3, target, .8),
        Detection(42, (5, 6, 40, 15), 3, target, .7),
    ]
    options = detector.model.predict.call_args.kwargs
    assert options["device"] == "cpu" and options["classes"] == [3]
    assert detector.last_inference_ms == 12.5


def test_empty_and_bad_frames(tmp_path, monkeypatch):
    detector = make_detector(tmp_path, monkeypatch, [])
    assert detector.detect(np.zeros((30, 40, 3), np.uint8), 0) == []
    with pytest.raises(ValueError):
        detector.detect(None, 1)


@pytest.mark.parametrize("kwargs", [{"confidence": -1}, {"image_size": 641}])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        Detector(**kwargs)
