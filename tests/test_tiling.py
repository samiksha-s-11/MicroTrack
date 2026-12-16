import numpy as np
import pytest

from src.compare_detection import score, small
from src.detector import Detection
from src.tiling import TiledDetector, project, starts, suppress


def bike(box, confidence=.8):
    return Detection(50, box, 3, "motorcycle", confidence)


def test_grid_coverage():
    assert starts(1280, 720, 160) == [0, 560]
    assert starts(720, 720, 160) == [0]
    assert starts(500, 720, 160) == [0]
    assert starts(1500, 720, 160) == [0, 560, 780]
    for invalid in (-1, 720):
        with pytest.raises(ValueError):
            starts(720, 720, invalid)


def test_project_clips_and_keeps_precision():
    assert project(bike((2.3, 1, 80, 90)), 10, 30, 70, 80) == bike((12.3, 31, 70, 80))
    assert project(bike((20, 20, 25, 30)), 80, 40, 90, 80) is None


def test_overlap_from_four_crops():
    class Fake:
        last_inference_ms = 2

        def detect(self, frame, frame_index):
            y, x = frame[0, 0, :2].astype(int)
            return [bike((45-x, 45-y, 55-x, 55-y), .9 if x and y else .7)]

    image = np.zeros((100, 100, 3), np.uint8)
    image[:, :, :2] = np.indices((100, 100)).transpose(1, 2, 0)
    detector = TiledDetector(Fake(), size=60, overlap=20)
    assert detector.detect(image, 50) == [bike((45, 45, 55, 55), .9)]
    assert len(detector.last_candidates) == 4
    assert detector.last_inference_ms == 8


def test_nms_preserves_neighbors_and_other_classes():
    best = bike((0, 0, 20, 20))
    neighbor = bike((14, 0, 34, 20))
    bicycle = Detection(50, best.xyxy, 1, "bicycle", .7)
    assert suppress([bike((2, 1, 20, 20), .5), best, neighbor, bicycle]) == [
        best, neighbor, bicycle]
    assert suppress([]) == []


def test_evaluation_counts_duplicates_and_misses():
    box = (50, 330, 70, 350)
    labels = [box, (100, 350, 140, 370)]
    assert small(box) and not small(labels[1])
    assert score(labels, [bike(box), bike(box, .9), bike((5, 5, 10, 10))]) == {
        "matches": [[1, 0]], "fp": [0], "fn": [1], "excluded": [2]}


def test_scoring_bands_do_not_double_count():
    near = (400, 330, 420, 350)
    far = (400, 310, 420, 330)
    predictions = [bike(near), bike(far)]
    assert score([near], predictions)["excluded"] == [1]
    assert score([far], predictions, distant=True)["excluded"] == [0]
