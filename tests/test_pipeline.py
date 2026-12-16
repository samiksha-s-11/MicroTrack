"""Offline pipeline integration. Only the neural predictions are simulated."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src import main
from src.boxes import Detection
from src.motion_filter import Motion
from src.track import State
from src.video_processor import encoder
from src.visualization import annotate, color


def test_render_policy():
    frame = np.zeros((720, 1280, 3), np.uint8)
    tracks, decisions = [], {}
    for i, (state, motion) in enumerate([
        (State.TENTATIVE, Motion.MOVING), (State.LOST, Motion.MOVING),
        (State.DELETED, Motion.MOVING), (State.CONFIRMED, Motion.STATIONARY),
        (State.CONFIRMED, Motion.PAUSED), (State.CONFIRMED, Motion.UNCERTAIN),
        (State.CONFIRMED, None), (State.CONFIRMED, Motion.MOVING),
        (State.CONFIRMED, Motion.MOVING),
    ]):
        x = 100*i
        last = Detection(0 if i == 7 else 1, (x, 40, x+20, 70), 3, "motorcycle", .8)
        tracks.append(SimpleNamespace(id=i, state=state, misses=0, last=last))
        decisions[i] = motion
    assert annotate(frame, tracks, decisions, 1) == {8: [800, 40, 820, 70]}
    assert not frame[:, :790].any()
    assert tuple(frame[60, 800]) == color(8)


def test_cli_short_video(tmp_path, monkeypatch):
    source = tmp_path / "short.mp4"
    output = tmp_path / "nested" / "result.mp4"
    image = np.full((720, 1280, 3), 60, np.uint8)
    for x in (50, 320, 1160):
        cv2.circle(image, (x, 45 if x == 320 else 220), 10, (255, 255, 255), -1)
    with encoder(source) as stream:
        for _ in range(14):
            stream.write(image.tobytes())

    class Model:
        last_inference_ms = 0

        def __init__(self, model, confidence, image_size):
            assert (model, confidence, image_size) == ("test.pt", .4, 640)

        def detect(self, tile, index):
            assert tile.shape == (720, 720, 3)
            if tile[220, 50, 0] < 200:  # right crop
                return []
            x = 100 + 5*index
            return [Detection(index, (x, 300, x+20, 330), 3, "motorcycle", .9),
                    Detection(index, (400, 300, 420, 330), 3, "motorcycle", .9)]

    monkeypatch.setattr(main, "Detector", Model)
    main.main(["--input", str(source), "--output", str(output),
               "--confidence", ".4", "--model", "test.pt"])
    log = [json.loads(line) for line in output.with_suffix(".audit.jsonl").read_text().splitlines()]
    assert len(log) == 14 and not any(r["drawn"] for r in log[:5])
    assert log[-1]["drawn"] == {"1": [165, 300, 185, 330]}
    video = cv2.VideoCapture(str(output))
    try:
        assert video.get(cv2.CAP_PROP_FPS) == 10
        for i in range(14):
            ok, frame = video.read()
            assert ok and frame.shape == image.shape
            assert video.get(cv2.CAP_PROP_POS_MSEC) == pytest.approx(i*100)
        assert frame[310, 165].max() > 150
        assert not video.read()[0]
    finally:
        video.release()


@pytest.mark.parametrize("options", [
    ["--confidence", "1.5"], ["--confirm-hits", "0"], ["--max-misses", "-1"],
    ["--overlap", "720"], ["--output", "bad.avi"], ["--nms", "0"],
    ["--input", "nonexistent.mp4"],
])
def test_cli_invalid_arguments(tmp_path, options):
    source = tmp_path / "input.mp4"
    source.touch()
    with pytest.raises(SystemExit) as exc:
        main.main(["--input", str(source), *options])
    assert exc.value.code == 2


def test_cli_protects_input(tmp_path):
    source = tmp_path / "test.mp4"
    source.write_bytes(b"original")
    with pytest.raises(SystemExit):
        main.main(["--input", str(source), "--output", str(source)])
    assert source.read_bytes() == b"original"
