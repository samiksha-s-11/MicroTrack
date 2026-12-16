"""Sequential, constant-rate video processing for the validated fixed view."""

import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import imageio_ffmpeg

from .camera_drift import CameraDrift
from .motion_filter import MotionVerifier
from .tracker import Tracker, TrackerConfig
from .visualization import annotate


@contextmanager
def encoder(path):
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", "1280x720",
        "-framerate", "10", "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        try:
            yield proc.stdin
        finally:
            proc.stdin.close()
    if proc.returncode:
        raise OSError(f"FFmpeg failed with exit code {proc.returncode}")


def process_video(source, destination, detector, config=TrackerConfig()):
    source, destination = Path(source), Path(destination)
    if destination.suffix.lower() != ".mp4" or source.resolve() == destination.resolve():
        raise ValueError("Choose a separate .mp4 output file")
    audit_path = destination.with_suffix(".audit.jsonl")
    if source.resolve() == audit_path.resolve():
        raise ValueError("Audit would overwrite the source")
    destination.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(source))
    start = perf_counter()
    tracker, verifier = Tracker(config), MotionVerifier()
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open {source}")
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 1 or abs(capture.get(cv2.CAP_PROP_FPS) - 10) > .0001:
            raise ValueError("Expected a nonempty constant 10 FPS input")
        # Publish only after all frames are consumed and FFmpeg closes successfully.
        with TemporaryDirectory(dir=destination.parent) as folder:
            video, log = Path(folder)/"render.mp4", Path(folder)/"frames.jsonl"
            with log.open("w", encoding="utf-8") as audit, encoder(video) as stream:
                for i in range(total):
                    ok, frame = capture.read()
                    if not ok:
                        raise OSError(f"Decode failed on frame {i} of {total}")
                    if frame.shape != (720, 1280, 3):
                        raise ValueError("Expected 1280x720 frames for the calibrated landmarks")
                    now = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                    if not abs(now - i / 10) < .0001:
                        raise ValueError(f"Unexpected timestamp {now} s at frame {i}")
                    if i == 0:
                        camera = CameraDrift(frame)
                    offset = camera.estimate(frame)
                    boxes = detector.detect(frame, i)
                    tracker.step(boxes, now)
                    decisions = verifier.update(tracker.tracks, now, offset)
                    drawn = annotate(frame, tracker.tracks, decisions, i)
                    stream.write(frame.tobytes())
                    states = {t.id: [t.state, t.last.frame_index, t.last.xyxy, decisions.get(t.id)]
                              for t in tracker.tracks}
                    audit.write(json.dumps(dict(frame=i, seconds=now, states=states, drawn=drawn)) + "\n")
                    if (i+1) % 100 == 0 or i+1 == total:
                        print(f"{i+1}/{total} frames | {perf_counter()-start:.1f} s elapsed", flush=True)
                if capture.read()[0]:
                    raise OSError("More frames than reported by the input")
            video.replace(destination)
            log.replace(audit_path)
    finally:
        capture.release()
    return total
