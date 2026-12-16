"""Time one normal CPU run with temporary measurement hooks and separate output."""

import hashlib
import json
import os
from collections import Counter
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import psutil

from . import video_processor as pipeline
from .detector import Detector
from .tiling import TiledDetector


def digest(file):
    with open(file, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path.cwd()))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    source = Path("input/traffic_video.mp4")
    destination = Path("output/phase8/profile.mp4")
    process = psutil.Process()
    seconds, calls = Counter(), Counter()

    def timer(fn, name):
        @wraps(fn)
        def timed(*args, **kwargs):
            start = perf_counter()
            result = fn(*args, **kwargs)
            seconds[name] += perf_counter() - start
            calls[name] += 1
            if name == "tiled":
                seconds["forward"] += args[0].last_inference_ms / 1000
            return result
        return timed

    def cpu_seconds():
        t = process.cpu_times()
        return t.user + t.system

    with ExitStack() as hooks:
        for obj, attr, name in [
            (Detector, "detect", "detector"),
            (TiledDetector, "detect", "tiled"),
            (pipeline.CameraDrift, "estimate", "drift"),
            (pipeline.Tracker, "step", "tracking"),
            (pipeline.MotionVerifier, "update", "motion"),
            (pipeline, "annotate", "drawing"),
        ]:
            hooks.enter_context(patch.object(obj, attr, timer(getattr(obj, attr), name)))
        cpu_start = cpu_seconds()
        start = perf_counter()
        detector = TiledDetector(Detector())
        seconds["load"] = perf_counter() - start
        frames = pipeline.process_video(source, destination, detector)
        elapsed = perf_counter() - start
        cpu = cpu_seconds() - cpu_start
        memory = process.memory_info()

    seconds["tile_overhead"] = seconds["tiled"] - seconds["detector"]
    seconds["other"] = elapsed - sum(seconds[k] for k in
                                     ("load", "tiled", "drift", "tracking", "motion", "drawing"))
    cap = cv2.VideoCapture(str(destination))
    try:
        decoded = 0
        while cap.read()[0]:
            decoded += 1
    finally:
        cap.release()
    if decoded != frames or frames != 1200 or calls["detector"] != 2 * frames:
        raise RuntimeError("Unexpected video or detector call count")
    prior = Path("output/annotated_video.audit.jsonl")
    audit = digest(destination.with_suffix(".audit.jsonl"))
    report = dict(frames=frames, elapsed_s=elapsed, fps=frames/elapsed, seconds=seconds,
                  calls=calls, cpu_s=cpu, logical_cpus=psutil.cpu_count(),
                  peak_working_set_bytes=getattr(memory, "peak_wset", None),
                  ram_bytes=psutil.virtual_memory().total, input_sha256=digest(source),
                  model_sha256=digest("yolo11n.pt"), audit_sha256=audit,
                  same_as_phase7=digest(prior) == audit if prior.exists() else None)
    text = json.dumps(report, indent=2)
    destination.with_suffix(".json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
