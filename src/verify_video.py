"""Read-only acceptance checks for the original 1,200-frame MicroTrack clip."""

import json
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import cv2
import imageio_ffmpeg

from .visualization import annotate


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(source, output):
    # Strict independent decoder pass. Do not rely on the MP4 header count.
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-xerror",
                    "-err_detect", "explode", "-i", str(output), "-f", "null", "-"],
                   check=True)
    original = cv2.VideoCapture(str(source))
    rendered = cv2.VideoCapture(str(output))
    counts = Counter()
    lowest = float("inf")
    empty = 0
    try:
        for cap in (original, rendered):
            check(cap.isOpened(), "Could not open video")
            check(cap.get(cv2.CAP_PROP_FRAME_COUNT) == 1200, "Wrong frame count")
            check(cap.get(cv2.CAP_PROP_FPS) == 10, "Wrong frame rate")
        codec = int(rendered.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode()
        with output.with_suffix(".audit.jsonl").open(encoding="utf-8") as log:
            for i in range(1200):
                ok, raw = original.read()
                decoded, result = rendered.read()
                check(ok and decoded and result.shape == raw.shape == (720, 1280, 3),
                      f"Missing or malformed frame {i}")
                row = json.loads(next(log))
                check(row["frame"] == i and abs(row["seconds"] - i/10) < .0001,
                      f"Wrong audit time at {i}")
                for cap in (original, rendered):
                    check(abs(cap.get(cv2.CAP_PROP_POS_MSEC) - i*100) < .1,
                          f"Wrong presentation time at {i}")
                eligible = []
                for key, (state, seen, box, motion) in row["states"].items():
                    counts[motion or state] += 1
                    if state == "confirmed" and motion == "moving" and seen == i:
                        last = SimpleNamespace(frame_index=seen, xyxy=box)
                        eligible.append(SimpleNamespace(id=int(key), last=last, state=state, misses=0))
                check({str(t.id) for t in eligible} == set(row["drawn"]), f"Wrong IDs at {i}")
                empty += not eligible
                # Reconstruct using only independently selected eligible records.
                drawn = annotate(raw, eligible, {t.id: "moving" for t in eligible}, i)
                check({str(k): v for k, v in drawn.items()} == row["drawn"], f"Wrong boxes at {i}")
                quality = cv2.PSNR(raw, result)
                lowest = min(lowest, quality)
                check(quality > 28, f"Unexpected image difference at {i}: {quality:.2f} dB")
            check(not log.readline(), "Excess audit records")
        check(not original.read()[0] and not rendered.read()[0], "Excess video frames")
    finally:
        original.release()
        rendered.release()
    print(f"{codec}, 1200 frames, 1280x720, 10 FPS, 120 s, {empty} unannotated frames")
    print(f"Minimum reconstruction PSNR {lowest:.2f} dB. Audit totals: {dict(counts)}")


if __name__ == "__main__":
    verify(Path("input/traffic_video.mp4"), Path("output/annotated_video.mp4"))
