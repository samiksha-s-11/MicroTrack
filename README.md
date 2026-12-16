# MicroTrack

Small two-wheeler detection and motion-based tracking for 720p traffic video at
10 FPS. Phase 6 verifies movement separately from track confirmation.
Only confirmed observations labeled `Motion.MOVING` qualify as moving.
Paused, uncertain and stationary IDs remain internal.

## Verify movement

After running the tracker check below, replay its saved observations and the
[measured camera shifts](reports/drift.csv) without running video inference.

```powershell
.\.venv\Scripts\python.exe -m src.check_motion
```

Use one `MotionVerifier` per tracker. Immediately after each `tracker.step`,
including empty frames, call `verifier.update(tracker.tracks, timestamp_s, offset)`.
It returns a dictionary mapping currently observed confirmed IDs to decisions.
Use the same timestamp for both calls. Supply the frame's translation from
`CameraDrift(reference).estimate(frame)`, keeping one fixed reference per clip.
Missing compensation produces uncertainty. See [Phase 6](reports/phase6.md)
for thresholds, drift assumptions and validation limits.

## Check the tracker

After setup and weight download below, run the first 60 consecutive frames.

```powershell
$env:YOLO_CONFIG_DIR = "$PWD"
$env:YOLO_OFFLINE = "true"
.\.venv\Scripts\python.exe -m src.check_tracker
```

The check writes observed IDs, raw detections, recovery gaps and a duplicate
birth control to `output/tracker_check.json`. See the [Phase 5 report](reports/phase5.md)
for settings, tests and limitations.

```python
from src.tracker import Tracker, TrackerConfig

tracker = Tracker(TrackerConfig(confirm_hits=3, max_misses=8))
# For each frame, pass detector.detect(frame, index) or [] and time in seconds.
observed = tracker.step(detections, timestamp_s)
```

Keep one tracker per video. Read `t.id`, `t.xyxy` (filtered) and `t.last`
(latest detection) from each returned track. These objects update in place.

## Compare detection quality

After setup and weight download below, run from the project root in PowerShell.
The local settings path also works when Windows blocks writes to AppData.

```powershell
$env:YOLO_CONFIG_DIR = "$PWD"
$env:YOLO_OFFLINE = "true"
.\.venv\Scripts\python.exe -m src.compare_detection --tile-size 720 --overlap 160 --nms 0.45
.\.venv\Scripts\python.exe -m src.compare_detection --rescore output/comparison/results.json
```

The first command running Python writes 75 previews and per-frame predictions
to `output/comparison/`. To audit the saved run without media or weights, use
`--rescore reports/comparison.json`. Read [the comparison](reports/phase4.md)
for the annotation regions and failure cases. On 304 annotated bikes across
25 frames, tiles achieved 60.3% F1 at 4.99 detector FPS. Full-frame 960
achieved 50.7% at 8.94 FPS. Very distant bikes remain difficult.

## Run the detector benchmark

After setup below, download the official COCO weights once in the repository root.

```powershell
curl.exe -fLsS https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt -o yolo11n.pt
.\.venv\Scripts\python.exe -m src.benchmark_detector --output output/baseline
```

Open the numbered JPG previews and results.json in `output/baseline`.
M means motorcycle and B means bicycle. Scores are model confidence.
Use `--help` for input, model, sample count, image size and confidence options.
See [baseline results and limitations](reports/detector.md).

## Windows CPU setup

Use 64-bit Python 3.13 (tested with 3.13.7) and PowerShell from the repository
root. Run the first line only when creating the environment. Calling the
environment's interpreter directly avoids activation and execution-policy changes.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
```

Installation needs PyPI and the PyTorch CPU wheel index. The tests run offline
without weights, CUDA or video. They exercise CPU tensor operations through
Torchvision NMS, the Ultralytics import, OpenCV array conversion and SciPy
assignment. Direct dependencies are pinned in [requirements.txt](requirements.txt).

## Workspace

- `src/` holds the Python package and `tests/` holds automated checks.
- Place the supplied clip at `input/traffic_video.mp4`. Keep generated video in
  `output/`. Both directories exclude media from Git.
- [Input validation](reports/input_validation.md) documents hardware, footage,
  the original source attribution still needed and the proposed experiments.

Keep the Phase 1 inspection folder off PYTHONPATH. Its separate OpenCV build
was used only to inspect the source clip.
