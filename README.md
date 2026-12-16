# MicroTrack

MicroTrack detects and tracks small two-wheelers in traffic on one CPU. It
draws a box and persistent ID only when a vehicle is **confirmed, observed
in the current frame and classified as moving**. The detector is pretrained.
The motion model, matching rules and track lifecycle are custom Python code.

## Video Source and Attribution

[Busy Mumbai Road Traffic Scene on Sunny Day](https://www.pexels.com/video/busy-mumbai-road-traffic-scene-on-sunny-day-30608914/)
by **aksinfo7 universe** (as displayed on Pexels), published February 7, 2025.
The original is listed at 3840 × 2160, 30 FPS, with a duration of 1:59.
The assignment uses a conversion to 1280 × 720 at 10 FPS. The local file
decodes to 1,200 frames (120 seconds).

The [Pexels licence](https://www.pexels.com/license/) permits free use and
modification subject to its conditions. Credit is optional and appreciated.
Redistributing unaltered copies on stock platforms is prohibited.
The [submission checklist](SUBMISSION.md#submission-media) links to the media.
Reviewer access to the shared folder remains unverified.

## Run on Windows

Use PowerShell from the repository root with 64-bit Python 3.13 (tested on
3.13.7). Place the supplied clip at `input/traffic_video.mp4`. It is a fixed
traffic view, 1280 × 720, 10 FPS, 120 seconds. The reader expects timestamps
starting at zero and the camera landmarks are specific to this view.
See [input checks](reports/input_validation.md).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
if (!(Test-Path yolo11n.pt)) {
    curl.exe -fLsS https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt -o yolo11n.pt
}
.\.venv\Scripts\python.exe -m src.main --input input/traffic_video.mp4 --output output/annotated_video.mp4
.\.venv\Scripts\python.exe -m src.verify_video
```

Setup needs network access for packages and weights. Tests use no external
footage or weights. The run replaces the silent H.264 MP4 and
`output/annotated_video.audit.jsonl` on success. The verifier checks the
default input, output and audit together. To check existing files without
rendering again, run only the last command after setup. Use
`.\.venv\Scripts\python.exe -m src.main --help` for overrides.

## How it works

```mermaid
flowchart TD
    A[Input video] --> B[OpenCV frame decoding and timestamp]
    B --> C[Estimate camera translation]
    C --> D[Overlapping tiled YOLO11n detection]
    D --> E[Map boxes to frame and suppress duplicates]
    E --> F[Kalman prediction]
    F --> G[Motion-aware Hungarian association]
    G --> H[Correct tracks and update lifecycle]
    H --> I[Verify movement from observation history]
    C -->|Frame translation| I
    H -.->|Retained state for next frame| F
    I --> J[Draw observed confirmed moving IDs]
    J --> K[FFmpeg annotated MP4]
```

- **Detection.** Ultralytics YOLO11n on CPU PyTorch keeps the model small.
  To preserve detail, each frame yields two 720 px squares with 160 px
  overlap, each inferred at 640. Keep motorcycle and motorbike predictions at confidence ≥ 0.25.
  Scooters are detected through the motorcycle class. Bicycle predictions are excluded.
  Add the crop origin to tile coordinates, clip to
  the frame and apply same-class non-maximum suppression at IoU 0.45.
- **Tracking.** A NumPy Kalman filter predicts `[cx, cy, vx, vy, w, h]`
  using elapsed seconds. Small fast bikes can lose box overlap between frames.
  The [association cost](reports/phase5.md) weights normalized centre error
  45%, IoU loss 30%, direction disagreement 15% and size change 10%.
  Reject class mismatches and implausible jumps or size changes. SciPy
  solves the Hungarian assignment with a miss option for each track.
- **Lifecycle.** An unmatched detection starts a tentative ID unless it looks
  like a duplicate fragment. Three consecutive hits confirm it. Two consecutive
  misses delete a tentative track. A confirmed track becomes lost on a miss,
  can recover its ID after up to eight misses and is deleted on the ninth.
  IDs are never reused in a video.
- **Movement.** OpenCV matches three fixed landmarks to frame zero.
  Subtract each frame's estimated shift from measured centres. Require
  consistent progress across groups of observations, normally 6 px over
  1 or 5 second windows. A stricter slow-motion check allows 3 px after
  at least 4 seconds. Paused, stationary, uncertain and lost tracks stay
  off screen. A brief stop does not erase identity. See [motion rules](reports/phase6.md).

## Results and limitations

### Current regenerated output

The motorcycle/motorbike-only run processed **1,200 frames in 881.10 seconds
at 1.36 FPS**. The video plays at 10 FPS. Processing is offline.

### Historical evaluation

The earlier detector also accepted bicycles. Phase 8 scored only motorcycles and scooters.
Track IDs in the earlier reports apply only to those runs.

[Phase 8](reports/phase8.md) scored 304 manually marked motorcycle/scooter
instances in two road regions on 25 frames. Match once per label at IoU
≥ 0.50. Small means both dimensions below 40 px (242 labels). This is a
development sample, including a distant region labeled after reviewing predictions.

| YOLO11n input | Precision | Recall | F1 | Small recall |
|---|---:|---:|---:|---:|
| Full 640 | 78.9% | 19.7% | 31.6% | 5.4% |
| Full 960 | 79.6% | 37.2% | 50.7% | 24.0% |
| Tiled | 89.6% | 45.4% | 60.3% | 33.5% |

Tiling had the highest F1 but detected only 5 of 99 distant bikes.
On an Intel Core i5-1335U (10 cores, 12 threads, 15.72 GiB visible RAM),
1,200 frames took **578.44 s at 2.07 processing FPS**. Playback is 10 FPS.
Processing is offline. Detector calls took 94.2% of wall time.

In **synthetic** trials the default tracker recovered the same ID after six
misses in 20/20 runs. In the Phase 8 video, [ID 202 transferred to another bike](reports/phase8_identity.jpg).
Incomplete identity labels preclude video-wide IDF1, MOTA and switch counts.
Slow travel can be paused or uncertain. Real parked-bike rejection accuracy
is unknown. Camera compensation handles small translations only.

**Future work.** First label independent sequences with distant bikes, parked
vehicles and exits. Use them to test a detector trained on small bikes and
recovery rules near image boundaries. These improvements are not implemented.

<details>
<summary>Optional diagnostics and evidence</summary>

Run after setup. The first two commands use the saved detection predictions
and the local full-video audit respectively. The tracker check generates
the observations required by the motion check.

```powershell
$env:YOLO_CONFIG_DIR = "$PWD"
$env:YOLO_OFFLINE = "true"
.\.venv\Scripts\python.exe -m src.compare_detection --rescore reports/comparison.json
.\.venv\Scripts\python.exe -m src.evaluate
.\.venv\Scripts\python.exe -m src.check_tracker
.\.venv\Scripts\python.exe -m src.check_motion
```

[Detector baseline](reports/detector.md) · [Tiling and annotations](reports/phase4.md) ·
[Phase 7 output verification](reports/phase7.md) · [Phase 8 timing and input/model hashes](reports/phase8_profile.json)

</details>
