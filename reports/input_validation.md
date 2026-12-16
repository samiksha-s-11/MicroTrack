# MicroTrack | Phase 1 input validation

**Recommendation — retain the supplied clip.** No observed input failure. The small-target judgment is a visual sample. The original attribution is still needed for submission.

## Assignment and input

I read [the brief](../assignment.pdf) using pypdf 7.4.0. It requires stable IDs for moving vehicles, primarily small two-wheelers, and suppression of stationary vehicles. The detector may be pretrained. Motion, association and lifecycle must be our own. Use one consumer CPU or GPU, measure throughput, provide runnable code and instructions, the attributed clip or link, annotated video and a roughly one-page README explaining assumptions, trade-offs, failures and next steps. Real-time inference is not specified as a pass condition.

| Check | Evidence | Assessment |
|---|---|---|
| Format | input/traffic_video.mp4, 70,401,320 bytes, H.264, 1280 × 720 | Pass |
| Rate | 10 FPS, all 1,199 adjacent timestamp deltas 100 ms to 0.001 ms precision | Pass |
| At least 30 s | 120.0 s including last frame interval, timestamps 0–119.9 s | Pass |
| Decode | OpenCV 5.1.0.95 FFmpeg backend, sequential reads to EOF, 1,200 expected (120 × 10), 1,200 decoded at expected shape | Pass |
| Small two-wheelers | Multiple examples at all three sampled times below | Visual pass, no population estimate |
| At least one challenge | Signpost occlusion on left carriageway | Pass |
| Source | User reports conversion from 3840 × 2160 at 30 FPS. Only the converted file was available | Original creator, URL and conversion command unverified |

## Evidence at original pixel scale

![Road crops from start, middle and end](samples.jpg)

Rows show frames 0, 600 and 1199, zero-based, cropped to x=[320,960), y=[245,395). Approximate manual centres in the **full frame** and visible widths × heights in pixels follow. I included the rider where visible to make the size check conservative. Both dimensions should be under roughly 40 px. These are examples, not ground truth or detector results.

| Time | Examples |
|---|---|
| 0 s | (380,344) ~15×32, (428,340) ~15×27, (869,317) ~13×27 |
| 60 s | (728,356) ~17×37, (755,346) ~17×35, (899,302) ~10×19 |
| 119.9 s | (747,325) ~14×31, (838,304) ~12×25, (853,269) ~9×17 |

![Left carriageway at 0.2 second intervals](detail.jpg)

Frames 10, 12, 14, 16 and 18 show the rider with a light back passing behind the pole near x=210 and emerging to its right. Much of the rider and bike disappears. Complete invisibility and actual bike-to-bike path crossings were not established. The red-shirted rider follows. Compare frames 0 and 10 for traffic entering from the left and a foreground rider exiting at the bottom. Cars and a truck remain along the right curb across samples. No clearly parked bike was verified. Shadows, pedestrians, foliage, lane paint, the median and signs could obscure targets or cause false positives.

The viewpoint is nearly fixed. I matched the first frame's sign patch [30,390) × [185,280) within [0,420) × [155,310) using grayscale normalized correlation on every frame. Peak positions spanned 2 px horizontally and 7 px vertically, at most 1 px per axis between successive frames. This is a local drift check, not a global stabilization model. Test motion thresholds against sign drift and box jitter before accepting slow tracks.

## Proposed design and tests

Windows 11 Home Single Language build 26300, Intel Core i5-1335U (10 cores, 12 threads), 15.72 GiB visible RAM, integrated Iris Xe (Windows reports ~2 GiB adapter RAM, dedicated capacity unverified), no NVIDIA adapter or CUDA driver detected. Python 3.13.7, NumPy 2.3.3. Use CPU initially.

Start with COCO YOLO11n motorcycle and bicycle detections. The nano variant limits CPU work and memory demand. Compare full-frame long sides 640 and 960 against two 720×720 crops starting at x=0 and 560 (160 px overlap), each resized to 640. A 20 px object becomes about 10 px at full-frame 640 and 18 px in a tile. Map back through scale and padding, clip and suppress duplicates with NMS. Check seam errors and runtime on identical frames. Try YOLO11s if misses warrant extra compute. No inference benchmark yet.

Predict centre, velocity and size with a custom constant-velocity Kalman filter. Reject implausible jumps, then combine normalized centre distance, IoU loss, direction, size and class penalties. Use SciPy Hungarian assignment and correct matched predictions. Try three observations in five frames, retain lost IDs for eight misses, then retire permanently. Verify persistent drift-corrected displacement and velocity over about a second using observations only. Allow a longer window for slow bikes and a grace period for stops. Show only confirmed moving IDs. All settings are hypotheses.

## Inspection record

Ran git status, git log, git ls-files, Get-CimInstance, python --version and python -m pip list. Sandbox restrictions initially blocked CIM and package lookup. Retried with approval. Installed inspection-only packages with python -m pip install --target .venv/inspection --no-deps opencv-python-headless pypdf. Used inline Python with PYTHONPATH=.venv/inspection for PdfReader, VideoCapture.read, timestamp and shape checks, frame extraction and matchTemplate. Original media unchanged. No application tests or accuracy claims in this phase.
