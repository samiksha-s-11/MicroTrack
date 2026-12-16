# Phase 8 | Evaluation and experiments

## Protocol

One 120 s traffic clip at 1280 × 720 and 10 FPS. The 25 annotated frames
support box evaluation. The full 1,200-frame audit supports lifecycle counts
and selected visual checks. Only synthetic trajectories provide continuous
identity labels. No production thresholds were changed. This clip informed
development, including the duplicate-birth rule and slow-motion settings.
Results describe this sample and do not constitute independent validation.

From the repository root, use the [Windows setup](../README.md) and local
YOLO11n checkpoint. Run each command separately in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m src.profile_pipeline
.\.venv\Scripts\python.exe -m src.evaluate --audit output/phase8/profile.audit.jsonl
.\.venv\Scripts\python.exe -m pytest -q
```

The profiler writes a separate MP4, audit and profile.json under output/phase8.
If the Phase 7 audit exists, it compares their SHA-256 digests. To skip the
render and replay Phase 7 directly, omit the first command and run the second
without --audit. The evaluation writes output/phase8/evaluation.json.
The checked-in [evaluation](phase8_results.json) and [timings](phase8_profile.json)
record this run. Timing varies with host load.

## Detection on real frames

Recomputed from [saved predictions](comparison.json), [primary annotations](annotations.json)
and [distant annotations](distant.json). Same 25 Phase 3 frame indices per
method, COCO YOLO11n CPU, confidence ≥ 0.25, per-call class NMS 0.70.
Tiles use two 720 px squares with 160 px overlap, inference size 640 and
global NMS 0.45. See [Phase 4](phase4.md) for the earlier inference runs,
region boundaries and the same-NMS control. This comparison includes both
the crop and merging choices. It does not isolate resolution alone.

Per frame and region, score motorcycle/scooter bodies in descending confidence
against the highest-IoU unused label at IoU ≥ 0.50. Sum counts before dividing.
Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN).
Both dimensions must be below 40 px for small recall. Of 304 instances,
205 were in the primary region and 99 in a supplementary distant band marked
after looking at predictions. Labels are approximate, single-reviewer and
limited to those regions. A boundary error can count as both a miss and an FP.

| Method | TP / FP / FN | Precision | Recall | F1 | Small hits / 242 | Distant hits / 99 |
|---|---:|---:|---:|---:|---:|---:|
| Full 640 | 60 / 16 / 244 | 78.9% | 19.7% | 31.6% | 13 (5.4%) | 0 |
| Full 960 | 113 / 29 / 191 | 79.6% | 37.2% | 50.7% | 58 (24.0%) | 1 |
| Tiled | 138 / 16 / 166 | 89.6% | 45.4% | 60.3% | 81 (33.5%) | 5 |

Tiling recovered 23 more small instances than 960. It still missed 94 of
99 distant bikes. At widths around 10–15 pixels, a few pixels of box error
can fail the IoU test. Downsampling, traffic overlap and partial occlusion
also obscure bikes. Frame 600 illustrates the misses in [this crop](frame600.jpg).

Of the 16, 29 and 16 FPs respectively, 13, 21 and 0 overlapped an already
claimed label at IoU ≥ 0.50. These are duplicate candidates. Another 3, 7
and 14 had nonzero but insufficient overlap with the nearest same-band
label by IoU. The remaining 0, 1 and 2 had no overlap. Geometric categories
cannot distinguish a real unlabeled bike from a hallucination.

**Confidence sensitivity.** Filtering the same post-NMS predictions at 0.35
gave the following results. This is a controlled replay without retraining
or a new detector run.

| Method | TP / FP / FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Full 640 | 45 / 5 / 259 | 90.0% | 14.8% | 25.4% |
| Full 960 | 88 / 6 / 216 | 93.6% | 28.9% | 44.2% |
| Tiled | 106 / 10 / 198 | 91.4% | 34.9% | 50.5% |

## Real identity and movement observations

The Phase 7 audit recorded 355 IDs created, 198 ever confirmed and 171
ever drawn. These are algorithm IDs, not a count of unique physical vehicles.
Of 7,146 confirmed observations, 6,489 were moving, 617 uncertain, 40 paused
and none stationary. There is no independently verified parked-bike set.
No stationary rejection rate or real movement accuracy follows from these counts.

| Consecutive missed frames before return | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lost → confirmed transitions | 125 | 39 | 26 | 18 | 18 | 14 | 5 | 3 |

There were 248 transitions. A return to confirmed status can be an incorrect
association. I inspected all three maximum-gap returns and the previously
reviewed ID 9 case in consecutive source crops. Green marks the selected ID
and yellow other current observations, including ones withheld from display.
Read left to right by row. These are diagnostic overlays.

* ID 9, frames 18 → 24. The red-shirted rider's path behind the post is
  consistent with the recovered ID. This is the known development case.
* ID 36, 109 → 118. A dark-clad rider disappears behind a sign. The crowded
  road and complete occlusion leave the identity uncertain.
* ID 146, 438 → 447. A white-shirted rider appears to continue beyond the
  sign along the expected trajectory. The hidden interval precludes certainty.

![ID 146 crossing behind a sign, frames 435–450](phase8_recovery.jpg)

* ID 202, 744 → 753. The white scooter exits at the bottom and a different
  rider in dark clothing follows. The tracker assigns ID 202 to the following
  bike at frames 753–754. Both observations are classified PAUSED, so the
  wrong reassociation is hidden in the rendered video.

![ID 202 transfers between different bikes, frames 741–756](phase8_identity.jpg)

This is evidence of an identity error. There is no complete identity ground
truth to compute a video-wide switch count, IDF1, MOTA or a recovery success rate.

## Synthetic tracking controls

Each row pools 20 repeatable trials per configuration (NumPy default_rng
seeds 0–19). Two 16 × 24 boxes cross horizontally over 32 frames at 10 FPS
with uniform ±2 px noise per axis and shuffled order. One target disappears
starting at frame 14 in gap tests. Both trajectories continue at constant
velocity. No clutter detections are added.

Cells show **confirmed observations / ID changes**. Count a change whenever
the same synthetic identity's next confirmed observation has a different
track ID, including after deletion. This includes fragmentation and is not
a standardized MOT score. Unconfirmed observations cannot register a switch.

| px/frame, missing frames | Available | Default | IoU cost only | Confirm after 5 | Delete after >4 misses |
|---|---:|---:|---:|---:|---:|
| 5, 0 | 1,280 | 1,200 / 0 | 1,200 / 0 | 1,120 / 0 | 1,200 / 0 |
| 15, 0 | 1,280 | 1,200 / 0 | 1 / 0 | 1,120 / 0 | 1,200 / 0 |
| 5, 6 | 1,160 | 1,080 / 0 | 1,078 / 1 | 1,000 / 0 | 1,040 / 20 |
| 5, 10 | 1,080 | 960 / 20 | 960 / 20 | 840 / 20 | 960 / 20 |

Each control changes one setting from [Phase 5](phase5.md). The IoU cost
sets weights to (0,1,0,0) and retains Kalman prediction, gates and miss
costs. At 15 px/frame, little initial overlap prevents most confirmations.
The zero changes in that cell are misleading without the observation count.
Five hits instead of three delay first output. With a six-frame gap, the
same ID was confirmed immediately before and after the gap in 20/20 default,
19/20 IoU, 20/20 five-hit and 0/20 four-miss trials. Ten misses exceed every
tested retention limit. These simple trajectories do not test arbitrary traffic.

## Movement controls

Each synthetic test supplies a 16 × 24 box at confidence 0.8 for 100 frames
at 10 FPS, except during the stated gap. Defaults are in [Phase 6](phase6.md).
The same seed 42 uniform ±2 px jitter per axis is used in the stationary
and noisy slow cases. Each scenario maintained one confirmed ID.

| Input | First moving | Moving frames | Observation |
|---|---:|---:|---|
| Stationary + jitter | Never | 0 | 55 stationary, 43 uncertain, 2 tentative |
| 1 px/s | 4.0 s | 60 | Slow motion requires a long view |
| 2 px/s + jitter | 4.1 s | 45 | 14 false paused observations |
| 30 px/s | 0.5 s | 95 | Three uncertain after two tentative frames |
| 30 px/s with stop from 3.0 to 4.5 s | 0.5 s | 85 | Paused at 3.8 s, moving again at 4.8 s |
| 30 px/s missing frames 30–34 | 0.5 s | 90 | No gap output, moving again at 3.5 s |
| Stationary + oscillating camera, raw | 1.4 s | 12 | False movement |
| Same drift with known correction | Never | 0 | 55 stationary observations |

The simulated shift is rounded (3 sin(i/8), 8 sin(i/12)) in pixels. Supplying
its exact value tests the verifier separately from landmark estimation.
With measured [camera offsets](drift.csv), synthetic 20 × 30 boxes following
the two held-out patches each produced 1,151 stationary, 43 uncertain, six
absent and zero moving decisions across 1,200 frames. Neither control is
an annotated parked bike. Increasing ordinary displacement from 6 to 9 px
reduced noisy slow moving observations from 45 to 37, with no change in
stationary jitter or normal travel. The crawl rule stayed active in both.

## Performance on the full clip

Windows 11 build 26300, Intel Core i5-1335U (10 cores, 12 logical CPUs),
15.72 GiB visible RAM. Python 3.13.7, CPU PyTorch 2.8.0, Ultralytics 8.3.228,
NumPy 2.2.6, SciPy 1.16.3, OpenCV 4.12.0.88, imageio-ffmpeg 0.6.0, psutil
7.2.2. No GPU inference. Peak Windows Python working set was 380.1 MiB.
Python user + kernel CPU time was 1,537.84 s, averaging 2.66 logical CPUs
or 22.2% of all 12 logical CPUs. These process measurements exclude the
FFmpeg child and other applications.

One timed run used the existing video processor with temporary wall-clock
wrappers. From model construction to output publication, including cold
inference and H.264 writing, **1,200 frames took 578.44 s (2.07 FPS)**.
Module imports, post-run decoding, file hashing and offline scoring are
excluded from timing. All 1,200 frames decoded and the audit SHA-256 matched
Phase 7. Source playback is 10 FPS. Processing ran at 20.7% of source rate,
about 4.82 times playback duration. Phase 7 took 593.35 s. Host load was
uncontrolled, including brief offline checks during this pass. No speedup
is inferred.

| Non-overlapping component | Total s | ms per source frame |
|---|---:|---:|
| Model setup, amortized | 8.91 | 7.42 |
| Camera estimation | 6.74 | 5.62 |
| Detector calls, two per frame | 544.83 | 454.02 |
| Tile slicing, coordinate mapping and global suppression | 0.24 | 0.20 |
| Tracker including association | 4.82 | 4.02 |
| Movement verifier | 3.08 | 2.57 |
| Box and label drawing | 0.45 | 0.38 |
| Remaining time including decoding, audit, encoder pipe and finalization | 9.37 | 7.81 |

The inclusive tiled call took 545.06 s. Subtracting the 2,400 nested detector
calls gives the tile overhead, including timer overhead. Ultralytics reported
515.59 s of forward inference inside the detector calls (429.66 ms per frame).
Drawing excludes encoding. FFmpeg runs asynchronously, so the residual cannot
be interpreted as isolated encoder compute time.

## Conclusions

The tiled configuration had the strongest sample F1, but still missed over
half the labels. Its two model calls consumed 94.2% of wall time. Tracking
and drawing were comparatively inexpensive. The main reliability issues
are distant targets, identity transfer at the image boundary and intermittent
output for slow noisy trajectories. These findings do not justify claiming
real-time operation, complete identity preservation or parked-bike accuracy.
No configuration was promoted on the basis of these development-set controls.
The full test run passed 51 tests, including three evaluation accounting checks.
