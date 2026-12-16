# Phase 6 | Movement verification

The [verifier](../src/motion_filter.py) reads Phase 5 tracks after each step.
It never modifies the filter, assignments, confirmation, misses or IDs. Only
MOVING qualifies for moving-vehicle output. STATIONARY, PAUSED and UNCERTAIN
are withheld. Tentative, lost and deleted IDs do not produce decisions.
The verifier retains prior motion evidence during short losses and removes
state for retired IDs. A stationary candidate can stay confirmed internally.

## Evidence and defaults

Use the original detection centre from each timestamp in the 64-observation
history. Subtract that timestamp's camera translation. Predictions never count.
MotionConfig uses pixels, seconds and detector confidence in [0,1].

| Parameter | Default | Interpretation |
|---|---:|---|
| min_confidence | 0.25 | Ignore weaker observations. A weak current hit or unknown current shift yields UNCERTAIN. |
| min_samples, min_duration | 6, 0.5 s | Require both before any positive decision. |
| max_gap | 1 s | Discard older evidence across a larger gap between reliable samples. |
| short_window, long_window | 1 s, 5 s | Try recent movement, then accumulated slow travel. |
| displacement | 6 px | Required progress between first and last group medians. |
| crawl_duration, crawl_displacement | 4 s, 3 px | Smaller displacement requires stronger evidence across five groups. |
| jitter_radius, stationary_duration | 3 px, 4.5 s | Require 80th percentile distance to the median centre within the radius. |
| stop_grace | 1.5 s | PAUSED after the last positive decision while evidence remains adequate. |

Ordinary movement uses three chronological groups of similar sample counts.
The middle median must project 20–80% along the total displacement, with
lateral error at most the larger of the jitter radius and 30% of displacement.
After removing the largest forward step, at least 20% of net median progress
must remain. This rejects a single box jump. For longer evidence, the most
recent second must have four samples and at least 0.5 px forward change between
half-window medians.

The crawl check requires at least 20 samples. All four successive median
increments must advance at least 10% of overall travel with directional
cosine ≥ 0.8. The recent half-window comparison must show ≥ 0.25 px progress
with at least four recent samples. This rule was added after the ordinary
threshold missed a synthetic 1 px/s trajectory. It is a heuristic tuned to
this frame rate. Very slow or short observations can still be missed.

If progress stops, PAUSED expires without deleting the ID. Residual displacement
can delay the start of PAUSED. Older movement can also prevent an immediate
STATIONARY decision, leaving UNCERTAIN. A long detection outage can still
exceed Phase 5's eight-miss allowance.

## Camera translation

[CameraDrift](../src/camera_drift.py) matches grayscale templates from frame 0
at three fixed landmarks on each frame. Search ±12 px, normalized correlation
≥ 0.75, reject boundary peaks. Require a majority within 2 px per axis of the
median shift. Return the median of agreeing shifts or None. Offsets are
absolute relative to frame 0, never accumulated. The correction is applied to
movement evidence only.

All three templates matched on all 1,200 frames. Estimated (dx, dy) spanned
[-1,+1] and [-3,+5] px. [drift.csv](drift.csv) also contains independent
measurements from a second sign patch and a curbside car. To reproduce the
columns, use CameraDrift with its defaults for dx,dy and call offsets on a
second instance with rectangles (218,193,392,269) and (974,380,1025,414).
Use both control values only when both patches match. Frames 921–924 have
missing paired controls. Residuals are Euclidean distances after compensation.

| Held-out patch | Median | p95 | Maximum |
|---|---:|---:|---:|
| Sign | 0 px | 1 px | 1.41 px |
| Curbside car | 1 px | 2.92 px | 3.20 px |

This is translation compensation for the supplied viewpoint. Rotation, zoom,
parallax, scene cuts, obscured landmarks and sustained detector box bias can
defeat it. Other clips need different landmarks. Coherent residual drift can
resemble a very slow bike.

## Verification

Run the README tracker check first if its JSON is missing, then run
`python -m src.check_motion` and `python -m pytest -q` in the project environment.
The full suite passed 38 tests, including 12 movement tests.

**Synthetic trajectories.** Tests cover jitter with an outlier, a lone box
jump, slow and normal travel, irregular timing, short and prolonged stops,
resumption, occlusion, confidence, missing offsets, lifecycle and validation.
In separate 10 FPS trials, clean 1 and 2 px/s trajectories first qualified
at 4.0 s and 30 px/s at 0.5 s. A 1.5 s stop and restart kept the same ID.
With a reversing simulated translation and one hidden landmark, the stationary
target triggered movement without correction and never did with correction.
The moving target under the same drift still qualified.

**Measured shifts with synthetic boxes.** For each held-out patch, move a
20 × 30 box with its measured offset, omit missing observations and subtract
the independently estimated shifts. Both controls returned 1,151 stationary,
43 uncertain and zero moving observations each. The remaining six frames
per control were tentative or missed. These are not real parked-bike detections.

**Real detections.** Replaying the first 60 consecutive frames of Phase 5
preserved the observed ID set on every frame. Of 357 confirmed observations,
306 were moving across 15 IDs and 51 uncertain. ID 9 was moving at frame 18,
absent at 19–23 and moving again at 24 with the same ID. No parked motorcycle
was independently verified, so real stationary rejection accuracy and overall
motion precision/recall are unknown. No annotated output video was generated.
