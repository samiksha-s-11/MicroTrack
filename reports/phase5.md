# Phase 5 | Custom multi-object tracker

The tracker accepts original-frame detections and increasing timestamps in seconds.
No detector, video library or pretrained tracker is imported by the tracking core.
Pass an empty list on frames without detections. Time drives prediction while
miss limits count calls. Skipping calls changes the lifecycle.

## Prediction and correction

1. [boxes.py](../src/boxes.py) defines the shared xyxy detection and IoU.
2. [kalman_filter.py](../src/kalman_filter.py) predicts where each box should be.
   The NumPy state is [cx, cy, vx, vy, width, height] in pixels and pixels/s.
   F is identity with dt at (0,2) and (1,3). H reads entries 0, 1, 4 and 5.
   Initial velocity is zero with standard deviation 150 px/s per axis.
   Initial centre and size standard deviations are 3 and 5 px respectively,
   also used for measurement noise. Q models independent 120 px/s² acceleration
   disturbances integrated over each interval and size variance 90 dt per axis.
   These are engineering defaults, not calibrated sensor statistics.
3. [association.py](../src/association.py) compares the predictions with the new
   observations. A matched box corrects the filter by weighting the residual
   with the Kalman gain. A linear solve and Joseph covariance update avoid an
   explicit inverse. Misses leave the prediction uncorrected.
4. [track.py](../src/track.py) and [tracker.py](../src/tracker.py) maintain
   IDs, states, age, total hits, consecutive hits and misses, predicted box,
   last observation including confidence and class, and 64 timestamped detections.

## Cost and gates

Default AssociationConfig weights are 0.45 centre distance, 0.30 (1 − IoU),
0.15 direction disagreement and 0.10 size change. Distance is divided by
the gate radius of three predicted measurement standard deviations. Direction
compares estimated velocity with displacement since the last observation using
(1 − cosine)/2. It contributes zero if velocity is undefined in direction or
displacement is within 6 px of jitter. Size cost is log(ratio)/log(2.5), using
the largest reciprocal width or height ratio.

Reject class changes, ratios above 2.5, centre errors outside the uncertainty
gate and displacements above 400 px/s × elapsed seconds since last hit + 6 px.
Edges must cost less than 0.78, or 0.65 for lost tracks. Adjust these via
weights, max_size_ratio, gate_sigma, max_displacement_rate, jitter, max_cost
and recovery_cost. SciPy linear_sum_assignment minimizes total cost with
a private miss column for each track at its limit. Invalid edges cost infinity.
Unused detection columns are candidates for new IDs.

## Lifecycle defaults

| TrackerConfig | Effect |
|---|---|
| confirm_hits=3 | Three consecutive detections including birth confirm an ID. |
| tentative_misses=1 | One miss resets the streak. A second consecutive miss deletes the candidate. |
| max_misses=8 | First miss makes a confirmed track lost. Reacquisition after up to eight misses restores its ID immediately. A ninth miss deletes it. |
| association | Pass an AssociationConfig to change costs and gates. |
| fragment_iou=0.20 | Optional duplicate birth check. Set to None to disable. |

Only currently observed confirmed IDs are returned. Deleted IDs are never
reissued within a tracker. At 10 FPS eight missing frames occupy 0.8 s.
The next measurement can be 0.9 s after the last one.

The duplicate check was tuned on the short sample below. An unused same-class
box is skipped if it overlaps an observed confirmed box at the configured IoU,
their horizontal intersection covers at least 75% of the narrower width,
one box is at least 10% narrower and at least as tall, and their bottom
edges differ by at most 30% of the shorter height. Either box may be a seam
fragment. Existing tracks are never merged. Two nearby real bikes can satisfy
these conditions, delaying a genuine birth. A duplicate at initial entry can
still create two IDs.

## Evidence

**Synthetic tests.** The full pytest suite passed 26 tests, 14 new in Phase 5.
These check prediction, analytical correction, covariance, irregular timestamps,
assignment conflicts, rejection, lifecycle boundaries, duplicate handling and
two opposing trajectories with shuffled input order. Both crossing IDs stayed
correct after confirmation. This controlled case does not cover identical
observations at a complete overlap.

**Real footage.** Run the README check with YOLO11n CPU, confidence 0.25,
720 px tiles at 640 inference size, overlap 160 and NMS 0.45. Frames 0–59
produced 421 detections. The tracker created 30 IDs, confirmed 20 at least
once and returned 357 observed boxes. Nine recoveries followed 1–6 misses.
These counts measure behavior, not unique vehicles or accuracy.

![Left signpost and central lanes, sampled in chronological order](tracker_samples.jpg)

Rows show frames 6, 10, 14, 18, 21, 24 and 28. Green boxes are last detections
of currently confirmed tracks. The red-shirted rider on the left retained
ID 9 through frame 18, missed frames 19–23 behind the signpost and returned
with ID 9 on frame 24. ID 1 was last observed at frame 11 before the pole
and did not recover. On the right, the control without the duplicate check
assigned IDs 6 and 10 to the same rider on frame 10. With the check, ID 6
was observed continuously on frames 4–31. This sample informed the rule and
is not a held-out validation set.

No identity ground truth is available. Other recoveries may be wrong.
Long gaps, abrupt turns, class flips and similar bikes can break continuity.
The filter has no appearance information. Repeated observations can confirm
parked bikes. No moving/stationary decision is made in this phase.
