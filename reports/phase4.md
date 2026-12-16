# Phase 4 | Full frames versus overlapping crops

**Recommendation.** Prefer tiled detection for offline quality on this clip.
Full-frame 960 saves about 88 ms per frame. Neither consistently fits the
100 ms source interval on this run. The comparison covers detection alone.

## What was measured

The [saved run](comparison.json) uses the exact 25 zero-based frames in
[Phase 3](baseline.json). Predictions for 640 matched Phase 3 exactly.
All methods used YOLO11n COCO, CPU FP32, confidence 0.25, rectangular padding
and per-call class-aware NMS at IoU 0.70. The detector accepts bicycles and
motorcycles. All returned boxes were motorcycle predictions. Scooters count
as motorcycles. No movement criterion was applied.

For tiled inference the original 1280 × 720 image is cropped at x=0 and
x=560, y=0. Each 720 × 720 tile is resized to 640. Ultralytics returns
tile-pixel coordinates after undoing padding and scaling. Add the origin,
clip to frame bounds and discard empty boxes. In the combined list, retain
the highest confidence remaining box and discard same-class overlaps at
IoU ≥ 0.45. Repeat until no candidates remain. The grid supports both axes
and anchors the final tile at the edge, so actual overlap can exceed the
requested minimum on other frame sizes.

## Manual reference and scoring

I marked visible motorcycle and scooter bodies on gridded source frames and
reviewed individual crops with the boxes overlaid. Coordinates are approximate
original-pixel [left, top, right, bottom]. Upper bodies of riders are excluded.
Visible portions of occluded or truncated bikes count when identifiable.
Rider-only fragments and unresolved silhouettes were omitted. The same bike
visible in two frames counts twice. These are single-reviewer annotations.

* [Primary region](annotations.json) has 205 labels, 143 small. Vehicle bottom
  ≥ 350 and horizontal centre < 1200. I marked these before inspecting new
  model outputs. Phase 3 previews had previously been available.
* [Distant supplement](distant.json) adds 99 small labels with bottom in
  [300,350) and centre x in [300,1000). I added this harder band after seeing
  predictions outside the primary region. It is exploratory and less certain.
  All other locations are outside the evaluation. This is not exhaustive
  whole-image ground truth. The two bands cover all predictions in this run.

Score each band separately per frame. In descending confidence order, a
motorcycle prediction earns a TP for the highest-IoU unused label if IoU ≥ 0.50.
Otherwise it is an FP. Remaining labels are FN. A box crossing the band
boundary can therefore produce both an FP and FN. Pool counts before computing
precision TP/(TP+FP), recall TP/(TP+FN) and F1 2TP/(2TP+FP+FN).
Small recall uses matched labels with **both** dimensions below 40 pixels.
The saved JSON summary and match indices refer to the primary region.
Use the README rescore command for both bands and sensitivity checks.
Match pairs index predictions and labels respectively, starting at zero.

## Pooled results on 304 labels

| Method | TP | FP | FN | Precision | Recall | F1 | Small recall (242) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full 640 | 60 | 16 | 244 | 78.9% | 19.7% | 31.6% | 13 / 242 (5.4%) |
| Full 960 | 113 | 29 | 191 | 79.6% | 37.2% | 50.7% | 58 / 242 (24.0%) |
| Tiles | 138 | 16 | 166 | 89.6% | 45.4% | 60.3% | 81 / 242 (33.5%) |

| Method | Primary TP/FP/FN | Precision | Recall | F1 | Small hits / 143 | Distant TP/FP/FN |
|---|---|---:|---:|---:|---:|---|
| Full 640 | 60/16/145 | 78.9% | 29.3% | 42.7% | 13 | 0/0/99 |
| Full 960 | 112/29/93 | 79.4% | 54.6% | 64.7% | 57 | 1/0/98 |
| Tiles | 133/11/72 | 92.4% | 64.9% | 76.2% | 76 | 5/5/94 |

## Timing and confidence

Intel Core i5-1335U, Windows 11, Python 3.13.7, Torch 2.8.0+cpu,
Ultralytics 8.3.228. Three warm-up frames per configuration, then one
measurement per sampled frame, rotating method order. Forward time sums
both tile calls. Detector wall time includes preprocessing, prediction,
coordinate conversion and suppression. Loading, decoding, scoring, preview
drawing and writing are excluded. FPS is 1000 divided by mean wall ms.

| Method | Forward ms | Mean wall ms | p95 ms | FPS | Confidence min / median / max |
|---|---:|---:|---:|---:|---|
| Full 640 | 65.34 | 68.04 | 84.38 | 14.70 | .252 / .405 / .614 |
| Full 960 | 105.42 | 111.84 | 129.72 | 8.94 | .251 / .430 / .684 |
| Tiles | 189.56 | 200.25 | 226.63 | 4.99 | .255 / .452 / .735 |

The previous 640 run took 102.53 ms. The cause of timing variation was
not isolated. This short benchmark cannot establish sustained performance.

## Error review and controls

* Frame 600, road centre, top to bottom 640, 960 and tiles. The 640 pass
  returned nothing. Tiles recovered the yellow-shirted rider's bike at
  confidence .414 and one central bike at .257. The blue scooter outside
  this crop scored .735. Two primary bikes remained unmatched.

![Frame 600 comparison](frame600.jpg)

* I reviewed crops of all 56 primary FPs across the three configurations.
  Many show repeated or poorly localized boxes on real bikes. Frame 999
  has two excess 640 predictions. Frame 50 has a box spanning close riders.
  At IoU 0.30, primary F1 becomes 44.8%, 68.2% and 79.7% respectively.
  Small shifts matter greatly at these sizes.
* Global NMS reduced 214 tiled candidates to 154. Primary FP fell from
  70 to 11, TP from 134 to 133. At frame 949 a higher-scoring, taller
  box (.355) suppressed a better-aligned .258 box near x=752.
* Applying the same extra 0.45 NMS to saved full-frame predictions gives
  primary F1 of 44.8% and 69.1% at 640 and 960. Tiles still lead at 76.2%.
  These are offline controls without retiming. Some precision gain comes
  from suppression. Adjacent bikes can still be merged or seam fragments
  retained.
* Distant targets remain the largest weakness. Small, partially hidden
  bodies can be only 10–15 pixels wide. Ambiguous labels, band boundaries,
  and a single clip limit generalization. Independent relabeling and a
  separate validation clip would improve confidence in the estimates.
