# Phase 3 | Full-frame detection

YOLO11n is the lightweight starting point for the i5-1335U CPU. No larger
model was tested. The input is the [validated clip](input_validation.md).
See the [run command](../README.md) and [per-frame results](baseline.json).
The downloaded yolo11n.pt SHA-256 was
`0EBBC80D4A7680D14987A577CD21342B65ECFD94632BD9A8DA63AE6417644EE1`.

## Protocol

Windows 11, Python 3.13.7, PyTorch 2.8.0+cpu, Ultralytics 8.3.228.
Single images, FP32, rectangular padding, 640 long side, confidence 0.25,
class-aware NMS IoU 0.70, COCO bicycle (1) and motorcycle (3).
Each run used three warm-ups on frame 0 and 25 evenly spaced frames
including both endpoints. Each measured frame was processed once per run.

| Run | Mean detector ms | Median ms | p95 ms | Detector FPS |
|---|---:|---:|---:|---:|
| Initial | 107.18 | 106.25 | 121.13 | 9.33 |
| With model timing recorded | 102.53 | 100.11 | 121.64 | 9.75 |

In the second run the model forward pass averaged 97.93 ms according to
Ultralytics. The wall-clock detector call includes preprocessing, prediction,
NMS and conversion to Detection objects. It excludes model setup, decoding,
drawing and disk writes. Both means exceed the 100 ms source frame interval.
These samples do not establish sustained pipeline throughput.

## Visual review

The two runs produced identical detection lists. All 76 boxes were in bounds,
all labeled motorcycle. Three frames returned no boxes. Confidence ranged
from 0.252 to 0.614 with median 0.405. No ground-truth labels were available.

| Frame | Boxes | Manual inspection |
|---|---:|---|
| 0 | 1 | Foreground bike at (815,536)–(846,588), score 0.514. Several farther bikes missed. |
| 600 | 0 | Missed the central group and a large blue scooter at bottom right. |
| 1199 | 3 | Scores 0.500, 0.426 and 0.283 on foreground bikes. White scooter between riders missed. |

Only three boxes were under 40 px in both dimensions. Frame 50 shows a
partially obscured scooter (0.264), frame 949 a motorcycle (0.489), and
frame 999 a likely duplicate (0.435) overlapping another prediction on
the same motorcycle. The boxes often exclude the rider's upper body,
unlike the conservative rider-inclusive estimates in Phase 1. Small box
counts cannot establish small-object recall or distinct vehicle counts.
Compare these frames and inspect duplicates in the next phase.
