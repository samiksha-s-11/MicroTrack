# Phase 7 | Integrated annotated video

The complete run produced `output/annotated_video.mp4` (72,098,036 bytes).
SHA-256 for this render is
`18DB351C6C5DC4AE4D147D11F8DFC45EB243520A8AE7EC6266A613893CCD96D5`.
The video and its local audit log are ignored by Git. See the [README](../README.md)
for setup, model download and CLI options.

## Reproduce in PowerShell

```powershell
.\.venv\Scripts\python.exe -m src.main --input input/traffic_video.mp4 --output output/annotated_video.mp4
.\.venv\Scripts\python.exe -m src.verify_video
.\.venv\Scripts\python.exe -m pytest -q
```

OpenCV reads sequentially and supplies presentation times in seconds to the
tracker and verifier. For this constant-rate source the writer emits one
frame every 100 ms starting at zero. The pipeline rejects incompatible
dimensions, unexpected timestamps or a mismatch with the declared frame count.
The camera templates assume this scene. This CLI does not support variable-rate
footage. The H.264 video contains no audio.

Camera translation is estimated before detection. YOLO11n CPU processes
two 720 px tiles with 160 px overlap at inference size 640 and confidence
0.25. The pipeline restores frame coordinates and applies global NMS at
0.45 IoU. The custom tracker uses three consecutive hits and up to eight
misses. The Phase 6 verifier reads the original observations and corresponding
camera shifts. Default model, tracker and movement settings are unchanged.

Only confirmed, currently observed MOVING IDs receive labels. The renderer
uses the current detection coordinates, a consistent color per ID, a dark
outline and white text. Lost tracks have no predicted overlay. Extrapolated
trails were omitted to avoid implying observations during gaps.

## Execution and runtime issues

On the Intel Core i5-1335U, Windows 11, Python 3.13.7 CPU environment,
the CLI measured **593.35 s** from model setup through MP4 finalization
and audit publication, or **2.02 processed frames/s**. The tests ran during
part of the render. This is a single offline run, below the 10 FPS source
rate. Playback duration is unchanged. Separate verification time is excluded.

The OpenCV H.264 encoder probe reported an unavailable OpenH264 library.
The pinned imageio-ffmpeg wheel supplied FFmpeg with libx264. The writer
uses CRF 17, yuv420p and faststart. The initial package download failed
under sandbox DNS restrictions and succeeded with network approval.
All 48 tests passed in 51.25 s. The ten new cases cover display eligibility,
CLI validation, source protection and a 14-frame H.264 round trip using
simulated detector predictions. The actual full render used YOLO11n.

## Independent file checks

FFmpeg decoded the saved file with strict error handling and reported no
decoding errors. OpenCV separately read both input and output to EOF.

| Check | Result |
|---|---|
| Codec and dimensions | H.264, 1280 × 720 throughout |
| Header and decoded frame counts | 1,200 each, no additional frames |
| Playback | 10 FPS, 120.0 seconds |
| Presentation order | All frame times matched 0.0 through 119.9 s at 0.1 s intervals |
| Rendering audit | 6,489 eligible ID boxes, eight frames with no annotations, no mismatches |

Each JSONL record contains the frame number, time, per-ID lifecycle state,
last observed frame, observed box, motion decision and actual drawn boxes.
The verifier selects eligible IDs from those records, checks the exact drawn
set, then reconstructs each overlay on the corresponding source frame with
the same drawing function. The minimum PSNR against the compressed output
was 36.09 dB, above the 28 dB sanity threshold. This checks correspondence
and gross visual changes. It cannot establish physical identity or motion
accuracy. The 6,489 boxes count repeated observations, not distinct vehicles.

## Visual inspection of decoded output

| Frame | Time | Observation |
|---|---|---|
| 0 | 0.0 s | No premature labels during confirmation and motion warm-up. |
| 10 | 1.0 s | Eight IDs on both carriageways. Labels 3 and 5 crowd the adjacent bikes. |
| 600 | 60.0 s | IDs 169, 185 and 187, including the blue scooter. Some distant riders remain unmarked. |
| 1199 | 119.9 s | Six labeled bikes, including ID 344 in the foreground and ID 354 near the left signpost. |

Small or briefly visible bikes may never gather sufficient evidence.
Temporary misses interrupt drawing even when the ID survives. Labels may
obscure nearby objects. Real parked-bike rejection and identity continuity
are not established by this audit. No independently annotated parked-bike
ground truth was available. No Phase 8 experiments were performed.
