# MicroTrack submission checklist

**Reviewer media delivery is pending.**

## Video source and usage

- [x] **Source attribution resolved.** [Busy Mumbai Road Traffic Scene on Sunny Day](https://www.pexels.com/video/busy-mumbai-road-traffic-scene-on-sunny-day-30608914/) by **aksinfo7 universe**, as displayed on Pexels, published February 7, 2025.
- [x] **Usage permission supported by the published [Pexels licence](https://www.pexels.com/license/)**, subject to its conditions. The licence allows free use and modification. Attribution is optional and appreciated. Do not redistribute unaltered copies on stock platforms.

## Verified locally

- [x] Python source and tests in `src/` and `tests/`. Full suite passed 51 tests in 22.10 s during final review.
- [x] [README](README.md) includes setup, CLI, architecture, measured results and limitations.
- [x] All nine direct pins in [requirements.txt](requirements.txt) matched the existing Python 3.13.7 environment. Pip reported no broken requirements. A clean install was not repeated in Phase 9.
- [x] Local input `input/traffic_video.mp4` matches the [recorded hash](reports/phase8_profile.json).
- [x] Local output `output/annotated_video.mp4` and `output/annotated_video.audit.jsonl` passed [verification](reports/phase7.md). Both videos decoded fully at 1280 × 720, 10 FPS, 1,200 frames and 120 seconds.
- [x] [Evaluation](reports/phase8.md) and [measurement record](reports/phase8_profile.json) include hardware, throughput, controls and failures.

## Reviewer media delivery

- [ ] Supply the converted input clip or a reviewer-accessible link, as required by the [assignment](assignment.pdf). Test access to all shared links from outside the owner's account.
- [ ] Include the annotated MP4 separately or supply an accessible link. Include its audit log if the reviewer will run the verifier without regenerating the video.

Git excludes both videos, the audit log and weights. A checkout alone does
not contain the media. The README includes the weight download command.
