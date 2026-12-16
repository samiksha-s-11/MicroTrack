# MicroTrack submission checklist

**Reviewer access to the shared folder remains unverified.**

## Video source and usage

- [x] **Source attribution resolved.** [Busy Mumbai Road Traffic Scene on Sunny Day](https://www.pexels.com/video/busy-mumbai-road-traffic-scene-on-sunny-day-30608914/) by **aksinfo7 universe**, as displayed on Pexels, published February 7, 2025.
- [x] **Usage permission supported by the published [Pexels licence](https://www.pexels.com/license/)**, subject to its conditions. The licence allows free use and modification. Attribution is optional and appreciated. Do not redistribute unaltered copies on stock platforms.

## Verified locally

- [x] Python source and tests in `src/` and `tests/`. The motorcycle-only pre-commit run passed all 52 tests in 5.86 s. The earlier Phase 9 review passed 51 tests in 22.10 s.
- [x] [README](README.md) includes setup, CLI, architecture, measured results and limitations.
- [x] All nine direct pins in [requirements.txt](requirements.txt) matched the existing Python 3.13.7 environment. Pip reported no broken requirements. A clean install was not repeated in Phase 9.
- [x] Local input `input/traffic_video.mp4` matches the [recorded hash](reports/phase8_profile.json).
- [x] **Current regenerated output.** The motorcycle/motorbike-only run processed 1,200 frames in 881.10 seconds at 1.36 FPS. `output/annotated_video.mp4` and `output/annotated_video.audit.jsonl` passed verification. Both videos decoded fully at 1280 × 720, 10 FPS and 120 seconds.
- [x] **Historical results.** The [Phase 7 verification](reports/phase7.md), [Phase 8 evaluation](reports/phase8.md) and [measurement record](reports/phase8_profile.json) describe the earlier configuration that also accepted bicycles. Reported track IDs belong to those runs.

## Submission Media

The [Google Drive folder](https://drive.google.com/drive/folders/1IXQmML9rvkD0diHsQgILMDCarTtzcv6P?usp=sharing) contains the following files for reviewers.

1. `traffic_video.mp4` - original input clip used for the project
2. `annotated_video.mp4` - final annotated tracking output
3. `annotated_video.audit.jsonl` - supporting audit log

- [ ] Verify access to all three files from outside the owner's account before submitting the [assignment](assignment.pdf).

Git excludes both videos, the audit log and weights. A checkout alone does
not contain the media. The README includes the weight download command.
