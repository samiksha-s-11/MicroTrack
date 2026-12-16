# MicroTrack submission checklist

**Blocked pending source attribution and permission.** The input file's
download metadata identifies a video-editing service. It does not establish
the original creator, publication URL or usage rights. No matching license
or permission record was found in the repository.

## Verified locally

- [x] Python source and tests in `src/` and `tests/`. Full suite passed 51 tests in 22.10 s during final review.
- [x] [README](README.md) includes setup, CLI, architecture, measured results and limitations.
- [x] All nine direct pins in [requirements.txt](requirements.txt) matched the existing Python 3.13.7 environment. Pip reported no broken requirements. A clean install was not repeated in Phase 9.
- [x] Local input `input/traffic_video.mp4` matches the [recorded hash](reports/phase8_profile.json).
- [x] Local output `output/annotated_video.mp4` and `output/annotated_video.audit.jsonl` passed [verification](reports/phase7.md). Both videos decoded fully at 1280 × 720, 10 FPS, 1,200 frames and 120 seconds.
- [x] [Evaluation](reports/phase8.md) and [measurement record](reports/phase8_profile.json) include hardware, throughput, controls and failures.

## Before sharing

- [ ] Record the original creator, source URL or ownership details, and required credit. If the footage is your own, document that provenance.
- [ ] Verify and retain evidence that the proposed sharing of the footage, annotated video and extracted images is permitted.
- [ ] Supply the approved input clip or a reviewer-accessible link, as required by the [assignment](assignment.pdf). Test access from outside the owner's account.
- [ ] Include the annotated MP4 separately or supply an accessible link. Include its audit log if the reviewer will run the verifier without regenerating the video.

Git excludes both videos, the audit log and weights. A checkout alone does
not contain the media. The README includes the weight download command.
