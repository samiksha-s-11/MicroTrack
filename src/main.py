"""Render verified MicroTrack observations for the calibrated traffic scene."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import cv2

from .detector import Detector
from .tiling import TiledDetector, starts
from .tracker import TrackerConfig
from .video_processor import process_video


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("input/traffic_video.mp4"))
    parser.add_argument("--output", type=Path, default=Path("output/annotated_video.mp4"))
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--tile-size", type=int, default=720)
    parser.add_argument("--overlap", type=int, default=160)
    parser.add_argument("--nms", type=float, default=.45)
    parser.add_argument("--confirm-hits", type=int, default=3)
    parser.add_argument("--max-misses", type=int, default=8)
    args = parser.parse_args(argv)
    start = perf_counter()
    try:
        if not args.input.is_file():
            raise FileNotFoundError(f"Missing input: {args.input}")
        if args.input.resolve() == args.output.resolve() or args.output.suffix.lower() != ".mp4":
            raise ValueError("Choose a separate .mp4 output file")
        if not 0 < args.nms <= 1:
            raise ValueError("NMS must be in (0, 1]")
        starts(1280, args.tile_size, args.overlap)
        config = TrackerConfig(confirm_hits=args.confirm_hits, max_misses=args.max_misses)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(Path.cwd()))
        os.environ.setdefault("YOLO_OFFLINE", "true")
        print(f"Loading {args.model} on CPU for {args.input}", flush=True)
        model = Detector(args.model, args.confidence, args.image_size)
        detector = TiledDetector(model, args.tile_size, args.overlap, args.nms)
        count = process_video(args.input, args.output, detector, config)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        parser.error(str(error))
    elapsed = perf_counter() - start
    print(f"Saved {args.output} | {count} frames in {elapsed:.2f} s ({count/elapsed:.2f} FPS)")


if __name__ == "__main__":
    main()
