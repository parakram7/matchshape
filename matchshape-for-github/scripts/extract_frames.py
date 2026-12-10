#!/usr/bin/env python3
"""Step 2: save sample frames from a video.

Example:
    python scripts/extract_frames.py data/videos/match1.mp4 --every 10
"""

import argparse
import sys
from pathlib import Path

# Let this script import the matchshape package from the folder above.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from matchshape.video_io import save_sample_frames, video_info  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description="Save one frame every N seconds as a JPEG.")
    parser.add_argument("video", help="path to the video file")
    parser.add_argument("--every", type=float, default=5.0, help="seconds between saved frames (default 5)")
    parser.add_argument("--max", type=int, default=None, help="stop after this many frames")
    parser.add_argument("--out", default="data/frames", help="output folder (default data/frames)")
    args = parser.parse_args(argv)

    info = video_info(args.video)
    seconds = info["frame_count"] / info["fps"]
    print(f"{args.video}: {info['width']}x{info['height']}, {info['fps']:.1f} fps, "
          f"{info['frame_count']} frames (~{seconds / 60:.1f} min)")
    saved = save_sample_frames(args.video, args.out, args.every, args.max)
    print(f"Saved {len(saved)} frames to {args.out}/")


if __name__ == "__main__":
    main()
