#!/usr/bin/env python3
"""See the whole tool working, without a real match video or the YOLO download.

    python scripts/run_demo.py            # makes the demo, saves outputs/demo_match/
    python scripts/run_demo.py --show     # ...and plays it in a window

It draws a 20-second fake match (cartoon players) where our midfield pushes
up and drops back, so the gap opens past 15 m twice. Then it runs the real
analyze.py on it, with a simple blob detector instead of YOLO.
"""

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from matchshape.synthetic import BlobDetector, demo_players, render_scene, synthetic_calibration  # noqa: E402

FPS, SECONDS = 15, 20


def gap_at(t):
    """Gap in metres at time t (seconds): wobbles around 11 m, with two big openings."""
    gap = 11 + 1.5 * math.sin(t * 1.3)
    for centre in (6.0, 14.5):  # the two moments the lines split
        gap += 10 * math.exp(-((t - centre) / 1.3) ** 2)
    return gap


def main():
    parser = argparse.ArgumentParser(description="Run the full pipeline on a fake match.")
    parser.add_argument("--show", action="store_true", help="play it in a window while analysing")
    args = parser.parse_args()

    data_dir = ROOT / "data" / "videos"
    data_dir.mkdir(parents=True, exist_ok=True)
    video_path = data_dir / "demo_match.mp4"
    cal_path = ROOT / "data" / "demo_calibration.json"

    print(f"Drawing a {SECONDS}-second fake match...")
    cal = synthetic_calibration()
    cal.save(cal_path)
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (1280, 720))
    for i in range(FPS * SECONDS):
        t = i / FPS
        # the back line also drifts forward and back a little, like a real team
        frame, _ = render_scene(demo_players(gap=gap_at(t), defensive_depth=22 + 4 * math.sin(t * 0.4)),
                                cal, draw_lines=True)
        writer.write(frame)
    writer.release()

    sys.path.insert(0, str(ROOT / "scripts"))
    import analyze

    argv = [str(video_path), "--calibration", str(cal_path), "--our-colour", "red", "--threshold", "15",
            "--step", "1", "--colour-frames", "5", "--save-video", "--out", str(ROOT / "outputs")]
    if args.show:
        argv.append("--show")
    analyze.main(argv, detector=BlobDetector())
    print("Open outputs/demo_match/annotated.mp4 to watch the result.")


if __name__ == "__main__":
    main()
