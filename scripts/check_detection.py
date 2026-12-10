#!/usr/bin/env python3
"""Check steps 3 and 4 only: does the tool find the players, and does it
split them into the right teams?

This needs NO calibration, so it works on any video - even one where the
camera moves (which the full analyze.py can't handle).

Instead of the pitch map, people are kept only if the ground under their
feet is grass-coloured (that removes the crowd and people on the touchline).

Example (check one minute starting at 20:00):
    python scripts/check_detection.py data/videos/match1.mp4 --start 1200 --our-colour white

Output folder (default outputs/<video name>_check/):
    check.mp4     the minute with coloured boxes (blue = ours, red = other, grey = unsure)
    frame_*.jpg   a few snapshots
    summary.txt   how many players were found per frame
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from matchshape.detect import make_detector  # noqa: E402
from matchshape.drawing import put_text  # noqa: E402
from matchshape.teams import TeamClassifier, parse_colour, shirt_colour  # noqa: E402
from matchshape.video_io import iter_frames, video_info  # noqa: E402

BOX_COLOURS = {"ours": (255, 150, 0), "other": (0, 0, 255), "unknown": (140, 140, 140)}  # BGR


def standing_on_grass(frame, det, min_fraction=0.3):
    """True if the strip just under the player's feet is mostly green."""
    h, w = frame.shape[:2]
    x1, x2 = int(max(0, det.x1)), int(min(w, det.x2))
    y1, y2 = int(min(h - 1, det.y2)), int(min(h, det.y2 + max(4, det.height * 0.1)))
    if x2 <= x1 or y2 <= y1:
        return False
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV).reshape(-1, 3)
    grass = (hsv[:, 0] >= 30) & (hsv[:, 0] <= 90) & (hsv[:, 1] > 40) & (hsv[:, 2] > 40)
    return grass.mean() >= min_fraction


def main(argv=None):
    p = argparse.ArgumentParser(description="Check player detection and team colours on part of a video.")
    p.add_argument("video")
    p.add_argument("--our-colour", required=True, help="our shirt colour, e.g. white, red, '#c81e1e'")
    p.add_argument("--start", type=float, default=0.0, help="start time in seconds (default 0)")
    p.add_argument("--duration", type=float, default=60.0, help="how many seconds to check (default 60)")
    p.add_argument("--every", type=float, default=0.2, help="seconds between checked frames (default 0.2)")
    p.add_argument("--detector", choices=["yolo", "hog"], default="yolo")
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--confidence", type=float, default=0.3)
    p.add_argument("--clusters", type=int, default=3)
    p.add_argument("--out", default=None, help="output folder (default outputs/<video>_check)")
    args = p.parse_args(argv)

    info = video_info(args.video)
    fps = info["fps"]
    step = max(1, round(args.every * fps))
    start = int(args.start * fps)
    n_frames = max(1, int(args.duration / (step / fps)))
    out = Path(args.out) if args.out else Path("outputs") / f"{Path(args.video).stem}_check"
    out.mkdir(parents=True, exist_ok=True)

    detector = make_detector(args.detector, args.model, args.confidence, args.imgsz)

    def players_in(frame):
        return [d for d in detector.detect(frame) if d.height >= 15 and standing_on_grass(frame, d)]

    # 1) Learn the shirt colours from the first 10 checked frames.
    print("Learning shirt colours...")
    samples = []
    for _, frame in iter_frames(args.video, step=step * 5, start=start, max_frames=10):
        samples += [c for c in (shirt_colour(frame, d) for d in players_in(frame)) if c is not None]
    classifier = TeamClassifier(parse_colour(args.our_colour), args.clusters)
    if len(samples) >= args.clusters * 3:
        classifier.fit(samples)
    print(classifier.describe())

    # 2) Go through the clip, draw boxes, count.
    print(f"Checking {args.duration:.0f} s from {args.start / 60:.1f} min...")
    writer = None
    counts = []
    snapshot_every = max(1, n_frames // 5)
    for k, (index, frame) in enumerate(iter_frames(args.video, step=step, start=start, max_frames=n_frames)):
        players = players_in(frame)
        labels = [classifier.predict(shirt_colour(frame, d)) for d in players]
        counts.append((len(players), labels.count("ours"), labels.count("other"), labels.count("unknown")))

        shown = frame.copy()
        for d, label in zip(players, labels):
            cv2.rectangle(shown, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), BOX_COLOURS[label], 2)
        seconds = index / fps
        put_text(shown, f"{int(seconds // 60):02d}:{seconds % 60:04.1f}  players: {len(players)}  "
                        f"ours (blue): {labels.count('ours')}  other (red): {labels.count('other')}  "
                        f"unsure (grey): {labels.count('unknown')}", (12, 36), scale=0.8)

        if writer is None:
            writer = cv2.VideoWriter(str(out / "check.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps / step, (shown.shape[1], shown.shape[0]))
        writer.write(shown)
        if k % snapshot_every == 0:
            cv2.imwrite(str(out / f"frame_{index:06d}.jpg"), shown)
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{n_frames} frames")
    if writer is not None:
        writer.release()

    c = np.array(counts, dtype=float)
    summary = (
        f"Frames checked: {len(c)}\n"
        f"Players found per frame: average {c[:, 0].mean():.1f}, min {c[:, 0].min():.0f}, max {c[:, 0].max():.0f}\n"
        f"Average per frame: ours {c[:, 1].mean():.1f}, other {c[:, 2].mean():.1f}, unsure {c[:, 3].mean():.1f}\n"
        f"Shirt colour groups:\n{classifier.describe()}\n"
    )
    (out / "summary.txt").write_text(summary)
    print("\n" + summary + f"Results in {out}/")


if __name__ == "__main__":
    main()
