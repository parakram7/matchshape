#!/usr/bin/env python3
"""Steps 3-7: analyse a match video and flag big gaps between our lines.

Example:
    python scripts/analyze.py data/videos/match1.mp4 --our-colour red --threshold 15 --show

What you get in outputs/<video name>/:
    frames.csv   one row per analysed frame (gap, number of players, ...)
    events.csv   one row per flagged moment
    images/      a snapshot of each flagged moment (camera view + pitch diagram)
    clips/       a short video clip around each flagged moment
    annotated.mp4  (only with --save-video) the whole analysed video with drawings
"""

import argparse
import csv
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from matchshape.detect import make_detector  # noqa: E402
from matchshape.drawing import PitchCanvas, annotate_frame, fit_for_display, side_by_side  # noqa: E402
from matchshape.flagging import GapFlagger  # noqa: E402
from matchshape.homography import Calibration  # noqa: E402
from matchshape.pipeline import PipelineConfig, analyse_frame, collect_shirt_colours  # noqa: E402
from matchshape.teams import TeamClassifier, parse_colour  # noqa: E402
from matchshape.video_io import iter_frames, save_clip, video_info  # noqa: E402

WINDOW = "matchshape  (space = pause, q = quit)"


def build_parser():
    p = argparse.ArgumentParser(description="Show our defensive & midfield lines and flag big gaps.")
    p.add_argument("video")
    p.add_argument("--calibration", default="calibration.json", help="file made by calibrate.py")
    p.add_argument("--our-colour", required=True, help="our shirt colour: name (red), hex (#c81e1e) or R,G,B")
    p.add_argument("--our-goal", choices=["left", "right"], default="left",
                   help="the goal WE defend, as seen in the video (swap at half time!)")

    g = p.add_argument_group("shape rule (step 6)")
    g.add_argument("--defenders", type=int, default=4, help="players in the defensive line (default 4)")
    g.add_argument("--midfielders", type=int, default=4, help="players in the midfield line (default 4)")
    g.add_argument("--goalkeeper-zone", type=float, default=16.5, help="metres from goal for the keeper rule")

    g = p.add_argument_group("flagging (step 7)")
    g.add_argument("--threshold", type=float, default=15.0, help="flag when the gap is over this many metres")
    g.add_argument("--min-duration", type=float, default=0.5, help="seconds the gap must stay over (default 0.5)")
    g.add_argument("--smoothing", type=int, default=5, help="rolling-median window in analysed frames")
    g.add_argument("--pad", type=float, default=3.0, help="seconds of video kept before/after each clip")
    g.add_argument("--no-clips", action="store_true", help="don't export video clips (faster)")

    g = p.add_argument_group("detection and colours (steps 3-4)")
    g.add_argument("--detector", choices=["yolo", "hog"], default="yolo")
    g.add_argument("--model", default="yolov8n.pt", help="YOLO weights (yolov8s.pt = slower, more accurate)")
    g.add_argument("--confidence", type=float, default=0.3)
    g.add_argument("--imgsz", type=int, default=1280, help="YOLO input size; bigger finds smaller players")
    g.add_argument("--min-box-height", type=float, default=15, help="ignore boxes shorter than this (pixels)")
    g.add_argument("--clusters", type=int, default=3, help="shirt colour groups (us, them, referee)")
    g.add_argument("--max-colour-distance", type=float, default=60.0)
    g.add_argument("--colour-frames", type=int, default=20, help="frames (1 per second) used to learn colours")
    g.add_argument("--no-grass-filter", action="store_true", help="use if your team plays in green")

    g = p.add_argument_group("running")
    g.add_argument("--step", type=int, default=3, help="analyse every Nth frame (default 3)")
    g.add_argument("--max-frames", type=int, default=None, help="stop after this many analysed frames")
    g.add_argument("--show", action="store_true", help="show a live window")
    g.add_argument("--pause-on-flag", action="store_true", help="with --show: pause when a gap is flagged")
    g.add_argument("--save-video", action="store_true", help="also save the full annotated video")
    g.add_argument("--out", default="outputs", help="output folder (default outputs)")
    return p


def clock(seconds):
    """83.4 -> '01:23.4' (for printing)"""
    return f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"


def file_clock(seconds):
    """83.4 -> '01m23s' (safe in file names)"""
    return f"{int(seconds // 60):02d}m{int(seconds % 60):02d}s"


def learn_team_colours(video, detector, H, cfg, classifier, fps, n_frames):
    """Look at one frame per second for n_frames seconds and cluster the shirt colours."""
    samples = []
    for _, frame in iter_frames(video, step=max(1, int(round(fps))), max_frames=n_frames):
        samples.extend(collect_shirt_colours(frame, detector.detect(frame), H, cfg))
    if len(samples) < classifier.n_clusters * 3:
        print(f"  Only {len(samples)} shirt samples - comparing directly with your colour instead.")
        return
    classifier.fit(samples)
    print(classifier.describe())
    if classifier.our_centre_distance > classifier.max_distance:
        print("  WARNING: no cluster looks much like the colour you gave. Check --our-colour.")


def main(argv=None, detector=None):
    """`detector` can be passed in by tests; normally it is created from the arguments."""
    args = build_parser().parse_args(argv)
    cal = Calibration.load(args.calibration)
    H = cal.homography()
    info = video_info(args.video)
    fps = info["fps"]

    cfg = PipelineConfig(
        pitch_length=cal.pitch_length, pitch_width=cal.pitch_width, our_goal=args.our_goal,
        n_defenders=args.defenders, n_midfielders=args.midfielders, goalkeeper_zone=args.goalkeeper_zone,
        min_box_height=args.min_box_height, remove_grass=not args.no_grass_filter,
    )
    if detector is None:
        print(f"Loading {args.detector} detector...")
        detector = make_detector(args.detector, args.model, args.confidence, args.imgsz)

    print("Learning shirt colours...")
    classifier = TeamClassifier(parse_colour(args.our_colour), args.clusters, args.max_colour_distance)
    learn_team_colours(args.video, detector, H, cfg, classifier, fps, args.colour_frames)

    out_dir = Path(args.out) / Path(args.video).stem
    images_dir, clips_dir = out_dir / "images", out_dir / "clips"
    images_dir.mkdir(parents=True, exist_ok=True)

    canvas = PitchCanvas(cal.pitch_length, cal.pitch_width)
    flagger = GapFlagger(
        threshold_m=args.threshold,
        min_frames=max(1, math.ceil(args.min_duration * fps / args.step)),
        smoothing_window=args.smoothing,
        max_missing=max(1, round(fps / args.step)),  # tolerate ~1 s without a measurable gap
    )

    events = []  # list of dicts, one per flagged moment
    peak_image = None  # picture of the biggest gap in the event currently running
    writer = None
    processed = 0
    started = time.time()

    def save_event(event, image):
        number = len(events) + 1
        stem = f"event_{number:02d}_{file_clock(event.peak_frame / fps)}"
        image_path = images_dir / f"{stem}.jpg"
        if image is not None:
            cv2.imwrite(str(image_path), image)
        events.append({"event": event, "stem": stem, "image": image_path})
        print(f"  FLAG {number}: {clock(event.start_frame / fps)}-{clock(event.end_frame / fps)}, "
              f"peak gap {event.peak_gap:.1f} m at {clock(event.peak_frame / fps)}")

    with open(out_dir / "frames.csv", "w", newline="") as frames_file:
        rows = csv.writer(frames_file)
        rows.writerow(["frame", "time_s", "our_players", "defenders", "midfielders",
                       "defensive_depth_m", "midfield_depth_m", "gap_m", "smoothed_gap_m", "flagged"])
        print("Analysing...")
        for index, frame in iter_frames(args.video, step=args.step, max_frames=args.max_frames):
            result = analyse_frame(frame, detector.detect(frame), H, classifier, cfg)
            finished = flagger.update(index, result.shape.gap)
            if finished:
                save_event(finished, peak_image)

            seconds = index / fps
            composite = side_by_side(
                annotate_frame(frame, result, args.threshold, flagger.smoothed, flagger.is_flagging, clock(seconds)),
                canvas.render(result, args.threshold, flagger.smoothed),
            )
            if flagger.peak_updated:
                peak_image = composite.copy()

            shape = result.shape
            rows.writerow([index, f"{seconds:.2f}", len(result.our_indices), len(shape.defender_idx),
                           len(shape.midfielder_idx), _fmt(shape.defensive_depth), _fmt(shape.midfield_depth),
                           _fmt(shape.gap), _fmt(flagger.smoothed), int(flagger.is_flagging)])

            if args.save_video:
                if writer is None:
                    size = (composite.shape[1], composite.shape[0])
                    writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps / args.step, size)
                writer.write(composite)

            if args.show:
                cv2.imshow(WINDOW, fit_for_display(composite))
                paused = args.pause_on_flag and flagger.just_confirmed
                key = cv2.waitKey(0 if paused else 1) & 0xFF
                if key == ord(" "):
                    key = cv2.waitKey(0) & 0xFF  # pause until another key
                if key == ord("q"):
                    print("Stopped early.")
                    break

            processed += 1
            if processed % 100 == 0:
                rate = processed / (time.time() - started)
                print(f"  {clock(seconds)} analysed ({rate:.1f} frames/s)")

    finished = flagger.finish()
    if finished:
        save_event(finished, peak_image)
    if writer is not None:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()

    # Export a clip around each flagged moment, from the original video.
    pad = int(round(args.pad * fps))
    for item in events:
        item["clip"] = ""
        if not args.no_clips:
            ev = item["event"]
            clip_path = save_clip(args.video, max(0, ev.start_frame - pad), ev.end_frame + pad,
                                  clips_dir / f"{item['stem']}.mp4")
            item["clip"] = str(clip_path)

    with open(out_dir / "events.csv", "w", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(["event", "start", "end", "peak_time", "peak_gap_m", "image", "clip"])
        for number, item in enumerate(events, 1):
            ev = item["event"]
            rows.writerow([number, clock(ev.start_frame / fps), clock(ev.end_frame / fps),
                           clock(ev.peak_frame / fps), f"{ev.peak_gap:.1f}", item["image"], item["clip"]])

    print(f"\nDone: {processed} frames analysed, {len(events)} moments flagged. Results in {out_dir}/")
    return {"out_dir": out_dir, "events": [item["event"] for item in events], "frames_processed": processed}


def _fmt(value):
    return "" if value is None else f"{value:.2f}"


if __name__ == "__main__":
    main()
