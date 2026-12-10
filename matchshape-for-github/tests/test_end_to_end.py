"""Run the whole thing on a fake video where we know the right answer.

The real detector (YOLO) isn't used here - it would need a big download and
can't detect cartoon players anyway. Instead BlobDetector finds the
non-grass blobs that synthetic.py draws. Everything after detection is the
real code.
"""

import csv
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

from matchshape.pipeline import PipelineConfig, analyse_frame
from matchshape.synthetic import BlobDetector, demo_players, render_scene, synthetic_calibration
from matchshape.teams import TeamClassifier, parse_colour, shirt_colour

ROOT = Path(__file__).resolve().parent.parent


def test_single_frame_gap_matches_what_we_drew():
    cal = synthetic_calibration()
    frame, detections = render_scene(demo_players(gap=18.0), cal)
    classifier = TeamClassifier(parse_colour("red")).fit([shirt_colour(frame, d) for d in detections])
    result = analyse_frame(frame, detections, cal.homography(), classifier, PipelineConfig())
    assert result.shape.goalkeeper_idx is not None
    assert len(result.shape.defender_idx) == 4 and len(result.shape.midfielder_idx) == 4
    # Boxes from perfect detections: should be within a few cm of the true 18 m.
    assert result.shape.gap == pytest.approx(18.0, abs=0.5)


def load_analyze_script():
    spec = importlib.util.spec_from_file_location("analyze", ROOT / "scripts" / "analyze.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_full_script_flags_the_big_gap(tmp_path):
    # 1. Make a 6-second fake match at 10 fps: gap 10 m, then 22 m, then 10 m.
    cal = synthetic_calibration()
    cal.save(tmp_path / "calibration.json")
    video_path = tmp_path / "fake_match.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 720))
    for i in range(60):
        gap = 22.0 if 20 <= i < 40 else 10.0
        frame, _ = render_scene(demo_players(gap=gap), cal, draw_lines=False)
        writer.write(frame)
    writer.release()

    # 2. Run the real analyze.py with the test detector.
    analyze = load_analyze_script()
    summary = analyze.main([
        str(video_path), "--calibration", str(tmp_path / "calibration.json"), "--our-colour", "red",
        "--threshold", "15", "--step", "1", "--min-duration", "0.5", "--smoothing", "3", "--pad", "0.5",
        "--colour-frames", "3", "--out", str(tmp_path / "out"),
    ], detector=BlobDetector())

    # 3. Exactly one flagged moment, in the right place, with an image and a clip.
    events = summary["events"]
    assert len(events) == 1
    assert 18 <= events[0].start_frame <= 23 and 37 <= events[0].end_frame <= 42
    assert events[0].peak_gap == pytest.approx(22.0, abs=1.0)
    out = summary["out_dir"]
    assert len(list((out / "images").glob("*.jpg"))) == 1
    assert len(list((out / "clips").glob("*.mp4"))) == 1
    with open(out / "frames.csv") as f:
        assert len(list(csv.DictReader(f))) == 60
