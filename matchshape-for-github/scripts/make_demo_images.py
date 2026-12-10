#!/usr/bin/env python3
"""Make the example pictures used in the README, from a synthetic (cartoon) frame.

    python scripts/make_demo_images.py

Replace them with screenshots from your own matches once you have some
(the images/ folder of an analyze.py run is a good source).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from matchshape.drawing import PitchCanvas, annotate_frame, project_pitch_outline, side_by_side, topdown_preview  # noqa: E402
from matchshape.pipeline import PipelineConfig, analyse_frame  # noqa: E402
from matchshape.synthetic import demo_players, render_scene, synthetic_calibration  # noqa: E402
from matchshape.teams import TeamClassifier, parse_colour, shirt_colour  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "images"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cal = synthetic_calibration()
    H = cal.homography()
    canvas = PitchCanvas(cal.pitch_length, cal.pitch_width)

    for name, gap in (("demo_ok", 11.0), ("demo_flagged", 19.0)):
        frame, detections = render_scene(demo_players(gap=gap), cal)
        classifier = TeamClassifier(parse_colour("red")).fit([shirt_colour(frame, d) for d in detections])
        result = analyse_frame(frame, detections, H, classifier, PipelineConfig())
        flagged = result.shape.gap > 15
        composite = side_by_side(annotate_frame(frame, result, 15, flagging=flagged, time_text="12:34.0"),
                                 canvas.render(result, 15))
        cv2.imwrite(str(OUT / f"{name}.png"), cv2.resize(composite, None, fx=0.6, fy=0.6))

    frame, _ = render_scene(demo_players(), cal)
    clicked = project_pitch_outline(frame, H, cal.pitch_length, cal.pitch_width, (0, 0, 255))
    check = side_by_side(clicked, topdown_preview(frame, H, canvas))
    cv2.imwrite(str(OUT / "calibration_check.png"), cv2.resize(check, None, fx=0.6, fy=0.6))
    print(f"Wrote images to {OUT}")


if __name__ == "__main__":
    main()
