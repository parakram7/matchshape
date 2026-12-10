#!/usr/bin/env python3
"""Step 5: click 4 known pitch points to calibrate the camera.

Default: click the 4 corners of the pitch in this order
    1 far-left   2 far-right   3 near-right   4 near-left
("far" = the touchline away from the camera, "left" = left as you look at the screen).

Can't see the far corners? Click any rectangle whose real size you know and
give its coordinates in metres in the same click order, e.g. the left
penalty area of a 105 x 68 m pitch:
    --pitch-points "0,13.84;16.5,13.84;16.5,54.16;0,54.16"
(A bigger rectangle gives more accurate results than a small one.)

Keys:  u = undo last click    s or Enter = save (after 4 clicks)    q / Esc = quit

Examples:
    python scripts/calibrate.py data/videos/match1.mp4 --frame 300 --length 90 --width 55
    python scripts/calibrate.py data/frames/frame_000300.jpg
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from matchshape.drawing import (PitchCanvas, draw_clicked_points, fit_for_display,  # noqa: E402
                                project_pitch_outline, put_text, topdown_preview)
from matchshape.homography import Calibration, default_pitch_corners  # noqa: E402

WINDOW = "calibrate - click 4 points"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_points(text):
    """'0,0;105,0;105,68;0,68' -> [[0,0],[105,0],[105,68],[0,68]]"""
    points = [[float(v) for v in pair.split(",")] for pair in text.split(";") if pair.strip()]
    if len(points) != 4 or any(len(p) != 2 for p in points):
        raise ValueError("--pitch-points needs exactly 4 'x,y' pairs separated by ';'")
    return points


def load_frame(source, frame_number):
    if Path(source).suffix.lower() in IMAGE_EXTENSIONS:
        frame = cv2.imread(str(source))
    else:
        cap = cv2.VideoCapture(str(source))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ok, frame = cap.read()
        cap.release()
        frame = frame if ok else None
    if frame is None:
        raise FileNotFoundError(f"Could not read a frame from {source}")
    return frame


def main(argv=None):
    parser = argparse.ArgumentParser(description="Click 4 pitch points to map pixels to metres.")
    parser.add_argument("source", help="video file or image")
    parser.add_argument("--frame", type=int, default=0, help="which video frame to use (default 0)")
    parser.add_argument("--length", type=float, default=105.0, help="pitch length in metres (default 105)")
    parser.add_argument("--width", type=float, default=68.0, help="pitch width in metres (default 68)")
    parser.add_argument("--pitch-points", default=None, help="real coordinates of your 4 clicks (see top of file)")
    parser.add_argument("--out", default="calibration.json", help="where to save (default calibration.json)")
    args = parser.parse_args(argv)

    frame = load_frame(args.source, args.frame)
    if args.pitch_points:
        pitch_points = parse_points(args.pitch_points)
        labels = [f"{i + 1} ({p[0]:g},{p[1]:g})" for i, p in enumerate(pitch_points)]
    else:
        pitch_points = default_pitch_corners(args.length, args.width)
        labels = ["1 far-left", "2 far-right", "3 near-right", "4 near-left"]

    # Phone frames can be bigger than the screen: show a scaled copy and
    # convert each click back to full-size pixel coordinates.
    display = fit_for_display(frame, 1400, 850)
    scale = display.shape[1] / frame.shape[1]
    clicks = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append([x / scale, y / scale])

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        shown = draw_clicked_points(display, [[x * scale, y * scale] for x, y in clicks], labels)
        msg = f"Click {labels[len(clicks)]}" if len(clicks) < 4 else "Press s to save, u to undo"
        put_text(shown, msg + "   (u = undo, q = quit)", (10, 30))
        cv2.imshow(WINDOW, shown)
        key = cv2.waitKey(20) & 0xFF
        if key in (ord("q"), 27):
            print("Quit without saving.")
            cv2.destroyAllWindows()
            return
        if key in (ord("u"), 8, 127) and clicks:
            clicks.pop()
        if key in (ord("s"), 13) and len(clicks) == 4:
            break

    cal = Calibration(clicks, pitch_points, args.length, args.width, notes=f"from {args.source} frame {args.frame}")
    H = cal.homography()
    cal.save(args.out)
    print(f"Saved {args.out}")

    # Checking aid: top-down warp of the frame (real lines should match the red
    # drawn ones) and the pitch outline projected back onto the camera view.
    canvas = PitchCanvas(args.length, args.width)
    preview = topdown_preview(frame, H, canvas)
    cv2.imwrite("calibration_preview.jpg", preview)
    cv2.imshow(WINDOW, fit_for_display(project_pitch_outline(frame, H, args.length, args.width), 1400, 850))
    cv2.imshow("top-down check (red = expected lines)", fit_for_display(preview))
    print("Check the two windows: white/red lines should sit on the real pitch lines. Press any key to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
