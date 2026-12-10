"""Step 5: turning pixel positions into metres on the pitch.

A *homography* is a 3x3 matrix that maps points on one flat plane to another
flat plane, seen from a different angle. The grass is (nearly) flat, so if we
know where 4 known pitch points appear in the image (you click them), OpenCV
can work out the matrix and then convert any player's foot position from
pixels to metres.

Pitch coordinates used everywhere in this project (metres):

        (0,0) -------- far touchline -------- (L,0)
          |                                     |
     left goal                              right goal
          |                                     |
        (0,W) -------- near touchline ------- (L,W)      <- the camera is here

    X runs along the pitch (0 = left goal line as seen from the camera).
    Y runs across the pitch (0 = far touchline, W = near touchline).

Reliability notes (important!):
- The camera must NOT move. One calibration is only valid while the phone is
  fixed (tripod or wedged on a fence). If it pans or zooms, positions are wrong.
- Errors grow with distance: on the far side one pixel can be over a metre.
  A higher filming position (stand, bank, ladder) helps enormously.
- Wide-angle phone lenses bend straight lines near the edges of the image
  (lens distortion). A homography assumes straight lines stay straight, so
  positions near the edges of the frame are less accurate.
- If the far corners are out of shot, click a rectangle you *can* see - e.g.
  the corners of the penalty area - and type its real coordinates.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List

import cv2
import numpy as np


def default_pitch_corners(length: float, width: float) -> List[List[float]]:
    """Corners in click order: far-left, far-right, near-right, near-left."""
    return [[0.0, 0.0], [length, 0.0], [length, width], [0.0, width]]


def compute_homography(image_points, pitch_points) -> np.ndarray:
    """3x3 matrix that maps image pixels -> pitch metres, from exactly 4 point pairs."""
    src = np.asarray(image_points, dtype=np.float32).reshape(-1, 2)
    dst = np.asarray(pitch_points, dtype=np.float32).reshape(-1, 2)
    if src.shape != (4, 2) or dst.shape != (4, 2):
        raise ValueError("Need exactly 4 image points and 4 pitch points")
    # If 3 of the points lie on (nearly) one straight line the maths has no good answer.
    for pts, name in ((src, "image"), (dst, "pitch")):
        if _has_three_in_a_line(pts):
            raise ValueError(f"3 of the 4 {name} points are (almost) in a straight line - pick other points")
    return cv2.getPerspectiveTransform(src, dst)


def _has_three_in_a_line(pts: np.ndarray) -> bool:
    size = float(np.ptp(pts, axis=0).max()) or 1.0
    for i, j, k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        a, b = pts[j] - pts[i], pts[k] - pts[i]
        triangle_area = abs(a[0] * b[1] - a[1] * b[0]) / 2
        if triangle_area < 1e-3 * size * size:
            return True
    return False


def _apply(matrix: np.ndarray, points) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    if len(pts) == 0:
        return np.empty((0, 2), dtype=np.float32)
    return cv2.perspectiveTransform(pts, matrix).reshape(-1, 2)


def image_to_pitch(H: np.ndarray, points) -> np.ndarray:
    """Convert pixel points, shape (N, 2), to pitch metres, shape (N, 2)."""
    return _apply(H, points)


def pitch_to_image(H: np.ndarray, points) -> np.ndarray:
    """The reverse: pitch metres back to pixels (used for drawing and tests)."""
    return _apply(np.linalg.inv(H), points)


def on_pitch(points, length: float, width: float, margin: float = 3.0) -> np.ndarray:
    """True for points inside the pitch (plus a margin, so players on the line count).
    This removes coaches, subs and parents standing beside the pitch."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    x, y = pts[:, 0], pts[:, 1]
    return (x >= -margin) & (x <= length + margin) & (y >= -margin) & (y <= width + margin)


@dataclass
class Calibration:
    """Everything calibrate.py saves to calibration.json."""

    image_points: List[List[float]]  # the 4 clicked pixels
    pitch_points: List[List[float]]  # the same 4 points in metres
    pitch_length: float = 105.0  # school pitches vary! Measure or look it up.
    pitch_width: float = 68.0
    notes: str = field(default="")

    def homography(self) -> np.ndarray:
        return compute_homography(self.image_points, self.pitch_points)

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path) -> "Calibration":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run scripts/calibrate.py first.")
        return cls(**json.loads(path.read_text()))
