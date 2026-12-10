"""Drawing: boxes and lines on the video frame, plus a top-down pitch diagram.

All colours here are BGR (OpenCV order), not RGB.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .homography import pitch_to_image
from .lines import depth_to_x
from .pipeline import FrameResult

DEFENDER_COLOUR = (255, 150, 0)  # blue
MIDFIELD_COLOUR = (0, 200, 255)  # amber
GOALKEEPER_COLOUR = (220, 0, 220)  # magenta
OUR_OTHER_COLOUR = (255, 255, 255)  # our forwards: white
OPPONENT_COLOUR = (150, 150, 150)  # grey
UNKNOWN_COLOUR = (80, 80, 80)
ALERT_COLOUR = (0, 0, 255)  # red
OK_COLOUR = (80, 220, 80)  # green
LABEL_COLOURS = {"ours": OUR_OTHER_COLOUR, "other": OPPONENT_COLOUR, "unknown": UNKNOWN_COLOUR}


def put_text(img, text, origin, colour=(255, 255, 255), scale=0.7, thickness=2):
    """Text on a dark background box so it's readable on any frame."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = int(origin[0]), int(origin[1])
    cv2.rectangle(img, (x - 4, y - h - 6), (x + w + 4, y + baseline + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), font, scale, colour, thickness, cv2.LINE_AA)


def _polyline(img, points, colour, thickness):
    pts = np.round(np.asarray(points)).astype(np.int32).reshape(-1, 1, 2)
    if len(pts) >= 2:
        cv2.polylines(img, [pts], False, colour, thickness, cv2.LINE_AA)
    for p in pts.reshape(-1, 2):
        cv2.circle(img, tuple(int(v) for v in p), thickness + 3, colour, -1, cv2.LINE_AA)


def gap_text(gap: Optional[float]) -> str:
    return "gap: --" if gap is None else f"gap: {gap:.1f} m"


class PitchCanvas:
    """A top-down pitch diagram. Converts metres to pixels with to_px()."""

    def __init__(self, length: float, width: float, px_per_m: float = 8.0, margin_m: float = 5.0):
        self.length, self.width = length, width
        self.px_per_m, self.margin_m = px_per_m, margin_m
        self.image_width = int(round((length + 2 * margin_m) * px_per_m))
        self.image_height = int(round((width + 2 * margin_m) * px_per_m))
        self._base = self._draw_markings()

    @property
    def metres_to_pixels(self) -> np.ndarray:
        """3x3 matrix doing the same as to_px(); used for the calibration preview."""
        s, m = self.px_per_m, self.margin_m * self.px_per_m
        return np.array([[s, 0, m], [0, s, m], [0, 0, 1]], dtype=np.float64)

    def to_px(self, points) -> np.ndarray:
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        return np.round((pts + self.margin_m) * self.px_per_m).astype(int)

    def _pt(self, x, y):
        return tuple(int(v) for v in self.to_px([[x, y]])[0])

    def _draw_markings(self) -> np.ndarray:
        L, W = self.length, self.width
        img = np.full((self.image_height, self.image_width, 3), (50, 120, 50), np.uint8)
        white, t = (235, 235, 235), 2
        cv2.rectangle(img, self._pt(0, 0), self._pt(L, W), white, t)
        cv2.line(img, self._pt(L / 2, 0), self._pt(L / 2, W), white, t)
        cv2.circle(img, self._pt(L / 2, W / 2), int(9.15 * self.px_per_m), white, t)
        for box_depth, box_width in ((16.5, 40.32), (5.5, 18.32)):  # penalty area, goal area
            box_width = min(box_width, W)
            y0 = (W - box_width) / 2
            cv2.rectangle(img, self._pt(0, y0), self._pt(box_depth, y0 + box_width), white, t)
            cv2.rectangle(img, self._pt(L - box_depth, y0), self._pt(L, y0 + box_width), white, t)
        return img

    def _dashed_vertical(self, img, x_m, colour):
        y = 0.0
        while y < self.width:
            cv2.line(img, self._pt(x_m, y), self._pt(x_m, min(y + 2.0, self.width)), colour, 2)
            y += 4.0

    def render(self, result: FrameResult, threshold: float, display_gap: Optional[float] = None) -> np.ndarray:
        """Draw everyone on the diagram. display_gap: value shown in the title
        (e.g. the smoothed gap); defaults to this frame's raw gap."""
        img = self._base.copy()
        cfg, shape = result.config, result.shape
        gap = shape.gap if display_gap is None else display_gap

        # Opponents/referee/unknown: small grey dots
        for pos, label in zip(result.positions, result.labels):
            if label != "ours":
                cv2.circle(img, self._pt(*pos), 5, LABEL_COLOURS[label], -1, cv2.LINE_AA)

        # Our players not in either line (forwards): white dots
        in_lines = set(shape.defender_idx.tolist()) | set(shape.midfielder_idx.tolist())
        for i, pos in enumerate(result.our_positions):
            if i not in in_lines and i != shape.goalkeeper_idx:
                cv2.circle(img, self._pt(*pos), 6, OUR_OTHER_COLOUR, -1, cv2.LINE_AA)
        if shape.goalkeeper_idx is not None:
            cv2.circle(img, self._pt(*result.our_positions[shape.goalkeeper_idx]), 6, GOALKEEPER_COLOUR, -1)

        # Each line's average depth (dashed) and the players joined up (solid)
        for depth, colour in ((shape.defensive_depth, DEFENDER_COLOUR), (shape.midfield_depth, MIDFIELD_COLOUR)):
            if depth is not None:
                self._dashed_vertical(img, depth_to_x(depth, cfg.pitch_length, cfg.our_goal), colour)
        _polyline(img, self.to_px(result.line_points("defenders")), DEFENDER_COLOUR, 3)
        _polyline(img, self.to_px(result.line_points("midfielders")), MIDFIELD_COLOUR, 3)

        # Arrow showing the gap, drawn in the margin below the pitch
        if shape.gap is not None:
            x_def = depth_to_x(shape.defensive_depth, cfg.pitch_length, cfg.our_goal)
            x_mid = depth_to_x(shape.midfield_depth, cfg.pitch_length, cfg.our_goal)
            y = self.width + self.margin_m * 0.5
            colour = ALERT_COLOUR if shape.gap > threshold else OK_COLOUR
            cv2.arrowedLine(img, self._pt(x_def, y), self._pt(x_mid, y), colour, 2, tipLength=0.15)
            cv2.arrowedLine(img, self._pt(x_mid, y), self._pt(x_def, y), colour, 2, tipLength=0.15)

        colour = ALERT_COLOUR if gap is not None and gap > threshold else (255, 255, 255)
        put_text(img, f"{gap_text(gap)}  (limit {threshold:g} m)", (10, 28), colour, 0.6)
        return img


def annotate_frame(frame, result: FrameResult, threshold: float, display_gap: Optional[float] = None,
                   flagging: bool = False, time_text: str = "") -> np.ndarray:
    """Draw boxes, the two lines and the gap on a copy of the camera frame."""
    img = frame.copy()
    for det, label in zip(result.detections, result.labels):
        cv2.rectangle(img, (int(det.x1), int(det.y1)), (int(det.x2), int(det.y2)), LABEL_COLOURS[label], 2)
    _polyline(img, result.line_points("defenders", "image"), DEFENDER_COLOUR, 3)
    _polyline(img, result.line_points("midfielders", "image"), MIDFIELD_COLOUR, 3)
    if result.shape.goalkeeper_idx is not None:
        foot = result.our_feet[result.shape.goalkeeper_idx]
        cv2.circle(img, (int(foot[0]), int(foot[1])), 8, GOALKEEPER_COLOUR, -1)

    gap = result.shape.gap if display_gap is None else display_gap
    n_def, n_mid = len(result.shape.defender_idx), len(result.shape.midfielder_idx)
    info = f"{time_text}  ours: {len(result.our_indices)}  def: {n_def}  mid: {n_mid}  {gap_text(gap)}"
    put_text(img, info.strip(), (12, 32))
    if flagging:
        put_text(img, f"GAP OVER {threshold:g} m", (12, 72), ALERT_COLOUR, 1.0, 3)
        cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), ALERT_COLOUR, 8)
    return img


def side_by_side(frame, pitch_img) -> np.ndarray:
    """Camera view on the left, pitch diagram (scaled to the same height) on the right."""
    h = frame.shape[0]
    scale = h / pitch_img.shape[0]
    pitch = cv2.resize(pitch_img, (int(round(pitch_img.shape[1] * scale)), h))
    return np.hstack([frame, pitch])


def fit_for_display(img, max_width: int = 1600, max_height: int = 900) -> np.ndarray:
    """Shrink big images so the window fits on a laptop screen."""
    scale = min(1.0, max_width / img.shape[1], max_height / img.shape[0])
    return img if scale == 1.0 else cv2.resize(img, None, fx=scale, fy=scale)


def topdown_preview(frame, H, canvas: PitchCanvas) -> np.ndarray:
    """Warp the camera frame into the top-down view with pitch markings on top.
    If the calibration is good, the real white lines match the drawn ones."""
    warp = cv2.warpPerspective(frame, canvas.metres_to_pixels @ H, (canvas.image_width, canvas.image_height))
    markings = canvas._base
    is_line = np.all(markings > 200, axis=2)
    out = warp.copy()
    out[is_line] = (0, 0, 255)  # draw the expected markings in red
    return out


def draw_clicked_points(img, points, labels=None) -> np.ndarray:
    """Used by calibrate.py to show the points clicked so far."""
    out = img.copy()
    pts = [tuple(int(v) for v in p) for p in points]
    for i, p in enumerate(pts):
        cv2.circle(out, p, 6, ALERT_COLOUR, -1)
        put_text(out, labels[i] if labels else str(i + 1), (p[0] + 8, p[1] - 8), scale=0.6)
    if len(pts) >= 2:
        cv2.polylines(out, [np.array(pts, np.int32)], len(pts) == 4, ALERT_COLOUR, 2)
    return out


def project_pitch_outline(frame, H, length, width, colour=(255, 255, 255)) -> np.ndarray:
    """Draw the pitch outline and halfway line back onto the camera frame (checking aid)."""
    out = frame.copy()
    corners = pitch_to_image(H, [[0, 0], [length, 0], [length, width], [0, width]])
    cv2.polylines(out, [np.round(corners).astype(np.int32)], True, colour, 2)
    halfway = pitch_to_image(H, [[length / 2, 0], [length / 2, width]])
    cv2.line(out, tuple(np.round(halfway[0]).astype(int)), tuple(np.round(halfway[1]).astype(int)), colour, 2)
    return out
