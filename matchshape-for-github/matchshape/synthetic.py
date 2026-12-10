"""Fake "camera" images of a match, drawn from known player positions.

Real footage has no answer key, so for tests and README pictures we draw
simple cartoon players (head, coloured shirt, black shorts, legs) at known
pitch positions, viewed through a known homography. Then we can check that
the pipeline finds the gap we put in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from .detect import Detection
from .homography import Calibration, default_pitch_corners, pitch_to_image

GRASS_BGR = (50, 140, 50)
SKIN_BGR = (150, 180, 225)
SHORTS_BGR = (30, 30, 30)

OUR_RGB = (220, 30, 30)  # red shirts
OPPONENT_RGB = (30, 70, 210)  # blue shirts
REFEREE_RGB = (240, 220, 0)  # yellow shirt


@dataclass
class SyntheticPlayer:
    x: float  # metres along the pitch
    y: float  # metres across the pitch
    shirt_rgb: Tuple[int, int, int]


def synthetic_calibration(frame_size=(1280, 720), length=105.0, width=68.0) -> Calibration:
    """A camera on the near touchline, high up, seeing the whole pitch."""
    w, h = frame_size
    image_points = [[0.27 * w, 0.25 * h], [0.73 * w, 0.25 * h], [0.98 * w, 0.97 * h], [0.02 * w, 0.97 * h]]
    return Calibration(image_points, default_pitch_corners(length, width), length, width, "synthetic")


def render_scene(players: Sequence[SyntheticPlayer], cal: Calibration, frame_size=(1280, 720),
                 draw_lines: bool = True) -> Tuple[np.ndarray, List[Detection]]:
    """Return (frame, perfect detections) for the given players."""
    w, h = frame_size
    frame = np.full((h, w, 3), GRASS_BGR, np.uint8)
    H = cal.homography()
    L, W = cal.pitch_length, cal.pitch_width

    if draw_lines:  # straight lines stay straight under a homography, so endpoints are enough
        for a, b in [((0, 0), (L, 0)), ((L, 0), (L, W)), ((L, W), (0, W)), ((0, W), (0, 0)), ((L / 2, 0), (L / 2, W))]:
            p, q = pitch_to_image(H, [a, b])
            cv2.line(frame, tuple(np.round(p).astype(int)), tuple(np.round(q).astype(int)), (230, 230, 230), 2)

    detections = []
    for player in sorted(players, key=lambda pl: pl.y):  # far players first, near ones drawn on top
        fx, fy = pitch_to_image(H, [[player.x, player.y]])[0]
        height = h * (0.05 + 0.07 * player.y / W)  # nearer players look bigger
        width = 0.4 * height
        x1, y1 = fx - width / 2, fy - height

        def band(top, bottom, colour, frac_width=1.0):
            bw = width * frac_width
            cv2.rectangle(frame, (int(fx - bw / 2), int(y1 + top * height)),
                          (int(fx + bw / 2), int(y1 + bottom * height)), colour, -1)

        r, g, b = player.shirt_rgb
        band(0.00, 0.15, SKIN_BGR, 0.45)  # head
        band(0.15, 0.55, (b, g, r))  # shirt
        band(0.55, 0.72, SHORTS_BGR, 0.9)  # shorts
        band(0.72, 1.00, SKIN_BGR, 0.6)  # legs
        detections.append(Detection(x1, y1, x1 + width, fy, 1.0))
    return frame, detections


class BlobDetector:
    """Demo/test-only detector: every connected non-grass blob is a 'person'.
    Works on the cartoon frames above, NOT on real video (use YOLO for that)."""

    def detect(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        grass = (hsv[..., 0] >= 35) & (hsv[..., 0] <= 85) & (hsv[..., 1] > 40) & (hsv[..., 2] > 40)
        mask = cv2.morphologyEx((~grass).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        return [Detection(x, y, x + w, y + h) for x, y, w, h, area in stats[1:count] if h >= 15 and area >= 60]


def demo_players(gap: float = 18.0, defensive_depth: float = 22.0) -> List[SyntheticPlayer]:
    """A red team (defending the left goal) in a 4-4-2 with a chosen gap, plus
    blue opponents and a yellow referee, spaced so nobody overlaps."""
    d, m = defensive_depth, defensive_depth + gap
    ours = [(5, 34)]  # goalkeeper (in red here too, to test the goalkeeper rule)
    ours += [(d - 1, 12), (d + 1, 27), (d, 41), (d, 56)]  # back four
    ours += [(m, 10), (m + 1, 25), (m - 1, 43), (m, 58)]  # midfield four
    ours += [(m + 18, 26), (m + 18, 42)]  # two strikers
    opponents = [(x, y) for x in (75, 87) for y in (8, 24, 40, 56)] + [(97, 30), (97, 46), (101, 64)]
    players = [SyntheticPlayer(x, y, OUR_RGB) for x, y in ours]
    players += [SyntheticPlayer(x, y, OPPONENT_RGB) for x, y in opponents]
    players.append(SyntheticPlayer(66, 66, REFEREE_RGB))
    return players
