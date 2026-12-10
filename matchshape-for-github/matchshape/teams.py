"""Step 4: telling our players apart from opponents and the referee.

Idea:
1. For each detected box, cut out the shirt area (upper-middle of the box,
   which avoids the head, shorts, legs and most of the background).
2. Throw away green "grass" pixels that sneak into the crop.
3. Summarise the remaining pixels as one colour (the median).
4. Collect those colours from many players over many frames and group them
   with k-means clustering into k groups (default 3: us, them, referee).
5. The group whose centre is closest to the shirt colour you typed in
   (e.g. "red") is "ours". Everything else is "other".

We compare colours in the **Lab** colour space instead of BGR/RGB: in Lab,
the straight-line distance between two colours roughly matches how different
they look to a human, and brightness (L) is separate from colour (a, b).

Reliability notes:
- Shadows, evening light and white balance changes shift colours. Re-run on
  each match rather than reusing old settings.
- If both teams wear similar colours (e.g. white vs light grey), this fails.
- If your team plays in green, use --no-grass-filter (or the shirt is erased).
- Goalkeepers wear a different colour, so ours is usually labelled "other" and
  ignored. That's OK: we only need outfield players for the lines.
- Overlapping players mix two shirts into one box.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import cv2
import numpy as np

from .detect import Detection

# A few named colours (RGB) so users can type --our-colour red
NAMED_COLOURS = {
    "red": (200, 30, 30),
    "maroon": (120, 20, 30),
    "orange": (240, 120, 20),
    "yellow": (240, 220, 30),
    "green": (30, 150, 60),
    "sky": (110, 170, 230),
    "blue": (30, 60, 200),
    "navy": (20, 30, 80),
    "purple": (110, 40, 150),
    "white": (235, 235, 235),
    "grey": (130, 130, 130),
    "black": (25, 25, 25),
}


def parse_colour(text: str) -> tuple:
    """Turn 'red', '#c81e1e' or '200,30,30' into an (R, G, B) tuple."""
    text = text.strip().lower()
    if text in NAMED_COLOURS:
        return NAMED_COLOURS[text]
    if text.startswith("#") and len(text) == 7:
        return tuple(int(text[i : i + 2], 16) for i in (1, 3, 5))
    parts = [p for p in text.replace(" ", "").split(",") if p]
    if len(parts) == 3:
        values = tuple(int(p) for p in parts)
        if all(0 <= v <= 255 for v in values):
            return values
    raise ValueError(f"Can't understand colour '{text}'. Try a name like 'red', '#ff0000' or '255,0,0'.")


def rgb_to_lab(rgb: Sequence[int]) -> np.ndarray:
    """Convert one RGB colour to OpenCV's 8-bit Lab (each value 0-255)."""
    bgr = np.uint8([[[rgb[2], rgb[1], rgb[0]]]])
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).reshape(3).astype(np.float32)


def lab_to_rgb(lab: Sequence[float]) -> tuple:
    """Convert an OpenCV 8-bit Lab colour back to (R, G, B), for printing."""
    lab = np.clip(np.asarray(lab, dtype=np.float32), 0, 255).astype(np.uint8).reshape(1, 1, 3)
    b, g, r = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR).reshape(3)
    return int(r), int(g), int(b)


def shirt_colour(frame: np.ndarray, det: Detection, remove_grass: bool = True) -> Optional[np.ndarray]:
    """Median Lab colour of the shirt area of one detection, or None if unclear."""
    h, w = frame.shape[:2]
    bw, bh = det.width, det.height
    # Shirt region: 15%-50% down the box (below the head, above the shorts),
    # and the middle half of the width (avoids arms and background).
    x1 = int(max(0, det.x1 + 0.25 * bw))
    x2 = int(min(w, det.x2 - 0.25 * bw))
    y1 = int(max(0, det.y1 + 0.15 * bh))
    y2 = int(min(h, det.y1 + 0.50 * bh))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None  # box too small or off the edge of the frame
    crop = frame[y1:y2, x1:x2]
    pixels = crop.reshape(-1, 3)

    if remove_grass:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        hue, sat, val = hsv[:, 0], hsv[:, 1], hsv[:, 2]
        # OpenCV hue runs 0-180; grass green is roughly 35-85.
        is_grass = (hue >= 35) & (hue <= 85) & (sat > 40) & (val > 40)
        pixels = pixels[~is_grass]

    if len(pixels) < 6:
        return None  # nearly all grass: probably not a real player box
    lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    # Median (not mean) so a few odd pixels (a logo, a shadow) don't matter.
    return np.median(lab.astype(np.float32), axis=0)


class TeamClassifier:
    """Labels a shirt colour as 'ours', 'other' or 'unknown'."""

    def __init__(self, our_colour_rgb: Sequence[int], n_clusters: int = 3, max_distance: float = 60.0):
        self.our_lab = rgb_to_lab(our_colour_rgb)
        self.n_clusters = n_clusters
        # Colours further than this (Lab units) from every cluster centre are 'unknown'.
        self.max_distance = max_distance
        self.centres: Optional[np.ndarray] = None
        self.cluster_sizes: Optional[np.ndarray] = None
        self.our_cluster: Optional[int] = None

    def fit(self, colours: Iterable[np.ndarray]) -> "TeamClassifier":
        """Find the main shirt colours with k-means, then pick the one closest to ours."""
        data = np.asarray([c for c in colours if c is not None], dtype=np.float32).reshape(-1, 3)
        if len(data) < self.n_clusters:
            raise ValueError(f"Need at least {self.n_clusters} colours to cluster, got {len(data)}")
        cv2.setRNGSeed(0)  # same answer every run
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
        _, labels, centres = cv2.kmeans(data, self.n_clusters, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
        self.centres = centres
        self.cluster_sizes = np.bincount(labels.ravel(), minlength=self.n_clusters)
        self.our_cluster = int(np.argmin(np.linalg.norm(centres - self.our_lab, axis=1)))
        return self

    @property
    def our_centre_distance(self) -> Optional[float]:
        """How far the 'ours' cluster is from the colour you typed. Big = suspicious."""
        if self.centres is None:
            return None
        return float(np.linalg.norm(self.centres[self.our_cluster] - self.our_lab))

    def describe(self) -> str:
        """Human-readable summary of the clusters, printed by analyze.py."""
        if self.centres is None:
            return "Not fitted: comparing every shirt directly with your colour."
        lines = []
        for i, (centre, size) in enumerate(zip(self.centres, self.cluster_sizes)):
            tag = "  <- ours" if i == self.our_cluster else ""
            lines.append(f"  cluster {i}: RGB {lab_to_rgb(centre)}  ({size} samples){tag}")
        return "\n".join(lines)

    def predict(self, colour: Optional[np.ndarray]) -> str:
        if colour is None:
            return "unknown"
        colour = np.asarray(colour, dtype=np.float32)
        if self.centres is None:
            # Not fitted yet: just compare with the reference colour.
            return "ours" if np.linalg.norm(colour - self.our_lab) < self.max_distance else "other"
        distances = np.linalg.norm(self.centres - colour, axis=1)
        nearest = int(np.argmin(distances))
        if distances[nearest] > self.max_distance:
            return "unknown"
        return "ours" if nearest == self.our_cluster else "other"
