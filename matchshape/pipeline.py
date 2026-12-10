"""Glue code: run one frame through steps 4-6.

    detections (pixels) -> keep people on the pitch -> shirt colour -> ours?
                        -> pitch positions (metres) -> defensive/midfield lines

Kept separate from scripts/analyze.py so that tests can call it directly
with fake detections.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np

from .detect import Detection
from .homography import image_to_pitch, on_pitch
from .lines import ShapeResult, group_lines
from .teams import TeamClassifier, shirt_colour


@dataclass
class PipelineConfig:
    pitch_length: float = 105.0
    pitch_width: float = 68.0
    our_goal: str = "left"  # which goal we defend, as seen from the camera
    n_defenders: int = 4
    n_midfielders: int = 4
    goalkeeper_zone: float = 16.5
    min_box_height: float = 15.0  # pixels; smaller boxes are usually noise
    pitch_margin: float = 3.0  # metres outside the lines still counted as "on the pitch"
    remove_grass: bool = True


@dataclass
class FrameResult:
    config: PipelineConfig
    detections: List[Detection]  # people on the pitch
    labels: List[str]  # 'ours' / 'other' / 'unknown', one per detection
    feet: np.ndarray  # (N, 2) foot points in pixels
    positions: np.ndarray  # (N, 2) the same points in pitch metres
    our_indices: np.ndarray  # which detections are ours
    shape: ShapeResult = field(default_factory=ShapeResult)  # indices into our_indices

    @property
    def our_positions(self) -> np.ndarray:
        return self.positions[self.our_indices]

    @property
    def our_feet(self) -> np.ndarray:
        return self.feet[self.our_indices]

    def line_points(self, which: str, space: str = "pitch") -> np.ndarray:
        """Points of one line ('defenders' or 'midfielders'), sorted across the
        pitch (far touchline to near) so they can be joined with a polyline."""
        idx = {"defenders": self.shape.defender_idx, "midfielders": self.shape.midfielder_idx}[which]
        if len(idx) == 0:
            return np.empty((0, 2))
        pitch = self.our_positions[idx]
        points = pitch if space == "pitch" else self.our_feet[idx]
        return points[np.argsort(pitch[:, 1])]


def _on_pitch_detections(detections, H, cfg: PipelineConfig):
    """Drop tiny boxes and people whose feet are off the pitch."""
    dets = [d for d in detections if d.height >= cfg.min_box_height]
    feet = np.array([d.foot for d in dets], dtype=float).reshape(-1, 2)
    positions = image_to_pitch(H, feet).astype(float)
    keep = on_pitch(positions, cfg.pitch_length, cfg.pitch_width, cfg.pitch_margin)
    return [d for d, k in zip(dets, keep) if k], feet[keep], positions[keep]


def collect_shirt_colours(frame, detections, H, cfg: PipelineConfig) -> list:
    """Shirt colours of everyone on the pitch (used to train the TeamClassifier)."""
    dets, _, _ = _on_pitch_detections(detections, H, cfg)
    colours = [shirt_colour(frame, d, cfg.remove_grass) for d in dets]
    return [c for c in colours if c is not None]


def analyse_frame(frame, detections, H, classifier: TeamClassifier, cfg: PipelineConfig) -> FrameResult:
    dets, feet, positions = _on_pitch_detections(detections, H, cfg)
    labels = [classifier.predict(shirt_colour(frame, d, cfg.remove_grass)) for d in dets]
    our_indices = np.array([i for i, label in enumerate(labels) if label == "ours"], dtype=int)
    shape = group_lines(
        positions[our_indices],
        pitch_length=cfg.pitch_length,
        our_goal=cfg.our_goal,
        n_defenders=cfg.n_defenders,
        n_midfielders=cfg.n_midfielders,
        goalkeeper_zone=cfg.goalkeeper_zone,
    )
    return FrameResult(cfg, dets, labels, feet, positions, our_indices, shape)
