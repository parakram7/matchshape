"""Step 6: grouping our players into a defensive line and a midfield line.

The simple, adjustable rule:
1. Measure each of our players' *depth*: distance (metres) from our own goal line.
2. Goalkeeper: if the deepest player is inside `goalkeeper_zone` (default:
   the 16.5 m penalty-area depth) AND at least `goalkeeper_gap` metres deeper
   than the next player, call them the goalkeeper and leave them out.
   (Usually the keeper's different shirt colour has already removed them.)
3. Defenders = the next `n_defenders` deepest players (default 4).
4. Midfielders = the next `n_midfielders` deepest players (default 4).
5. Each line's depth = the average depth of its players.
6. Gap = midfield depth - defensive depth, in metres.

Change n_defenders / n_midfielders to match your formation, e.g. 3 and 5 for 3-5-2.

Reliability notes:
- The rule counts players, so if a defender is missed (occluded, out of
  shot), the deepest midfielder gets "promoted" to defender and the gap shrinks.
  Check `len(defender_idx)` and treat frames with too few players carefully.
- Full-backs who bomb forward will be counted as midfielders. That's often
  exactly the moment you care about, but read the diagram, not just the number.
- If our players leave the frame (camera doesn't see the whole pitch), lines
  are built from whoever is visible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class ShapeResult:
    """Indices refer to the positions array passed to group_lines()."""

    goalkeeper_idx: Optional[int] = None
    defender_idx: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    midfielder_idx: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    defensive_depth: Optional[float] = None  # metres from our goal line
    midfield_depth: Optional[float] = None

    @property
    def gap(self) -> Optional[float]:
        """Distance between the lines in metres, or None if a line is missing."""
        if self.defensive_depth is None or self.midfield_depth is None:
            return None
        return self.midfield_depth - self.defensive_depth


def depth_from_own_goal(positions, pitch_length: float, our_goal: str = "left") -> np.ndarray:
    """Distance of each player from the goal line we are defending."""
    if our_goal not in ("left", "right"):
        raise ValueError("our_goal must be 'left' or 'right' (as seen from the camera)")
    x = np.asarray(positions, dtype=float).reshape(-1, 2)[:, 0]
    return x if our_goal == "left" else pitch_length - x


def depth_to_x(depth: float, pitch_length: float, our_goal: str = "left") -> float:
    """Inverse of depth_from_own_goal for one value (used for drawing)."""
    return depth if our_goal == "left" else pitch_length - depth


def group_lines(
    positions,
    pitch_length: float = 105.0,
    our_goal: str = "left",
    n_defenders: int = 4,
    n_midfielders: int = 4,
    goalkeeper_zone: float = 16.5,
    goalkeeper_gap: float = 5.0,
    min_per_line: int = 2,
) -> ShapeResult:
    """Split our players (pitch positions in metres, shape (N, 2)) into lines."""
    positions = np.asarray(positions, dtype=float).reshape(-1, 2)
    if len(positions) == 0:
        return ShapeResult()

    depth = depth_from_own_goal(positions, pitch_length, our_goal)
    order = np.argsort(depth, kind="stable")  # deepest (closest to our goal) first

    goalkeeper_idx = None
    if len(order) >= 2:
        deepest, next_deepest = depth[order[0]], depth[order[1]]
        if deepest < goalkeeper_zone and next_deepest - deepest >= goalkeeper_gap:
            goalkeeper_idx = int(order[0])
            order = order[1:]

    defender_idx = order[:n_defenders]
    midfielder_idx = order[n_defenders : n_defenders + n_midfielders]

    # A "line" of one player isn't a line: require at least min_per_line players.
    def line_depth(idx):
        return float(depth[idx].mean()) if len(idx) >= min_per_line else None

    return ShapeResult(
        goalkeeper_idx=goalkeeper_idx,
        defender_idx=defender_idx,
        midfielder_idx=midfielder_idx,
        defensive_depth=line_depth(defender_idx),
        midfield_depth=line_depth(midfielder_idx),
    )
