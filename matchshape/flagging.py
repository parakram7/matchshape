"""Step 7: noticing when the gap between the lines is too big.

The raw gap jumps around from frame to frame because detections flicker
(a player is missed for one frame, a box wobbles). So we:
1. Smooth it with a *rolling median* of the last few values.
2. Start an "event" when the smoothed gap goes above the threshold.
3. End the event when it drops back below (or when we lose sight of the
   lines for too long).
4. Only keep events that lasted at least `min_frames` analysed frames, so a
   single glitchy frame doesn't create a false alarm.

What this does NOT do: know who has the ball. It flags every big gap, not
only gaps "after we lose the ball". Detecting the ball and possession
reliably from a phone video is much harder - for now the coach watches the
exported clips and decides. (Ideas in docs/TASKS.md.)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class GapEvent:
    start_frame: int  # first frame where the smoothed gap was over the threshold
    end_frame: int  # last frame where it was over
    peak_frame: int  # frame with the biggest gap
    peak_gap: float  # metres
    frames_flagged: int  # how many analysed frames were over


class GapFlagger:
    """Feed it one gap per analysed frame with update(); it returns finished events."""

    def __init__(self, threshold_m: float = 15.0, min_frames: int = 3, smoothing_window: int = 5, max_missing: int = 5):
        self.threshold = threshold_m
        self.min_frames = min_frames
        self.max_missing = max_missing  # frames with no gap allowed before we give up on an event
        self._recent = deque(maxlen=max(1, smoothing_window))
        self._missing = 0
        self._active: Optional[dict] = None
        self.smoothed: Optional[float] = None
        # Set by update(), handy for the caller:
        self.peak_updated = False  # this frame is the new biggest gap of the current event
        self.just_confirmed = False  # the current event has just become long enough to count

    @property
    def is_flagging(self) -> bool:
        """True while a (long enough) event is in progress."""
        return self._active is not None and self._active["count"] >= self.min_frames

    def update(self, frame_index: int, gap: Optional[float]) -> Optional[GapEvent]:
        self.peak_updated = False
        self.just_confirmed = False

        if gap is None:  # we couldn't measure the gap in this frame
            self._missing += 1
            if self._missing > self.max_missing:
                self._recent.clear()  # old values are stale now
                self.smoothed = None
                if self._active is not None:
                    return self._close()
            return None

        self._missing = 0
        self._recent.append(float(gap))
        self.smoothed = float(np.median(self._recent))

        if self.smoothed > self.threshold:
            if self._active is None:  # a new event starts
                self._active = {"start": frame_index, "end": frame_index, "peak_frame": frame_index,
                                "peak": self.smoothed, "count": 0}
                self.peak_updated = True
            event = self._active
            event["end"] = frame_index
            event["count"] += 1
            if self.smoothed > event["peak"]:
                event["peak"] = self.smoothed
                event["peak_frame"] = frame_index
                self.peak_updated = True
            if event["count"] == self.min_frames:
                self.just_confirmed = True
            return None

        # Below the threshold: if an event was running, it has just finished.
        if self._active is not None:
            return self._close()
        return None

    def finish(self) -> Optional[GapEvent]:
        """Call at the end of the video to close an event that is still running."""
        return self._close() if self._active is not None else None

    def _close(self) -> Optional[GapEvent]:
        event, self._active = self._active, None
        if event["count"] < self.min_frames:
            return None  # too short: probably noise
        return GapEvent(event["start"], event["end"], event["peak_frame"], event["peak"], event["count"])
