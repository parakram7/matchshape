"""Step 2: reading video files with OpenCV.

A video is just a long list of still images ("frames"), shown e.g. 30 times a
second (30 fps). OpenCV's VideoCapture hands us those frames one at a time as
NumPy arrays of shape (height, width, 3). The 3 colour channels are in
**BGR** order (blue, green, red) - not RGB - which is an OpenCV quirk.

Reliability notes:
- Phone videos often use a *variable* frame rate. OpenCV reports one average
  fps, so times we print (frame number / fps) can drift by a fraction of a
  second over a long video.
- Recent OpenCV versions rotate portrait phone videos automatically. If your
  frames come out sideways, record in landscape.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np


def open_video(path) -> cv2.VideoCapture:
    """Open a video file, raising a clear error if OpenCV can't read it."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    return cap


def video_info(path) -> dict:
    """Return basic facts about a video: fps, number of frames, size."""
    cap = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    info = {
        # Some files report 0 fps; fall back to 30 so maths doesn't divide by zero.
        "fps": fps if fps and fps > 0 else 30.0,
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


def iter_frames(
    path, step: int = 1, start: int = 0, max_frames: Optional[int] = None
) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield (frame_index, frame) pairs, keeping every `step`-th frame.

    step=1 keeps every frame; step=3 keeps frames 0, 3, 6, ... which makes
    analysis ~3x faster. Football shape changes over seconds, not
    milliseconds, so analysing 10 frames per second is plenty.
    """
    if step < 1:
        raise ValueError("step must be 1 or more")
    cap = open_video(path)
    try:
        if start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        index = start
        yielded = 0
        while True:
            # grab() moves to the next frame without decoding it (fast);
            # retrieve() decodes it into an image (slow) - only for kept frames.
            if not cap.grab():
                break  # end of the video
            if (index - start) % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield index, frame
                yielded += 1
                if max_frames is not None and yielded >= max_frames:
                    break
            index += 1
    finally:
        cap.release()


def save_sample_frames(path, out_dir, every_seconds: float = 5.0, max_frames: Optional[int] = None) -> list:
    """Save one JPEG every `every_seconds` seconds. Handy for choosing a
    calibration frame and for checking the detector on a few images."""
    info = video_info(path)
    step = max(1, round(info["fps"] * every_seconds))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for index, frame in iter_frames(path, step=step, max_frames=max_frames):
        out_path = out_dir / f"frame_{index:06d}.jpg"
        cv2.imwrite(str(out_path), frame)
        saved.append(out_path)
    return saved


def save_clip(path, start_frame: int, end_frame: int, out_path) -> Path:
    """Copy frames start_frame..end_frame (inclusive) of a video into a new .mp4."""
    info = video_info(path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),  # a widely supported, free codec
        info["fps"],
        (info["width"], info["height"]),
    )
    cap = open_video(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, start_frame))
    for _ in range(max(0, start_frame), end_frame + 1):
        ok, frame = cap.read()
        if not ok:
            break  # reached the end of the video early: that's fine
        writer.write(frame)
    cap.release()
    writer.release()
    return out_path
