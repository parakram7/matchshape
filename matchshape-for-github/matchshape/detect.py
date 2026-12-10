"""Step 3: finding people in a frame.

Default: YOLOv8n ("You Only Look Once", version 8, *nano* size) from the
free, open-source `ultralytics` package.

How it works, at a high level:
1. The image is resized (here to 1280 px wide) and passed through a
   convolutional neural network - layers of small filters that first respond
   to edges and colours, then to shapes like legs and heads, then to whole
   objects.
2. The network divides the image into a grid. For every grid cell it predicts
   a few boxes, each with a score for 80 object types ("person", "ball", ...).
   It does this for the whole image in one pass - hence "you only look once" -
   which is why it is fast.
3. Overlapping boxes for the same person are merged ("non-maximum
   suppression") and boxes below a confidence threshold are dropped.
The model was trained on the COCO dataset (everyday photos), so it knows
"person" but not "footballer"; that's fine for us. The nano model has ~3
million parameters, runs on a laptop CPU, and the weights (~6 MB) download
automatically the first time.

Fallback: OpenCV's classic HOG people detector (no download, no PyTorch).
It slides a window over the image looking for the outline of a standing
person. It is much worse: it misses small/far players and people who are
running or bent over. Use it only if you can't install ultralytics.

Reliability notes:
- Far-away players can be only ~20 pixels tall and are often missed.
  A bigger `image_size` helps, at the cost of speed.
- When two players overlap, the detector often returns one box (occlusion).
- Spectators, coaches and subs are "people" too; the pipeline removes anyone
  whose feet are outside the pitch, but people standing on the line may slip in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np


@dataclass
class Detection:
    """One detected person: a box in pixel coordinates plus a confidence 0-1."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 1.0

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def foot(self):
        """Bottom-centre of the box: roughly where the player touches the grass.
        We map this point onto the pitch (the head is in the air, so mapping it
        would give the wrong position)."""
        return ((self.x1 + self.x2) / 2.0, self.y2)


class YoloPersonDetector:
    """Wraps an ultralytics YOLO model and returns only 'person' boxes."""

    PERSON_CLASS_ID = 0  # in the COCO dataset, class 0 is "person"

    def __init__(self, model_name: str = "yolov8n.pt", confidence: float = 0.3, image_size: int = 1280):
        try:
            from ultralytics import YOLO  # imported here so the rest of the project works without it
        except ImportError as error:
            raise ImportError(
                "The 'ultralytics' package is not installed. Run: pip install ultralytics\n"
                "Or use the simpler detector with: --detector hog"
            ) from error
        self.model = YOLO(model_name)  # downloads the weights the first time
        self.confidence = confidence
        self.image_size = image_size

    def detect(self, frame: np.ndarray) -> List[Detection]:
        results = self.model.predict(
            frame,
            classes=[self.PERSON_CLASS_ID],
            conf=self.confidence,
            imgsz=self.image_size,
            verbose=False,
        )
        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        return [Detection(float(a), float(b), float(c), float(d), float(s)) for (a, b, c, d), s in zip(xyxy, conf)]


class HogPersonDetector:
    """OpenCV's built-in pedestrian detector. No extra installs, low accuracy."""

    def __init__(self, confidence: float = 0.3, upscale: float = 1.5):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.confidence = confidence
        # HOG needs people at least ~128 px tall, so we enlarge the frame first.
        self.upscale = upscale

    def detect(self, frame: np.ndarray) -> List[Detection]:
        big = cv2.resize(frame, None, fx=self.upscale, fy=self.upscale)
        rects, weights = self.hog.detectMultiScale(big, winStride=(8, 8), padding=(8, 8), scale=1.05)
        if len(rects) == 0:
            return []
        weights = np.asarray(weights, dtype=float).ravel()
        # Merge overlapping boxes ("non-maximum suppression").
        keep = cv2.dnn.NMSBoxes([list(map(int, r)) for r in rects], weights.tolist(), 0.0, 0.4)
        detections = []
        for i in np.asarray(keep).ravel():
            x, y, w, h = rects[i] / self.upscale
            # HOG scores aren't 0-1 probabilities; squash them roughly into that range.
            score = float(1.0 - np.exp(-weights[i]))
            if score >= self.confidence:
                detections.append(Detection(float(x), float(y), float(x + w), float(y + h), score))
        return detections


def make_detector(name: str = "yolo", model: str = "yolov8n.pt", confidence: float = 0.3, image_size: int = 1280):
    """Create a detector by name: 'yolo' (recommended) or 'hog' (no PyTorch needed)."""
    if name == "yolo":
        return YoloPersonDetector(model, confidence, image_size)
    if name == "hog":
        return HogPersonDetector(confidence)
    raise ValueError(f"Unknown detector '{name}'. Use 'yolo' or 'hog'.")
