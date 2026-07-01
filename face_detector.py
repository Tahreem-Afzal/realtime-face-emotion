"""
face_detector.py

Wraps MediaPipe's Face Detection model. Its only job is: given a video frame,
find faces and return their bounding boxes. It knows nothing about emotions —
that separation is intentional, so you can swap detectors or classifiers
independently later (e.g. drop in your own trained model without touching this file).
"""

import mediapipe as mp
import numpy as np
from dataclasses import dataclass


@dataclass
class FaceBox:
    """Bounding box for a detected face, in pixel coordinates."""
    x: int
    y: int
    w: int
    h: int
    confidence: float

    def crop(self, frame: np.ndarray, padding: float = 0.15) -> np.ndarray:
        """
        Crop the face region out of the frame, with a bit of padding around it.

        Why padding? MediaPipe's box is tight around facial landmarks. Emotion
        classifiers (trained on datasets like FER2013) expect a bit of context
        around the face — forehead, chin, jaw — or accuracy drops noticeably.
        """
        frame_h, frame_w = frame.shape[:2]

        pad_w = int(self.w * padding)
        pad_h = int(self.h * padding)

        x1 = max(0, self.x - pad_w)
        y1 = max(0, self.y - pad_h)
        x2 = min(frame_w, self.x + self.w + pad_w)
        y2 = min(frame_h, self.y + self.h + pad_h)

        return frame[y1:y2, x1:x2]


class FaceDetector:
    """Thin wrapper around MediaPipe Face Detection."""

    def __init__(self, min_confidence: float = 0.6):
        self._mp_face = mp.solutions.face_detection
        self._detector = self._mp_face.FaceDetection(
            model_selection=0,  # 0 = short-range model, optimized for faces within ~2m (webcam use case)
            min_detection_confidence=min_confidence,
        )

    def detect(self, frame_bgr: np.ndarray) -> list[FaceBox]:
        """
        Detect faces in a BGR frame (the format OpenCV gives you from a webcam).

        Returns a list of FaceBox, one per detected face, sorted by confidence
        descending. Empty list if no face found — caller must handle that.
        """
        # MediaPipe expects RGB, OpenCV gives BGR. Easy bug if you forget this.
        frame_rgb = frame_bgr[:, :, ::-1]
        results = self._detector.process(frame_rgb)

        if not results.detections:
            return []

        frame_h, frame_w = frame_bgr.shape[:2]
        boxes = []

        for detection in results.detections:
            # MediaPipe returns relative (0-1) coordinates, not pixels.
            rel_box = detection.location_data.relative_bounding_box
            x = int(rel_box.xmin * frame_w)
            y = int(rel_box.ymin * frame_h)
            w = int(rel_box.width * frame_w)
            h = int(rel_box.height * frame_h)

            # Clamp — relative boxes can slightly exceed [0,1] near frame edges.
            x = max(0, x)
            y = max(0, y)

            confidence = detection.score[0] if detection.score else 0.0
            boxes.append(FaceBox(x=x, y=y, w=w, h=h, confidence=confidence))

        boxes.sort(key=lambda b: b.confidence, reverse=True)
        return boxes

    def close(self):
        self._detector.close()