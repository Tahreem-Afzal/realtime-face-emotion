"""
crying_detector.py

Detects crying using MediaPipe FaceMesh landmarks by measuring:
  1. Eye Aspect Ratio (EAR) — puffy/squinted eyes = low EAR
  2. Mouth Open Ratio (MOR) — open/trembling mouth = high MOR

Crying triggers when:
  - EAR is low AND MOR is high  (classic crying: squinted eyes + open mouth)
  - OR EAR is very low alone    (silent crying: puffy eyes, mouth may be closed)
"""

import numpy as np
import mediapipe as mp

# Left eye landmarks (6 points around the eye)
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
# Right eye landmarks
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

# Mouth landmarks
MOUTH_TOP    = 13
MOUTH_BOTTOM = 14
MOUTH_LEFT   = 78
MOUTH_RIGHT  = 308

# Thresholds — tuned to be more sensitive than before
EAR_THRESHOLD       = 0.25   # below this = squinted/puffy eyes (was 0.22, too strict)
EAR_SILENT_CRY      = 0.20   # below this = trigger crying even without open mouth
MOR_THRESHOLD       = 0.25   # above this = mouth open (was 0.35, too strict)


def _eye_aspect_ratio(landmarks, eye_indices, img_w, img_h):
    """
    EAR = (vertical distances) / (2 * horizontal distance)
    Open eye ~0.30. Puffy/squinted crying eye ~0.18-0.24.
    Formula from Soukupova & Cech 2016.
    """
    pts = [np.array([landmarks[i].x * img_w, landmarks[i].y * img_h])
           for i in eye_indices]

    A = np.linalg.norm(pts[1] - pts[5])  # vertical pair 1
    B = np.linalg.norm(pts[2] - pts[4])  # vertical pair 2
    C = np.linalg.norm(pts[0] - pts[3])  # horizontal

    return (A + B) / (2.0 * C) if C > 0 else 0.0


def _mouth_open_ratio(landmarks, img_w, img_h):
    """
    MOR = vertical opening / horizontal width.
    Closed mouth ~0.02-0.08. Open crying mouth ~0.25+.
    """
    top    = landmarks[MOUTH_TOP]
    bottom = landmarks[MOUTH_BOTTOM]
    left   = landmarks[MOUTH_LEFT]
    right  = landmarks[MOUTH_RIGHT]

    vertical   = abs(bottom.y - top.y) * img_h
    horizontal = abs(right.x  - left.x) * img_w

    return vertical / horizontal if horizontal > 0 else 0.0


class CryingDetector:

    def __init__(self):
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def is_crying(self, face_crop_bgr: np.ndarray) -> tuple[bool, float, float]:
        """
        Returns (crying: bool, ear: float, mor: float).
        Two ways crying can trigger:
          1. Puffy eyes + open mouth  (EAR < 0.25 AND MOR > 0.25)
          2. Very puffy eyes alone    (EAR < 0.20, silent crying)
        """
        if face_crop_bgr.size == 0:
            return False, 0.0, 0.0

        img_h, img_w = face_crop_bgr.shape[:2]
        rgb = face_crop_bgr[:, :, ::-1]
        results = self._face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return False, 0.0, 0.0

        landmarks = results.multi_face_landmarks[0].landmark

        left_ear  = _eye_aspect_ratio(landmarks, LEFT_EYE,  img_w, img_h)
        right_ear = _eye_aspect_ratio(landmarks, RIGHT_EYE, img_w, img_h)
        ear = (left_ear + right_ear) / 2.0

        mor = _mouth_open_ratio(landmarks, img_w, img_h)

        # Crying conditions
        classic_cry = (ear < EAR_THRESHOLD) and (mor > MOR_THRESHOLD)
        silent_cry  = (ear < EAR_SILENT_CRY)

        return (classic_cry or silent_cry), ear, mor

    def close(self):
        self._face_mesh.close()