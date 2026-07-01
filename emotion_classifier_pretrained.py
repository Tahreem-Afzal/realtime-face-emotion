"""
emotion_classifier_pretrained.py

Uses trpakov/vit-face-expression (ViT fine-tuned on FER2013 + MMI + AffectNet).

Two fixes applied:
  Fix 1 — Class remapping:
    - disgust  → neutral  (least data in FER2013, ~600 images, very unreliable)
    - fear     → fear / surprise  (physically too similar to separate reliably)
    - surprise → fear / surprise
    - low-confidence angry → fear / surprise (likely misclassified)

  Fix 2 — Crying is handled externally in crying_detector.py, not here.
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL_NAME = "trpakov/vit-face-expression"

REMAP = {
    "angry":    "angry",
    "disgust":  "neutral",           # removed: too unreliable, merging into neutral
    "fear":     "fear / surprise",   # removed: merged with surprise
    "surprise": "fear / surprise",   # removed: merged with fear
    "sad":      "sad",
    "happy":    "happy",
    "neutral":  "neutral",
}

# Low-confidence angry is almost always fear/surprise — downgrade it
ANGRY_THRESHOLD = 0.55

EMOTION_COLORS = {
    "angry":           (0, 0, 255),      # red
    "fear / surprise": (0, 165, 255),    # orange
    "happy":           (0, 215, 255),    # gold
    "sad":             (180, 105, 0),    # slate blue
    "neutral":         (200, 200, 200),  # grey
    "crying":          (255, 100, 100),  # light blue
}


class EmotionClassifier:

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)

        print(f"Loading {MODEL_NAME} (first run downloads ~340MB, then cached)...")
        self.processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
        self.model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)
        self.model.to(self.device)
        self.model.eval()

        self.labels = [self.model.config.id2label[i]
                       for i in range(len(self.model.config.id2label))]
        print(f"Model ready. Output labels after remapping: {sorted(set(REMAP.values()))}")

    @torch.no_grad()
    def predict(self, face_crop_bgr: np.ndarray) -> tuple[str, float, np.ndarray]:
        """
        Returns (label, confidence, full_probs).
        Label is already remapped — disgust and fear/surprise are merged.
        """
        rgb = face_crop_bgr[:, :, ::-1]
        pil_image = Image.fromarray(rgb)

        inputs = self.processor(images=pil_image, return_tensors="pt").to(self.device)
        logits = self.model(**inputs).logits
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]

        top_idx = int(np.argmax(probs))
        raw_label = self.labels[top_idx].lower()
        confidence = float(probs[top_idx])

        # Fix 1: remap
        if raw_label == "angry" and confidence < ANGRY_THRESHOLD:
            label = "fear / surprise"
        else:
            label = REMAP.get(raw_label, raw_label)

        return label, confidence, probs