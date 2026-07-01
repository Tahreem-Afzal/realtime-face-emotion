"""
emotion_classifier_custom.py

⚠️ THIS IS NOT THE DEFAULT CLASSIFIER. See emotion_classifier_pretrained.py
for the one main.py uses out of the box.

This file is here for when you want to understand a CNN's internals end-to-end,
or eventually train your own weights on FER2013 (similar to how you built
SketchCNN for your air-drawing project). Random-initialized weights here
produce meaningless predictions until you actually train them — there is no
ready-made .pth file matching this exact architecture, since hand-rolled
architectures don't have universal pretrained weights floating around.

A small CNN for 7-class emotion classification (FER2013 label set), plus
the wrapper that loads pretrained weights and runs inference on a face crop.

FER2013 classes, in the standard label order:
    0 Angry, 1 Disgust, 2 Fear, 3 Happy, 4 Sad, 5 Surprise, 6 Neutral

Architecture note: this mirrors the classic FER2013 baseline CNN — several
conv blocks with increasing channel depth, batchnorm, maxpool, then a small
FC head. It's small enough to run in real time on CPU, which matters since
this needs to keep up with webcam frame rate.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2

EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# Colors (BGR, for OpenCV drawing) — purely cosmetic, makes the live feed easier to read at a glance
EMOTION_COLORS = {
    "Angry": (0, 0, 255),
    "Disgust": (0, 128, 0),
    "Fear": (128, 0, 128),
    "Happy": (0, 215, 255),
    "Sad": (180, 105, 0),
    "Surprise": (0, 165, 255),
    "Neutral": (200, 200, 200),
}


class EmotionCNN(nn.Module):
    """
    Input: (batch, 1, 48, 48) grayscale face crops.
    Output: (batch, 7) raw logits over EMOTION_LABELS.

    Why 48x48 grayscale? That's the native format of FER2013, the dataset
    this architecture (and most pretrained weights you'll find for it) were
    trained on. Match it exactly or accuracy degrades — the model never
    learned to handle other resolutions or color.
    """

    def __init__(self, num_classes: int = 7):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)

        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)

        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)

        # After 3 pools on a 48x48 input: 48 -> 24 -> 12 -> 6
        self.fc1 = nn.Linear(256 * 6 * 6, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))

        x = x.view(x.size(0), -1)  # flatten
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)  # raw logits — softmax applied later, not here
        return x


class EmotionClassifier:
    """
    Loads weights and runs inference. Keeps the messy preprocessing details
    (resize, grayscale, normalize, tensor conversion) out of the main loop.
    """

    def __init__(self, weights_path: str | None, device: str = "cpu"):
        self.device = torch.device(device)
        self.model = EmotionCNN(num_classes=len(EMOTION_LABELS)).to(self.device)

        if weights_path:
            state_dict = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            print(f"Loaded pretrained weights from {weights_path}")
        else:
            print(
                "WARNING: no weights loaded — model is randomly initialized. "
                "Predictions will be meaningless until you load real weights. "
                "See README for where to get them."
            )

        self.model.eval()  # disables dropout/batchnorm training behavior — important for inference

    def preprocess(self, face_crop_bgr: np.ndarray) -> torch.Tensor:
        """
        Convert an arbitrary-size BGR face crop into the (1, 1, 48, 48)
        normalized tensor the model expects.

        Each step exists for a specific reason:
        """
        # 1. Grayscale — FER2013 has no color information, model was never trained on it
        gray = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2GRAY)

        # 2. Resize to 48x48 — model's fixed input size
        resized = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)

        # 3. Scale pixel values from [0, 255] to [0, 1] — standard normalization,
        #    keeps gradients/activations in a sane numeric range
        normalized = resized.astype(np.float32) / 255.0

        # 4. Add batch and channel dims: (48, 48) -> (1, 1, 48, 48)
        #    PyTorch conv layers expect (batch, channels, height, width)
        tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)

        return tensor.to(self.device)

    @torch.no_grad()  # inference only, no need to track gradients — saves memory and time
    def predict(self, face_crop_bgr: np.ndarray) -> tuple[str, float, np.ndarray]:
        """
        Returns (label, confidence, full_probability_array).
        full_probability_array lets the caller show a breakdown across all
        7 emotions, not just the top one — useful for debugging misclassifications.
        """
        tensor = self.preprocess(face_crop_bgr)
        logits = self.model(tensor)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]

        top_idx = int(np.argmax(probs))
        label = EMOTION_LABELS[top_idx]
        confidence = float(probs[top_idx])

        return label, confidence, probs