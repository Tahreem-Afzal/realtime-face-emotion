# Live Face Emotion Detection

Real-time webcam pipeline: detect faces → classify emotion → detect crying → draw results live.

## Setup

```bash
pip install -r requirements.txt
```

First run downloads the pretrained ViT model (~340MB) from HuggingFace and caches it locally — only happens once.

## Run

```bash
python main.py
```

Press `q` to quit.

```bash
python main.py --camera 1           # different webcam index
python main.py --min-confidence 0.7 # stricter face detection
python main.py --show-landmarks     # shows live EAR/MOR values for tuning crying thresholds
```

---

## Emotions detected

| Label | Notes |
|-------|-------|
| Happy | Most reliable — FER2013 has 8000+ happy images |
| Sad | Reliable |
| Angry | Only shown when confidence > 55%, otherwise merged below |
| Fear / Surprise | Merged intentionally — too similar to separate reliably |
| Neutral | Also catches disgust (see why below) |
| Crying | Detected via eye + mouth geometry, not the model |

**Why disgust is removed:** FER2013 only has ~600 disgust images vs 8000+ for other classes. The model barely learned it and fires it randomly. Merged into neutral.

**Why fear and surprise are merged:** Both show raised eyebrows, wide eyes, open mouth. Even human annotators disagreed on FER2013 labels for these. Showing "fear / surprise" is more honest than confidently showing the wrong one.

---

## How it works

```
webcam frame
     │
     ▼
FaceDetector (MediaPipe)
     │  finds face bounding box
     ▼
face crop (padded region around the face)
     │
     ├──► EmotionClassifier (ViT from HuggingFace)
     │         classifies into: happy, sad, angry,
     │         fear/surprise, neutral
     │
     └──► CryingDetector (MediaPipe FaceMesh landmarks)
               measures EAR (eye openness) + MOR (mouth openness)
               if eyes are puffy/squinted → override label to "crying"
     │
     ▼
draw bounding box + label + confidence on frame
```

---

## Files

| File | What it does |
|------|-------------|
| `main.py` | Live webcam loop, ties everything together |
| `face_detector.py` | Finds faces using MediaPipe, returns bounding boxes |
| `emotion_classifier_pretrained.py` | Classifies emotion using HuggingFace ViT model |
| `crying_detector.py` | Detects crying via facial landmark geometry (EAR + MOR) |
| `emotion_classifier_custom.py` | Educational reference — small CNN you can train yourself on FER2013 |

---

## Model & Dataset

**Model:** `trpakov/vit-face-expression` on HuggingFace
- Architecture: Vision Transformer (ViT-Base, patch size 16, image size 224)
- Fine-tuned on: FER2013 + MMI Facial Expression Database + AffectNet
- Eval accuracy: ~71%

**Dataset:** FER2013 (Kaggle, 2013)
- 35,887 grayscale images, 48×48 pixels
- 7 original classes: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral
- Known issue: noisy labels (~30% human disagreement), especially for fear/surprise/disgust

---

## Tuning crying detection

If crying is not triggering on your face, run:

```bash
python main.py --show-landmarks
```

This shows live EAR and MOR values on screen. Crying fires when:
- EAR < 0.25 AND MOR > 0.25 (classic cry: puffy eyes + open mouth)
- OR EAR < 0.20 alone (silent cry: very puffy eyes, mouth closed)

Adjust these thresholds in `crying_detector.py`:
```python
EAR_THRESHOLD  = 0.25   # raise this if crying is not triggering
EAR_SILENT_CRY = 0.20   # raise this for silent crying sensitivity
MOR_THRESHOLD  = 0.25   # lower this if mouth doesn't open much when you cry
```