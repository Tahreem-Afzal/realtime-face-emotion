"""
main.py

Live webcam loop: detect faces → classify emotion → check for crying → draw results.

Pipeline per frame:
    1. Grab frame from webcam (OpenCV)
    2. Find face(s) in the frame (MediaPipe, via face_detector.py)
    3. Crop each face region
    4. Classify emotion (emotion_classifier_pretrained.py)
           → Fix 1 applied here: fear/surprise merged, low-confidence angry downgraded
    5. Check for crying (crying_detector.py)
           → Fix 2 applied here: if EAR low + MOR high + label is sad/fear → override to "crying"
    6. Draw bounding box + label + confidence on frame
    7. Show it

Run:
    python main.py
    python main.py --camera 1          # different webcam index
    python main.py --min-confidence 0.7
    python main.py --show-landmarks    # shows EAR/MOR values on screen for debugging
"""

import argparse
import time

import cv2

from face_detector import FaceDetector
from crying_detector import CryingDetector

# Labels where crying override makes sense — if model says one of these
# AND landmark check says crying → override to "crying"
CRYING_ELIGIBLE_LABELS = {"sad", "fear / surprise", "fear", "neutral"}


def draw_prediction(frame, box, label, confidence, color_map):
    color = color_map.get(label.lower(), (255, 255, 255))
    cv2.rectangle(frame, (box.x, box.y), (box.x + box.w, box.y + box.h), color, 2)

    text = f"{label} ({confidence * 100:.0f}%)"
    text_y = box.y - 10 if box.y - 10 > 10 else box.y + box.h + 20
    cv2.putText(frame, text, (box.x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


def draw_debug(frame, box, ear, mor):
    """Shows raw EAR/MOR values — useful when tuning crying thresholds."""
    text = f"EAR:{ear:.2f} MOR:{mor:.2f}"
    cv2.putText(frame, text, (box.x, box.y + box.h + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)


def draw_fps(frame, fps):
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)


def build_classifier(args):
    if args.classifier == "pretrained":
        from emotion_classifier_pretrained import EmotionClassifier, EMOTION_COLORS
        return EmotionClassifier(), EMOTION_COLORS
    elif args.classifier == "custom":
        from emotion_classifier_custom import EmotionClassifier, EMOTION_COLORS
        return EmotionClassifier(weights_path=args.weights), EMOTION_COLORS
    raise ValueError(f"Unknown classifier: {args.classifier}")


def main():
    parser = argparse.ArgumentParser(description="Live face detection + emotion recognition")
    parser.add_argument("--classifier", default="pretrained", choices=["pretrained", "custom"])
    parser.add_argument("--weights", default=None, help="Path to .pth (only with --classifier custom)")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--min-confidence", type=float, default=0.6)
    parser.add_argument("--show-landmarks", action="store_true",
                        help="Show EAR/MOR debug values on screen")
    args = parser.parse_args()

    print("Initializing face detector...")
    detector = FaceDetector(min_confidence=args.min_confidence)

    print(f"Initializing '{args.classifier}' emotion classifier...")
    classifier, color_map = build_classifier(args)

    print("Initializing crying detector...")
    crying_detector = CryingDetector()

    print(f"Opening camera {args.camera}...")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"ERROR: could not open camera {args.camera}.")
        return

    prev_time = time.time()
    print("Running. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # mirror like a selfie camera
            faces = detector.detect(frame)

            for box in faces:
                face_crop = box.crop(frame)
                if face_crop.size == 0:
                    continue

                # Step 1: Get emotion label (Fix 1 already applied inside predict())
                label, confidence, _ = classifier.predict(face_crop)

                # Step 2: Check for crying and override if conditions met (Fix 2)
                # Only override if the emotion model already thinks it's a
                # negative/low-arousal state — we don't want to call someone
                # crying if the model says "happy" with high confidence.
                is_crying, ear, mor = crying_detector.is_crying(face_crop)
                if is_crying and label.lower() in CRYING_ELIGIBLE_LABELS:
                    label = "crying"

                draw_prediction(frame, box, label, confidence, color_map)

                if args.show_landmarks:
                    draw_debug(frame, box, ear, mor)

            now = time.time()
            fps = 1.0 / (now - prev_time) if now != prev_time else 0.0
            prev_time = now
            draw_fps(frame, fps)

            cv2.imshow("Live Emotion Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        crying_detector.close()
        print("Stopped cleanly.")


if __name__ == "__main__":
    main()