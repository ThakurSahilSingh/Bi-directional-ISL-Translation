"""
Standalone inference script.

Usage:
    python inference/predict.py                          # synthetic smoke-test
    python inference/predict.py --video path/to/clip.mp4
    python inference/predict.py --realtime               # live webcam
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import mediapipe as mp
import numpy as np
import torch
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.sign_model import SignLanguageCNNLSTM

# ── Config ────────────────────────────────────────────────────────────────────
ROOT          = Path(__file__).resolve().parents[1]
MODEL_DIR     = ROOT / "models"
SEQUENCE_LENGTH = 30
INPUT_DIM       = 258
TOP_K           = 5

DEFAULT_LABELS: List[str] = [
    "hello", "thank you", "please", "sorry", "yes", "no",
    "help", "good", "bad", "name", "what", "how",
    "where", "when", "who", "my", "your", "come",
    "go", "eat", "drink", "sleep", "morning", "night",
    "friend", "family", "school", "teacher", "student", "learn",
]


# ── Model loading ─────────────────────────────────────────────────────────────
def load_model() -> Tuple[SignLanguageCNNLSTM, List[str], torch.device]:
    label_path  = MODEL_DIR / "label_map.npy"
    weight_path = MODEL_DIR / "sign_model.pth"

    labels = (
        list(np.load(str(label_path), allow_pickle=True))
        if label_path.exists()
        else DEFAULT_LABELS
    )
    if not label_path.exists():
        logger.warning("label_map.npy not found — using built-in default labels")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = SignLanguageCNNLSTM(
        input_dim=INPUT_DIM,
        num_classes=len(labels),
    ).to(device)

    if weight_path.exists():
        model.load_state_dict(
            torch.load(str(weight_path), map_location=device, weights_only=True)
        )
        logger.info(f"Loaded trained weights from {weight_path}")
    else:
        logger.warning("sign_model.pth not found — predictions will be random")

    model.eval()
    return model, labels, device


# ── Landmark extraction ───────────────────────────────────────────────────────
def extract_landmarks(holistic, frame_bgr: np.ndarray) -> np.ndarray:
    """Return 258-dim landmark vector (zeros if nothing detected)."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    res = holistic.process(rgb)

    pose = (
        np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in res.pose_landmarks.landmark],
                  dtype=np.float32).flatten()
        if res.pose_landmarks else np.zeros(33 * 4, dtype=np.float32)
    )
    lh = (
        np.array([[lm.x, lm.y, lm.z] for lm in res.left_hand_landmarks.landmark],
                  dtype=np.float32).flatten()
        if res.left_hand_landmarks else np.zeros(21 * 3, dtype=np.float32)
    )
    rh = (
        np.array([[lm.x, lm.y, lm.z] for lm in res.right_hand_landmarks.landmark],
                  dtype=np.float32).flatten()
        if res.right_hand_landmarks else np.zeros(21 * 3, dtype=np.float32)
    )
    return np.concatenate([pose, lh, rh])


# ── Inference ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def predict(
    model: SignLanguageCNNLSTM,
    sequence: np.ndarray,
    labels: List[str],
    device: torch.device,
    top_k: int = TOP_K,
) -> Tuple[str, float, List[Tuple[str, float]]]:
    """Return (best_label, best_conf, top_k_list)."""
    tensor = (
        torch.tensor(sequence, dtype=torch.float32)
        .unsqueeze(0)
        .to(device)
    )
    logits = model(tensor)
    probs  = torch.softmax(logits, dim=-1).squeeze(0)
    k      = min(top_k, len(labels))
    top_probs, top_idx = probs.topk(k)

    results = [(labels[i.item()], float(p.item())) for i, p in zip(top_idx, top_probs)]
    return results[0][0], results[0][1], results


# ── Video file inference ──────────────────────────────────────────────────────
def predict_from_video(video_path: str) -> None:
    model, labels, device = load_model()
    holistic = mp.solutions.holistic.Holistic(
        static_image_mode=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Cannot open video: {video_path}")
        return

    lm_buffer: List[np.ndarray] = []
    logger.info(f"Processing {video_path} …")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        lm_buffer.append(extract_landmarks(holistic, frame))

    cap.release()
    holistic.close()

    if len(lm_buffer) < SEQUENCE_LENGTH:
        logger.error(
            f"Only {len(lm_buffer)} frames detected — "
            f"need at least {SEQUENCE_LENGTH}"
        )
        return

    # Use last SEQUENCE_LENGTH frames
    seq = np.array(lm_buffer[-SEQUENCE_LENGTH:])
    label, conf, top_k = predict(model, seq, labels, device)

    logger.info(f"Best prediction: '{label}'  ({conf * 100:.1f}%)")
    logger.info("Top-K alternatives:")
    for rank, (lbl, c) in enumerate(top_k, 1):
        logger.info(f"  {rank}. {lbl:<20} {c * 100:.1f}%")


# ── Real-time webcam inference ────────────────────────────────────────────────
def predict_realtime() -> None:
    model, labels, device = load_model()
    holistic = mp.solutions.holistic.Holistic(
        static_image_mode=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    mp_draw   = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.error("Cannot open webcam")
        return

    lm_buffer: List[np.ndarray] = []
    prediction_text = "Waiting for landmarks…"
    fps_counter, fps_t0 = 0, time.time()
    fps_display = 0.0

    logger.info("Real-time ISL inference — press 'q' to quit, 'c' to clear buffer")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)    # Mirror for natural feel

        # ── Extract landmarks ──────────────────────────────────────────
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = holistic.process(rgb)
        rgb.flags.writeable = True

        lm = extract_landmarks(holistic, frame)
        lm_buffer.append(lm)

        # ── Predict ────────────────────────────────────────────────────
        if len(lm_buffer) >= SEQUENCE_LENGTH:
            seq = np.array(lm_buffer[-SEQUENCE_LENGTH:])
            label, conf, _ = predict(model, seq, labels, device)
            prediction_text = f"{label.upper()}  {conf * 100:.0f}%"
            lm_buffer = lm_buffer[-(SEQUENCE_LENGTH // 2):]  # sliding window

        # ── Draw landmarks ─────────────────────────────────────────────
        mp_draw.draw_landmarks(
            frame, results.pose_landmarks,
            mp.solutions.holistic.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style(),
        )
        mp_draw.draw_landmarks(frame, results.left_hand_landmarks,  mp.solutions.holistic.HAND_CONNECTIONS)
        mp_draw.draw_landmarks(frame, results.right_hand_landmarks, mp.solutions.holistic.HAND_CONNECTIONS)

        # ── HUD ────────────────────────────────────────────────────────
        fps_counter += 1
        elapsed = time.time() - fps_t0
        if elapsed >= 1.0:
            fps_display = fps_counter / elapsed
            fps_counter, fps_t0 = 0, time.time()

        h, w = frame.shape[:2]
        # Prediction banner
        cv2.rectangle(frame, (0, h - 60), (w, h), (0, 0, 0), -1)
        cv2.putText(frame, prediction_text, (10, h - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 100), 2, cv2.LINE_AA)
        # FPS
        cv2.putText(frame, f"FPS: {fps_display:.1f}", (w - 130, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1, cv2.LINE_AA)
        # Buffer indicator
        buf_pct = min(len(lm_buffer) / SEQUENCE_LENGTH, 1.0)
        cv2.rectangle(frame, (10, 10), (10 + int(200 * buf_pct), 25), (0, 180, 255), -1)
        cv2.rectangle(frame, (10, 10), (210, 25), (255, 255, 255), 1)

        cv2.imshow("ISL Real-time Inference  [q=quit  c=clear]", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            lm_buffer.clear()
            prediction_text = "Buffer cleared"

    cap.release()
    cv2.destroyAllWindows()
    holistic.close()


# ── Synthetic smoke-test ──────────────────────────────────────────────────────
def test_synthetic() -> None:
    model, labels, device = load_model()
    logger.info("Running synthetic smoke-test …")

    rng = np.random.default_rng(123)
    seq = rng.normal(0, 0.1, size=(SEQUENCE_LENGTH, INPUT_DIM)).astype(np.float32)
    label, conf, top_k = predict(model, seq, labels, device)

    logger.info(f"Prediction: '{label}'  ({conf * 100:.1f}%)")
    logger.info("Top-K:")
    for rank, (lbl, c) in enumerate(top_k, 1):
        bar = "█" * int(c * 20)
        logger.info(f"  {rank}. {lbl:<20} {c * 100:5.1f}%  {bar}")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ISL inference — video file, webcam, or synthetic test"
    )
    parser.add_argument("--video",    type=str, default=None, help="Path to video file")
    parser.add_argument("--realtime", action="store_true",    help="Live webcam inference")
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stderr, level="INFO",
               format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}")

    if args.video:
        predict_from_video(args.video)
    elif args.realtime:
        predict_realtime()
    else:
        test_synthetic()
