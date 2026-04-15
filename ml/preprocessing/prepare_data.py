"""
Data preparation script.

1. Scans raw dataset directories for images / videos.
2. Extracts MediaPipe landmarks from each sample.
3. Optionally augments sequences with jitter + time-warp.
4. Saves landmark sequences + labels as .npy files for training.

Usage:
    python preprocessing/prepare_data.py [--augment] [--samples-per-class 50]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import cv2
import mediapipe as mp
import numpy as np
from loguru import logger
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT          = Path(__file__).resolve().parents[1]
RAW_DIR       = ROOT / "data" / "raw"
PROC_DIR      = ROOT / "data" / "processed"
LANDMARKS_DIR = PROC_DIR / "landmarks"
LABELS_DIR    = PROC_DIR / "labels"

SEQUENCE_LENGTH = 30   # frames per training sample


# ── MediaPipe setup ───────────────────────────────────────────────────────────
def setup_mediapipe(static: bool = True) -> mp.solutions.holistic.Holistic:
    return mp.solutions.holistic.Holistic(
        static_image_mode=static,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


# ── Landmark extraction ───────────────────────────────────────────────────────
def extract_landmarks(holistic, frame_bgr: np.ndarray) -> np.ndarray:
    """Return a 258-dim float32 landmark vector (zeros if nothing detected)."""
    frame_bgr = cv2.resize(frame_bgr, (640, 480))
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    res = holistic.process(rgb)

    pose = (
        np.array([[lm.x, lm.y, lm.z, lm.visibility]
                   for lm in res.pose_landmarks.landmark], dtype=np.float32).flatten()
        if res.pose_landmarks else np.zeros(33 * 4, dtype=np.float32)
    )
    lh = (
        np.array([[lm.x, lm.y, lm.z]
                   for lm in res.left_hand_landmarks.landmark], dtype=np.float32).flatten()
        if res.left_hand_landmarks else np.zeros(21 * 3, dtype=np.float32)
    )
    rh = (
        np.array([[lm.x, lm.y, lm.z]
                   for lm in res.right_hand_landmarks.landmark], dtype=np.float32).flatten()
        if res.right_hand_landmarks else np.zeros(21 * 3, dtype=np.float32)
    )
    return np.concatenate([pose, lh, rh])


# ── Augmentation ──────────────────────────────────────────────────────────────
def augment_sequence(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Apply random augmentations to a landmark sequence:
      - Gaussian jitter (simulates sensor noise)
      - Scale jitter (slight size variation)
      - Time warp (random speed-up / slow-down by resampling)
    """
    T, D = seq.shape

    # Gaussian noise
    seq = seq + rng.normal(0, 0.01, size=(T, D)).astype(np.float32)

    # Scale jitter (±5%)
    scale = rng.uniform(0.95, 1.05)
    seq = seq * scale

    # Time warp — resample to a different number of frames then resize back
    new_T = int(T * rng.uniform(0.8, 1.2))
    new_T = max(new_T, 5)
    indices = np.linspace(0, T - 1, new_T)
    warped  = np.array([seq[int(i)] for i in indices])
    # Resample back to T
    indices2 = np.linspace(0, new_T - 1, T, dtype=int)
    return warped[indices2]


# ── Process static image dataset ─────────────────────────────────────────────
def process_image_dataset(holistic, augment: bool, samples_per_aug: int) -> None:
    img_dir = RAW_DIR / "indian-sign-language-dataset"
    if not img_dir.exists():
        logger.warning(f"Image dataset not found at {img_dir} — skipping")
        return

    labels: List[str] = []
    sequences: List[np.ndarray] = []
    rng = np.random.default_rng(0)

    for class_dir in sorted(img_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        label = class_dir.name
        img_paths = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))

        for img_path in tqdm(img_paths, desc=f"  {label}", leave=False):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            lm  = extract_landmarks(holistic, img)
            seq = np.tile(lm, (SEQUENCE_LENGTH, 1)).astype(np.float32)
            sequences.append(seq)
            labels.append(label)

            if augment:
                for _ in range(samples_per_aug):
                    sequences.append(augment_sequence(seq, rng))
                    labels.append(label)

    if sequences:
        save_processed(sequences, labels, "image_dataset")
        logger.info(f"Image dataset: {len(sequences)} samples")
    else:
        logger.warning("No images processed from image dataset")


# ── Process video datasets ────────────────────────────────────────────────────
def process_video_dataset(holistic, augment: bool, samples_per_aug: int) -> None:
    rng = np.random.default_rng(1)

    for ds_name in ["isltranslate", "include"]:
        vid_dir = RAW_DIR / ds_name / "videos"
        if not vid_dir.exists():
            logger.info(f"{ds_name} not found at {vid_dir} — skipping")
            continue

        labels: List[str] = []
        sequences: List[np.ndarray] = []
        video_paths = sorted(vid_dir.glob("*.*"))

        for vid_path in tqdm(video_paths, desc=ds_name):
            cap = cv2.VideoCapture(str(vid_path))
            frame_lms: List[np.ndarray] = []

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frame_lms.append(extract_landmarks(holistic, frame))
            cap.release()

            if len(frame_lms) < SEQUENCE_LENGTH:
                continue

            # Uniform sub-sample to SEQUENCE_LENGTH frames
            idx = np.linspace(0, len(frame_lms) - 1, SEQUENCE_LENGTH, dtype=int)
            seq = np.array([frame_lms[i] for i in idx], dtype=np.float32)

            label = vid_path.stem.split("_")[0]
            sequences.append(seq)
            labels.append(label)

            if augment:
                for _ in range(samples_per_aug):
                    sequences.append(augment_sequence(seq, rng))
                    labels.append(label)

        if sequences:
            save_processed(sequences, labels, ds_name)
            logger.info(f"{ds_name}: {len(sequences)} samples")


# ── Synthetic data ────────────────────────────────────────────────────────────
def generate_synthetic_data(samples_per_class: int = 50) -> None:
    """Generate class-separable synthetic landmark data for demo/CI runs."""
    logger.info("Generating synthetic training data …")

    class_labels = [
        "hello", "thank you", "please", "sorry", "yes", "no",
        "help", "good", "bad", "name", "what", "how",
        "where", "when", "who", "my", "your", "come",
        "go", "eat", "drink", "sleep", "morning", "night",
        "friend", "family", "school", "teacher", "student", "learn",
    ]

    sequences: List[np.ndarray] = []
    labels:    List[str]        = []
    rng = np.random.default_rng(42)

    for idx, label in enumerate(class_labels):
        # Class-specific mean ensures linear separability
        centre = rng.normal(loc=idx * 0.12, scale=0.02, size=(258,)).astype(np.float32)
        for _ in range(samples_per_class):
            noise = rng.normal(0, 0.04, size=(SEQUENCE_LENGTH, 258)).astype(np.float32)
            seq   = np.tile(centre, (SEQUENCE_LENGTH, 1)) + noise
            sequences.append(seq)
            labels.append(label)

    save_processed(sequences, labels, "synthetic")
    logger.info(f"Synthetic: {len(sequences)} samples  ({len(class_labels)} classes)")


# ── Save helper ───────────────────────────────────────────────────────────────
def save_processed(
    sequences: List[np.ndarray],
    labels: List[str],
    name: str,
) -> None:
    LANDMARKS_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)

    X = np.array(sequences, dtype=np.float32)
    y = np.array(labels)

    np.save(str(LANDMARKS_DIR / f"{name}_X.npy"), X)
    np.save(str(LABELS_DIR    / f"{name}_y.npy"), y)
    logger.info(f"  Saved '{name}': X={X.shape}  classes={len(set(labels))}")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare ISL landmark datasets",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--augment",          action="store_true", help="Apply data augmentation")
    parser.add_argument("--samples-per-aug",  type=int, default=3, help="Augmented copies per sample")
    parser.add_argument("--samples-per-class",type=int, default=50,help="Synthetic samples per class")
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stderr, level="INFO",
               format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}")

    LANDMARKS_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Real datasets ─────────────────────────────────────────────────────
    has_real_data = False
    holistic = setup_mediapipe(static=True)
    try:
        if (RAW_DIR / "indian-sign-language-dataset").exists():
            logger.info("Processing image dataset …")
            process_image_dataset(holistic, args.augment, args.samples_per_aug)
            has_real_data = True

        if any((RAW_DIR / ds).exists() for ds in ["isltranslate", "include"]):
            logger.info("Processing video datasets …")
            process_video_dataset(holistic, args.augment, args.samples_per_aug)
            has_real_data = True
    finally:
        holistic.close()

    # ── Fallback to synthetic ─────────────────────────────────────────────
    if not has_real_data:
        logger.warning("No real datasets found — generating synthetic data for demo")
        generate_synthetic_data(samples_per_class=args.samples_per_class)

    logger.info("Data preparation complete ✓")
