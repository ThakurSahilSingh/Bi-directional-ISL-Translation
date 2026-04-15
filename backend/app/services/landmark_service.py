"""
MediaPipe landmark extraction service.

Extracts hand + pose landmarks from a single BGR frame and returns a flat
numpy vector that the ML model consumes.

Landmark layout (258 dimensions):
  [0  : 132]  pose   — 33 × (x, y, z, visibility)
  [132: 195]  left hand  — 21 × (x, y, z)
  [195: 258]  right hand — 21 × (x, y, z)
"""
from __future__ import annotations

from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from loguru import logger

# Target frame size for consistent landmark extraction
_FRAME_W = 640
_FRAME_H = 480


class LandmarkExtractor:
    """Wraps MediaPipe Holistic to extract hand + pose landmarks.

    Note: MediaPipe Holistic is NOT thread-safe.  Create one instance per
    thread / async worker.  The route layer creates a single module-level
    instance which is fine for single-process uvicorn.
    """

    # Landmark counts
    POSE_LANDMARKS = 33          # 33 × 4 (x, y, z, visibility)
    HAND_LANDMARKS = 21          # 21 × 3 (x, y, z) per hand
    POSE_DIM = POSE_LANDMARKS * 4           # 132
    HAND_DIM = HAND_LANDMARKS * 3           # 63
    TOTAL_DIM = POSE_DIM + 2 * HAND_DIM    # 258

    def __init__(
        self,
        static_image_mode: bool = False,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_complexity: int = 1,
    ):
        self._mp_holistic = mp.solutions.holistic
        self._holistic = self._mp_holistic.Holistic(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        logger.info(
            f"LandmarkExtractor ready — "
            f"static={static_image_mode}  dim={self.TOTAL_DIM}"
        )

    # ── Public API ────────────────────────────────────────────────────────────
    def extract(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract landmarks from a single BGR frame.

        The frame is resized to a fixed resolution before processing so that
        landmark coordinates are scale-consistent across different camera
        resolutions.

        Returns
        -------
        np.ndarray  shape (258,) dtype float32   — or —
        None        if no body/hand landmarks detected at all.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        # Resize for consistent scale
        if frame_bgr.shape[1] != _FRAME_W or frame_bgr.shape[0] != _FRAME_H:
            frame_bgr = cv2.resize(frame_bgr, (_FRAME_W, _FRAME_H))

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False          # minor perf boost in mediapipe
        results = self._holistic.process(frame_rgb)
        frame_rgb.flags.writeable = True

        pose = self._flatten_pose(results.pose_landmarks)
        lh   = self._flatten_hand(results.left_hand_landmarks)
        rh   = self._flatten_hand(results.right_hand_landmarks)

        # Return None only if absolutely nothing was detected
        if pose is None and lh is None and rh is None:
            return None

        pose = pose if pose is not None else np.zeros(self.POSE_DIM,  dtype=np.float32)
        lh   = lh   if lh   is not None else np.zeros(self.HAND_DIM,  dtype=np.float32)
        rh   = rh   if rh   is not None else np.zeros(self.HAND_DIM,  dtype=np.float32)

        return np.concatenate([pose, lh, rh]).astype(np.float32)

    def extract_with_overlay(
        self, frame_bgr: np.ndarray
    ) -> tuple[Optional[np.ndarray], np.ndarray]:
        """
        Same as extract() but also returns the frame with landmarks drawn on it.
        Useful for debugging / live preview.
        """
        mp_draw = mp.solutions.drawing_utils
        mp_styles = mp.solutions.drawing_styles

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = self._holistic.process(frame_rgb)
        frame_rgb.flags.writeable = True

        annotated = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        mp_draw.draw_landmarks(
            annotated, results.pose_landmarks,
            self._mp_holistic.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style(),
        )
        mp_draw.draw_landmarks(
            annotated, results.left_hand_landmarks,
            self._mp_holistic.HAND_CONNECTIONS,
        )
        mp_draw.draw_landmarks(
            annotated, results.right_hand_landmarks,
            self._mp_holistic.HAND_CONNECTIONS,
        )

        pose = self._flatten_pose(results.pose_landmarks)
        lh   = self._flatten_hand(results.left_hand_landmarks)
        rh   = self._flatten_hand(results.right_hand_landmarks)

        if pose is None and lh is None and rh is None:
            return None, annotated

        pose = pose if pose is not None else np.zeros(self.POSE_DIM,  dtype=np.float32)
        lh   = lh   if lh   is not None else np.zeros(self.HAND_DIM,  dtype=np.float32)
        rh   = rh   if rh   is not None else np.zeros(self.HAND_DIM,  dtype=np.float32)

        return np.concatenate([pose, lh, rh]).astype(np.float32), annotated

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._holistic.close()

    # ── Private helpers ───────────────────────────────────────────────────────
    @staticmethod
    def _flatten_pose(landmarks) -> Optional[np.ndarray]:
        if landmarks is None:
            return None
        return np.array(
            [[lm.x, lm.y, lm.z, lm.visibility] for lm in landmarks.landmark],
            dtype=np.float32,
        ).flatten()

    @staticmethod
    def _flatten_hand(landmarks) -> Optional[np.ndarray]:
        if landmarks is None:
            return None
        return np.array(
            [[lm.x, lm.y, lm.z] for lm in landmarks.landmark],
            dtype=np.float32,
        ).flatten()
