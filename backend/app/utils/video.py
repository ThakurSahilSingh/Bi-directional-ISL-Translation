"""
Video utility helpers.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import List

import cv2
import numpy as np
from loguru import logger

# Target frame dimensions for consistent processing
TARGET_W = 640
TARGET_H = 480


def decode_video_frames(
    video_bytes: bytes,
    max_frames: int = 300,
    target_fps: float = 10.0,
) -> List[np.ndarray]:
    """
    Decode raw video bytes into a list of BGR numpy frames.

    Parameters
    ----------
    video_bytes : raw video file bytes
    max_frames  : hard limit — stop after this many frames
    target_fps  : sub-sample the video to this frame rate to reduce computation
                  (e.g. target_fps=10 keeps 1 in every 3 frames of a 30fps video)

    Returns
    -------
    List of BGR numpy arrays each resized to (TARGET_H, TARGET_W)
    """
    if not video_bytes:
        logger.warning("decode_video_frames received empty bytes")
        return []

    # Write to a temp file — OpenCV VideoCapture requires a path
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    try:
        tmp.write(video_bytes)
        tmp.flush()
        tmp_path = tmp.name
    finally:
        tmp.close()

    frames: List[np.ndarray] = []
    try:
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            logger.error(f"OpenCV could not open temp video: {tmp_path}")
            return []

        source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        # How many source frames to skip between kept frames
        frame_step = max(1, round(source_fps / target_fps))
        frame_idx = 0

        while cap.isOpened() and len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % frame_step == 0:
                # Resize for uniform scale
                if frame.shape[1] != TARGET_W or frame.shape[0] != TARGET_H:
                    frame = cv2.resize(frame, (TARGET_W, TARGET_H))
                frames.append(frame)
            frame_idx += 1

        cap.release()
        logger.debug(
            f"Decoded {len(frames)} frames "
            f"(source_fps={source_fps:.1f}, step={frame_step})"
        )
    except Exception as exc:
        logger.error(f"Error decoding video: {exc}", exc_info=True)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return frames


def frames_to_sequence(
    frames: List[np.ndarray],
    sequence_length: int = 30,
) -> np.ndarray | None:
    """
    Uniformly sample exactly ``sequence_length`` frames from a list.

    Returns None if the list is empty.
    """
    if not frames:
        return None
    indices = np.linspace(0, len(frames) - 1, sequence_length, dtype=int)
    return np.array([frames[i] for i in indices])
