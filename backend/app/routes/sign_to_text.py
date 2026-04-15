"""
Sign-to-Text routes — REST upload + WebSocket streaming.
"""
from __future__ import annotations

import base64
import json
import time
from typing import List

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from loguru import logger

from app.schemas.prediction import PredictionResponse, TopKPrediction
from app.services.landmark_service import LandmarkExtractor
from app.services.model_service import ModelService
from app.utils.video import decode_video_frames

router = APIRouter()

# Module-level extractor — shared across requests (MediaPipe is thread-safe in process mode)
_extractor: LandmarkExtractor | None = None


def get_extractor() -> LandmarkExtractor:
    global _extractor
    if _extractor is None:
        _extractor = LandmarkExtractor(static_image_mode=False)
    return _extractor


# ── Sequence buffer config ────────────────────────────────────────────────────
SEQUENCE_LENGTH = 30        # frames per prediction window
MAX_VIDEO_MB = 50           # reject uploads larger than this


# ── REST: upload a video file ─────────────────────────────────────────────────
@router.post(
    "/sign-to-text",
    response_model=PredictionResponse,
    summary="Upload video → predicted ISL sign text",
)
async def sign_to_text_upload(request: Request, file: UploadFile = File(...)):
    """
    Accept a video file (mp4 / webm / avi), extract MediaPipe landmarks,
    run the CNN+LSTM model, and return the predicted English text.
    """
    logger.info(f"Video upload: {file.filename!r}  content-type={file.content_type}")
    start = time.perf_counter()

    # ── Validate size ─────────────────────────────────────────────────────
    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > MAX_VIDEO_MB:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({size_mb:.1f} MB). Limit is {MAX_VIDEO_MB} MB.",
        )

    model_service: ModelService = request.app.state.model_service
    extractor = get_extractor()

    # ── Decode frames ─────────────────────────────────────────────────────
    frames = decode_video_frames(contents)
    logger.info(f"Decoded {len(frames)} frames")

    if len(frames) == 0:
        raise HTTPException(status_code=422, detail="Could not decode any frames from the video.")

    # ── Extract landmarks ─────────────────────────────────────────────────
    all_landmarks: List[np.ndarray] = []
    for frame in frames:
        lm = extractor.extract(frame)
        if lm is not None:
            all_landmarks.append(lm)

    if len(all_landmarks) < SEQUENCE_LENGTH:
        return PredictionResponse(
            text="Not enough frames with detectable landmarks "
                 f"(got {len(all_landmarks)}, need {SEQUENCE_LENGTH}).",
            confidence=0.0,
            processing_time=round(time.perf_counter() - start, 4),
            top_k=[],
        )

    # ── Run inference ─────────────────────────────────────────────────────
    sequence = np.array(all_landmarks[-SEQUENCE_LENGTH:])
    prediction, confidence, top_k = model_service.predict_sign(sequence, top_k=5)

    return PredictionResponse(
        text=prediction,
        confidence=round(float(confidence), 4),
        processing_time=round(time.perf_counter() - start, 4),
        top_k=top_k,
    )


# ── WebSocket: real-time webcam stream ────────────────────────────────────────
@router.websocket("/ws/sign-to-text")
async def sign_to_text_ws(websocket: WebSocket):
    """
    Real-time sign recognition over WebSocket.

    Client sends JSON: ``{"frame": "<base64-jpeg>"}``
    Server replies JSON: ``{"text": "...", "confidence": 0.95, "top_k": [...]}``
    """
    await websocket.accept()
    client = websocket.client
    logger.info(f"WebSocket connected: {client}")

    model_service: ModelService = websocket.app.state.model_service
    extractor = get_extractor()
    frame_buffer: List[np.ndarray] = []

    try:
        while True:
            raw = await websocket.receive_text()

            # ── Parse payload ─────────────────────────────────────────────
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_json({"error": "Invalid JSON payload"})
                continue

            img_b64 = payload.get("frame", "")
            if not img_b64:
                await websocket.send_json({"error": "Missing 'frame' field"})
                continue

            # ── Decode frame ──────────────────────────────────────────────
            try:
                img_bytes = base64.b64decode(img_b64)
            except Exception:
                await websocket.send_json({"error": "Invalid base64 data"})
                continue

            np_arr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            # ── Extract & buffer landmarks ────────────────────────────────
            landmarks = extractor.extract(frame)
            if landmarks is not None:
                frame_buffer.append(landmarks)

            # ── Predict when buffer is full ───────────────────────────────
            if len(frame_buffer) >= SEQUENCE_LENGTH:
                sequence = np.array(frame_buffer[-SEQUENCE_LENGTH:])
                prediction, confidence, top_k = model_service.predict_sign(sequence, top_k=3)

                await websocket.send_json({
                    "text": prediction,
                    "confidence": round(float(confidence), 4),
                    "top_k": [{"text": t, "confidence": round(float(c), 4)} for t, c in top_k],
                    "buffer_size": len(frame_buffer),
                })

                # Sliding window — keep the second half for context
                frame_buffer = frame_buffer[-(SEQUENCE_LENGTH // 2):]

    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected: {client}")
    except Exception as exc:
        logger.error(f"WebSocket error ({client}): {exc}", exc_info=True)
        try:
            await websocket.send_json({"error": str(exc)})
            await websocket.close(code=1011)
        except Exception:
            pass
