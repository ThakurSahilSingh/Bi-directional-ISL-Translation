"""
Health-check and model-status routes.
"""
from __future__ import annotations

import time

from fastapi import APIRouter, Request

router = APIRouter()

_START_TIME = time.time()


@router.get("/health", summary="Service health check")
async def health_check():
    """Returns service status and uptime."""
    return {
        "status": "healthy",
        "service": "isl-translation-system",
        "uptime_seconds": round(time.time() - _START_TIME, 1),
    }


@router.get("/model/status", summary="ML model loading status")
async def model_status(request: Request):
    """Returns whether the sign-language model has been loaded."""
    model_service = getattr(request.app.state, "model_service", None)
    loaded = model_service.is_loaded if model_service else False
    num_classes = len(model_service.labels) if model_service and loaded else 0
    return {
        "model_loaded": loaded,
        "num_classes": num_classes,
        "labels": model_service.labels if model_service and loaded else [],
        "device": str(model_service.device) if model_service else "unknown",
    }
