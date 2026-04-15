"""
Pydantic schemas for sign-to-text predictions.
"""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class TopKPrediction(BaseModel):
    """A single entry in the top-k predictions list."""
    text: str
    confidence: float = Field(ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    """Response schema for sign-to-text inference."""
    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    processing_time: float = Field(description="Wall-clock time in seconds")
    top_k: Optional[List[TopKPrediction]] = Field(
        default=[], description="Top-k alternative predictions"
    )
