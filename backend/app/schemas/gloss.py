"""
Pydantic schemas for text-to-sign (gloss + animation).
"""
from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel


class TextToSignRequest(BaseModel):
    text: str


class GlossFrame(BaseModel):
    """A single animation keyframe for the avatar."""
    gloss: str
    duration_ms: int = 800
    landmarks: Optional[Dict[str, List[float]]] = None
    animation_url: Optional[str] = None


class TextToSignResponse(BaseModel):
    input_text: str
    gloss_tokens: List[str]
    frames: List[GlossFrame]
