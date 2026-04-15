"""
Text-to-Sign routes — convert English text → ISL gloss → animation data.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from loguru import logger

from app.schemas.gloss import TextToSignRequest, TextToSignResponse, GlossFrame
from app.services.gloss_service import GlossConverter
from app.services.avatar_service import AvatarService

router = APIRouter()
gloss_converter = GlossConverter()
avatar_service = AvatarService()

_MAX_TEXT_LEN = 500


@router.post("/text-to-sign", response_model=TextToSignResponse)
async def text_to_sign(request: Request, body: TextToSignRequest):
    """Convert English text → ISL gloss → animation keyframes."""
    text = body.text.strip()

    # ── Validation ────────────────────────────────────────────────────────────
    if not text:
        raise HTTPException(status_code=422, detail="Input text must not be empty.")
    if len(text) > _MAX_TEXT_LEN:
        raise HTTPException(
            status_code=422,
            detail=f"Input text exceeds {_MAX_TEXT_LEN} characters ({len(text)} given).",
        )

    logger.info(f"Text-to-Sign request: '{text[:80]}{'…' if len(text) > 80 else ''}'")

    # ── Step 1 — English → ISL gloss tokens ──────────────────────────────────
    gloss_tokens = gloss_converter.convert(text)
    logger.info(f"Gloss tokens: {gloss_tokens}")

    if not gloss_tokens:
        raise HTTPException(
            status_code=422,
            detail="No recognisable ISL gloss tokens found in the input text.",
        )

    # ── Step 2 — Gloss tokens → animation keyframes ───────────────────────────
    animation_frames = avatar_service.get_animation(gloss_tokens)

    logger.info(f"Returning {len(animation_frames)} animation frames.")

    return TextToSignResponse(
        input_text=text,
        gloss_tokens=gloss_tokens,
        frames=animation_frames,
    )


@router.get("/glossary")
async def get_glossary():
    """Return the list of supported ISL signs / glossary."""
    supported = gloss_converter.get_supported_signs()
    return {
        "supported_signs": supported,
        "total": len(supported),
    }

