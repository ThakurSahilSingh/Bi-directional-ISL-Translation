"""
Avatar animation service — maps ISL gloss tokens to animation keyframes.

Each entry in _ANIM_DB specifies:
  right_hand : [x, y, z]   normalised 0–1 position on the canvas
  left_hand  : [x, y, z]
  head_tilt  : [pitch, yaw, roll] in degrees

For the MVP these are manually-crafted approximations of real ISL signs.
In production they would come from motion-capture data or the INCLUDE dataset.
"""
from __future__ import annotations

from typing import Dict, List

from app.schemas.gloss import GlossFrame

# ─────────────────────────────────────────────────────────────────────────────
# Full animation database — covers every word in GLOSS_VOCABULARY
# Convention: right/left are from the signer's perspective (mirrored on screen)
# ─────────────────────────────────────────────────────────────────────────────
_ANIM_DB: Dict[str, Dict[str, List[float]]] = {
    # ── Greetings / Basics ────────────────────────────────────────────────
    "HELLO":       {"right_hand": [0.65, 0.25, 0.0], "left_hand": [0.35, 0.65, 0.0], "head_tilt": [0.0,  5.0,  5.0]},
    "THANK":       {"right_hand": [0.50, 0.20, 0.0], "left_hand": [0.50, 0.65, 0.0], "head_tilt": [5.0,  0.0, -5.0]},
    "PLEASE":      {"right_hand": [0.50, 0.38, 0.0], "left_hand": [0.50, 0.38, 0.0], "head_tilt": [0.0,  5.0,  0.0]},
    "SORRY":       {"right_hand": [0.50, 0.32, 0.0], "left_hand": [0.50, 0.65, 0.0], "head_tilt": [0.0,-10.0,  0.0]},
    "YES":         {"right_hand": [0.58, 0.28, 0.0], "left_hand": [0.42, 0.65, 0.0], "head_tilt": [0.0, 10.0,  0.0]},
    "NO":          {"right_hand": [0.60, 0.28, 0.0], "left_hand": [0.40, 0.65, 0.0], "head_tilt": [10.0, 0.0,  0.0]},
    "GOOD":        {"right_hand": [0.50, 0.22, 0.0], "left_hand": [0.50, 0.50, 0.0], "head_tilt": [0.0,  5.0,  0.0]},
    "BAD":         {"right_hand": [0.50, 0.22, 0.0], "left_hand": [0.50, 0.50, 0.0], "head_tilt": [0.0, -5.0,  0.0]},

    # ── Question words ────────────────────────────────────────────────────
    "WHAT":        {"right_hand": [0.62, 0.38, 0.0], "left_hand": [0.38, 0.38, 0.0], "head_tilt": [0.0,  0.0, 10.0]},
    "HOW":         {"right_hand": [0.58, 0.28, 0.0], "left_hand": [0.42, 0.28, 0.0], "head_tilt": [0.0,  0.0,-10.0]},
    "WHERE":       {"right_hand": [0.65, 0.32, 0.0], "left_hand": [0.35, 0.65, 0.0], "head_tilt": [0.0, -5.0, 10.0]},
    "WHEN":        {"right_hand": [0.62, 0.30, 0.0], "left_hand": [0.38, 0.65, 0.0], "head_tilt": [5.0,  0.0,  8.0]},
    "WHO":         {"right_hand": [0.60, 0.30, 0.0], "left_hand": [0.40, 0.65, 0.0], "head_tilt": [0.0,  8.0,  5.0]},
    "NAME":        {"right_hand": [0.62, 0.33, 0.0], "left_hand": [0.38, 0.33, 0.0], "head_tilt": [0.0,  0.0,  0.0]},

    # ── Pronouns ──────────────────────────────────────────────────────────
    "I":           {"right_hand": [0.50, 0.38, 0.0], "left_hand": [0.50, 0.65, 0.0], "head_tilt": [0.0,  0.0,  0.0]},
    "ME":          {"right_hand": [0.50, 0.36, 0.0], "left_hand": [0.50, 0.65, 0.0], "head_tilt": [0.0,  0.0,  0.0]},
    "MY":          {"right_hand": [0.50, 0.36, 0.0], "left_hand": [0.50, 0.65, 0.0], "head_tilt": [0.0,  2.0,  0.0]},
    "YOUR":        {"right_hand": [0.68, 0.38, 0.0], "left_hand": [0.32, 0.65, 0.0], "head_tilt": [0.0,  5.0,  0.0]},
    "YOU":         {"right_hand": [0.70, 0.38, 0.0], "left_hand": [0.30, 0.65, 0.0], "head_tilt": [0.0,  5.0,  0.0]},
    "WE":          {"right_hand": [0.55, 0.32, 0.0], "left_hand": [0.45, 0.32, 0.0], "head_tilt": [0.0,  0.0,  0.0]},
    "HE":          {"right_hand": [0.68, 0.35, 0.0], "left_hand": [0.32, 0.65, 0.0], "head_tilt": [0.0, -5.0,  0.0]},
    "SHE":         {"right_hand": [0.68, 0.35, 0.0], "left_hand": [0.32, 0.65, 0.0], "head_tilt": [0.0,  5.0,  0.0]},
    "THEY":        {"right_hand": [0.65, 0.32, 0.0], "left_hand": [0.35, 0.32, 0.0], "head_tilt": [0.0,  0.0,  5.0]},

    # ── Actions / Verbs ───────────────────────────────────────────────────
    "COME":        {"right_hand": [0.55, 0.30, 0.0], "left_hand": [0.45, 0.30, 0.0], "head_tilt": [5.0,  0.0,  0.0]},
    "GO":          {"right_hand": [0.65, 0.30, 0.0], "left_hand": [0.35, 0.65, 0.0], "head_tilt": [-5.0, 0.0,  0.0]},
    "EAT":         {"right_hand": [0.52, 0.22, 0.0], "left_hand": [0.48, 0.65, 0.0], "head_tilt": [5.0,  0.0,  0.0]},
    "DRINK":       {"right_hand": [0.55, 0.20, 0.0], "left_hand": [0.45, 0.65, 0.0], "head_tilt": [8.0,  0.0,  0.0]},
    "SLEEP":       {"right_hand": [0.52, 0.22, 0.0], "left_hand": [0.48, 0.22, 0.0], "head_tilt": [0.0,  0.0, 15.0]},
    "LEARN":       {"right_hand": [0.58, 0.28, 0.0], "left_hand": [0.42, 0.42, 0.0], "head_tilt": [5.0,  0.0,  0.0]},
    "WRITE":       {"right_hand": [0.55, 0.45, 0.0], "left_hand": [0.45, 0.45, 0.0], "head_tilt": [5.0,  0.0,  0.0]},
    "READ":        {"right_hand": [0.52, 0.42, 0.0], "left_hand": [0.48, 0.42, 0.0], "head_tilt": [8.0,  0.0,  0.0]},
    "UNDERSTAND":  {"right_hand": [0.55, 0.28, 0.0], "left_hand": [0.45, 0.65, 0.0], "head_tilt": [0.0,  5.0,  5.0]},
    "HELP":        {"right_hand": [0.55, 0.33, 0.0], "left_hand": [0.45, 0.50, 0.0], "head_tilt": [0.0,  0.0,  0.0]},
    "SEE":         {"right_hand": [0.58, 0.22, 0.0], "left_hand": [0.42, 0.65, 0.0], "head_tilt": [0.0,  0.0,  0.0]},
    "HEAR":        {"right_hand": [0.62, 0.25, 0.0], "left_hand": [0.38, 0.65, 0.0], "head_tilt": [0.0,  5.0,  0.0]},
    "KNOW":        {"right_hand": [0.55, 0.25, 0.0], "left_hand": [0.45, 0.65, 0.0], "head_tilt": [5.0,  0.0,  0.0]},
    "LIKE":        {"right_hand": [0.50, 0.32, 0.0], "left_hand": [0.50, 0.65, 0.0], "head_tilt": [0.0,  5.0,  0.0]},
    "LOVE":        {"right_hand": [0.50, 0.35, 0.0], "left_hand": [0.50, 0.35, 0.0], "head_tilt": [0.0,  5.0,  0.0]},
    "WANT":        {"right_hand": [0.55, 0.35, 0.0], "left_hand": [0.45, 0.35, 0.0], "head_tilt": [0.0,  0.0,  0.0]},
    "NEED":        {"right_hand": [0.55, 0.38, 0.0], "left_hand": [0.45, 0.38, 0.0], "head_tilt": [5.0,  0.0,  0.0]},

    # ── Feelings ─────────────────────────────────────────────────────────
    "HAPPY":       {"right_hand": [0.55, 0.35, 0.0], "left_hand": [0.45, 0.65, 0.0], "head_tilt": [0.0, 10.0,  5.0]},
    "SAD":         {"right_hand": [0.50, 0.30, 0.0], "left_hand": [0.50, 0.65, 0.0], "head_tilt": [0.0,-10.0,  0.0]},
    "ANGRY":       {"right_hand": [0.55, 0.28, 0.0], "left_hand": [0.45, 0.28, 0.0], "head_tilt": [0.0, -8.0, -5.0]},
    "FINE":        {"right_hand": [0.55, 0.32, 0.0], "left_hand": [0.45, 0.65, 0.0], "head_tilt": [0.0,  5.0,  0.0]},
    "SICK":        {"right_hand": [0.52, 0.28, 0.0], "left_hand": [0.48, 0.65, 0.0], "head_tilt": [0.0, -5.0,  0.0]},

    # ── People / Family ───────────────────────────────────────────────────
    "FRIEND":      {"right_hand": [0.55, 0.30, 0.0], "left_hand": [0.45, 0.30, 0.0], "head_tilt": [0.0,  5.0,  0.0]},
    "FAMILY":      {"right_hand": [0.58, 0.32, 0.0], "left_hand": [0.42, 0.32, 0.0], "head_tilt": [0.0,  0.0,  0.0]},
    "MOTHER":      {"right_hand": [0.55, 0.25, 0.0], "left_hand": [0.45, 0.65, 0.0], "head_tilt": [0.0,  5.0,  0.0]},
    "FATHER":      {"right_hand": [0.55, 0.25, 0.0], "left_hand": [0.45, 0.65, 0.0], "head_tilt": [0.0, -5.0,  0.0]},
    "BROTHER":     {"right_hand": [0.60, 0.30, 0.0], "left_hand": [0.40, 0.65, 0.0], "head_tilt": [0.0, -3.0,  0.0]},
    "SISTER":      {"right_hand": [0.60, 0.30, 0.0], "left_hand": [0.40, 0.65, 0.0], "head_tilt": [0.0,  3.0,  0.0]},
    "CHILD":       {"right_hand": [0.50, 0.45, 0.0], "left_hand": [0.50, 0.65, 0.0], "head_tilt": [5.0,  0.0,  0.0]},
    "TEACHER":     {"right_hand": [0.58, 0.28, 0.0], "left_hand": [0.42, 0.28, 0.0], "head_tilt": [0.0,  0.0,  0.0]},
    "STUDENT":     {"right_hand": [0.55, 0.32, 0.0], "left_hand": [0.45, 0.45, 0.0], "head_tilt": [5.0,  0.0,  0.0]},
    "DOCTOR":      {"right_hand": [0.58, 0.30, 0.0], "left_hand": [0.42, 0.65, 0.0], "head_tilt": [0.0,  5.0,  0.0]},

    # ── Places / Things ───────────────────────────────────────────────────
    "SCHOOL":      {"right_hand": [0.60, 0.28, 0.0], "left_hand": [0.40, 0.42, 0.0], "head_tilt": [0.0,  0.0,  0.0]},
    "HOME":        {"right_hand": [0.55, 0.30, 0.0], "left_hand": [0.45, 0.30, 0.0], "head_tilt": [0.0,  0.0,  0.0]},
    "HOSPITAL":    {"right_hand": [0.58, 0.28, 0.0], "left_hand": [0.42, 0.28, 0.0], "head_tilt": [0.0, -5.0,  0.0]},
    "WORK":        {"right_hand": [0.55, 0.35, 0.0], "left_hand": [0.45, 0.35, 0.0], "head_tilt": [0.0,  0.0,  0.0]},
    "BOOK":        {"right_hand": [0.52, 0.42, 0.0], "left_hand": [0.48, 0.42, 0.0], "head_tilt": [5.0,  0.0,  0.0]},
    "FOOD":        {"right_hand": [0.52, 0.22, 0.0], "left_hand": [0.48, 0.65, 0.0], "head_tilt": [5.0,  0.0,  0.0]},
    "WATER":       {"right_hand": [0.55, 0.22, 0.0], "left_hand": [0.45, 0.65, 0.0], "head_tilt": [8.0,  0.0,  0.0]},
    "MONEY":       {"right_hand": [0.55, 0.40, 0.0], "left_hand": [0.45, 0.65, 0.0], "head_tilt": [0.0,  0.0,  0.0]},
    "PHONE":       {"right_hand": [0.62, 0.25, 0.0], "left_hand": [0.38, 0.65, 0.0], "head_tilt": [0.0,  5.0,  0.0]},
    "INTERNET":    {"right_hand": [0.58, 0.32, 0.0], "left_hand": [0.42, 0.32, 0.0], "head_tilt": [0.0,  0.0,  0.0]},

    # ── Time ─────────────────────────────────────────────────────────────
    "MORNING":     {"right_hand": [0.60, 0.25, 0.0], "left_hand": [0.40, 0.45, 0.0], "head_tilt": [-5.0, 5.0, 0.0]},
    "NIGHT":       {"right_hand": [0.55, 0.30, 0.0], "left_hand": [0.45, 0.30, 0.0], "head_tilt": [0.0,  0.0, -5.0]},
    "TODAY":       {"right_hand": [0.55, 0.38, 0.0], "left_hand": [0.45, 0.65, 0.0], "head_tilt": [0.0,  0.0,  0.0]},
    "TOMORROW":    {"right_hand": [0.65, 0.25, 0.0], "left_hand": [0.35, 0.65, 0.0], "head_tilt": [-5.0, 5.0, 0.0]},
    "YESTERDAY":   {"right_hand": [0.62, 0.30, 0.0], "left_hand": [0.38, 0.65, 0.0], "head_tilt": [5.0, -5.0, 0.0]},
    "TIME":        {"right_hand": [0.58, 0.35, 0.0], "left_hand": [0.42, 0.65, 0.0], "head_tilt": [0.0,  0.0,  0.0]},
    "DAY":         {"right_hand": [0.60, 0.30, 0.0], "left_hand": [0.40, 0.45, 0.0], "head_tilt": [0.0,  3.0,  0.0]},
    "MONTH":       {"right_hand": [0.58, 0.32, 0.0], "left_hand": [0.42, 0.45, 0.0], "head_tilt": [0.0,  0.0,  0.0]},
    "YEAR":        {"right_hand": [0.58, 0.35, 0.0], "left_hand": [0.42, 0.45, 0.0], "head_tilt": [0.0,  0.0,  0.0]},
    "NUMBER":      {"right_hand": [0.58, 0.38, 0.0], "left_hand": [0.42, 0.65, 0.0], "head_tilt": [0.0,  0.0,  0.0]},

    # ── Adjectives ────────────────────────────────────────────────────────
    "BIG":         {"right_hand": [0.65, 0.35, 0.0], "left_hand": [0.35, 0.35, 0.0], "head_tilt": [0.0,  0.0,  0.0]},
    "SMALL":       {"right_hand": [0.55, 0.40, 0.0], "left_hand": [0.45, 0.40, 0.0], "head_tilt": [5.0,  0.0,  0.0]},
    "FAST":        {"right_hand": [0.62, 0.30, 0.0], "left_hand": [0.38, 0.65, 0.0], "head_tilt": [0.0,  0.0, -5.0]},
    "SLOW":        {"right_hand": [0.55, 0.40, 0.0], "left_hand": [0.45, 0.40, 0.0], "head_tilt": [0.0,  0.0,  5.0]},
    "NEW":         {"right_hand": [0.55, 0.35, 0.0], "left_hand": [0.45, 0.45, 0.0], "head_tilt": [0.0,  5.0,  0.0]},
    "OLD":         {"right_hand": [0.55, 0.32, 0.0], "left_hand": [0.45, 0.65, 0.0], "head_tilt": [0.0, -5.0,  0.0]},
    "HOT":         {"right_hand": [0.58, 0.28, 0.0], "left_hand": [0.42, 0.65, 0.0], "head_tilt": [0.0,  8.0,  0.0]},
    "COLD":        {"right_hand": [0.52, 0.32, 0.0], "left_hand": [0.48, 0.32, 0.0], "head_tilt": [0.0, -8.0,  0.0]},
    "FAR":         {"right_hand": [0.68, 0.35, 0.0], "left_hand": [0.32, 0.65, 0.0], "head_tilt": [0.0,  0.0,  0.0]},
    "NEAR":        {"right_hand": [0.55, 0.38, 0.0], "left_hand": [0.45, 0.38, 0.0], "head_tilt": [0.0,  0.0,  0.0]},
}

# Default pose for unknown glosses
_DEFAULT_FRAME: Dict[str, List[float]] = {
    "right_hand": [0.50, 0.50, 0.0],
    "left_hand":  [0.50, 0.50, 0.0],
    "head_tilt":  [0.0,  0.0,  0.0],
}


class AvatarService:
    """Convert ISL gloss token list into animation keyframes."""

    def get_animation(self, gloss_tokens: List[str]) -> List[GlossFrame]:
        """
        Map each gloss token to one or more GlossFrames.

        - Known glosses → single frame from _ANIM_DB
        - FS(WORD) → one frame per letter (finger-spelling)
        - Unknown glosses → default neutral pose
        """
        frames: List[GlossFrame] = []

        for token in gloss_tokens:
            if token.startswith("FS(") and token.endswith(")"):
                # Finger-spell each letter separately
                word = token[3:-1]   # strip FS( and )
                for ch in word:
                    lm = _ANIM_DB.get(f"FS-{ch}", _DEFAULT_FRAME)
                    frames.append(GlossFrame(
                        gloss=f"FS-{ch}",
                        duration_ms=350,
                        landmarks=lm,
                        animation_url=None,
                    ))
            else:
                lm = _ANIM_DB.get(token, _DEFAULT_FRAME)
                is_known = token in _ANIM_DB
                frames.append(GlossFrame(
                    gloss=token,
                    duration_ms=800 if is_known else 600,
                    landmarks=lm,
                    animation_url=None,
                ))

        return frames

    def get_supported_glosses(self) -> List[str]:
        return sorted(_ANIM_DB.keys())
