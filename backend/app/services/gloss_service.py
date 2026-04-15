"""
English → ISL Gloss conversion service.

ISL grammar rules applied:
  1. Lowercase + remove punctuation
  2. Drop ISL stop-words (articles, prepositions, auxiliaries, "be" verbs)
  3. Normalise tense (present-tense verbs — remove -ed, -ing suffixes)
  4. SOV reorder: subject pronouns pushed first, verbs pushed last
  5. Map to known vocabulary or finger-spell unknown words

Reference: ISL grammar described in
  Kadakia & Chaudhary (2020) "Indian Sign Language Recognition Using Deep Learning"
"""
from __future__ import annotations

import re
from typing import List, Set

from loguru import logger

# ── Stop-words dropped in ISL ────────────────────────────────────────────────
ISL_STOP_WORDS: Set[str] = {
    "a", "an", "the",
    "is", "am", "are", "was", "were", "be", "been", "being",
    "do", "does", "did",
    "will", "shall", "would", "could", "should", "might", "may", "can",
    "to", "of", "in", "on", "at", "for", "with", "by", "from", "up",
    "about", "into", "through", "during", "before", "after",
    "above", "below", "between",
    "it", "its", "this", "that", "these", "those",
    "has", "have", "had",
    "not", "n't",
    "very", "just", "also", "too",
}

# ── Subject pronouns (always placed first in ISL) ────────────────────────────
SUBJECT_PRONOUNS: Set[str] = {"i", "we", "he", "she", "they", "you", "me"}

# ── Verb stems (placed at the end in ISL SOV order) ──────────────────────────
VERB_STEMS: Set[str] = {
    "go", "come", "eat", "drink", "sleep", "learn", "write", "read",
    "understand", "see", "hear", "know", "like", "love", "want", "need",
    "help", "teach", "study", "play", "work",
}

# ── Full gloss vocabulary ─────────────────────────────────────────────────────
GLOSS_VOCABULARY: Set[str] = {
    "hello", "thank", "please", "sorry", "yes", "no",
    "help", "good", "bad", "name", "what", "how", "where",
    "when", "who", "my", "your", "come", "go", "eat",
    "drink", "sleep", "morning", "night", "friend", "family",
    "school", "teacher", "student", "learn", "book", "write",
    "read", "understand", "happy", "sad", "angry", "love",
    "want", "need", "like", "know", "see", "hear",
    "i", "we", "he", "she", "they", "you", "me",
    "today", "tomorrow", "yesterday", "home", "hospital", "work",
    "food", "water", "time", "day", "month", "year",
    "mother", "father", "brother", "sister", "child",
    "sick", "fine", "big", "small", "fast", "slow",
    "new", "old", "hot", "cold", "far", "near",
    "money", "number", "phone", "internet", "doctor",
}

# ── Tense/number suffixes to strip ───────────────────────────────────────────
_SUFFIX_RULES = [
    ("tion", ""),     # e.g. education → educat  (will fall to FS)
    ("ness", ""),     # sadness → sad
    ("ing", ""),      # eating → eat
    ("ed", ""),       # learned → learn
    ("er", ""),       # teacher already in vocab
    ("ly", ""),       # quickly → quick
    ("s", ""),        # friends → friend  (handled last)
]


class GlossConverter:
    """Convert English sentences to ISL gloss token sequences."""

    # ── Public ────────────────────────────────────────────────────────────────
    def convert(self, text: str) -> List[str]:
        """
        Full pipeline: tokenise → stop-word removal → normalise →
        SOV reorder → vocabulary mapping.
        """
        text = text.lower().strip()
        text = re.sub(r"[^\w\s]", " ", text)   # remove punctuation
        text = re.sub(r"\s+", " ", text).strip()
        tokens = text.split()

        # 1. Remove stop-words
        tokens = [t for t in tokens if t not in ISL_STOP_WORDS]

        # 2. Normalise suffixes
        tokens = [self._normalise(t) for t in tokens]

        # 3. Remove empty strings produced by stripping
        tokens = [t for t in tokens if t]

        # 4. SOV reorder
        tokens = self._sov_reorder(tokens)

        # 5. Map to gloss tokens
        result: List[str] = []
        for t in tokens:
            if t in GLOSS_VOCABULARY:
                result.append(t.upper())
            else:
                # Finger-spell unknowns letter by letter
                result.append(f"FS({t.upper()})")

        logger.debug(f"Input: {text!r}  →  Gloss: {result}")
        return result

    def get_supported_signs(self) -> List[str]:
        return sorted(GLOSS_VOCABULARY)

    # ── Helpers ───────────────────────────────────────────────────────────────
    @staticmethod
    def _normalise(word: str) -> str:
        """
        Strip common English suffixes to reach a base form that is likely
        in the ISL vocabulary.  Priority order matters — check longest first.
        """
        # First check if the word is already in vocabulary (no need to strip)
        if word in GLOSS_VOCABULARY:
            return word

        for suffix, replacement in _SUFFIX_RULES:
            if word.endswith(suffix) and len(word) - len(suffix) > 2:
                candidate = word[: -len(suffix)] + replacement
                if candidate in GLOSS_VOCABULARY:
                    return candidate
                # Even if not in vocab, prefer the stripped form for FS
                # (only if suffix is a long one like -ing/-ed/-tion)
                if len(suffix) >= 3:
                    return candidate
        return word

    @staticmethod
    def _sov_reorder(tokens: List[str]) -> List[str]:
        """
        Rearrange tokens to approximate ISL SOV word order:
          - Subject pronouns → front
          - Verb stems → back
          - Everything else → middle (original order preserved)

        Example: "I eat food" → ["i", "food", "eat"]  ✓
        """
        subjects: List[str] = []
        verbs:    List[str] = []
        middle:   List[str] = []

        for t in tokens:
            if t in SUBJECT_PRONOUNS:
                subjects.append(t)
            elif t in VERB_STEMS:
                verbs.append(t)
            else:
                middle.append(t)

        return subjects + middle + verbs
