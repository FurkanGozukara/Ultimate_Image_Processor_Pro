"""Backwards-compatible shim.

The SAM 3.1 backend now lives in :mod:`uipp.detection.sam3`, which adds direct
to-VRAM weight loading, selectable precision, chunked mask upsampling and
optional ``torch.compile``.  This module keeps the old import path working.
"""

from __future__ import annotations

from uipp.detection.sam3 import (  # noqa: F401
    SAM3_DISPLAY_NAME,
    Sam3Options,
    Sam3Predictor,
    build_sam3_predictor,
    clear_predictor_cache,
    split_prompt,
)
from uipp.detection.status import sam3_status
from uipp.paths import SAM3_BPE_PATH, SAM3_CHECKPOINT, SAM3_MODEL_DIR  # noqa: F401

Sam3ImagePredictor = Sam3Predictor


def is_available() -> bool:
    """True when the SAM 3.1 weights and vendored code are both present."""

    return sam3_status() is None


def availability_error():
    """Human-readable reason SAM 3.1 cannot run, or None."""

    return sam3_status()


__all__ = [
    "SAM3_BPE_PATH",
    "SAM3_CHECKPOINT",
    "SAM3_DISPLAY_NAME",
    "SAM3_MODEL_DIR",
    "Sam3ImagePredictor",
    "Sam3Options",
    "Sam3Predictor",
    "availability_error",
    "build_sam3_predictor",
    "clear_predictor_cache",
    "is_available",
    "split_prompt",
]
