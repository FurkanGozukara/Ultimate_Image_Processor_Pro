"""Detection overlays.

The previous implementation picked ``np.random.randint`` colours per detection,
so the same image annotated twice came out differently and before/after
comparisons were impossible.  Colours are now derived from the concept label,
which makes them stable across runs *and* consistent between images.
"""

from __future__ import annotations

import hashlib
from typing import Sequence

import cv2
import numpy as np

from .types import Detection

_PALETTE = [
    (239, 68, 68), (34, 197, 94), (59, 130, 246), (234, 179, 8),
    (168, 85, 247), (14, 165, 233), (249, 115, 22), (20, 184, 166),
    (236, 72, 153), (132, 204, 22), (99, 102, 241), (245, 158, 11),
]


def label_color(label: str) -> tuple[int, int, int]:
    """Stable RGB colour for a concept label."""

    digest = hashlib.sha1(str(label).encode("utf-8")).digest()
    return _PALETTE[digest[0] % len(_PALETTE)]


def annotate_detections(
    image_rgb: np.ndarray,
    detections: Sequence[Detection],
    *,
    mask_alpha: float = 0.45,
    draw_labels: bool = True,
    thickness: int | None = None,
) -> np.ndarray:
    """Overlay masks, boxes and labels onto an RGB image."""

    image = np.ascontiguousarray(np.asarray(image_rgb, dtype=np.uint8))
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    height, width = image.shape[:2]
    if thickness is None:
        thickness = max(1, int(round(min(height, width) / 400)))
    font_scale = max(0.4, min(1.4, min(height, width) / 1100))

    canvas = image.copy()
    for detection in detections:
        color = label_color(detection.label)
        mask = detection.mask
        if mask is not None and mask.shape[:2] == (height, width):
            binary = mask.astype(bool, copy=False)
            if binary.any():
                overlay = canvas[binary].astype(np.float32)
                tint = np.asarray(color, dtype=np.float32)
                canvas[binary] = (
                    overlay * (1.0 - mask_alpha) + tint * mask_alpha
                ).astype(np.uint8)
                contours, _ = cv2.findContours(
                    binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(canvas, contours, -1, color, thickness)

    for detection in detections:
        color = label_color(detection.label)
        box = detection.box
        cv2.rectangle(canvas, (box.xmin, box.ymin), (box.xmax, box.ymax), color, thickness)
        if not draw_labels:
            continue
        text = f"{detection.label}: {detection.score:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness)
        )
        top = max(text_h + baseline + 2, box.ymin)
        cv2.rectangle(
            canvas,
            (box.xmin, top - text_h - baseline - 2),
            (box.xmin + text_w + 4, top),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            text,
            (box.xmin + 2, top - baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness),
            cv2.LINE_AA,
        )
    return canvas


def combined_mask(
    detections: Sequence[Detection],
    shape: tuple[int, int],
) -> np.ndarray:
    """Boolean OR of every instance mask, as a uint8 0/1 array."""

    mask = np.zeros(shape, dtype=np.uint8)
    for detection in detections:
        if detection.mask is None:
            continue
        binary = detection.mask.astype(bool, copy=False)
        if binary.shape != shape:
            continue
        mask |= binary.astype(np.uint8)
    return mask
