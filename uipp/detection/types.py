"""Backend-neutral detection records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


@dataclass
class BoundingBox:
    """Pixel box in the original image's coordinate system."""

    xmin: int
    ymin: int
    xmax: int
    ymax: int

    @property
    def xyxy(self) -> list[int]:
        return [self.xmin, self.ymin, self.xmax, self.ymax]

    @property
    def width(self) -> int:
        return max(0, self.xmax - self.xmin)

    @property
    def height(self) -> int:
        return max(0, self.ymax - self.ymin)

    @property
    def area(self) -> int:
        return self.width * self.height


@dataclass
class Detection:
    """One detected instance from any backend."""

    score: float
    label: str
    box: BoundingBox
    mask: Optional[np.ndarray] = None
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_xyxy(
        cls,
        score: float,
        label: str,
        xyxy,
        mask: Optional[np.ndarray] = None,
        **meta: Any,
    ) -> "Detection":
        x1, y1, x2, y2 = (int(round(float(v))) for v in xyxy)
        return cls(
            score=float(score),
            label=str(label),
            box=BoundingBox(x1, y1, x2, y2),
            mask=mask,
            meta=dict(meta),
        )

    @property
    def mask_pixels(self) -> int:
        return int(self.mask.sum()) if self.mask is not None else 0


def detections_to_rows(detections) -> list[list]:
    """Flatten detections into the Single Image tab's dataframe rows."""

    return [
        [
            det.label,
            round(float(det.score), 4),
            det.box.xmin,
            det.box.ymin,
            det.box.xmax,
            det.box.ymax,
            det.mask_pixels,
        ]
        for det in detections
    ]


# How a mask was produced, in the words the Segmentation tab shows the user.
MASK_SOURCE_NOTES = {
    "box": (
        "Masks are the YOLO boxes filled in - switch the YOLO mask source to "
        "SAM 2.1 for pixel-accurate edges."
    ),
    "sam2": "SAM 2.1 turned the YOLO boxes into pixel-accurate masks.",
    "yolo-seg": "Masks came from the YOLO segmentation head.",
}


def mask_source_note(detections) -> str:
    """One sentence about where these masks came from, or '' when it is obvious."""

    sources = {det.meta.get("mask_source") for det in detections}
    sources.discard(None)
    if len(sources) != 1:
        return ""
    return MASK_SOURCE_NOTES.get(sources.pop(), "")


def masks_union(detections, shape: tuple[int, int]) -> Optional[np.ndarray]:
    """Boolean OR of every instance mask, or None when there are none."""

    union: Optional[np.ndarray] = None
    for det in detections:
        if det.mask is None:
            continue
        mask = det.mask.astype(bool, copy=False)
        if union is None:
            union = np.zeros(shape, dtype=bool)
        if mask.shape != union.shape:
            continue
        union |= mask
    return union
