"""Bounding-box maths for the cropping tabs.

The previous implementation fitted the target aspect ratio *first* and then
added padding.  With the ``pixel`` unit that added the same absolute amount to
both axes, so the resulting crop no longer had the requested aspect ratio, and
when the fitted box was larger than the image it was clamped axis-by-axis, which
also silently changed the aspect.  Both are fixed here:

1. padding is applied to the subject box **before** the aspect fit,
2. a box that does not fit is scaled down proportionally instead of clamped.
"""

from __future__ import annotations

from typing import Sequence

from .constants import REGION_BEST


def pad_box(
    box: Sequence[float],
    width: int,
    height: int,
    *,
    padding_value: float = 0.0,
    padding_unit: str = "percent",
    clamp: bool = True,
) -> list[float]:
    """Grow (or shrink, for negative values) a box on every side."""

    x1, y1, x2, y2 = (float(v) for v in box)
    if padding_value:
        if str(padding_unit).lower().startswith("per"):
            pad_x = (x2 - x1) * (float(padding_value) / 100.0)
            pad_y = (y2 - y1) * (float(padding_value) / 100.0)
        else:
            pad_x = pad_y = float(padding_value)
        x1 -= pad_x
        y1 -= pad_y
        x2 += pad_x
        y2 += pad_y
        if x2 - x1 < 1.0:
            centre = (x1 + x2) / 2.0
            x1, x2 = centre - 0.5, centre + 0.5
        if y2 - y1 < 1.0:
            centre = (y1 + y2) / 2.0
            y1, y2 = centre - 0.5, centre + 0.5
    if clamp:
        x1 = max(0.0, x1)
        y1 = max(0.0, y1)
        x2 = min(float(width), x2)
        y2 = min(float(height), y2)
    return [x1, y1, x2, y2]


def fit_box_to_aspect(
    box: Sequence[float],
    target_width: int,
    target_height: int,
    image_width: int,
    image_height: int,
    *,
    padding_value: float = 0.0,
    padding_unit: str = "percent",
) -> list[int] | None:
    """Smallest box with the target aspect ratio that still contains ``box``.

    Returns integer ``[x1, y1, x2, y2]`` clamped to the image, or ``None`` when
    the input box is degenerate.
    """

    if target_width <= 0 or target_height <= 0:
        return None

    x1, y1, x2, y2 = pad_box(
        box,
        image_width,
        image_height,
        padding_value=padding_value,
        padding_unit=padding_unit,
        clamp=False,
    )
    subject_w = x2 - x1
    subject_h = y2 - y1
    if subject_w <= 0 or subject_h <= 0:
        return None

    centre_x = (x1 + x2) / 2.0
    centre_y = (y1 + y2) / 2.0
    target_aspect = float(target_width) / float(target_height)

    # Grow the short axis so the box exactly matches the requested aspect.
    if subject_w / subject_h > target_aspect:
        new_w = subject_w
        new_h = subject_w / target_aspect
    else:
        new_h = subject_h
        new_w = subject_h * target_aspect

    # If it no longer fits, shrink *both* axes by the same factor so the aspect
    # ratio survives.  (Clamping one axis is what used to corrupt it.)
    scale = min(1.0, float(image_width) / new_w, float(image_height) / new_h)
    if scale < 1.0:
        new_w *= scale
        new_h *= scale

    left = centre_x - new_w / 2.0
    top = centre_y - new_h / 2.0
    left = min(max(0.0, left), max(0.0, float(image_width) - new_w))
    top = min(max(0.0, top), max(0.0, float(image_height) - new_h))

    width_i, height_i = _best_integer_size(new_w, new_h, target_aspect, image_width, image_height)
    x1_i = max(0, min(int(round(left)), image_width - width_i))
    y1_i = max(0, min(int(round(top)), image_height - height_i))
    x2_i = x1_i + width_i
    y2_i = y1_i + height_i
    if x2_i <= x1_i or y2_i <= y1_i:
        return None
    return [x1_i, y1_i, x2_i, y2_i]


def _best_integer_size(
    width: float,
    height: float,
    target_aspect: float,
    max_width: int,
    max_height: int,
) -> tuple[int, int]:
    """Integer width/height closest to ``target_aspect`` near ``width``x``height``.

    Rounding each axis independently can be off by a whole pixel on both, which on
    a small crop is a several-percent aspect error.  Testing the four neighbouring
    integer pairs costs nothing and picks the exact best one.
    """

    base_w = max(1, int(round(width)))
    base_h = max(1, int(round(height)))
    best: tuple[int, int] | None = None
    best_error = float("inf")
    for candidate_w in {base_w - 1, base_w, base_w + 1}:
        if candidate_w < 1 or candidate_w > max_width:
            continue
        for candidate_h in {base_h - 1, base_h, base_h + 1}:
            if candidate_h < 1 or candidate_h > max_height:
                continue
            error = abs(candidate_w / candidate_h - target_aspect)
            # Prefer the larger crop when two candidates tie, so we never shrink
            # the subject for a rounding gain that is not there.
            if error < best_error - 1e-12 or (
                abs(error - best_error) <= 1e-12
                and best is not None
                and candidate_w * candidate_h > best[0] * best[1]
            ):
                best_error = error
                best = (candidate_w, candidate_h)
    return best or (base_w, base_h)


def union_box(boxes: Sequence[Sequence[float]]) -> list[float] | None:
    """Axis-aligned box covering every input box."""

    valid = [b for b in boxes if b is not None and len(b) >= 4]
    if not valid:
        return None
    return [
        min(float(b[0]) for b in valid),
        min(float(b[1]) for b in valid),
        max(float(b[2]) for b in valid),
        max(float(b[3]) for b in valid),
    ]


def box_area(box: Sequence[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def pick_detection(detections: Sequence, strategy: str = "Highest confidence"):
    """Choose one detection from a list.

    ``detections`` items must expose ``.score`` and ``.box`` (either a 4-tuple or
    an object with ``.xyxy``).  The old code always took ``detections[0]``, which
    for YOLO is arbitrary ordering rather than the most confident match.
    """

    if not detections:
        return None
    text = str(strategy or "").lower()
    if text.startswith("first"):
        return detections[0]
    if text.startswith("largest"):
        return max(detections, key=lambda d: box_area(_xyxy(d)))
    return max(detections, key=lambda d: float(getattr(d, "score", 0.0)))


def _xyxy(detection) -> list[float]:
    box = getattr(detection, "box", detection)
    xyxy = getattr(box, "xyxy", box)
    return [float(v) for v in xyxy]


def bbox_from_detections(
    detections: Sequence,
    region_mode: str,
    image_width: int,
    image_height: int,
    *,
    pick_strategy: str = "Highest confidence",
) -> list[int] | None:
    """Reduce backend detections to one crop box."""

    if not detections:
        return None
    if region_mode == REGION_BEST:
        chosen = pick_detection(detections, pick_strategy)
        boxes = [_xyxy(chosen)] if chosen is not None else []
    else:
        boxes = [_xyxy(d) for d in detections]
    merged = union_box(boxes)
    if merged is None:
        return None
    x1 = max(0, int(merged[0]))
    y1 = max(0, int(merged[1]))
    x2 = min(int(image_width), int(merged[2]))
    y2 = min(int(image_height), int(merged[3]))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]
