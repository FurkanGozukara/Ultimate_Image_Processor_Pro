"""Single-image segmentation job (SAM 3.1, SAM 2.1 + GroundingDINO or YOLO)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..constants import DETECTION_YOLO
from ..detection.annotate import annotate_detections, combined_mask
from ..detection.manager import DetectorConfig, load_detector
from ..detection.types import detections_to_rows, mask_source_note
from ..imaging import read_rgb_array, unique_path
from ..paths import MASKS_DIR, NEGATIVE_MASKS_DIR, OUTPUTS_DIR, ensure_dir


def _safe_slug(text: str, limit: int = 40) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(text or "").strip())
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    return cleaned[:limit] or "prompt"


def run(payload: dict[str, Any], ctx) -> dict[str, Any]:
    image_path = str(payload.get("image_path") or "")
    if not image_path or not os.path.isfile(image_path):
        return {"ok": False, "error": "No input image was provided."}
    prompt = str(payload.get("prompt") or "").strip()
    config = DetectorConfig.from_dict(payload.get("detector"))
    is_yolo = config.method == DETECTION_YOLO
    if not prompt:
        return {
            "ok": False,
            "error": (
                "Pick at least one YOLO class to segment."
                if is_yolo
                else "Enter at least one concept to segment (e.g. 'face. hair.')."
            ),
        }

    negative_prompt = str(payload.get("negative_prompt") or "").strip()
    negative_classes = payload.get("yolo_negative_classes") or []

    ctx.status(f"Loading {config.method}", force=True)
    started = time.time()
    detector = load_detector(config, log=ctx.log)

    ctx.status("Reading image", force=True)
    image = read_rgb_array(image_path)
    height, width = image.shape[:2]

    ctx.status(f"Segmenting '{prompt}'", force=True)
    detections = detector.detect(image, prompt, need_masks=True)

    negative_detections = []
    if negative_prompt:
        ctx.status(f"Segmenting negative prompt '{negative_prompt}'", force=True)
        negative_detections = detector.detect(
            image,
            negative_prompt,
            need_masks=True,
            yolo_classes=negative_classes if is_yolo else None,
        )

    positive = combined_mask(detections, (height, width))
    negative = combined_mask(negative_detections, (height, width)) if negative_detections else None
    final = positive.copy()
    if negative is not None:
        final = (positive.astype(bool) & ~negative.astype(bool)).astype(np.uint8)

    ctx.status("Rendering overlay", force=True)
    overlay = annotate_detections(
        image, detections, mask_alpha=float(payload.get("mask_alpha", 0.45))
    )

    from PIL import Image as PILImage

    stamp = time.strftime("%Y%m%d_%H%M%S")
    slug = _safe_slug(prompt)
    results: dict[str, Any] = {}

    output_dir = ensure_dir(payload.get("output_dir") or OUTPUTS_DIR)
    overlay_path = unique_path(Path(output_dir) / f"segmented_{stamp}_{slug}.png")
    PILImage.fromarray(overlay).save(overlay_path)
    results["overlay_path"] = str(overlay_path)

    if payload.get("save_mask", True):
        masks_dir = ensure_dir(payload.get("masks_dir") or MASKS_DIR)
        mask_path = unique_path(Path(masks_dir) / f"mask_{stamp}_{slug}.png")
        PILImage.fromarray((final * 255).astype(np.uint8)).save(mask_path)
        results["mask_path"] = str(mask_path)
        if negative is not None:
            negative_dir = ensure_dir(payload.get("negative_masks_dir") or NEGATIVE_MASKS_DIR)
            negative_path = unique_path(
                Path(negative_dir) / f"negative_mask_{stamp}_{_safe_slug(negative_prompt)}.png"
            )
            PILImage.fromarray((negative.astype(np.uint8) * 255)).save(negative_path)
            results["negative_mask_path"] = str(negative_path)
    else:
        # Still hand the arrays back to the UI as files so the caller stays
        # subprocess-agnostic; they land in the scratch folder next to the input.
        scratch = ensure_dir(Path(image_path).parent)
        mask_path = unique_path(scratch / f"mask_preview_{stamp}.png")
        PILImage.fromarray((final * 255).astype(np.uint8)).save(mask_path)
        results["mask_path"] = str(mask_path)
        if negative is not None:
            negative_path = unique_path(scratch / f"negative_preview_{stamp}.png")
            PILImage.fromarray((negative.astype(np.uint8) * 255)).save(negative_path)
            results["negative_mask_path"] = str(negative_path)

    elapsed = time.time() - started
    mask_pixels = int(final.sum())
    coverage = 100.0 * mask_pixels / max(1, width * height)
    if detections:
        summary = (
            f"Segmented **{len(detections)}** instance(s) of *{prompt}* with **{config.method}** "
            f"in {elapsed:.2f}s. Mask covers **{coverage:.2f}%** of the image "
            f"({mask_pixels:,} px)."
        )
        if negative_detections:
            summary += f" Subtracted {len(negative_detections)} negative instance(s)."
        # Only YOLO leaves a choice of mask source open, so only it needs the note;
        # SAM 2.1 refining GroundingDINO boxes is simply how that backend works.
        note = mask_source_note(detections) if is_yolo else ""
        if note:
            summary += f" {note}"
    else:
        hint = (
            "Try lowering the YOLO confidence, raising the inference size, or picking "
            "another class."
            if is_yolo
            else "Try lowering the confidence threshold or rephrasing the concept "
            "(short lowercase noun phrases work best)."
        )
        summary = f"No **{prompt}** found with {config.method} in {elapsed:.2f}s. {hint}"

    results.update(
        {
            "ok": True,
            "rows": detections_to_rows(detections),
            "count": len(detections),
            "negative_count": len(negative_detections),
            "summary": summary,
            "seconds": round(elapsed, 3),
            "message": summary,
        }
    )
    return results
