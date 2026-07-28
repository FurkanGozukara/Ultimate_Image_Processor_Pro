"""Batch segmentation job: masks + overlays for a whole folder."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..constants import DETECTION_YOLO
from ..imaging import list_images, read_rgb_array
from .pool import map_pool_devices, worker_detector, worker_extra


def segment_one(path: str) -> dict[str, Any]:
    params = worker_extra()
    detector = worker_detector()
    name = os.path.basename(path)
    stem = Path(path).stem
    started = time.time()

    mask_path = Path(params["masks_folder"]) / f"mask_{stem}.png"
    overlay_path = (
        Path(params["segmented_folder"]) / f"segmented_{stem}.png"
        if params.get("segmented_folder")
        else None
    )
    if params.get("skip_existing") and mask_path.exists():
        return {"ok": True, "name": name, "skipped": True, "note": "mask exists"}

    try:
        image = read_rgb_array(path)
    except Exception as exc:
        return {"ok": False, "name": name, "error": f"could not read: {exc}"}

    height, width = image.shape[:2]
    try:
        detections = detector.detect(image, params.get("prompt") or "", need_masks=True)
    except Exception as exc:
        return {"ok": False, "name": name, "error": f"segmentation failed: {exc}"}

    from PIL import Image as PILImage
    from ..detection.annotate import annotate_detections, combined_mask

    negative_detections = []
    if params.get("negative_prompt"):
        try:
            negative_detections = detector.detect(
                image,
                params["negative_prompt"],
                need_masks=True,
                yolo_classes=params.get("yolo_negative_classes") or None,
            )
        except Exception:
            negative_detections = []

    positive = combined_mask(detections, (height, width))
    final = positive
    negative = None
    if negative_detections:
        negative = combined_mask(negative_detections, (height, width))
        final = (positive.astype(bool) & ~negative.astype(bool)).astype(np.uint8)

    mask_path.parent.mkdir(parents=True, exist_ok=True)
    PILImage.fromarray((final * 255).astype(np.uint8)).save(mask_path)

    if overlay_path is not None:
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        overlay = annotate_detections(
            image, detections, mask_alpha=float(params.get("mask_alpha", 0.45))
        )
        PILImage.fromarray(overlay).save(overlay_path)

    if negative is not None and params.get("negative_masks_folder"):
        negative_path = Path(params["negative_masks_folder"]) / f"negative_mask_{stem}.png"
        negative_path.parent.mkdir(parents=True, exist_ok=True)
        PILImage.fromarray((negative.astype(np.uint8) * 255)).save(negative_path)

    coverage = 100.0 * float(final.sum()) / max(1, width * height)
    return {
        "ok": True,
        "name": name,
        "detections": len(detections),
        "note": f"{len(detections)} instance(s), {coverage:.1f}% mask",
        "seconds": time.time() - started,
    }


def run(payload: dict[str, Any], ctx) -> dict[str, Any]:
    input_folder = str(payload.get("input_folder") or "").strip()
    masks_folder = str(payload.get("masks_folder") or "").strip()
    segmented_folder = str(payload.get("segmented_folder") or "").strip()
    prompt = str(payload.get("prompt") or "").strip()

    detector_payload = dict(payload.get("detector") or {})
    is_yolo = detector_payload.get("method") == DETECTION_YOLO

    if not input_folder or not os.path.isdir(input_folder):
        return {"ok": False, "error": f"Input folder does not exist: {input_folder or '(empty)'}"}
    if not masks_folder:
        return {"ok": False, "error": "Please set an output masks folder."}
    if not prompt:
        return {
            "ok": False,
            "error": (
                "Pick at least one YOLO class to segment."
                if is_yolo
                else "Enter at least one concept to segment."
            ),
        }

    ctx.status(f"Scanning {input_folder}", force=True)
    files = list_images(
        input_folder,
        recursive=bool(payload.get("recursive", False)),
        include_exotic=bool(payload.get("include_exotic", False)),
    )
    if not files:
        return {"ok": False, "error": f"No images found in {input_folder}"}

    os.makedirs(masks_folder, exist_ok=True)
    if segmented_folder:
        os.makedirs(segmented_folder, exist_ok=True)
    negative_masks_folder = str(payload.get("negative_masks_folder") or "").strip()
    if payload.get("negative_prompt") and negative_masks_folder:
        os.makedirs(negative_masks_folder, exist_ok=True)

    params = {
        "prompt": prompt,
        "negative_prompt": str(payload.get("negative_prompt") or "").strip(),
        "yolo_negative_classes": list(payload.get("yolo_negative_classes") or []),
        "masks_folder": masks_folder,
        "segmented_folder": segmented_folder,
        "negative_masks_folder": negative_masks_folder,
        "skip_existing": bool(payload.get("skip_existing", False)),
        "mask_alpha": float(payload.get("mask_alpha", 0.45)),
    }

    ctx.status(
        f"Segmenting {len(files)} image(s) with {detector_payload.get('method')}", force=True
    )
    started = time.time()
    results = map_pool_devices(
        segment_one,
        files,
        ctx=ctx,
        detector_payload=detector_payload,
        devices=payload.get("devices") or ["cuda:0"],
        workers_per_device=int(payload.get("workers_per_device", 1)),
        extra=params,
        label="segment",
    )

    processed = sum(1 for r in results if r.get("ok") and not r.get("skipped"))
    skipped = sum(1 for r in results if r.get("skipped"))
    failures = [r for r in results if not r.get("ok")]
    instances = sum(int(r.get("detections") or 0) for r in results)
    elapsed = time.time() - started
    return {
        "ok": True,
        "processed": processed,
        "instances": instances,
        "skipped": skipped,
        "failed": len(failures),
        "errors": [f"{r.get('name')}: {r.get('error')}" for r in failures[:200]],
        "seconds": round(elapsed, 2),
        "message": (
            f"Segmented {processed} image(s) ({instances} instances) in {elapsed:.1f}s "
            f"({processed / elapsed if elapsed else 0:.2f} img/s). "
            f"Skipped {skipped}, failed {len(failures)}."
        ),
    }
