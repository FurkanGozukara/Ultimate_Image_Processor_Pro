"""Extract Faces job: crop every (or the best) detected instance out of a photo."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..constants import REGION_BEST
from ..detection.manager import resolve_detection_method
from ..geometry import bbox_from_detections, pad_box
from ..imaging import list_images, open_image, save_image
from .pool import map_pool_devices, worker_detector, worker_extra


def extract_one(path: str) -> dict[str, Any]:
    params = worker_extra()
    detector = worker_detector()
    name = os.path.basename(path)
    started = time.time()

    try:
        image = open_image(path)
    except Exception as exc:
        return {"ok": False, "name": name, "path": path, "error": f"could not read: {exc}"}

    array = np.asarray(image, dtype=np.uint8)
    height, width = array.shape[:2]

    try:
        detections = detector.detect(array, params.get("prompt") or "", need_masks=False)
    except Exception as exc:
        return {"ok": False, "name": name, "path": path, "error": f"detection failed: {exc}"}

    if not detections:
        target = params.get("prompt") or params.get("selected_class") or "subject"
        return {
            "ok": True,
            "name": name,
            "path": path,
            "skipped": True,
            "note": f"no {target} detected",
        }

    save_as_png = bool(params.get("save_as_png", True))
    extension = ".png" if save_as_png else ".jpg"
    jpeg_quality = int(params.get("jpeg_quality", 95))
    png_level = int(params.get("png_compress_level", 4))
    padding_value = float(params.get("padding_value", 0.0))
    padding_unit = params.get("padding_unit", "pixel")
    min_size = int(params.get("min_size", 0))
    output_folder = params["output_folder"]
    overwrite = bool(params.get("overwrite", False))
    region_mode = params.get("region_mode", REGION_BEST)
    save_each = bool(params.get("save_every_instance", False))

    boxes: list[list[int]] = []
    if save_each:
        for detection in detections:
            clipped = bbox_from_detections([detection], REGION_BEST, width, height)
            if clipped:
                boxes.append(clipped)
    else:
        merged = bbox_from_detections(
            detections,
            region_mode,
            width,
            height,
            pick_strategy=params.get("pick_strategy", "Highest confidence"),
        )
        if merged:
            boxes.append(merged)

    written: list[str] = []
    too_small = 0
    for index, box in enumerate(boxes):
        padded = pad_box(
            box, width, height, padding_value=padding_value, padding_unit=padding_unit
        )
        x1, y1, x2, y2 = (int(round(v)) for v in padded)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        if min_size and (x2 - x1 < min_size or y2 - y1 < min_size):
            too_small += 1
            continue
        suffix = f"_{index + 1}" if len(boxes) > 1 else ""
        destination = Path(output_folder) / f"{Path(path).stem}{suffix}{extension}"
        if destination.exists() and not overwrite:
            continue
        save_image(
            image.crop((x1, y1, x2, y2)),
            destination,
            save_as_png=save_as_png,
            jpeg_quality=jpeg_quality,
            png_compress_level=png_level,
        )
        written.append(str(destination))

    if not written:
        note = "all crops below minimum size" if too_small else "nothing written"
        return {"ok": True, "name": name, "path": path, "skipped": True, "note": note}

    return {
        "ok": True,
        "name": name,
        "path": path,
        "written": written,
        "note": f"{len(written)} crop(s)",
        "seconds": time.time() - started,
    }


def run(payload: dict[str, Any], ctx) -> dict[str, Any]:
    input_folder = str(payload.get("input_folder") or "").strip()
    output_folder = str(payload.get("output_folder") or "").strip()
    if not input_folder or not os.path.isdir(input_folder):
        return {"ok": False, "error": f"Input folder does not exist: {input_folder or '(empty)'}"}
    if not output_folder:
        return {"ok": False, "error": "Please set an output folder."}

    detector_payload = dict(payload.get("detector") or {})
    prompt = str(payload.get("prompt") or "")
    detector_payload["method"] = resolve_detection_method(detector_payload.get("method"), prompt)

    ctx.status(f"Scanning {input_folder}", force=True)
    files = list_images(
        input_folder,
        recursive=bool(payload.get("recursive", False)),
        include_exotic=bool(payload.get("include_exotic", False)),
    )
    if not files:
        return {"ok": False, "error": f"No images found in {input_folder}"}

    os.makedirs(output_folder, exist_ok=True)
    params = {
        "prompt": prompt,
        "selected_class": detector_payload.get("selected_class"),
        "output_folder": output_folder,
        "save_as_png": bool(payload.get("save_as_png", True)),
        "jpeg_quality": int(payload.get("jpeg_quality", 95)),
        "png_compress_level": int(payload.get("png_compress_level", 4)),
        "padding_value": float(payload.get("padding_value", 0.0)),
        "padding_unit": payload.get("padding_unit", "pixel"),
        "min_size": int(payload.get("min_size", 0)),
        "overwrite": bool(payload.get("overwrite", False)),
        "region_mode": payload.get("region_mode", REGION_BEST),
        "pick_strategy": payload.get("pick_strategy", "Highest confidence"),
        "save_every_instance": bool(payload.get("save_every_instance", False)),
    }

    ctx.status(
        f"Extracting from {len(files)} image(s) with {detector_payload['method']}", force=True
    )
    started = time.time()
    results = map_pool_devices(
        extract_one,
        files,
        ctx=ctx,
        detector_payload=detector_payload,
        devices=payload.get("devices") or ["cuda:0"],
        workers_per_device=int(payload.get("workers_per_device", 1)),
        extra=params,
        label="extract",
    )

    processed = sum(1 for r in results if r.get("ok") and not r.get("skipped"))
    skipped = sum(1 for r in results if r.get("skipped"))
    failures = [r for r in results if not r.get("ok")]
    crops = sum(len(r.get("written") or []) for r in results)
    elapsed = time.time() - started
    return {
        "ok": True,
        "processed": processed,
        "crops": crops,
        "skipped": skipped,
        "failed": len(failures),
        "errors": [f"{r.get('name')}: {r.get('error')}" for r in failures[:200]],
        "seconds": round(elapsed, 2),
        "message": (
            f"Wrote {crops} crop(s) from {processed} image(s) in {elapsed:.1f}s "
            f"({processed / elapsed if elapsed else 0:.2f} img/s). "
            f"Skipped {skipped}, failed {len(failures)}."
        ),
    }
