"""Image Cropper job: detect a subject and crop it to one or more aspect ratios."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from ..constants import REGION_UNION
from ..detection.manager import DetectorConfig, resolve_detection_method
from ..geometry import bbox_from_detections, fit_box_to_aspect
from ..imaging import (
    list_images,
    open_image,
    output_path_for,
    parse_resolutions,
    resample_filter,
    read_rgb_array,
    save_image,
)
from .pool import init_detector_worker, map_pool_devices, worker_detector, worker_extra


def _aspect_folder(output_folder: str, width: int, height: int) -> Path:
    return Path(output_folder) / f"{width}x{height}"


def plan_files(payload: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Split the input folder into (to process, already done)."""

    files = list_images(
        payload["input_folder"],
        recursive=bool(payload.get("recursive", False)),
        include_exotic=bool(payload.get("include_exotic", False)),
    )
    if payload.get("overwrite", False):
        return files, []

    resolutions = parse_resolutions(payload["aspect_ratios"])
    extension = ".png" if payload.get("save_as_png", True) else ".jpg"
    output_folder = payload["output_folder"]

    todo: list[str] = []
    done: list[str] = []
    for path in files:
        stem = Path(path).stem
        missing = [
            (w, h)
            for w, h in resolutions
            if not (_aspect_folder(output_folder, w, h) / f"{stem}{extension}").exists()
        ]
        (todo if missing else done).append(path)
    return todo, done


def crop_one(path: str) -> dict[str, Any]:
    """Worker body: detect, fit, crop and save one image."""

    params = worker_extra()
    detector = worker_detector()
    name = os.path.basename(path)
    started = time.time()

    try:
        image = open_image(path)
    except Exception as exc:
        return {"ok": False, "name": name, "path": path, "error": f"could not read: {exc}"}

    import numpy as np

    array = np.asarray(image, dtype=np.uint8)
    height, width = array.shape[:2]

    prompt = params.get("prompt") or ""
    # Masks are never used by the cropper: only the boxes matter, and skipping
    # the full-resolution mask upsample is a large speed/VRAM win.
    need_masks = bool(params.get("save_detected") and params.get("draw_masks", True))
    try:
        detections = detector.detect(array, prompt, need_masks=need_masks)
    except Exception as exc:
        return {"ok": False, "name": name, "path": path, "error": f"detection failed: {exc}"}

    box = bbox_from_detections(
        detections,
        params.get("region_mode", REGION_UNION),
        width,
        height,
        pick_strategy=params.get("pick_strategy", "Highest confidence"),
    )
    if box is None:
        if params.get("skip_no_detection", False):
            return {"ok": True, "name": name, "path": path, "skipped": True, "note": "no detection"}
        return {"ok": False, "name": name, "path": path, "error": "no detection"}

    resolutions = params["resolutions"]
    save_as_png = bool(params.get("save_as_png", True))
    jpeg_quality = int(params.get("jpeg_quality", 95))
    png_level = int(params.get("png_compress_level", 4))
    resize_to_target = bool(params.get("resize_to_target", False))
    resampling = resample_filter(params.get("resample", "lanczos"))
    overwrite = bool(params.get("overwrite", False))

    written: list[str] = []
    for target_w, target_h in resolutions:
        folder = _aspect_folder(params["output_folder"], target_w, target_h)
        destination = folder / f"{Path(path).stem}{'.png' if save_as_png else '.jpg'}"
        if destination.exists() and not overwrite:
            continue
        fitted = fit_box_to_aspect(
            box,
            target_w,
            target_h,
            width,
            height,
            padding_value=float(params.get("padding_value", 0.0)),
            padding_unit=params.get("padding_unit", "percent"),
        )
        if fitted is None:
            continue
        crop = image.crop(tuple(fitted))
        if resize_to_target:
            crop = crop.resize((int(target_w), int(target_h)), resampling)
        folder.mkdir(parents=True, exist_ok=True)
        save_image(
            crop,
            destination,
            save_as_png=save_as_png,
            jpeg_quality=jpeg_quality,
            png_compress_level=png_level,
        )
        written.append(str(destination))

    if params.get("save_detected") and params.get("detected_folder"):
        try:
            from ..detection.annotate import annotate_detections
            from PIL import Image as PILImage

            preview = annotate_detections(array, detections)
            target = output_path_for(
                path, params["detected_folder"], save_as_png=save_as_png
            )
            save_image(
                PILImage.fromarray(preview),
                target,
                save_as_png=save_as_png,
                jpeg_quality=jpeg_quality,
                png_compress_level=png_level,
            )
            written.append(str(target))
        except Exception as exc:
            return {
                "ok": True,
                "name": name,
                "path": path,
                "written": written,
                "note": f"crop ok, preview failed: {exc}",
                "seconds": time.time() - started,
            }

    return {
        "ok": True,
        "name": name,
        "path": path,
        "written": written,
        "detections": len(detections),
        "note": f"{len(written)} file(s)",
        "seconds": time.time() - started,
    }


def run(payload: dict[str, Any], ctx) -> dict[str, Any]:
    """Entry point used by both the in-process and the subprocess runner."""

    input_folder = str(payload.get("input_folder") or "").strip()
    output_folder = str(payload.get("output_folder") or "").strip()
    if not input_folder or not os.path.isdir(input_folder):
        return {"ok": False, "error": f"Input folder does not exist: {input_folder or '(empty)'}"}
    if not output_folder:
        return {"ok": False, "error": "Please set an output folder."}

    try:
        resolutions = parse_resolutions(payload.get("aspect_ratios"))
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    detector_payload = dict(payload.get("detector") or {})
    prompt = str(payload.get("prompt") or "")
    method = resolve_detection_method(detector_payload.get("method"), prompt)
    detector_payload["method"] = method

    ctx.status(f"Scanning {input_folder}", force=True)
    todo, done = plan_files(payload)
    if not todo:
        return {
            "ok": True,
            "processed": 0,
            "skipped": len(done),
            "message": (
                f"Nothing to do: all {len(done)} image(s) already exist in the output "
                "folders. Tick 'Overwrite existing files' to redo them."
            ),
        }

    os.makedirs(output_folder, exist_ok=True)
    if payload.get("save_detected") and payload.get("detected_folder"):
        os.makedirs(payload["detected_folder"], exist_ok=True)

    params = {
        "prompt": prompt,
        "output_folder": output_folder,
        "detected_folder": payload.get("detected_folder"),
        "save_detected": bool(payload.get("save_detected", False)),
        "draw_masks": bool(payload.get("draw_masks", True)),
        "resolutions": resolutions,
        "save_as_png": bool(payload.get("save_as_png", True)),
        "jpeg_quality": int(payload.get("jpeg_quality", 95)),
        "png_compress_level": int(payload.get("png_compress_level", 4)),
        "overwrite": bool(payload.get("overwrite", False)),
        "skip_no_detection": bool(payload.get("skip_no_detection", False)),
        "padding_value": float(payload.get("padding_value", 0.0)),
        "padding_unit": payload.get("padding_unit", "percent"),
        "region_mode": payload.get("region_mode", REGION_UNION),
        "pick_strategy": payload.get("pick_strategy", "Highest confidence"),
        "resize_to_target": bool(payload.get("resize_to_target", False)),
        "resample": payload.get("resample", "lanczos"),
    }

    devices = payload.get("devices") or ["cuda:0"]
    ctx.status(
        f"Cropping {len(todo)} image(s) with {method}"
        + (f" (skipping {len(done)} already done)" if done else ""),
        force=True,
    )

    started = time.time()
    results = map_pool_devices(
        crop_one,
        todo,
        ctx=ctx,
        detector_payload=detector_payload,
        devices=devices,
        workers_per_device=int(payload.get("workers_per_device", 1)),
        extra=params,
        label="crop",
    )

    processed = sum(1 for r in results if r.get("ok") and not r.get("skipped"))
    skipped = sum(1 for r in results if r.get("skipped"))
    failures = [r for r in results if not r.get("ok")]
    elapsed = time.time() - started
    return {
        "ok": True,
        "processed": processed,
        "skipped": skipped + len(done),
        "failed": len(failures),
        "errors": [f"{r.get('name')}: {r.get('error')}" for r in failures[:200]],
        "seconds": round(elapsed, 2),
        "message": (
            f"Cropped {processed} image(s) in {elapsed:.1f}s "
            f"({processed / elapsed if elapsed else 0:.2f} img/s). "
            f"Skipped {skipped + len(done)}, failed {len(failures)}."
        ),
    }
