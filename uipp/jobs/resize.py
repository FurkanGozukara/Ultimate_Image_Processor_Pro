"""Image Resizer job.

Two long-standing problems are fixed here:

* the YOLO face model used to be constructed **inside the per-image function**,
  so it was re-read from disk for every image (and every worker),
* the input folder was silently required to contain ``<WxH>`` sub-folders
  produced by the Image Cropper; when it did not, the job reported "no images"
  with no explanation.  The layout is now auto-detected and reported.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from ..imaging import (
    list_images,
    open_image,
    parse_resolutions,
    resample_filter,
    save_image,
)
from .pool import init_plain_worker, map_pool, map_pool_devices, worker_detector, worker_extra

FIT_CROP = "Crop to fill (no bars)"
FIT_PAD = "Fit inside (add background bars)"
FIT_STRETCH = "Stretch to exact size"
FIT_CHOICES = [FIT_CROP, FIT_PAD, FIT_STRETCH]

CENTER_IMAGE = "Image centre"
CENTER_FACE = "Detected face / subject"
CENTER_CHOICES = [CENTER_IMAGE, CENTER_FACE]


def describe_input_layout(folder: str, resolutions_text: str, include_exotic: bool = False) -> dict:
    """Explain what the resizer will read from ``folder``."""

    info: dict[str, Any] = {"folder": folder, "subfolders": [], "direct": 0, "total": 0}
    if not folder or not os.path.isdir(folder):
        info["error"] = "Folder does not exist."
        return info
    try:
        resolutions = parse_resolutions(resolutions_text)
    except ValueError as exc:
        resolutions = []
        info["resolution_error"] = str(exc)

    for width, height in resolutions:
        sub = Path(folder) / f"{width}x{height}"
        if sub.is_dir():
            count = len(list_images(sub, include_exotic=include_exotic))
            info["subfolders"].append({"name": f"{width}x{height}", "count": count})
            info["total"] += count
    info["direct"] = len(list_images(folder, include_exotic=include_exotic))
    if not info["subfolders"]:
        info["total"] = info["direct"]
        info["mode"] = "flat"
    else:
        info["mode"] = "cropper-output"
    return info


def collect_sources(payload: dict[str, Any]) -> tuple[list[tuple[str, tuple[int, int]]], dict]:
    """Return ``[(image_path, (w, h)), ...]`` plus a layout report."""

    folder = payload["input_folder"]
    include_exotic = bool(payload.get("include_exotic", False))
    resolutions = parse_resolutions(payload["resolutions"])
    tasks: list[tuple[str, tuple[int, int]]] = []
    report = {"mode": "flat", "per_resolution": {}}

    subfolder_hits = 0
    for width, height in resolutions:
        sub = Path(folder) / f"{width}x{height}"
        if sub.is_dir():
            images = list_images(sub, include_exotic=include_exotic)
            subfolder_hits += 1
            report["per_resolution"][f"{width}x{height}"] = len(images)
            tasks.extend((path, (width, height)) for path in images)

    if subfolder_hits:
        report["mode"] = "cropper-output"
        return tasks, report

    images = list_images(
        folder, recursive=bool(payload.get("recursive", False)), include_exotic=include_exotic
    )
    for width, height in resolutions:
        report["per_resolution"][f"{width}x{height}"] = len(images)
        tasks.extend((path, (width, height)) for path in images)
    return tasks, report


def _parse_color(text: str) -> tuple[int, int, int]:
    value = str(text or "#ffffff").strip()
    if value.startswith("#"):
        value = value[1:]
    if len(value) == 3:
        value = "".join(ch * 2 for ch in value)
    try:
        return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))
    except (ValueError, IndexError):
        return (255, 255, 255)


def resize_one(task: tuple[str, tuple[int, int]]) -> dict[str, Any]:
    path, (target_w, target_h) = task
    params = worker_extra()
    name = os.path.basename(path)

    destination = (
        Path(params["output_folder"]) / f"{target_w}x{target_h}" /
        f"{Path(path).stem}{'.png' if params['save_as_png'] else '.jpg'}"
    )
    if destination.exists() and not params.get("overwrite", False):
        return {"ok": True, "name": name, "skipped": True, "note": "exists"}

    try:
        image = open_image(path)
    except Exception as exc:
        return {"ok": False, "name": name, "error": f"could not read: {exc}"}

    resampling = resample_filter(params.get("resample", "lanczos"))
    mode = params.get("fit_mode", FIT_CROP)
    width, height = image.size

    if mode == FIT_STRETCH:
        output = image.resize((target_w, target_h), resampling)
    elif mode == FIT_PAD:
        from PIL import Image as PILImage

        scale = min(target_w / width, target_h / height)
        new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        canvas = PILImage.new("RGB", (target_w, target_h), _parse_color(params.get("pad_color")))
        canvas.paste(
            image.resize(new_size, resampling),
            ((target_w - new_size[0]) // 2, (target_h - new_size[1]) // 2),
        )
        output = canvas
    else:
        target_aspect = target_w / target_h
        if width / height > target_aspect:
            crop_w = int(round(height * target_aspect))
            crop_h = height
        else:
            crop_w = width
            crop_h = int(round(width / target_aspect))
        centre_x, centre_y = width / 2.0, height / 2.0

        if params.get("center_mode") == CENTER_FACE:
            box = _detect_focus_box(image, params)
            if box is not None:
                centre_x = (box[0] + box[2]) / 2.0
                centre_y = (box[1] + box[3]) / 2.0

        left = int(round(min(max(0.0, centre_x - crop_w / 2.0), max(0, width - crop_w))))
        top = int(round(min(max(0.0, centre_y - crop_h / 2.0), max(0, height - crop_h))))
        output = image.crop((left, top, left + crop_w, top + crop_h)).resize(
            (target_w, target_h), resampling
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    save_image(
        output,
        destination,
        save_as_png=bool(params["save_as_png"]),
        jpeg_quality=int(params.get("jpeg_quality", 95)),
        png_compress_level=int(params.get("png_compress_level", 4)),
    )
    return {"ok": True, "name": name, "note": f"{target_w}x{target_h}"}


def _detect_focus_box(image, params):
    """Best detection box for face-centred cropping, or None."""

    try:
        import numpy as np

        detector = worker_detector()
        detections = detector.detect(np.asarray(image, dtype=np.uint8), params.get("prompt") or "", need_masks=False)
    except Exception:
        return None
    if not detections:
        return None
    best = max(detections, key=lambda d: d.score)
    return best.box.xyxy


def run(payload: dict[str, Any], ctx) -> dict[str, Any]:
    input_folder = str(payload.get("input_folder") or "").strip()
    output_folder = str(payload.get("output_folder") or "").strip()
    if not input_folder or not os.path.isdir(input_folder):
        return {"ok": False, "error": f"Input folder does not exist: {input_folder or '(empty)'}"}
    if not output_folder:
        return {"ok": False, "error": "Please set an output folder."}

    try:
        parse_resolutions(payload.get("resolutions"))
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    ctx.status(f"Scanning {input_folder}", force=True)
    tasks, report = collect_sources(payload)
    if not tasks:
        return {
            "ok": False,
            "error": (
                f"No images found under {input_folder}. Expected either images directly in "
                f"that folder, or '<width>x<height>' sub-folders produced by the Image Cropper."
            ),
        }

    os.makedirs(output_folder, exist_ok=True)
    params = {
        "output_folder": output_folder,
        "save_as_png": bool(payload.get("save_as_png", True)),
        "jpeg_quality": int(payload.get("jpeg_quality", 95)),
        "png_compress_level": int(payload.get("png_compress_level", 4)),
        "overwrite": bool(payload.get("overwrite", False)),
        "fit_mode": payload.get("fit_mode", FIT_CROP),
        "center_mode": payload.get("center_mode", CENTER_IMAGE),
        "pad_color": payload.get("pad_color", "#ffffff"),
        "resample": payload.get("resample", "lanczos"),
        "prompt": payload.get("prompt", ""),
    }

    layout = (
        "Image Cropper output layout (<WxH> sub-folders)"
        if report["mode"] == "cropper-output"
        else "flat folder"
    )
    ctx.status(f"Resizing {len(tasks)} job(s) from a {layout}", force=True)

    started = time.time()
    if params["center_mode"] == CENTER_FACE:
        results = map_pool_devices(
            resize_one,
            tasks,
            ctx=ctx,
            detector_payload=dict(payload.get("detector") or {}),
            devices=payload.get("devices") or ["cuda:0"],
            workers_per_device=int(payload.get("workers", 1)),
            extra=params,
            label="resize",
        )
    else:
        results = map_pool(
            resize_one,
            tasks,
            ctx=ctx,
            workers=int(payload.get("workers", 1)),
            initializer=init_plain_worker,
            initargs=(params,),
            label="resize",
        )

    processed = sum(1 for r in results if r.get("ok") and not r.get("skipped"))
    skipped = sum(1 for r in results if r.get("skipped"))
    failures = [r for r in results if not r.get("ok")]
    elapsed = time.time() - started
    return {
        "ok": True,
        "processed": processed,
        "skipped": skipped,
        "failed": len(failures),
        "errors": [f"{r.get('name')}: {r.get('error')}" for r in failures[:200]],
        "layout": report,
        "seconds": round(elapsed, 2),
        "message": (
            f"Resized {processed} file(s) in {elapsed:.1f}s "
            f"({processed / elapsed if elapsed else 0:.2f} img/s). "
            f"Skipped {skipped}, failed {len(failures)}."
        ),
    }
