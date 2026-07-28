"""Generate Tiled Images job: split each photo into an overlapping N x N grid."""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any

from ..imaging import list_images, open_image, resample_filter, save_image
from .pool import init_plain_worker, map_pool, worker_extra

TOO_SMALL_SKIP = "Skip the image"
TOO_SMALL_UPSCALE = "Upscale the image to fit"
TOO_SMALL_SHRINK_TILE = "Shrink the tile to fit"
TOO_SMALL_CHOICES = [TOO_SMALL_SKIP, TOO_SMALL_UPSCALE, TOO_SMALL_SHRINK_TILE]


def tile_one(path: str) -> dict[str, Any]:
    params = worker_extra()
    name = os.path.basename(path)
    tile_w = int(params["tile_width"])
    tile_h = int(params["tile_height"])
    grid = int(params["grid_dim"])
    save_as_png = bool(params["save_as_png"])
    extension = ".png" if save_as_png else ".jpg"
    overwrite = bool(params.get("overwrite", False))
    resampling = resample_filter(params.get("resample", "lanczos"))

    try:
        image = open_image(path)
    except Exception as exc:
        return {"ok": False, "name": name, "error": f"could not read: {exc}"}

    width, height = image.size
    if width < tile_w or height < tile_h:
        policy = params.get("too_small", TOO_SMALL_SKIP)
        if policy == TOO_SMALL_UPSCALE:
            scale = max(tile_w / width, tile_h / height)
            new_size = (max(tile_w, int(math.ceil(width * scale))), max(tile_h, int(math.ceil(height * scale))))
            image = image.resize(new_size, resampling)
            width, height = image.size
        elif policy == TOO_SMALL_SHRINK_TILE:
            tile_w = min(tile_w, width)
            tile_h = min(tile_h, height)
        else:
            return {
                "ok": True,
                "name": name,
                "skipped": True,
                "note": f"{width}x{height} is smaller than the {tile_w}x{tile_h} tile",
            }

    x_step = (width - tile_w) / (grid - 1) if grid > 1 else 0.0
    y_step = (height - tile_h) / (grid - 1) if grid > 1 else 0.0

    written = 0
    stem = Path(path).stem
    output_folder = Path(params["output_folder"])
    output_folder.mkdir(parents=True, exist_ok=True)
    for row in range(grid):
        for column in range(grid):
            left = int(round(column * x_step))
            top = int(round(row * y_step))
            destination = output_folder / f"{stem}_tile_{row}_{column}{extension}"
            if destination.exists() and not overwrite:
                continue
            tile = image.crop((left, top, left + tile_w, top + tile_h))
            save_image(
                tile,
                destination,
                save_as_png=save_as_png,
                jpeg_quality=int(params.get("jpeg_quality", 90)),
                png_compress_level=int(params.get("png_compress_level", 4)),
            )
            written += 1
    return {"ok": True, "name": name, "note": f"{written} tile(s)", "tiles": written}


def run(payload: dict[str, Any], ctx) -> dict[str, Any]:
    input_folder = str(payload.get("input_folder") or "").strip()
    output_folder = str(payload.get("output_folder") or "").strip()
    if not input_folder or not os.path.isdir(input_folder):
        return {"ok": False, "error": f"Input folder does not exist: {input_folder or '(empty)'}"}
    if not output_folder:
        return {"ok": False, "error": "Please set an output folder."}
    if os.path.abspath(output_folder) == os.path.abspath(input_folder):
        return {"ok": False, "error": "Output folder must be different from the input folder."}

    try:
        grid_count = int(payload.get("grid_count", 9))
    except (TypeError, ValueError):
        return {"ok": False, "error": "Grid count must be a whole number."}
    grid_dim = math.isqrt(grid_count)
    if grid_dim * grid_dim != grid_count or grid_dim < 1:
        return {"ok": False, "error": f"Grid count must be a perfect square (4, 9, 16, ...), got {grid_count}."}

    resolution = str(payload.get("tile_resolution") or "1024x1024").lower().replace(" ", "")
    try:
        tile_width, tile_height = (int(v) for v in resolution.replace("*", "x").split("x"))
    except ValueError:
        return {"ok": False, "error": f"Invalid tile resolution: {payload.get('tile_resolution')!r}. Use e.g. 1024x1024."}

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
        "output_folder": output_folder,
        "tile_width": tile_width,
        "tile_height": tile_height,
        "grid_dim": grid_dim,
        "save_as_png": bool(payload.get("save_as_png", True)),
        "jpeg_quality": int(payload.get("jpeg_quality", 90)),
        "png_compress_level": int(payload.get("png_compress_level", 4)),
        "overwrite": bool(payload.get("overwrite", False)),
        "too_small": payload.get("too_small", TOO_SMALL_SKIP),
        "resample": payload.get("resample", "lanczos"),
    }

    ctx.status(
        f"Tiling {len(files)} image(s) into a {grid_dim}x{grid_dim} grid of {tile_width}x{tile_height}",
        force=True,
    )
    started = time.time()
    results = map_pool(
        tile_one,
        files,
        ctx=ctx,
        workers=int(payload.get("workers", 4)),
        initializer=init_plain_worker,
        initargs=(params,),
        label="tile",
    )

    processed = sum(1 for r in results if r.get("ok") and not r.get("skipped"))
    skipped = sum(1 for r in results if r.get("skipped"))
    tiles = sum(int(r.get("tiles") or 0) for r in results)
    failures = [r for r in results if not r.get("ok")]
    elapsed = time.time() - started
    return {
        "ok": True,
        "processed": processed,
        "tiles": tiles,
        "skipped": skipped,
        "failed": len(failures),
        "errors": [f"{r.get('name')}: {r.get('error')}" for r in failures[:200]],
        "seconds": round(elapsed, 2),
        "message": (
            f"Wrote {tiles} tile(s) from {processed} image(s) in {elapsed:.1f}s. "
            f"Skipped {skipped}, failed {len(failures)}."
        ),
    }
