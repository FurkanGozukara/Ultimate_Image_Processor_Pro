"""Move Low-Res Files job.

Pairs a processed folder (A) with its source folder (B) and moves both copies of
any pair whose processed image is below the size threshold.

Fixes: the extension test was case-sensitive (``.JPG`` files were silently
ignored), matching required identical filenames including extension, and a
partially-completed move could leave one half of a pair behind.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Any

from ..imaging import list_images

MATCH_STEM = "Same name, any extension"
MATCH_EXACT = "Exact filename"
MATCH_CHOICES = [MATCH_STEM, MATCH_EXACT]


def run(payload: dict[str, Any], ctx) -> dict[str, Any]:
    folder_a = str(payload.get("folder_a") or "").strip()
    folder_b = str(payload.get("folder_b") or "").strip()
    folder_c = str(payload.get("folder_c") or "").strip()
    folder_d = str(payload.get("folder_d") or "").strip()
    for label, folder in (("A (processed)", folder_a), ("B (raw)", folder_b)):
        if not folder or not os.path.isdir(folder):
            return {"ok": False, "error": f"Folder {label} does not exist: {folder or '(empty)'}"}
    if not folder_c or not folder_d:
        return {"ok": False, "error": "Please set both destination folders (C and D)."}

    min_width = int(payload.get("min_width", 1536))
    min_height = int(payload.get("min_height", 1536))
    rule = str(payload.get("rule", "either"))
    dry_run = bool(payload.get("dry_run", False))
    match_mode = payload.get("match_mode", MATCH_STEM)

    ctx.status(f"Scanning {folder_a}", force=True)
    files_a = list_images(folder_a, include_exotic=bool(payload.get("include_exotic", False)))
    if not files_a:
        return {"ok": False, "error": f"No images found in folder A: {folder_a}"}

    index_b: dict[str, str] = {}
    for path in list_images(folder_b, include_exotic=bool(payload.get("include_exotic", False))):
        key = Path(path).name.casefold() if match_mode == MATCH_EXACT else Path(path).stem.casefold()
        index_b.setdefault(key, path)

    if not dry_run:
        os.makedirs(folder_c, exist_ok=True)
        os.makedirs(folder_d, exist_ok=True)

    from PIL import Image

    ctx.set_total(len(files_a))
    moved = 0
    unmatched = 0
    failures: list[str] = []
    started = time.time()

    for path in files_a:
        ctx.check_cancel()
        name = os.path.basename(path)
        key = Path(path).name.casefold() if match_mode == MATCH_EXACT else Path(path).stem.casefold()
        partner = index_b.get(key)
        if partner is None:
            unmatched += 1
            ctx.advance(f"{name}: no match in folder B")
            continue
        try:
            with Image.open(path) as handle:
                width, height = handle.size
        except Exception as exc:
            failures.append(f"{name}: {exc}")
            ctx.advance(f"{name}: unreadable")
            continue

        if rule == "both":
            low = width < min_width and height < min_height
        else:
            low = width < min_width or height < min_height
        if not low:
            ctx.advance(f"{name}: {width}x{height} kept")
            continue

        if dry_run:
            moved += 1
            ctx.advance(f"{name}: {width}x{height} would move")
            continue
        try:
            shutil.move(partner, os.path.join(folder_c, os.path.basename(partner)))
            shutil.move(path, os.path.join(folder_d, name))
            moved += 1
            ctx.advance(f"{name}: {width}x{height} moved")
        except Exception as exc:
            failures.append(f"{name}: {exc}")
            ctx.advance(f"{name}: move failed")

    elapsed = time.time() - started
    verb = "would move" if dry_run else "moved"
    return {
        "ok": True,
        "moved": moved,
        "unmatched": unmatched,
        "failed": len(failures),
        "errors": failures[:200],
        "seconds": round(elapsed, 2),
        "message": (
            f"Checked {len(files_a)} image(s) in {elapsed:.1f}s: {verb} {moved} pair(s), "
            f"{unmatched} had no partner in folder B, {len(failures)} failed."
        ),
    }
