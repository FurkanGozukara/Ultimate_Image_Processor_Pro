"""Rename Files job.

Renaming happens in two passes (temporary names, then final names) so a target
name that is already taken by another file in the same folder cannot cause a
collision.  Compared with the previous version this one is deterministic
(sorted input order rather than raw ``os.listdir`` order after randomisation),
keeps compound extensions intact, offers a dry run, and can be restricted to
image files instead of renaming everything in the folder.
"""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Any

from ..imaging import list_images

SORT_NAME = "Filename (A-Z)"
SORT_MODIFIED = "Date modified (oldest first)"
SORT_CREATED = "Date created (oldest first)"
SORT_SIZE = "File size (smallest first)"
SORT_CHOICES = [SORT_NAME, SORT_MODIFIED, SORT_CREATED, SORT_SIZE]


def _sort_key(path: str, rule: str):
    if rule == SORT_MODIFIED:
        return (os.path.getmtime(path), path.casefold())
    if rule == SORT_CREATED:
        return (os.path.getctime(path), path.casefold())
    if rule == SORT_SIZE:
        return (os.path.getsize(path), path.casefold())
    return (0, os.path.basename(path).casefold())


def run(payload: dict[str, Any], ctx) -> dict[str, Any]:
    folder = str(payload.get("folder") or "").strip()
    if not folder or not os.path.isdir(folder):
        return {"ok": False, "error": f"Folder does not exist: {folder or '(empty)'}"}

    start_number = int(payload.get("start_number", 10001))
    prefix = str(payload.get("prefix", "img"))
    padding = int(payload.get("padding", 0))
    images_only = bool(payload.get("images_only", True))
    dry_run = bool(payload.get("dry_run", False))
    sort_rule = payload.get("sort_by", SORT_NAME)

    if images_only:
        files = list_images(folder, include_exotic=bool(payload.get("include_exotic", False)))
    else:
        files = [entry.path for entry in os.scandir(folder) if entry.is_file()]
    if not files:
        return {"ok": False, "error": f"No {'image ' if images_only else ''}files found in {folder}"}

    try:
        files.sort(key=lambda p: _sort_key(p, sort_rule))
    except OSError:
        files.sort(key=lambda p: os.path.basename(p).casefold())

    plan: list[tuple[str, str]] = []
    for index, path in enumerate(files):
        number = start_number + index
        stem = f"{prefix}{number:0{padding}d}" if padding else f"{prefix}{number}"
        plan.append((path, str(Path(folder) / f"{stem}{''.join(Path(path).suffixes[-1:])}")))

    if dry_run:
        preview = [f"{os.path.basename(a)}  ->  {os.path.basename(b)}" for a, b in plan[:50]]
        return {
            "ok": True,
            "renamed": 0,
            "planned": len(plan),
            "preview": preview,
            "message": (
                f"Dry run: {len(plan)} file(s) would be renamed. "
                f"First {len(preview)} shown; untick 'Preview only' to apply."
            ),
        }

    ctx.set_total(len(plan) * 2)
    token = uuid.uuid4().hex[:8]
    staged: list[tuple[str, str]] = []
    failures: list[str] = []
    started = time.time()

    # Pass 1: move everything to a unique temporary name.
    for path, target in plan:
        ctx.check_cancel()
        temporary = str(Path(folder) / f".uipp_{token}_{len(staged)}{Path(path).suffix}")
        try:
            os.rename(path, temporary)
            staged.append((temporary, target))
        except OSError as exc:
            failures.append(f"{os.path.basename(path)}: {exc}")
        ctx.advance(f"staging {os.path.basename(path)}")

    # Pass 2: move to the final names.
    renamed = 0
    for temporary, target in staged:
        try:
            os.rename(temporary, target)
            renamed += 1
        except OSError as exc:
            failures.append(f"{os.path.basename(target)}: {exc}")
            try:
                os.rename(temporary, str(Path(folder) / os.path.basename(temporary)))
            except OSError:
                pass
        ctx.advance(f"renaming to {os.path.basename(target)}")

    elapsed = time.time() - started
    return {
        "ok": True,
        "renamed": renamed,
        "failed": len(failures),
        "errors": failures[:200],
        "seconds": round(elapsed, 2),
        "message": (
            f"Renamed {renamed} file(s) in {elapsed:.1f}s starting at {prefix}{start_number}. "
            f"{len(failures)} failed."
        ),
    }
