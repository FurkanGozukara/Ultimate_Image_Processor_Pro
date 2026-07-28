"""Shared UI pieces: folder previews, status cards, error formatting."""

from __future__ import annotations

import html
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from ..constants import IMG_FORMATS
from ..imaging import image_extensions, list_images, parse_resolutions


# --------------------------------------------------------------------------- #
# Folder preview
# --------------------------------------------------------------------------- #
def _card(kind: str, title: str, body: str = "") -> str:
    return (
        f"<div class='uipp-scan {kind}'><b>{title}</b>"
        + (f"<div style='margin-top:4px'>{body}</div>" if body else "")
        + "</div>"
    )


def scanning_card(folder: str) -> str:
    return _card("busy", "Scanning…", f"<code>{html.escape(str(folder))}</code>")


def idle_card(message: str = "Enter a folder path to see how many images will be processed.") -> str:
    return _card("", message)


def _human_size(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if num_bytes < 1024 or unit == "TB":
            return f"{num_bytes:.1f} {unit}" if unit != "B" else f"{int(num_bytes)} B"
        num_bytes /= 1024
    return f"{num_bytes:.1f} TB"


def scan_folder(
    folder: str | None,
    *,
    recursive: bool = False,
    include_exotic: bool = False,
    what: str = "image",
) -> str:
    """HTML summary of how many images a folder holds (and what kinds)."""

    folder = str(folder or "").strip().strip('"')
    if not folder:
        return idle_card()
    path = Path(folder).expanduser()
    if not path.exists():
        return _card(
            "error",
            "Folder not found",
            f"<code>{html.escape(str(path))}</code><br>"
            "Check the path, or create the folder first.",
        )
    if not path.is_dir():
        return _card("error", "Not a folder", f"<code>{html.escape(str(path))}</code>")

    started = time.time()
    try:
        files = list_images(path, recursive=recursive, include_exotic=include_exotic)
    except OSError as exc:
        return _card("error", "Could not read the folder", html.escape(str(exc)))

    if not files:
        try:
            entries = sum(1 for _ in os.scandir(path))
        except OSError:
            entries = 0
        hint = (
            "The folder is empty."
            if entries == 0
            else (
                f"The folder holds {entries} item(s), but none has a supported image "
                "extension. Tick <i>Include RAW/HEIC/PSD extensions</i> if your files "
                "need an extra decoder, or <i>Search sub-folders</i> if they are nested."
            )
        )
        return _card("warn", f"No {what}s found", hint)

    counts = Counter(Path(name).suffix.lower() for name in files)
    total_bytes = 0
    for name in files[:2000]:
        try:
            total_bytes += os.path.getsize(name)
        except OSError:
            pass
    estimated = total_bytes * (len(files) / min(len(files), 2000))

    chips = "".join(
        f"<span class='uipp-chip'>{html.escape(ext or '(none)')} × {count}</span>"
        for ext, count in counts.most_common(8)
    )
    extra = f" +{len(counts) - 8} more types" if len(counts) > 8 else ""
    elapsed = time.time() - started
    footer = (
        f"≈ {_human_size(estimated)} on disk"
        + (f" &middot; scanned in {elapsed:.1f}s" if elapsed > 0.5 else "")
        + (" &middot; including sub-folders" if recursive else "")
    )
    return _card(
        "ok",
        f"{len(files):,} {what}{'s' if len(files) != 1 else ''} ready to process",
        f"{chips}{extra}<div style='margin-top:4px;opacity:.8'>{footer}</div>",
    )


def scan_resize_input(
    folder: str | None,
    resolutions_text: str | None,
    *,
    include_exotic: bool = False,
) -> str:
    """Explain exactly which files the Image Resizer will pick up.

    This is the single most common source of confusion: the resizer historically
    only read ``<width>x<height>`` sub-folders (the Image Cropper's output layout)
    and said "no images found" for a plain folder of pictures.
    """

    folder = str(folder or "").strip().strip('"')
    if not folder:
        return idle_card(
            "Enter a folder. You can point at a plain folder of images, or at an "
            "Image Cropper output folder that contains <code>1024x1024</code>-style "
            "sub-folders."
        )
    path = Path(folder).expanduser()
    if not path.is_dir():
        return _card("error", "Folder not found", f"<code>{html.escape(str(path))}</code>")

    try:
        resolutions = parse_resolutions(resolutions_text)
        resolution_error = ""
    except ValueError as exc:
        resolutions = []
        resolution_error = str(exc)

    rows: list[str] = []
    total = 0
    for width, height in resolutions:
        sub = path / f"{width}x{height}"
        if sub.is_dir():
            count = len(list_images(sub, include_exotic=include_exotic))
            total += count
            rows.append(
                f"<span class='uipp-chip'>{width}x{height}/ &rarr; {count} image(s)</span>"
            )

    direct = len(list_images(path, include_exotic=include_exotic))

    if rows:
        missing = [
            f"{w}x{h}" for w, h in resolutions if not (path / f"{w}x{h}").is_dir()
        ]
        body = "".join(rows)
        if missing:
            body += (
                "<div style='margin-top:6px'>No sub-folder for: "
                + ", ".join(f"<code>{m}</code>" for m in missing)
                + " — those resolutions will be skipped.</div>"
            )
        if direct:
            body += (
                f"<div style='margin-top:4px;opacity:.8'>({direct} loose image(s) sit directly "
                "in this folder; they are ignored while sub-folders are present.)</div>"
            )
        head = f"Image Cropper layout detected — {total:,} file(s) to resize"
        return _card("ok" if total else "warn", head, body)

    if direct:
        per = ", ".join(f"{w}x{h}" for w, h in resolutions) or "the resolutions above"
        body = (
            f"<span class='uipp-chip'>{direct} image(s) directly in this folder</span>"
            f"<div style='margin-top:6px'>Each one will be written to <b>{per}</b> "
            f"&rarr; <b>{direct * max(1, len(resolutions)):,}</b> output file(s).</div>"
        )
        if resolution_error:
            body += f"<div style='margin-top:6px;color:#dc2626'>{html.escape(resolution_error)}</div>"
        return _card("ok", "Plain folder detected", body)

    return _card(
        "warn",
        "No images found",
        "This folder has neither images nor <code>&lt;width&gt;x&lt;height&gt;</code> "
        "sub-folders. Point at the folder that actually holds the pictures, or at the "
        "Image Cropper's output folder.",
    )


def scan_pair_folders(folder_a: str | None, folder_b: str | None) -> str:
    """Summary for the Move Low-Res tab (two folders that must line up)."""

    a = str(folder_a or "").strip()
    b = str(folder_b or "").strip()
    if not a or not b:
        return idle_card("Enter folder A (processed images) and folder B (their sources).")
    pa, pb = Path(a).expanduser(), Path(b).expanduser()
    if not pa.is_dir():
        return _card("error", "Folder A not found", f"<code>{html.escape(str(pa))}</code>")
    if not pb.is_dir():
        return _card("error", "Folder B not found", f"<code>{html.escape(str(pb))}</code>")

    files_a = list_images(pa)
    files_b = list_images(pb)
    stems_b = {Path(p).stem.casefold() for p in files_b}
    matched = sum(1 for p in files_a if Path(p).stem.casefold() in stems_b)
    kind = "ok" if matched else "warn"
    return _card(
        kind,
        f"{matched:,} matching pair(s)",
        f"<span class='uipp-chip'>A: {len(files_a):,} image(s)</span>"
        f"<span class='uipp-chip'>B: {len(files_b):,} image(s)</span>"
        + (
            ""
            if matched == len(files_a)
            else f"<div style='margin-top:4px'>{len(files_a) - matched} file(s) in A have no "
            "same-named file in B and will be left alone.</div>"
        ),
    )


# --------------------------------------------------------------------------- #
# Status card
# --------------------------------------------------------------------------- #
def status_card(
    state: str,
    title: str,
    *,
    detail: str = "",
    fraction: float = 0.0,
    done: int = 0,
    total: int = 0,
    speed: float = 0.0,
    eta: float = 0.0,
    elapsed: float = 0.0,
) -> str:
    """Render the shared run-status card (progress + speed + ETA)."""

    metrics: list[str] = []
    if total:
        metrics.append(f"<span>📦 {done:,} / {total:,}</span>")
    if speed:
        metrics.append(f"<span>⚡ {speed:.2f} img/s</span>")
    if eta:
        metrics.append(f"<span>⏳ ETA {format_seconds(eta)}</span>")
    if elapsed:
        metrics.append(f"<span>🕒 {format_seconds(elapsed)} elapsed</span>")

    width = max(0.0, min(100.0, float(fraction) * 100.0))
    bar = f"<div class='uipp-bar'><div style='width:{width:.1f}%'></div></div>" if total else ""
    body = f"<div style='opacity:.9'>{html.escape(detail)}</div>" if detail else ""
    metrics_html = f"<div class='uipp-metrics'>{''.join(metrics)}</div>" if metrics else ""
    return (
        f"<div class='uipp-status {state}'>"
        f"<div class='uipp-head'>{html.escape(title)}</div>{body}{metrics_html}{bar}</div>"
    )


def idle_status(message: str = "Ready.") -> str:
    return status_card("", message)


def format_seconds(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.0f}s"
    return time.strftime("%H:%M:%S", time.gmtime(seconds))


def format_errors(errors: Iterable[str] | None) -> str:
    items = [str(e) for e in (errors or [])]
    if not items:
        return ""
    head = f"{len(items)} problem(s):\n"
    return head + "\n".join(f"  • {item}" for item in items)


def summarize_result(result: dict[str, Any]) -> str:
    """One-line summary for the log textbox."""

    if not result:
        return "No result."
    if result.get("cancelled"):
        return "Stopped by user."
    if not result.get("ok"):
        return f"Error: {result.get('error', 'unknown error')}"
    return str(result.get("message") or "Done.")


def supported_extensions_text(include_exotic: bool = False) -> str:
    return ", ".join(image_extensions(include_exotic))
