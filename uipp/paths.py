"""Filesystem layout for the application.

Every path is derived from the repository root so the app behaves identically
on Windows and Linux and can be started from any working directory.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

# uipp/paths.py -> uipp/ -> repository root
REPO_DIR: Path = Path(__file__).resolve().parents[1]


def _env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name, "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return default


REPO_ROOT: Path = _env_path("UIPP_PROJECT_ROOT", REPO_DIR)

MODELS_DIR: Path = _env_path("UIPP_MODELS_DIR", REPO_ROOT / "models")
OUTPUTS_DIR: Path = _env_path("UIPP_OUTPUTS_DIR", REPO_ROOT / "outputs")
MASKS_DIR: Path = _env_path("UIPP_MASKS_DIR", REPO_ROOT / "generated_masks")
NEGATIVE_MASKS_DIR: Path = _env_path(
    "UIPP_NEGATIVE_MASKS_DIR", REPO_ROOT / "generated_negative_masks"
)
PRESETS_DIR: Path = _env_path("UIPP_PRESETS_DIR", REPO_ROOT / "user_presets")
CACHE_DIR: Path = _env_path("UIPP_CACHE_DIR", REPO_ROOT / ".cache" / "uipp")
REPORTS_DIR: Path = _env_path("UIPP_REPORTS_DIR", REPO_ROOT / "reports")

# --- Static files shipped with the code -------------------------------------
# Not env-overridable: these travel with the repository, not with the user's data.
ASSETS_DIR: Path = REPO_DIR / "assets"
FAVICON_PATH: Path = ASSETS_DIR / "favicon.svg"

# --- Model files shipped in models/ -----------------------------------------
SAM3_MODEL_DIR: Path = MODELS_DIR / "SAM_3_1_BF16"
SAM3_CHECKPOINT: Path = SAM3_MODEL_DIR / "sam3.1_multiplex_bf16.safetensors"
SAM3_CHECKPOINT_FP32: Path = SAM3_MODEL_DIR / "sam3.1_multiplex.pt"
SAM3_BPE_PATH: Path = REPO_DIR / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"

SAM2_CHECKPOINT: Path = MODELS_DIR / "sam2.1_hiera_large.pt"
SAM2_MODEL_CONFIG: Path = MODELS_DIR / "sam2.1_hiera_l.yaml"

GROUNDING_DINO_CONFIG: Path = MODELS_DIR / "GroundingDINO_SwinT_OGC.py"
GROUNDING_DINO_CHECKPOINT: Path = MODELS_DIR / "groundingdino_swint_ogc.pth"

YOLO_GENERAL_MODEL: Path = MODELS_DIR / "yolo26x.pt"
YOLO_FACE_MODEL: Path = MODELS_DIR / "yolov12l-face.pt"


def normalize_user_path(raw: str | os.PathLike[str] | None) -> str:
    """Clean up a path a user typed, pasted or dropped into a textbox.

    Handles the shapes people actually produce on both platforms:

    * ``"C:\\photos\\in"`` / ``'…'`` - quotes from Explorer's "Copy as path",
      from drag-and-drop, or from a shell,
    * ``& "C:\\photos"`` - PowerShell's copy-as-path prefix,
    * ``file:///home/me/pics`` - a URI dropped from a file manager,
    * ``~/pics`` and ``%USERPROFILE%\\pics`` / ``$HOME/pics`` - shell shorthand,
    * mixed or duplicated separators and a stray trailing separator,
    * a Windows-style path pasted on Linux (and vice versa) when the literal
      string does not exist but the slash-swapped version does.

    Returns "" for empty input.  The result is *not* required to exist - callers
    still validate - so this never raises.
    """

    text = str(raw or "").strip()
    if not text:
        return ""

    # PowerShell "Copy as path" produces:  & "C:\path\to"
    if text.startswith("&"):
        text = text[1:].strip()
    # Strip matched surrounding quotes (possibly repeated).
    for _ in range(3):
        if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
            text = text[1:-1].strip()
        else:
            break

    if text.lower().startswith("file://"):
        from urllib.parse import unquote, urlparse

        parsed = urlparse(text)
        path = unquote(parsed.path)
        if os.name == "nt":
            # file:///C:/x -> /C:/x   and   file://server/share -> //server/share
            if re.match(r"^/[A-Za-z]:", path):
                path = path[1:]
            elif parsed.netloc:
                path = f"//{parsed.netloc}{path}"
        text = path

    text = os.path.expandvars(text)
    if text.startswith("~"):
        text = os.path.expanduser(text)

    if os.name == "nt":
        text = text.replace("/", "\\")
    elif "\\" in text and not os.path.exists(text):
        # A Windows-style path pasted on Linux: try the POSIX spelling.
        swapped = text.replace("\\", "/")
        if os.path.exists(swapped):
            text = swapped

    # Collapse duplicate separators without destroying a UNC prefix.
    unc = os.name == "nt" and text.startswith("\\\\")
    try:
        cleaned = os.path.normpath(text)
    except (TypeError, ValueError):
        cleaned = text
    if unc and not cleaned.startswith("\\\\"):
        cleaned = "\\\\" + cleaned.lstrip("\\")

    # normpath already removes a trailing separator except for a bare root.
    return cleaned


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    """Create ``path`` (and parents) and return it as a :class:`Path`."""

    target = Path(path).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    return target


def repo_relative(path: str | os.PathLike[str]) -> str:
    """Return ``path`` relative to the repo root when possible, else absolute."""

    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except (ValueError, OSError):
        return str(path)
