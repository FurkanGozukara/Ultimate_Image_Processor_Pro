"""Image discovery, decoding and saving helpers (torch-free)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageOps

from .constants import ALL_IMG_FORMATS, IMG_FORMATS, RESAMPLE_CHOICES

# Users routinely batch-process 8K photos; the decompression-bomb guard would
# otherwise refuse them outright.
Image.MAX_IMAGE_PIXELS = None

_RESAMPLE = {
    "lanczos": Image.LANCZOS,
    "bicubic": Image.BICUBIC,
    "bilinear": Image.BILINEAR,
    "nearest": Image.NEAREST,
    "box": Image.BOX,
    "hamming": Image.HAMMING,
}


def resample_filter(name: str | None):
    """Map a UI resampling name to a Pillow filter (default: LANCZOS)."""

    return _RESAMPLE.get(str(name or "lanczos").lower(), Image.LANCZOS)


def resample_choices() -> list[str]:
    return list(RESAMPLE_CHOICES)


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def image_extensions(include_exotic: bool = False) -> tuple[str, ...]:
    return ALL_IMG_FORMATS if include_exotic else IMG_FORMATS


def list_images(
    folder: str | os.PathLike[str],
    *,
    recursive: bool = False,
    include_exotic: bool = False,
    sort: bool = True,
) -> list[str]:
    """Return absolute paths of image files in ``folder``."""

    root = Path(folder).expanduser()
    if not root.is_dir():
        return []
    extensions = image_extensions(include_exotic)
    found: list[str] = []
    if recursive:
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in filenames:
                if name.lower().endswith(extensions):
                    found.append(str(Path(dirpath) / name))
    else:
        for entry in os.scandir(root):
            if entry.is_file() and entry.name.lower().endswith(extensions):
                found.append(entry.path)
    if sort:
        found.sort(key=lambda p: os.path.basename(p).casefold())
    return found


def unique_path(path: str | os.PathLike[str]) -> Path:
    """Return ``path`` or ``path (2)`` / ``path (3)`` ... if it already exists."""

    target = Path(path)
    if not target.exists():
        return target
    stem, suffix, parent = target.stem, target.suffix, target.parent
    for index in range(2, 10_000):
        candidate = parent / f"{stem} ({index}){suffix}"
        if not candidate.exists():
            return candidate
    return parent / f"{stem}_{os.getpid()}{suffix}"


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #
def open_image(path: str | os.PathLike[str], *, apply_exif: bool = True) -> Image.Image:
    """Open an image as RGB, honouring the EXIF orientation tag.

    Pillow's ``exif_transpose`` is used instead of a hand-rolled orientation
    table: it covers all eight orientations and, unlike the previous
    implementation, never resizes the image to swap width/height (which
    resampled - and therefore degraded - every rotated photo).
    """

    with Image.open(path) as handle:
        handle.load()
        image = handle
        if apply_exif:
            try:
                image = ImageOps.exif_transpose(image)
            except Exception:
                pass
        return to_rgb(image)


def read_rgb_array(path: str | os.PathLike[str], *, apply_exif: bool = True) -> np.ndarray:
    """Decode an image to a **writable** ``uint8`` RGB ndarray.

    ``np.asarray`` on a Pillow image returns a read-only view; handing that to
    ``torch.from_numpy`` (which SAM 2.1's predictor does internally) triggers a
    "given NumPy array is not writable" warning and undefined behaviour if
    anything downstream writes to it.  One copy here removes both.
    """

    return np.array(open_image(path, apply_exif=apply_exif), dtype=np.uint8, copy=True)


def to_rgb(image: Image.Image) -> Image.Image:
    """Convert any Pillow mode to RGB, flattening transparency onto white."""

    if image.mode == "RGB":
        return image
    if image.mode in {"RGBA", "LA", "PA"} or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[-1])
        return background
    if image.mode in {"I;16", "I", "F"}:
        array = np.asarray(image, dtype=np.float32)
        peak = float(array.max()) if array.size else 1.0
        if peak > 0:
            array = array / peak * 255.0
        return Image.fromarray(array.astype(np.uint8)).convert("RGB")
    return image.convert("RGB")


def convert_image_for_jpeg(image: Image.Image) -> Image.Image:
    """Backwards-compatible alias of :func:`to_rgb`."""

    return to_rgb(image)


# --------------------------------------------------------------------------- #
# Saving
# --------------------------------------------------------------------------- #
def save_image(
    image: Image.Image,
    path: str | os.PathLike[str],
    *,
    save_as_png: bool = True,
    jpeg_quality: int = 95,
    png_compress_level: int = 4,
    webp_quality: int = 95,
) -> str:
    """Save ``image`` using the format implied by the file suffix."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix.lower()
    if suffix in {".jpg", ".jpeg"} or (not suffix and not save_as_png):
        to_rgb(image).save(
            target, format="JPEG", quality=int(jpeg_quality), subsampling=0, optimize=True
        )
    elif suffix == ".webp":
        image.save(target, format="WEBP", quality=int(webp_quality), method=4)
    else:
        image.save(target, format="PNG", compress_level=int(png_compress_level))
    return str(target)


def output_path_for(
    source: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    save_as_png: bool,
    suffix: str = "",
) -> Path:
    """Build ``<output_dir>/<stem><suffix>.<png|jpg>`` for a source image."""

    stem = Path(source).stem
    extension = ".png" if save_as_png else ".jpg"
    return Path(output_dir) / f"{stem}{suffix}{extension}"


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def parse_resolutions(text: str | Sequence[str] | None) -> list[tuple[int, int]]:
    """Parse ``"1024x1024, 1280x720"`` into ``[(1024,1024), (1280,720)]``.

    Raises:
        ValueError: when no valid ``WxH`` pair can be parsed.
    """

    if text is None:
        raise ValueError("No resolutions given.")
    if isinstance(text, (list, tuple)):
        chunks: Iterable[str] = [str(item) for item in text]
    else:
        chunks = str(text).replace(";", ",").replace("\n", ",").split(",")

    resolutions: list[tuple[int, int]] = []
    bad: list[str] = []
    for chunk in chunks:
        cleaned = str(chunk).strip().lower().replace(" ", "")
        if not cleaned:
            continue
        if isinstance(chunk, (list, tuple)) and len(chunk) == 2:
            resolutions.append((int(chunk[0]), int(chunk[1])))
            continue
        parts = cleaned.replace("*", "x").replace("×", "x").split("x")
        if len(parts) != 2:
            bad.append(chunk.strip())
            continue
        try:
            width, height = int(parts[0]), int(parts[1])
        except ValueError:
            bad.append(chunk.strip())
            continue
        if width <= 0 or height <= 0:
            bad.append(chunk.strip())
            continue
        if (width, height) not in resolutions:
            resolutions.append((width, height))
    if not resolutions:
        raise ValueError(
            f"No valid WxH resolution found in {text!r}. Use e.g. '1024x1024,1280x720'."
        )
    if bad:
        raise ValueError(f"Could not parse resolution(s): {', '.join(bad)}")
    return resolutions


def clamp_box(box: Sequence[float], width: int, height: int) -> list[int] | None:
    """Clamp ``[x1,y1,x2,y2]`` into the image, returning None when degenerate."""

    x1 = max(0, int(round(float(box[0]))))
    y1 = max(0, int(round(float(box[1]))))
    x2 = min(int(width), int(round(float(box[2]))))
    y2 = min(int(height), int(round(float(box[3]))))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def mask_bbox(mask: np.ndarray) -> list[int] | None:
    """Tight ``[x1,y1,x2,y2]`` around the True pixels of a boolean mask.

    Uses row/column reductions instead of materialising a coordinate list, which
    is what the previous implementation did (one Python tuple per mask pixel -
    tens of millions of allocations for a single 4K photo).
    """

    if mask is None or mask.size == 0:
        return None
    binary = mask.astype(bool, copy=False)
    rows = np.any(binary, axis=1)
    cols = np.any(binary, axis=0)
    if not rows.any() or not cols.any():
        return None
    y_indices = np.flatnonzero(rows)
    x_indices = np.flatnonzero(cols)
    return [
        int(x_indices[0]),
        int(y_indices[0]),
        int(x_indices[-1]) + 1,
        int(y_indices[-1]) + 1,
    ]
