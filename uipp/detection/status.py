"""Which backends can run right now - answered without importing torch.

Availability is decided from file existence plus ``importlib.util.find_spec``,
which resolves a module without executing it.  That is what lets the Gradio
process render an accurate backend banner while still holding zero VRAM.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from ..constants import BACKEND_SAM2, BACKEND_SAM3, DETECTION_YOLO
from ..paths import (
    GROUNDING_DINO_CHECKPOINT,
    GROUNDING_DINO_CONFIG,
    SAM2_CHECKPOINT,
    SAM2_MODEL_CONFIG,
    SAM3_BPE_PATH,
    SAM3_CHECKPOINT,
    YOLO_FACE_MODEL,
    YOLO_GENERAL_MODEL,
)
from ..runtime import module_available


def _missing(label: str, path: Path) -> Optional[str]:
    return None if Path(path).exists() else f"{label} missing at {path}"


def sam3_status() -> Optional[str]:
    """Reason SAM 3.1 cannot run, or None when it is ready."""

    problems = [
        p
        for p in (
            _missing("SAM 3.1 checkpoint", SAM3_CHECKPOINT),
            _missing("SAM 3.1 tokenizer vocabulary", SAM3_BPE_PATH),
        )
        if p
    ]
    for module in ("torch", "safetensors", "torchvision", "sam3"):
        if not module_available(module):
            problems.append(f"{module} is not importable")
    return "; ".join(problems) if problems else None


def sam2_status() -> Optional[str]:
    """Reason the legacy SAM 2.1 + GroundingDINO stack cannot run."""

    problems: list[str] = []
    for module, label in (("sam2", "sam2 package"), ("GroundingDINO", "GroundingDINO package")):
        if not module_available(module):
            problems.append(f"{label} is not importable")
    for label, path in (
        ("SAM 2.1 checkpoint", SAM2_CHECKPOINT),
        ("SAM 2.1 config", SAM2_MODEL_CONFIG),
        ("GroundingDINO config", GROUNDING_DINO_CONFIG),
        ("GroundingDINO checkpoint", GROUNDING_DINO_CHECKPOINT),
    ):
        problem = _missing(label, path)
        if problem:
            problems.append(problem)
    return "; ".join(problems) if problems else None


def sam2_refine_status() -> Optional[str]:
    """Reason SAM 2.1 cannot refine boxes into masks (GroundingDINO not needed)."""

    problems: list[str] = []
    if not module_available("sam2"):
        problems.append("sam2 package is not importable")
    for label, path in (
        ("SAM 2.1 checkpoint", SAM2_CHECKPOINT),
        ("SAM 2.1 config", SAM2_MODEL_CONFIG),
    ):
        problem = _missing(label, path)
        if problem:
            problems.append(problem)
    return "; ".join(problems) if problems else None


def yolo_status() -> Optional[str]:
    """Reason the YOLO detectors cannot run."""

    problems: list[str] = []
    if not module_available("ultralytics"):
        problems.append("ultralytics is not importable")
    if not Path(YOLO_GENERAL_MODEL).exists() and not Path(YOLO_FACE_MODEL).exists():
        problems.append(f"no YOLO weights found in {Path(YOLO_GENERAL_MODEL).parent}")
    return "; ".join(problems) if problems else None


def available_detection_methods() -> list[str]:
    """Detection methods offered by the Image Cropper / Extract Faces tabs."""

    methods: list[str] = []
    if sam3_status() is None:
        methods.append(BACKEND_SAM3)
    if yolo_status() is None:
        methods.append(DETECTION_YOLO)
    if sam2_status() is None:
        methods.append(BACKEND_SAM2)
    return methods or [DETECTION_YOLO]


def default_detection_method() -> str:
    methods = available_detection_methods()
    return BACKEND_SAM3 if BACKEND_SAM3 in methods else methods[0]


def available_segmentation_backends() -> list[str]:
    """Backends offered by the Segmentation tab (SAM 3.1 first).

    YOLO is included even though its weights are detectors: the tab turns its
    boxes into masks, either through SAM 2.1 or by filling them in.
    """

    backends: list[str] = []
    if sam3_status() is None:
        backends.append(BACKEND_SAM3)
    if sam2_status() is None:
        backends.append(BACKEND_SAM2)
    if yolo_status() is None:
        backends.append(DETECTION_YOLO)
    return backends or [BACKEND_SAM3]


def default_segmentation_backend() -> str:
    return available_segmentation_backends()[0]


_HINTS = {
    BACKEND_SAM3: (
        "One model detects <i>and</i> segments any concept you can name "
        "(&ldquo;red car. left eye.&rdquo;). Best quality, open vocabulary."
    ),
    DETECTION_YOLO: (
        "Fixed 80-class COCO detector plus a dedicated face model. "
        "Fastest option, no text prompt."
    ),
    BACKEND_SAM2: (
        "Legacy two-stage pipeline: GroundingDINO finds boxes, SAM 2.1 turns "
        "them into masks. Kept for reproducing older results."
    ),
}

# Same facts, trimmed to one line so the banner can sit beside the backend radio.
_COMPACT_HINTS = {
    BACKEND_SAM3: "detects <i>and</i> segments any concept you name, open vocabulary",
    DETECTION_YOLO: "fixed 80-class COCO plus a face model, fastest, no prompt",
    BACKEND_SAM2: "GroundingDINO boxes &rarr; SAM 2.1 masks, for reproducing older results",
}


def _row(name: str, problem: Optional[str], hint: str, compact: bool = False) -> str:
    if problem is None:
        state = "<span style='color:#16a34a;font-weight:600'>ready</span>"
        detail = hint
    else:
        state = "<span style='color:#dc2626;font-weight:600'>unavailable</span>"
        detail = problem
    if compact:
        return (
            f"<li style='margin:0'><b>{name}</b> &mdash; {state} "
            f"<span style='opacity:.72'>&middot; {detail}</span></li>"
        )
    return (
        f"<li><b>{name}</b> &mdash; {state}"
        f"<br><small style='opacity:.75'>{detail}</small></li>"
    )


def backend_status_html(include_yolo: bool = True, compact: bool = False) -> str:
    """Backend banner used by the sidebar of both apps.

    With ``compact`` the hint folds onto the backend's own line and the type
    shrinks, so the banner fits next to the backend radio instead of under it.
    """

    # Same order as the backend radio, so the two read as one control.
    hints = _COMPACT_HINTS if compact else _HINTS
    rows = [
        _row(BACKEND_SAM3, sam3_status(), hints[BACKEND_SAM3], compact),
        _row(BACKEND_SAM2, sam2_status(), hints[BACKEND_SAM2], compact),
    ]
    if include_yolo:
        rows.append(_row(DETECTION_YOLO, yolo_status(), hints[DETECTION_YOLO], compact))
    if compact:
        return (
            "<div style='font-size:0.8em;line-height:1.35'>"
            "<ul style='margin:0;padding-left:0.95em'>" + "".join(rows) + "</ul></div>"
        )
    return (
        "<div style='font-size:0.92em'><ul style='margin:0;padding-left:1.1em'>"
        + "".join(rows)
        + "</ul></div>"
    )
