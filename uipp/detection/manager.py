"""One detection API in front of SAM 3.1, SAM 2.1 + GroundingDINO and YOLO.

Jobs never import a backend directly: they build a :class:`DetectorConfig` from
the user's Gradio inputs and call :meth:`DetectorBundle.detect`.  That is what
keeps "no hard-coded parameters" true - every threshold on this dataclass comes
from a visible control.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

import numpy as np

from ..constants import (
    BACKEND_SAM2,
    BACKEND_SAM3,
    DETECTION_YOLO,
    FACE_MODEL_CHOICE,
    GDINO_DEFAULT_BOX_THRESHOLD,
    GDINO_DEFAULT_TEXT_THRESHOLD,
    SAM3_DEFAULT_CONFIDENCE,
    SAM3_RESOLUTION,
    YOLO_MASK_SAM,
)
from ..runtime import PerfSettings, apply_perf_settings, resolve_device, set_current_device
from .types import Detection


@dataclass
class DetectorConfig:
    """Everything a job needs to build and run a detector."""

    method: str = BACKEND_SAM3
    device: str = "cuda:0"
    perf: PerfSettings = field(default_factory=PerfSettings)

    # SAM 3.1
    sam3_confidence: float = SAM3_DEFAULT_CONFIDENCE
    sam3_max_detections: int = 0
    sam3_resolution: int = SAM3_RESOLUTION
    sam3_checkpoint: Optional[str] = None

    # SAM 2.1 + GroundingDINO
    box_threshold: float = GDINO_DEFAULT_BOX_THRESHOLD
    text_threshold: float = GDINO_DEFAULT_TEXT_THRESHOLD

    # YOLO
    selected_class: Any = "person"  # one class name, or a list of them
    yolo_confidence: float = 0.25
    yolo_iou: float = 0.7
    yolo_imgsz: int = 640
    yolo_max_detections: int = 300
    # Empty means "boxes only" - the cropping tabs never want synthetic masks.
    yolo_mask_mode: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = {
            key: getattr(self, key)
            for key in self.__dataclass_fields__  # type: ignore[attr-defined]
            if key != "perf"
        }
        payload["perf"] = self.perf.to_dict()
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "DetectorConfig":
        payload = dict(payload or {})
        perf = PerfSettings.from_dict(payload.pop("perf", None))
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs = {k: v for k, v in payload.items() if k in known}
        config = cls(**kwargs)  # type: ignore[arg-type]
        config.perf = perf
        return config


def resolve_detection_method(method: str | None, text_prompt: str | None) -> str:
    """Normalise the UI selection into a method the workers understand.

    Text-prompted methods fall back to YOLO when no prompt was typed, which keeps
    the old "leave the prompt empty to use YOLO" behaviour working.
    """

    if not method:
        return BACKEND_SAM3 if (text_prompt or "").strip() else DETECTION_YOLO
    if method != DETECTION_YOLO and not str(text_prompt or "").strip():
        return DETECTION_YOLO
    return method


class DetectorBundle:
    """A loaded backend plus the settings it was built with."""

    def __init__(self, config: DetectorConfig, backend: Any):
        self.config = config
        self.backend = backend

    @property
    def method(self) -> str:
        return self.config.method

    def detect(
        self,
        image_rgb: np.ndarray,
        prompt: Optional[str] = None,
        *,
        need_masks: bool = True,
        yolo_classes: Any = None,
    ) -> List[Detection]:
        """Detect with the loaded backend.

        ``prompt`` is the text prompt for the two SAM backends and is ignored by
        YOLO, which works from the class selection instead. ``yolo_classes``
        overrides that selection for a single call - the segmentation jobs use
        it for the negative pass.
        """

        config = self.config
        if config.method == BACKEND_SAM3:
            return self.backend.predict(
                image_rgb,
                prompt or "",
                confidence_threshold=float(config.sam3_confidence),
                max_detections=int(config.sam3_max_detections or 0),
                need_masks=need_masks,
            )
        if config.method == BACKEND_SAM2:
            return self.backend.detect(
                image_rgb,
                prompt or "",
                box_threshold=float(config.box_threshold),
                text_threshold=float(config.text_threshold),
                need_masks=need_masks,
            )
        return self.backend.detect(
            image_rgb,
            selected_class=config.selected_class if yolo_classes is None else yolo_classes,
            confidence=float(config.yolo_confidence),
            iou=float(config.yolo_iou),
            max_detections=int(config.yolo_max_detections),
            imgsz=int(config.yolo_imgsz),
            need_masks=need_masks,
        )

    def unload(self) -> None:
        try:
            self.backend.unload()
        except Exception:
            pass


def _effective_method(method: str) -> str:
    """The backend :func:`load_detector` will actually build for ``method``.

    Anything that is not one of the two SAM backends falls through to YOLO, so
    the eviction below has to resolve the same way the dispatch does.
    """

    return method if method in (BACKEND_SAM3, BACKEND_SAM2) else DETECTION_YOLO


def release_unused_backends(config: DetectorConfig, *, log=None) -> list[str]:
    """Unload every backend ``config`` does not need.  Returns what was released.

    Called before the requested backend is built, not after, so a switch never
    holds the outgoing and the incoming model on the card at the same time.
    """

    from ..jobs import other_jobs_running
    from . import sam2_gdino, sam3, yolo

    if other_jobs_running():
        # Another job in this process is using a model right now.  Both stay
        # loaded until the next switch happens on a quiet process.
        if log:
            log("[models] another job is running; keeping its model loaded")
        return []

    method = _effective_method(config.method)
    # YOLO is the only backend that keeps a second model around: SAM 2.1 alone,
    # used to turn its boxes into masks when the user asked for that mask source.
    need_refiner = method == DETECTION_YOLO and str(config.yolo_mask_mode) == YOLO_MASK_SAM

    released: list[str] = []
    if method != BACKEND_SAM3:
        released += sam3.release_predictors(log=log)
    if method != BACKEND_SAM2:
        released += sam2_gdino.release_detectors(log=log)
    if method != DETECTION_YOLO:
        released += yolo.release_detectors(log=log)
    if not need_refiner:
        released += sam2_gdino.release_refiners(log=log)
    return released


def load_detector(config: DetectorConfig, *, log=None) -> DetectorBundle:
    """Load whichever backend ``config`` asks for, applying perf switches first."""

    device = resolve_device(config.device)
    config.device = device
    set_current_device(device)
    apply_perf_settings(config.perf, device)
    release_unused_backends(config, log=log)

    if config.method == BACKEND_SAM3:
        from .sam3 import Sam3Options, build_sam3_predictor

        perf = config.perf
        options = Sam3Options(
            device=device,
            dtype=perf.torch_dtype_name,
            resolution=int(config.sam3_resolution or SAM3_RESOLUTION),
            direct_gpu_load=bool(perf.direct_gpu_load),
            channels_last=bool(perf.channels_last),
            compile_backbone=bool(perf.torch_compile and perf.compile_target_backbone),
            compile_mode=perf.compile_mode,
            chunked_masks=bool(perf.chunked_mask_upsample),
            mask_chunk=int(perf.mask_chunk_size),
            autocast=bool(perf.autocast),
            attention_backend=perf.attention_backend,
            **({"checkpoint": config.sam3_checkpoint} if config.sam3_checkpoint else {}),
        )
        return DetectorBundle(config, build_sam3_predictor(options, log=log))

    if config.method == BACKEND_SAM2:
        from .sam2_gdino import Sam2Options, build_sam2_gdino

        perf = config.perf
        options = Sam2Options(
            device=device,
            dtype=perf.torch_dtype_name,
            autocast=bool(perf.autocast),
            attention_backend=perf.attention_backend,
            compile_image_encoder=bool(perf.torch_compile and perf.compile_target_backbone),
            compile_mode=perf.compile_mode,
        )
        return DetectorBundle(config, build_sam2_gdino(options, log=log))

    from .yolo import YoloOptions, build_yolo, weights_for_class

    options = YoloOptions(
        device=device,
        weights=weights_for_class(config.selected_class),
        half=config.perf.torch_dtype_name != "float32",
        confidence=float(config.yolo_confidence),
        iou=float(config.yolo_iou),
        max_detections=int(config.yolo_max_detections),
        imgsz=int(config.yolo_imgsz),
    )
    detector = build_yolo(options, log=log)
    # Detectors are cached and shared, so both switches are set on every load.
    detector.refiner = _yolo_refiner(config, device, log=log)
    detector.fill_boxes = bool(str(config.yolo_mask_mode or ""))
    return DetectorBundle(config, detector)


def _yolo_refiner(config: DetectorConfig, device: str, *, log=None):
    """SAM 2.1 mask refinement for YOLO boxes, when the user asked for it.

    Detectors stay usable if SAM 2.1 is missing: the caller then falls back to
    filled boxes rather than failing the whole run.
    """

    if str(config.yolo_mask_mode) != YOLO_MASK_SAM:
        return None
    from .sam2_gdino import Sam2Options, build_sam2_refiner

    perf = config.perf
    options = Sam2Options(
        device=device,
        dtype=perf.torch_dtype_name,
        autocast=bool(perf.autocast),
        attention_backend=perf.attention_backend,
    )
    try:
        return build_sam2_refiner(options, log=log)
    except Exception as exc:  # missing package or checkpoint
        if log:
            log(f"[YOLO] SAM 2.1 refinement unavailable ({exc}); using filled boxes instead")
        return None


def unload_all(*, log=None) -> list[str]:
    """Drop every cached backend and free the RAM and VRAM it held."""

    from . import sam2_gdino, sam3, yolo

    released: list[str] = []
    for release in (
        sam3.release_predictors,
        sam2_gdino.release_detectors,
        sam2_gdino.release_refiners,
        yolo.release_detectors,
    ):
        try:
            released += release(log=log)
        except Exception:
            pass
    from ..runtime import clear_cublas_workspaces, release_memory

    # This is the explicit "give me the memory back" path, so it also drops the
    # scratch buffers a model switch would sensibly leave in place.
    clear_cublas_workspaces()
    release_memory()
    return released
