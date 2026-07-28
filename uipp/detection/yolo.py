"""YOLO detection backend (COCO classes + dedicated face model).

Improvements over the previous inline implementation:

* the confidence / IoU / max-detections thresholds are real user inputs instead
  of ultralytics defaults baked into the call,
* a detection is chosen by score (or area) rather than by list position - the
  old code took ``detections[0]``, which is arbitrary,
* models are cached per (weights, device, precision) instead of being rebuilt
  for every image,
* half precision and a fused graph are optional switches,
* several classes can be requested at once, and detections can carry masks so
  the Segmentation tab can use YOLO like any other backend.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from typing import Any, Iterable, List, Optional, Sequence

import numpy as np

from ..constants import FACE_MODEL_CHOICE
from ..paths import YOLO_FACE_MODEL, YOLO_GENERAL_MODEL
from ..runtime import get_torch
from .types import Detection

_BUILD_LOCK = threading.Lock()
_CACHE: dict[tuple, "YoloDetector"] = {}

# Class names are joined with commas, never periods: the face entry is a file
# name (``yolov12l-face.pt``) and would be split in half by a period.
_CLASS_SEPARATORS = (",", ";", "\n", "\r", "\t")


def parse_classes(value: Any) -> List[str]:
    """Normalise a class selection (list, or ``"person, car"``) to a list."""

    if value is None:
        return []
    if isinstance(value, (list, tuple, set, frozenset)):
        items: Iterable[Any] = list(value)
    else:
        text = str(value)
        for separator in _CLASS_SEPARATORS:
            text = text.replace(separator, ",")
        items = text.split(",")

    classes: List[str] = []
    seen: set[str] = set()
    for item in items:
        name = str(item).strip()
        if not name or name.casefold() in seen:
            continue
        seen.add(name.casefold())
        classes.append(name)
    return classes


def format_classes(value: Any) -> str:
    """Human-readable form of a class selection, used in titles and filenames."""

    return ", ".join(parse_classes(value))


@dataclass(frozen=True)
class YoloOptions:
    device: str = "cuda:0"
    weights: str = str(YOLO_GENERAL_MODEL)
    half: bool = True
    confidence: float = 0.25
    iou: float = 0.7
    max_detections: int = 300
    imgsz: int = 640

    def cache_key(self) -> tuple:
        return (self.device, self.weights, self.half)


def weights_for_class(selected_class: Any = None) -> str:
    """Face entry in the class dropdown swaps in the dedicated face detector."""

    if FACE_MODEL_CHOICE in parse_classes(selected_class):
        return str(YOLO_FACE_MODEL)
    return str(YOLO_GENERAL_MODEL)


class YoloDetector:
    """Thin wrapper that returns backend-neutral :class:`Detection` records."""

    def __init__(self, model, options: YoloOptions):
        self.model = model
        self.options = options
        self.names = dict(getattr(model, "names", {}) or {})
        # Both are set by the manager from the user's mask-source choice. The
        # default is "boxes only": tabs that just crop must not pay for masks,
        # and their annotated previews would otherwise gain tinted rectangles.
        self.refiner: Any = None
        self.fill_boxes: bool = False

    def detect(
        self,
        image_rgb: np.ndarray,
        *,
        selected_class: Any = None,
        confidence: Optional[float] = None,
        iou: Optional[float] = None,
        max_detections: Optional[int] = None,
        imgsz: Optional[int] = None,
        need_masks: bool = False,
    ) -> List[Detection]:
        """Detect objects, optionally filtered to the requested class names."""

        options = self.options
        image = np.asarray(image_rgb, dtype=np.uint8)
        results = self.model.predict(
            source=image,
            device=options.device,
            half=bool(options.half) and str(options.device).startswith("cuda"),
            conf=float(options.confidence if confidence is None else confidence),
            iou=float(options.iou if iou is None else iou),
            max_det=int(options.max_detections if max_detections is None else max_detections),
            imgsz=int(options.imgsz if imgsz is None else imgsz),
            verbose=False,
        )
        if not results:
            return []
        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        wanted = parse_classes(selected_class)
        face_model = str(options.weights).endswith(str(YOLO_FACE_MODEL).split("/")[-1]) or (
            FACE_MODEL_CHOICE in wanted
        )

        detections: List[Detection] = []
        for index, box in enumerate(boxes):
            class_index = int(box.cls)
            label = str(self.names.get(class_index, class_index))
            score = float(box.conf)
            xyxy = [float(v) for v in box.xyxy[0].tolist()]
            detections.append(
                Detection.from_xyxy(
                    score, label, xyxy, None, class_index=class_index, box_index=index
                )
            )

        detections = _filter_classes(detections, wanted, face_model=face_model)
        detections.sort(key=lambda d: d.score, reverse=True)
        if need_masks and detections:
            self._attach_masks(image, detections, results[0])
        return detections

    # -- masks -------------------------------------------------------------
    def _attach_masks(self, image_rgb: np.ndarray, detections: List[Detection], result) -> None:
        """Give the detections masks, from the best source available.

        SAM 2.1 wins when the user asked for it, then a YOLO ``-seg`` model's
        own polygons, then the filled box.
        """

        shape = (int(image_rgb.shape[0]), int(image_rgb.shape[1]))
        if self.refiner is not None:
            try:
                self.refiner.attach(image_rgb, detections)
                return
            except Exception:
                # A refinement failure must not lose the detections themselves.
                pass
        _attach_polygon_masks(detections, result, shape)
        if self.fill_boxes:
            _attach_box_masks(detections, shape)

    def plot(self, image_rgb: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """Render boxes/labels for the "save detected images" option."""

        from .annotate import annotate_detections

        return annotate_detections(image_rgb, detections)

    def unload(self) -> None:
        from ..runtime import release_memory

        _drop_from_cache(self)
        self.model = None
        # The refiner is owned by the SAM 2.1 module's own cache; dropping this
        # reference is enough here, and that cache decides when to unload it.
        self.refiner = None
        release_memory()


def _filter_classes(
    detections: List[Detection], wanted: Sequence[str], *, face_model: bool
) -> List[Detection]:
    """Keep the requested classes: exact names first, substrings as a fallback."""

    names = {name.casefold() for name in wanted if name != FACE_MODEL_CHOICE}
    if not names or face_model:
        return detections
    exact = [d for d in detections if d.label.casefold() in names]
    if exact:
        return exact
    return [d for d in detections if any(name in d.label.casefold() for name in names)]


def _attach_polygon_masks(
    detections: List[Detection], result, shape: tuple[int, int]
) -> bool:
    """Fill in masks from a YOLO ``-seg`` result. False when it has none."""

    masks = getattr(result, "masks", None)
    polygons = list(getattr(masks, "xy", None) or []) if masks is not None else []
    if not polygons:
        return False

    import cv2

    filled = 0
    for detection in detections:
        index = detection.meta.get("box_index")
        if index is None or index >= len(polygons):
            continue
        polygon = np.asarray(polygons[index], dtype=np.int32)
        if polygon.ndim != 2 or len(polygon) < 3:
            continue
        canvas = np.zeros(shape, dtype=np.uint8)
        cv2.fillPoly(canvas, [polygon.reshape(-1, 1, 2)], 1)
        detection.mask = canvas.astype(bool)
        detection.meta["mask_source"] = "yolo-seg"
        filled += 1
    return bool(filled)


def _attach_box_masks(detections: List[Detection], shape: tuple[int, int]) -> None:
    """Last resort: the detection box, filled in."""

    height, width = shape
    for detection in detections:
        if detection.mask is not None:
            continue
        box = detection.box
        x1 = max(0, min(int(box.xmin), width))
        y1 = max(0, min(int(box.ymin), height))
        x2 = max(x1, min(int(box.xmax), width))
        y2 = max(y1, min(int(box.ymax), height))
        canvas = np.zeros(shape, dtype=bool)
        canvas[y1:y2, x1:x2] = True
        detection.mask = canvas
        detection.meta["mask_source"] = "box"


def build_yolo(
    options: YoloOptions | None = None,
    *,
    device: str = "cuda:0",
    selected_class: Any = None,
    cache: bool = True,
    log=None,
    **overrides: Any,
) -> YoloDetector:
    """Build (or reuse) a YOLO detector."""

    torch = get_torch()
    base = options or YoloOptions(device=device, weights=weights_for_class(selected_class))
    if overrides:
        base = replace(base, **overrides)
    if not torch.cuda.is_available() and str(base.device).startswith("cuda"):
        base = replace(base, device="cpu", half=False)

    key = base.cache_key()
    with _BUILD_LOCK:
        # Switching class selection swaps the weights file (COCO <-> face), so
        # the previous model is dropped before the new one is read from disk.
        release_detectors(keep=key, log=log)
        cached = _CACHE.get(key) if cache else None
        if cached is not None:
            cached.options = base
            return cached
        import os

        if not os.path.exists(base.weights):
            raise RuntimeError(f"YOLO weights not found: {base.weights}")
        from ultralytics import YOLO

        model = YOLO(base.weights)
        try:
            model.to(base.device)
        except Exception:
            pass
        detector = YoloDetector(model, base)
        if log:
            log(f"[YOLO] loaded {os.path.basename(base.weights)} on {base.device}")
        if cache:
            _CACHE[key] = detector
        return detector


def _drop_from_cache(detector: "YoloDetector") -> None:
    """Forget ``detector`` so an unloaded object can never be handed out again."""

    for key, value in list(_CACHE.items()):
        if value is detector:
            _CACHE.pop(key, None)


def release_detectors(keep: tuple | None = None, *, log=None) -> list[str]:
    """Unload every cached YOLO model except ``keep``.  Returns what was released."""

    import os

    from . import eviction_allowed

    doomed = [(key, value) for key, value in _CACHE.items() if key != keep]
    if not doomed or not eviction_allowed():
        return []
    for key, _detector in doomed:
        _CACHE.pop(key, None)
    released: list[str] = []
    for key, detector in doomed:
        try:
            detector.unload()
        except Exception:
            pass
        released.append(f"YOLO [{os.path.basename(key[1])} @ {key[0]}]")
    if log:
        for name in released:
            log(f"[models] released {name}")
    return released


def clear_cache() -> None:
    release_detectors()
    from ..runtime import release_memory

    release_memory()
