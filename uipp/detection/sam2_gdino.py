"""Legacy two-stage backend: GroundingDINO boxes + SAM 2.1 masks.

Kept alongside SAM 3.1 so older results stay reproducible.  Compared with the
previous implementation this module:

* never writes a temporary PNG - GroundingDINO's own transform is applied to the
  in-memory PIL image, so a batch run does two fewer disk round-trips per image,
* honours the Performance tab (autocast dtype, SDPA backend, torch.compile)
  instead of a hard-coded float16 autocast that crashed outright on CPU,
* resolves the SAM 2.1 hydra config through the installed ``sam2`` package, which
  works identically on Windows and Linux (the old code prefixed a ``/`` to an
  absolute path on POSIX only).
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, replace
from typing import Any, List, Optional

import numpy as np

from ..paths import (
    GROUNDING_DINO_CHECKPOINT,
    GROUNDING_DINO_CONFIG,
    SAM2_CHECKPOINT,
    SAM2_MODEL_CONFIG,
)
from ..runtime import cast_module_floating, get_torch, sdpa_context
from .types import Detection

_BUILD_LOCK = threading.Lock()
_CACHE: dict[tuple, "Sam2GdinoDetector"] = {}
_REFINER_CACHE: dict[tuple, "Sam2MaskRefiner"] = {}

# Config shipped inside the sam2 wheel; hydra resolves it via the package search
# path, so no filesystem path juggling is needed.
_PACKAGED_SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"


@dataclass(frozen=True)
class Sam2Options:
    device: str = "cuda:0"
    dtype: str = "bfloat16"
    autocast: bool = True
    attention_backend: str = "auto"
    compile_image_encoder: bool = False
    compile_mode: str = "default"
    sam2_checkpoint: str = str(SAM2_CHECKPOINT)
    sam2_config: str = str(SAM2_MODEL_CONFIG)
    gdino_config: str = str(GROUNDING_DINO_CONFIG)
    gdino_checkpoint: str = str(GROUNDING_DINO_CHECKPOINT)

    def cache_key(self) -> tuple:
        return (
            self.device,
            self.dtype,
            self.compile_image_encoder,
            self.compile_mode,
            self.sam2_checkpoint,
            self.gdino_checkpoint,
        )


def _torch_dtype(name: str):
    torch = get_torch()
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }.get(str(name), torch.bfloat16)


def _quiet_transformers() -> None:
    """Stop transformers printing an alarming-looking BERT load report.

    GroundingDINO's text encoder is ``bert-base-uncased`` used purely as an
    encoder, so its masked-language-model head is genuinely unused. transformers
    5 prints every one of those tensors under a bold ``UNEXPECTED`` heading,
    which reads like a broken download.
    """

    try:
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
    except Exception:
        pass


def _autocast_for(options: Sam2Options):
    torch = get_torch()
    if not options.autocast or not str(options.device).startswith("cuda"):
        return _NullContext()
    dtype = _torch_dtype(options.dtype)
    if dtype == torch.float32:
        return _NullContext()
    return torch.autocast("cuda", dtype=dtype)


def _sdpa_for(options: Sam2Options):
    from ..runtime import PerfSettings

    return sdpa_context(PerfSettings(attention_backend=options.attention_backend), options.device)


def _resolve_sam2_config(path: str) -> str:
    """Prefer the packaged hydra config name; fall back to an absolute path."""

    try:
        import sam2

        packaged = os.path.join(os.path.dirname(sam2.__file__), *_PACKAGED_SAM2_CONFIG.split("/"))
        if os.path.exists(packaged):
            return _PACKAGED_SAM2_CONFIG
    except Exception:
        pass
    # Hydra treats a leading slash as "this is an absolute filesystem path".
    absolute = os.path.abspath(path)
    return absolute if os.name == "nt" else "/" + absolute.lstrip("/")


class Sam2MaskRefiner:
    """SAM 2.1's image predictor used on its own, as a box &rarr; mask stage.

    GroundingDINO is not involved, so any backend that can produce boxes - YOLO
    in the Segmentation tab, for instance - can borrow pixel-accurate masks.
    """

    def __init__(self, predictor, options: Sam2Options):
        self.predictor = predictor
        self.options = options

    def attach(self, image_rgb: np.ndarray, detections: List[Detection]) -> None:
        """Replace every detection's mask with SAM 2.1's mask for its box."""

        if not detections:
            return
        torch = get_torch()
        image = np.asarray(image_rgb, dtype=np.uint8)
        boxes = np.array([det.box.xyxy for det in detections], dtype=np.float32)
        with torch.inference_mode(), _autocast_for(self.options), _sdpa_for(self.options):
            self.predictor.set_image(image)
            masks, _scores, _logits = self.predictor.predict(
                point_coords=None, point_labels=None, box=boxes, multimask_output=False
            )
        masks = np.asarray(masks)
        if masks.ndim == 4:
            masks = masks.squeeze(1)
        if masks.ndim == 2:
            masks = masks[None, ...]
        for det, mask in zip(detections, masks):
            det.mask = mask > 0
            det.meta["mask_source"] = "sam2"

    def unload(self) -> None:
        from ..runtime import release_memory

        _drop_from_cache(_REFINER_CACHE, self)
        self.predictor = None
        release_memory()


class Sam2GdinoDetector:
    """Text-prompted detection (GroundingDINO) plus SAM 2.1 mask refinement."""

    def __init__(self, sam2_predictor, grounding_model, options: Sam2Options):
        self.sam2_predictor = sam2_predictor
        self.grounding_model = grounding_model
        self.options = options
        self._transform = None

    # -- internals ---------------------------------------------------------
    def _gdino_transform(self):
        if self._transform is None:
            import groundingdino.datasets.transforms as T

            self._transform = T.Compose(
                [
                    T.RandomResize([800], max_size=1333),
                    T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
        return self._transform

    def _autocast(self):
        return _autocast_for(self.options)

    def _sdpa(self):
        return _sdpa_for(self.options)

    # -- public API --------------------------------------------------------
    def detect(
        self,
        image_rgb: np.ndarray,
        prompt: str,
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
        need_masks: bool = True,
    ) -> List[Detection]:
        """Return detections for ``prompt`` on an RGB uint8 array."""

        if not prompt or not str(prompt).strip():
            return []

        torch = get_torch()
        from PIL import Image

        pil_image = Image.fromarray(np.asarray(image_rgb, dtype=np.uint8)).convert("RGB")
        height, width = np.asarray(image_rgb).shape[:2]
        tensor, _ = self._gdino_transform()(pil_image, None)

        boxes, scores, phrases = self._predict_boxes(
            tensor, str(prompt), float(box_threshold), float(text_threshold)
        )
        if boxes is None or len(boxes) == 0:
            return []

        from torchvision.ops import box_convert

        scaled = boxes * torch.tensor([width, height, width, height], dtype=boxes.dtype)
        xyxy = box_convert(boxes=scaled, in_fmt="cxcywh", out_fmt="xyxy").numpy()

        detections: List[Detection] = []
        for box, score, phrase in zip(xyxy, scores, phrases):
            x1 = max(0, min(int(round(float(box[0]))), width - 1))
            y1 = max(0, min(int(round(float(box[1]))), height - 1))
            x2 = max(x1 + 1, min(int(round(float(box[2]))), width))
            y2 = max(y1 + 1, min(int(round(float(box[3]))), height))
            detections.append(
                Detection.from_xyxy(float(score), str(phrase) or str(prompt), (x1, y1, x2, y2))
            )

        if need_masks and detections:
            self._attach_masks(np.asarray(image_rgb, dtype=np.uint8), detections)
        return detections

    def _predict_boxes(self, tensor, caption: str, box_threshold: float, text_threshold: float):
        torch = get_torch()
        from groundingdino.util.inference import preprocess_caption
        from groundingdino.util.utils import get_phrases_from_posmap

        device = self.options.device
        caption = preprocess_caption(caption=caption)
        tensor = tensor.to(device)

        with torch.inference_mode(), self._autocast(), self._sdpa():
            outputs = self.grounding_model(tensor[None], captions=[caption])

        logits = outputs["pred_logits"].float().cpu().sigmoid()[0]
        boxes = outputs["pred_boxes"].float().cpu()[0]
        mask = logits.max(dim=1)[0] > box_threshold
        logits = logits[mask]
        boxes = boxes[mask]
        if boxes.numel() == 0:
            return None, [], []

        tokenizer = self.grounding_model.tokenizer
        tokenized = tokenizer(caption)
        phrases = [
            get_phrases_from_posmap(logit > text_threshold, tokenized, tokenizer).replace(".", "")
            for logit in logits
        ]
        return boxes, logits.max(dim=1)[0].tolist(), phrases

    def _attach_masks(self, image_rgb: np.ndarray, detections: List[Detection]) -> None:
        Sam2MaskRefiner(self.sam2_predictor, self.options).attach(image_rgb, detections)

    def unload(self) -> None:
        from ..runtime import release_memory

        _drop_from_cache(_CACHE, self)
        self.sam2_predictor = None
        self.grounding_model = None
        self._transform = None
        release_memory()


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def build_sam2_gdino(
    options: Sam2Options | None = None,
    *,
    device: str = "cuda:0",
    cache: bool = True,
    log=None,
    **overrides: Any,
) -> Sam2GdinoDetector:
    """Build (or reuse) the SAM 2.1 + GroundingDINO pair."""

    torch = get_torch()
    base = options or Sam2Options(device=device)
    if overrides:
        base = replace(base, **overrides)
    if not torch.cuda.is_available() and str(base.device).startswith("cuda"):
        base = replace(base, device="cpu", dtype="float32", autocast=False)
    if not base.autocast and base.dtype != "float32":
        base = replace(base, dtype="float32")

    key = base.cache_key()

    def _note(message: str) -> None:
        if log:
            log(message)

    with _BUILD_LOCK:
        # Drop any pair built with other options before loading this one, so
        # switching precision or device never keeps two copies on the card.
        release_detectors(keep=key, log=log)
        cached = _CACHE.get(key) if cache else None
        if cached is not None:
            cached.options = base
            return cached

        _quiet_transformers()

        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        from GroundingDINO.groundingdino.util.inference import load_model

        sam2_model = build_sam2(
            _resolve_sam2_config(base.sam2_config), base.sam2_checkpoint, device=base.device
        )
        sam2_model.eval()
        for param in sam2_model.parameters():
            param.requires_grad_(False)
        sam2_predictor = SAM2ImagePredictor(sam2_model)

        grounding_model = load_model(
            model_config_path=base.gdino_config,
            model_checkpoint_path=base.gdino_checkpoint,
            device=base.device,
        )
        grounding_model = grounding_model.to(base.device).eval()
        for param in grounding_model.parameters():
            param.requires_grad_(False)

        if base.compile_image_encoder:
            from ..compile_support import compile_module

            encoder = getattr(sam2_model, "image_encoder", None)
            if encoder is not None:
                compile_module(
                    encoder,
                    label="sam2.image_encoder",
                    enabled=True,
                    mode=base.compile_mode or "default",
                    log=_note,
                )

        detector = Sam2GdinoDetector(sam2_predictor, grounding_model, base)
        _note(f"[SAM 2.1 + GroundingDINO] loaded on {base.device}")
        if cache:
            _CACHE[key] = detector
        return detector


def build_sam2_refiner(
    options: Sam2Options | None = None,
    *,
    device: str = "cuda:0",
    cache: bool = True,
    log=None,
    **overrides: Any,
) -> Sam2MaskRefiner:
    """Build (or reuse) SAM 2.1 alone, without loading GroundingDINO."""

    torch = get_torch()
    base = options or Sam2Options(device=device)
    if overrides:
        base = replace(base, **overrides)
    if not torch.cuda.is_available() and str(base.device).startswith("cuda"):
        base = replace(base, device="cpu", dtype="float32", autocast=False)
    if not base.autocast and base.dtype != "float32":
        base = replace(base, dtype="float32")

    key = (base.device, base.dtype, base.sam2_checkpoint)
    with _BUILD_LOCK:
        release_refiners(keep=key, log=log)
        cached = _REFINER_CACHE.get(key) if cache else None
        if cached is not None:
            cached.options = base
            return cached

        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        sam2_model = build_sam2(
            _resolve_sam2_config(base.sam2_config), base.sam2_checkpoint, device=base.device
        )
        sam2_model.eval()
        for param in sam2_model.parameters():
            param.requires_grad_(False)

        refiner = Sam2MaskRefiner(SAM2ImagePredictor(sam2_model), base)
        if log:
            log(f"[SAM 2.1] mask refiner loaded on {base.device}")
        if cache:
            _REFINER_CACHE[key] = refiner
        return refiner


def _drop_from_cache(cache: dict, obj: Any) -> None:
    """Forget ``obj`` so an unloaded object can never be handed out again."""

    for key, value in list(cache.items()):
        if value is obj:
            cache.pop(key, None)


def _release(cache: dict, keep: tuple | None, label: str, log=None) -> list[str]:
    from . import eviction_allowed

    doomed = [(key, value) for key, value in cache.items() if key != keep]
    if not doomed or not eviction_allowed():
        return []
    for key, _obj in doomed:
        cache.pop(key, None)
    released: list[str] = []
    for key, obj in doomed:
        try:
            obj.unload()
        except Exception:
            pass
        # Detector keys carry the compile flag at index 2; refiner keys are
        # (device, dtype, checkpoint) and are never compiled.
        if len(key) > 2 and key[2] is True:
            from ..runtime import reset_compiled_graphs

            reset_compiled_graphs()
        released.append(f"{label} [{key[1]} @ {key[0]}]")
    if log:
        for name in released:
            log(f"[models] released {name}")
    return released


def release_detectors(keep: tuple | None = None, *, log=None) -> list[str]:
    """Unload every cached GroundingDINO + SAM 2.1 pair except ``keep``."""

    return _release(_CACHE, keep, "SAM 2.1 + GroundingDINO", log)


def release_refiners(keep: tuple | None = None, *, log=None) -> list[str]:
    """Unload every cached standalone SAM 2.1 mask refiner except ``keep``."""

    return _release(_REFINER_CACHE, keep, "SAM 2.1 mask refiner", log)


def clear_cache() -> None:
    release_detectors()
    release_refiners()
    from ..runtime import release_memory

    release_memory()
