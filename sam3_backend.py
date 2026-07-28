"""Local SAM 3.1 (Segment Anything with Concepts) image backend.

Everything SAM 3.1 needs lives inside this repository:

* the model code is vendored under ``sam3/`` -- nothing is cloned at runtime and
  the ``sam3`` package does not have to be pip-installed,
* the weights are read from ``models/SAM_3_1_BF16/`` (the bf16 safetensors
  export of ``facebook/sam3.1``'s ``sam3.1_multiplex.pt``).

The released SAM 3.1 checkpoint is the *multiplex* checkpoint: its ``detector.*``
weights are the image detector (Tri-head ViT neck + text encoder + DETR
transformer + segmentation head) and its ``tracker.*`` weights drive video
tracking. This module builds just the detector, which is all that image
segmentation needs, and loads it with a strict key match.

Typical use::

    from sam3_backend import build_sam3_predictor

    predictor = build_sam3_predictor(device="cuda:0")
    detections = predictor.predict(image_rgb, "person. dog.", confidence_threshold=0.5)
    for det in detections:
        det.box   # (x1, y1, x2, y2) ints in original image pixels
        det.mask  # bool ndarray, original image resolution
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from typing import List, Optional, Sequence, Union

import numpy as np

__all__ = [
    "SAM3_MODEL_DIR",
    "SAM3_CHECKPOINT",
    "SAM3_BPE_PATH",
    "SAM3_DISPLAY_NAME",
    "Sam3Detection",
    "Sam3ImagePredictor",
    "availability_error",
    "build_sam3_predictor",
    "is_available",
    "split_prompt",
]

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_MODEL_DIR = os.path.join(REPO_DIR, "models")

# Folder mirrored from the Hugging Face repo by HF_model_downloader_img_process.py
SAM3_MODEL_DIR = os.path.join(BASE_MODEL_DIR, "SAM_3_1_BF16")
SAM3_CHECKPOINT = os.path.join(SAM3_MODEL_DIR, "sam3.1_multiplex_bf16.safetensors")
# BPE vocabulary that ships with the vendored sam3 package
SAM3_BPE_PATH = os.path.join(REPO_DIR, "sam3", "assets", "bpe_simple_vocab_16e6.txt.gz")

SAM3_DISPLAY_NAME = "SAM 3.1 (concept prompts)"

# Native inference resolution of SAM 3.1.
SAM3_RESOLUTION = 1008

_BUILD_LOCK = threading.Lock()
_PREDICTOR_CACHE: dict = {}


@dataclass
class Sam3Detection:
    """One detected instance: score, the concept that matched, box and mask."""

    score: float
    label: str
    box: tuple  # (x1, y1, x2, y2) in original-image pixels
    mask: np.ndarray  # bool array with the original image's height/width


def split_prompt(prompt: Optional[str]) -> List[str]:
    """Split a GroundingDINO-style prompt into individual SAM 3.1 concepts.

    ``"eye. lips. ear."`` -> ``["eye", "lips", "ear"]``. SAM 3 is prompted with a
    single short noun phrase at a time, so multi-concept prompts are run as one
    forward pass per concept (the image features are encoded only once).
    """
    if not prompt:
        return []
    parts = [p.strip() for p in re.split(r"[.;,\n]+", str(prompt))]
    concepts, seen = [], set()
    for part in parts:
        if part and part.lower() not in seen:
            seen.add(part.lower())
            concepts.append(part)
    return concepts


def is_available() -> bool:
    """True when the SAM 3.1 weights and vendored code are both present."""
    return availability_error() is None


def availability_error() -> Optional[str]:
    """Return a human-readable reason SAM 3.1 cannot run, or None if it can."""
    if not os.path.exists(SAM3_CHECKPOINT):
        return (
            f"SAM 3.1 checkpoint not found at {SAM3_CHECKPOINT}. "
            "Run HF_model_downloader_img_process.py to download it."
        )
    if not os.path.exists(SAM3_BPE_PATH):
        return f"SAM 3.1 tokenizer vocabulary not found at {SAM3_BPE_PATH}."
    try:
        import torch  # noqa: F401
        from safetensors import safe_open  # noqa: F401
    except ImportError as exc:
        return f"SAM 3.1 requires torch + safetensors: {exc}"
    return None


def _build_detector(device: str, bpe_path: str):
    """Instantiate the SAM 3.1 image detector with the released architecture."""
    from sam3.model.sam3_image_processor import Sam3Processor  # noqa: F401  (import check)
    from sam3.model.sam3_multiplex_detector import Sam3MultiplexDetector
    from sam3.model.vl_combiner import SAM3VLBackboneTri
    from sam3.model_builder import (
        _create_dot_product_scoring,
        _create_geometry_encoder,
        _create_multiplex_tri_backbone,
        _create_sam3_transformer,
        _create_segmentation_head,
        _create_text_encoder,
    )

    # use_fa3/use_rope_real are the FlashAttention-3 fast paths; they are not
    # available on every platform and are not needed for single-image inference.
    tri_neck = _create_multiplex_tri_backbone(
        compile_mode=None, use_fa3=False, use_rope_real=False
    )
    backbone = SAM3VLBackboneTri(
        scalp=0, visual=tri_neck, text=_create_text_encoder(bpe_path)
    )
    return Sam3MultiplexDetector(
        num_feature_levels=1,
        backbone=backbone,
        transformer=_create_sam3_transformer(use_fa3=False),
        segmentation_head=_create_segmentation_head(use_fa3=False),
        semantic_segmentation_head=None,
        input_geometry_encoder=_create_geometry_encoder(),
        use_early_fusion=True,
        use_dot_prod_scoring=True,
        dot_prod_scoring=_create_dot_product_scoring(),
        supervise_joint_box_scores=True,
        is_multiplex=True,
    )


def _load_detector_state_dict(checkpoint_path: str) -> dict:
    """Read the ``detector.*`` half of the bf16 multiplex checkpoint.

    safetensors has no complex dtype, so the 32 RoPE ``freqs_cis`` tables were
    stored as float32 real views of shape ``(..., 2)``; they are restored to
    complex64 here (bit-exact with the original ``.pt``).
    """
    import torch
    from safetensors import safe_open

    state_dict = {}
    with safe_open(checkpoint_path, framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        complex_keys = set(json.loads(metadata.get("complex64_keys", "[]")))
        for key in handle.keys():
            if not key.startswith("detector."):
                continue
            tensor = handle.get_tensor(key)
            if key in complex_keys:
                tensor = torch.view_as_complex(tensor.float().contiguous())
            state_dict[key[len("detector.") :]] = tensor
    if not state_dict:
        raise RuntimeError(
            f"No 'detector.*' weights found in {checkpoint_path}; "
            "the checkpoint does not look like a SAM 3.1 multiplex export."
        )
    return state_dict


class Sam3ImagePredictor:
    """Text-prompted detection + segmentation on a single image with SAM 3.1."""

    def __init__(self, model, device: str):
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor

        self._torch = torch
        self.model = model
        self.device = device
        self._processor = Sam3Processor(
            model,
            resolution=SAM3_RESOLUTION,
            device=device,
            confidence_threshold=0.5,
        )
        self._autocast_device = "cuda" if str(device).startswith("cuda") else "cpu"
        self._use_autocast = self._autocast_device == "cuda"

    # -- internals ---------------------------------------------------------
    def _autocast(self):
        if self._use_autocast:
            return self._torch.autocast(self._autocast_device, dtype=self._torch.bfloat16)
        return _NullContext()

    @staticmethod
    def _to_pil(image):
        from PIL import Image

        if isinstance(image, Image.Image):
            return image.convert("RGB")
        if isinstance(image, np.ndarray):
            array = image
            if array.dtype != np.uint8:
                array = np.clip(array, 0, 255).astype(np.uint8)
            if array.ndim == 2:
                return Image.fromarray(array).convert("RGB")
            if array.shape[-1] == 4:
                return Image.fromarray(array, mode="RGBA").convert("RGB")
            return Image.fromarray(array).convert("RGB")
        raise TypeError(f"Unsupported image type for SAM 3.1: {type(image)!r}")

    # -- public API --------------------------------------------------------
    def predict(
        self,
        image,
        prompt: Union[str, Sequence[str]],
        confidence_threshold: float = 0.5,
        max_detections: int = 0,
    ) -> List[Sam3Detection]:
        """Segment every instance of each concept in ``prompt``.

        Args:
            image: RGB ``np.ndarray`` or ``PIL.Image``.
            prompt: one concept, or several separated by ``.``/``,`` -- each is
                run as its own SAM 3.1 query against the same encoded image.
            confidence_threshold: keep instances scoring above this.
            max_detections: keep only the N highest-scoring instances (0 = all).

        Returns:
            Detections sorted by descending score.
        """
        torch = self._torch
        concepts = prompt if isinstance(prompt, (list, tuple)) else split_prompt(prompt)
        concepts = [c for c in concepts if c]
        if not concepts:
            return []

        pil_image = self._to_pil(image)
        width, height = pil_image.size
        self._processor.confidence_threshold = float(confidence_threshold)

        detections: List[Sam3Detection] = []
        with torch.inference_mode(), self._autocast():
            state = self._processor.set_image(pil_image)
            for concept in concepts:
                self._processor.reset_all_prompts(state)
                state = self._processor.set_text_prompt(state=state, prompt=concept)
                scores = state["scores"]
                if scores.numel() == 0:
                    continue
                masks = state["masks"].squeeze(1).to(torch.bool).cpu().numpy()
                boxes = state["boxes"].float().cpu().numpy()
                for score, box, mask in zip(scores.float().cpu().tolist(), boxes, masks):
                    x1, y1, x2, y2 = box.tolist()
                    x1 = max(0, min(int(round(x1)), width - 1))
                    y1 = max(0, min(int(round(y1)), height - 1))
                    x2 = max(x1 + 1, min(int(round(x2)), width))
                    y2 = max(y1 + 1, min(int(round(y2)), height))
                    detections.append(
                        Sam3Detection(
                            score=float(score),
                            label=concept,
                            box=(x1, y1, x2, y2),
                            mask=mask,
                        )
                    )

        detections.sort(key=lambda d: d.score, reverse=True)
        if max_detections and max_detections > 0:
            detections = detections[:max_detections]
        return detections

    def combined_mask(
        self,
        image,
        prompt: Union[str, Sequence[str]],
        confidence_threshold: float = 0.5,
    ) -> Optional[np.ndarray]:
        """Union of every instance mask, or None when nothing was detected."""
        detections = self.predict(image, prompt, confidence_threshold)
        return masks_to_union(detections)

    def unload(self) -> None:
        """Release the GPU copy of the model."""
        torch = self._torch
        self._processor = None
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def masks_to_union(detections: Sequence[Sam3Detection]) -> Optional[np.ndarray]:
    """Combine detection masks into a single boolean mask."""
    detections = [d for d in detections if d.mask is not None]
    if not detections:
        return None
    union = np.zeros_like(detections[0].mask, dtype=bool)
    for detection in detections:
        union |= detection.mask
    return union


def union_bbox(detections: Sequence[Sam3Detection]) -> Optional[List[int]]:
    """Axis-aligned box covering every detection, in ``[x1, y1, x2, y2]``."""
    if not detections:
        return None
    x1 = min(d.box[0] for d in detections)
    y1 = min(d.box[1] for d in detections)
    x2 = max(d.box[2] for d in detections)
    y2 = max(d.box[3] for d in detections)
    if x2 <= x1 or y2 <= y1:
        return None
    return [int(x1), int(y1), int(x2), int(y2)]


def build_sam3_predictor(
    device: str = "cuda",
    checkpoint_path: Optional[str] = None,
    bpe_path: Optional[str] = None,
    cache: bool = True,
) -> Sam3ImagePredictor:
    """Build (or reuse) a SAM 3.1 image predictor on ``device``.

    The model is kept in float32 and run under bfloat16 autocast, which is the
    configuration Meta's reference notebooks use.
    """
    import sys

    import torch

    error = availability_error()
    if error:
        raise RuntimeError(error)

    checkpoint_path = checkpoint_path or SAM3_CHECKPOINT
    bpe_path = bpe_path or SAM3_BPE_PATH

    if not torch.cuda.is_available() and str(device).startswith("cuda"):
        device = "cpu"

    cache_key = (device, checkpoint_path)
    if cache and cache_key in _PREDICTOR_CACHE:
        return _PREDICTOR_CACHE[cache_key]

    with _BUILD_LOCK:
        if cache and cache_key in _PREDICTOR_CACHE:
            return _PREDICTOR_CACHE[cache_key]

        # The vendored package sits next to this file; make sure it is importable
        # even when the app is started from another working directory.
        if REPO_DIR not in sys.path:
            sys.path.insert(0, REPO_DIR)

        model = _build_detector(device, bpe_path)
        state_dict = _load_detector_state_dict(checkpoint_path)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"[SAM 3.1] {len(missing)} missing checkpoint keys, e.g. {missing[:5]}")
        if unexpected:
            print(
                f"[SAM 3.1] {len(unexpected)} unexpected checkpoint keys, "
                f"e.g. {unexpected[:5]}"
            )
        model = model.eval().to(device)

        predictor = Sam3ImagePredictor(model, device)
        if cache:
            _PREDICTOR_CACHE[cache_key] = predictor
        return predictor


def clear_predictor_cache() -> None:
    """Drop every cached predictor and free the GPU memory they hold."""
    import torch

    for predictor in list(_PREDICTOR_CACHE.values()):
        try:
            predictor.unload()
        except Exception:
            pass
    _PREDICTOR_CACHE.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
