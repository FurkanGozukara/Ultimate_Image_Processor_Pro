"""SAM 3.1 (Segment Anything with Concepts) image backend.

Everything SAM 3.1 needs lives in this repository: the model code is vendored
under ``sam3/`` and the weights are read from ``models/SAM_3_1_BF16/``.

Beyond the reference wiring this module adds the optimisations exposed in the
Performance tab:

``direct_gpu_load``
    The module graph is built inside the target device's context and
    ``safetensors`` reads the weights straight into VRAM, so the ~3.4 GB float32
    host copy the reference path allocates - and the host-to-device transfer that
    follows it - never happen.
``dtype``
    The released checkpoint *is* bfloat16.  The reference path widens it to
    float32 on load; keeping it bfloat16 is therefore bit-identical to the
    published weights while halving resident VRAM.
``skip_unused_heads``
    The tri-head neck computes SAM-2 interactive and video-propagation features
    that pure text-prompted image segmentation never reads.
``chunked_masks`` / ``need_masks``
    Instance masks are upsampled to full resolution in chunks and thresholded on
    the logits (mathematically identical to the reference sigmoid > 0.5), and
    are skipped entirely when a caller only needs boxes.
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass, replace
from typing import Any, List, Optional, Sequence, Union

import numpy as np

from ..constants import SAM3_RESOLUTION
from ..paths import REPO_DIR, SAM3_BPE_PATH, SAM3_CHECKPOINT
from ..runtime import cast_module_floating, get_torch, sdpa_context
from .types import Detection

_BUILD_LOCK = threading.Lock()
_PREDICTOR_CACHE: dict[tuple, "Sam3Predictor"] = {}

SAM3_DISPLAY_NAME = "SAM 3.1 (concept prompts)"


# --------------------------------------------------------------------------- #
# Prompt handling
# --------------------------------------------------------------------------- #
def split_prompt(prompt: Optional[str]) -> List[str]:
    """Split a GroundingDINO-style prompt into individual SAM 3.1 concepts.

    ``"eye. lips. ear."`` -> ``["eye", "lips", "ear"]``.  SAM 3 is prompted with
    a single short noun phrase at a time, so multi-concept prompts run as one
    forward pass per concept while the image is encoded only once.
    """

    if not prompt:
        return []
    parts = [p.strip() for p in re.split(r"[.;,\n]+", str(prompt))]
    concepts: list[str] = []
    seen: set[str] = set()
    for part in parts:
        if part and part.lower() not in seen:
            seen.add(part.lower())
            concepts.append(part)
    return concepts


# --------------------------------------------------------------------------- #
# Options
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Sam3Options:
    """Everything that changes how the SAM 3.1 model is built or run."""

    device: str = "cuda:0"
    dtype: str = "bfloat16"
    checkpoint: str = str(SAM3_CHECKPOINT)
    bpe_path: str = str(SAM3_BPE_PATH)
    resolution: int = SAM3_RESOLUTION
    direct_gpu_load: bool = True
    channels_last: bool = False
    compile_backbone: bool = False
    compile_mode: str = "default"
    skip_unused_heads: bool = True
    chunked_masks: bool = True
    mask_chunk: int = 4
    autocast: bool = True
    attention_backend: str = "auto"

    def cache_key(self) -> tuple:
        return (
            self.device,
            self.dtype,
            self.checkpoint,
            self.resolution,
            self.direct_gpu_load,
            self.channels_last,
            self.compile_backbone,
            self.compile_mode,
        )


# --------------------------------------------------------------------------- #
# Checkpoint loading
# --------------------------------------------------------------------------- #
def _torch_dtype(name: str):
    torch = get_torch()
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }.get(str(name), torch.bfloat16)


def _load_detector_state_dict(checkpoint_path: str, device: str, dtype) -> dict:
    """Read the ``detector.*`` half of the checkpoint straight onto ``device``.

    safetensors has no complex dtype, so the RoPE ``freqs_cis`` tables are stored
    as float32 real views of shape ``(..., 2)``; they are restored to complex64
    here (bit-exact with the original ``.pt``).
    """

    import torch
    from safetensors import safe_open

    state_dict: dict[str, Any] = {}
    with safe_open(checkpoint_path, framework="pt", device=str(device)) as handle:
        metadata = handle.metadata() or {}
        complex_keys = set(json.loads(metadata.get("complex64_keys", "[]")))
        for key in handle.keys():
            if not key.startswith("detector."):
                continue
            tensor = handle.get_tensor(key)
            if key in complex_keys:
                tensor = torch.view_as_complex(tensor.float().contiguous())
            elif dtype is not None and tensor.is_floating_point():
                tensor = tensor.to(dtype)
            state_dict[key[len("detector.") :]] = tensor
    if not state_dict:
        raise RuntimeError(
            f"No 'detector.*' weights found in {checkpoint_path}; "
            "the checkpoint does not look like a SAM 3.1 multiplex export."
        )
    return state_dict


def _load_pt_detector_state_dict(checkpoint_path: str, dtype) -> dict:
    """Load the official float32 ``.pt`` multiplex checkpoint (reference path)."""

    import torch

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        for key in ("model", "state_dict", "module"):
            if key in payload and isinstance(payload[key], dict):
                payload = payload[key]
                break
    state_dict: dict[str, Any] = {}
    for key, tensor in payload.items():
        if not key.startswith("detector."):
            continue
        if dtype is not None and hasattr(tensor, "is_floating_point") and tensor.is_floating_point():
            tensor = tensor.to(dtype)
        state_dict[key[len("detector.") :]] = tensor
    if not state_dict:
        raise RuntimeError(f"No 'detector.*' weights found in {checkpoint_path}")
    return state_dict


def _build_detector(bpe_path: str):
    """Instantiate the SAM 3.1 image detector with the released architecture."""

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


def _build_model(options: Sam3Options, log=None) -> Any:
    """Build the detector and load weights, preferring the meta/direct path."""

    import sys

    import torch

    if REPO_DIR and str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))

    dtype = _torch_dtype(options.dtype)
    checkpoint = options.checkpoint
    is_safetensors = str(checkpoint).lower().endswith(".safetensors")
    device = options.device

    def _note(message: str) -> None:
        if log:
            log(message)

    if options.direct_gpu_load and is_safetensors and str(device).startswith("cuda"):
        try:
            # Building inside the device context puts the randomly-initialised
            # graph straight in VRAM, and safetensors reads the weights into VRAM
            # too, so the whole ~3.4 GB float32 host staging copy never exists and
            # there is no host-to-device transfer at all.
            with torch.device(device):
                model = _build_detector(options.bpe_path)
            state_dict = _load_detector_state_dict(checkpoint, device, dtype)
            missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
            _report_key_mismatch(missing, unexpected, _note)
            del state_dict
            _note(f"[SAM 3.1] loaded directly into {device} as {options.dtype}")
            return _finalise_model(model, options, dtype, _note)
        except Exception as exc:
            _note(f"[SAM 3.1] direct GPU load unavailable ({exc}); using staged load")
            model = None
            from ..runtime import empty_cuda_cache

            empty_cuda_cache()

    model = _build_detector(options.bpe_path)
    if is_safetensors:
        state_dict = _load_detector_state_dict(checkpoint, "cpu", dtype)
    else:
        state_dict = _load_pt_detector_state_dict(checkpoint, dtype)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    _report_key_mismatch(missing, unexpected, _note)
    del state_dict
    model = model.to(device)
    _note(f"[SAM 3.1] loaded via CPU staging to {device} as {options.dtype}")
    return _finalise_model(model, options, dtype, _note)


def _report_key_mismatch(missing, unexpected, note) -> None:
    if missing:
        note(f"[SAM 3.1] {len(missing)} missing checkpoint keys, e.g. {list(missing)[:5]}")
    if unexpected:
        note(f"[SAM 3.1] {len(unexpected)} unexpected checkpoint keys, e.g. {list(unexpected)[:5]}")


def _keep_reference_fp32_blocks(model, note) -> None:
    """Restore float32 on the layers SAM 3.1 deliberately runs outside autocast.

    ``TransformerDecoderLayer.forward_ffn`` wraps its two linears in
    ``autocast(enabled=False)``.  With float32 weights that block runs in float32
    exactly as Meta intended; if the weights were blanket-cast to bfloat16 the
    same block would silently downgrade to bfloat16 (and, because autocast is off
    there, would not even cast the activation - it raises a dtype error instead).
    These six layers are 6.3 M parameters, so keeping them float32 costs ~25 MB
    while preserving reference numerics.
    """

    torch = get_torch()
    try:
        from sam3.model.decoder import TransformerDecoderLayer
    except Exception as exc:  # pragma: no cover - vendored code always present
        note(f"[SAM 3.1] could not pin decoder FFN precision: {exc}")
        return
    pinned = 0
    for module in model.modules():
        if not isinstance(module, TransformerDecoderLayer):
            continue
        for name in ("linear1", "linear2"):
            linear = getattr(module, name, None)
            if linear is None:
                continue
            cast_module_floating(linear, torch.float32)
            pinned += 1
    if pinned:
        note(f"[SAM 3.1] kept {pinned} decoder FFN layers in float32 (reference numerics)")


def _finalise_model(model, options: Sam3Options, dtype, note) -> Any:
    torch = get_torch()
    cast_module_floating(model, dtype)
    if dtype != torch.float32:
        _keep_reference_fp32_blocks(model, note)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    if options.channels_last:
        try:
            model.backbone.vision_backbone.to(memory_format=torch.channels_last)
        except Exception as exc:
            note(f"[SAM 3.1] channels_last unavailable: {exc}")

    if options.compile_backbone:
        from ..compile_support import compile_module

        target = getattr(getattr(model, "backbone", None), "vision_backbone", None)
        if target is not None:
            compile_module(
                target,
                label="sam3.vision_backbone",
                enabled=True,
                mode=options.compile_mode or "default",
                log=note,
            )
    return model


# --------------------------------------------------------------------------- #
# Processor with chunked / skippable mask upsampling
# --------------------------------------------------------------------------- #
def _make_processor(model, options: Sam3Options):
    import torch
    from sam3.model import box_ops
    from sam3.model.sam3_image_processor import Sam3Processor

    class _FastSam3Processor(Sam3Processor):
        """Sam3Processor with optional mask skipping and chunked upsampling."""

        need_masks: bool = True
        mask_chunk: int = max(1, int(options.mask_chunk))
        chunked: bool = bool(options.chunked_masks)
        skip_unused_heads: bool = bool(options.skip_unused_heads)
        max_detections: int = 0

        @torch.inference_mode()
        def set_image(self, image, state=None):  # type: ignore[override]
            if not self.skip_unused_heads:
                return super().set_image(image, state)
            import PIL
            from torchvision.transforms import v2

            state = {} if state is None else state
            if isinstance(image, PIL.Image.Image):
                width, height = image.size
            elif isinstance(image, (torch.Tensor, np.ndarray)):
                height, width = image.shape[-2:]
            else:
                raise ValueError("Image must be a PIL image or a tensor")

            tensor = v2.functional.to_image(image).to(self.device)
            tensor = self.transform(tensor).unsqueeze(0)
            state["original_height"] = height
            state["original_width"] = width
            # The interactive (SAM-2 prompt) and propagation (video) neck heads
            # are never read by text-prompted image segmentation.
            state["backbone_out"] = self.model.backbone.forward_image(
                tensor, need_interactive_out=False, need_propagation_out=False
            )
            return state

        @torch.inference_mode()
        def _forward_grounding(self, state: dict):  # type: ignore[override]
            outputs = self.model.forward_grounding(
                backbone_out=state["backbone_out"],
                find_input=self.find_stage,
                geometric_prompt=state["geometric_prompt"],
                find_target=None,
            )

            out_bbox = outputs["pred_boxes"]
            out_logits = outputs["pred_logits"]
            out_masks = outputs["pred_masks"]
            probs = out_logits.sigmoid()
            presence = outputs["presence_logit_dec"].sigmoid().unsqueeze(1)
            probs = (probs * presence).squeeze(-1)

            keep = probs > self.confidence_threshold
            probs = probs[keep]
            out_masks = out_masks[keep]
            out_bbox = out_bbox[keep]

            if self.max_detections and probs.numel() > self.max_detections:
                order = torch.argsort(probs, descending=True)[: self.max_detections]
                probs = probs[order]
                out_masks = out_masks[order]
                out_bbox = out_bbox[order]

            img_h = state["original_height"]
            img_w = state["original_width"]
            boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
            scale = torch.tensor(
                [img_w, img_h, img_w, img_h], device=boxes.device, dtype=boxes.dtype
            )
            state["boxes"] = boxes * scale[None, :]
            state["scores"] = probs
            state["masks_logits"] = None

            if not self.need_masks or probs.numel() == 0:
                state["masks_np"] = np.zeros((int(probs.numel()), 0, 0), dtype=bool)
                return state

            state["masks_np"] = self._upsample_masks(out_masks, img_h, img_w)
            return state

        def _upsample_masks(self, mask_logits, img_h: int, img_w: int) -> np.ndarray:
            """Full-resolution boolean masks, computed in VRAM-bounded chunks.

            ``sigmoid(interp(logits)) > 0.5`` is exactly ``interp(logits) > 0``,
            so the sigmoid pass (a second full-resolution float tensor) is
            dropped without changing a single pixel.
            """

            count = int(mask_logits.shape[0])
            result = np.zeros((count, img_h, img_w), dtype=bool)
            step = self.mask_chunk if self.chunked else count
            step = max(1, step)
            for start in range(0, count, step):
                part = mask_logits[start : start + step].unsqueeze(1).float()
                part = torch.nn.functional.interpolate(
                    part, (img_h, img_w), mode="bilinear", align_corners=False
                )
                result[start : start + step] = (part.squeeze(1) > 0).cpu().numpy()
                del part
            return result

    return _FastSam3Processor(
        model,
        resolution=int(options.resolution),
        device=options.device,
        confidence_threshold=0.5,
    )


# --------------------------------------------------------------------------- #
# Predictor
# --------------------------------------------------------------------------- #
class Sam3Predictor:
    """Text-prompted detection + segmentation on a single image with SAM 3.1."""

    def __init__(self, model, options: Sam3Options):
        self.options = options
        self.model = model
        self.device = options.device
        self._processor = _make_processor(model, options)
        self._dtype = _torch_dtype(options.dtype)

    # -- internals ---------------------------------------------------------
    def _autocast(self):
        torch = get_torch()
        if not self.options.autocast or not str(self.device).startswith("cuda"):
            return _NullContext()
        if self._dtype == torch.float32:
            # Reference configuration: float32 weights under bfloat16 autocast.
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return torch.autocast("cuda", dtype=self._dtype)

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
        need_masks: bool = True,
    ) -> List[Detection]:
        """Segment every instance of each concept in ``prompt``.

        Args:
            image: RGB ``np.ndarray`` or ``PIL.Image``.
            prompt: one concept, or several separated by ``.``/``,``.
            confidence_threshold: keep instances scoring above this.
            max_detections: keep only the N highest-scoring instances (0 = all).
            need_masks: when False, masks are not upsampled at all.  Callers that
                only need a crop box save both time and VRAM.

        Returns:
            Detections sorted by descending score.
        """

        torch = get_torch()
        concepts = prompt if isinstance(prompt, (list, tuple)) else split_prompt(prompt)
        concepts = [c for c in concepts if c]
        if not concepts:
            return []

        pil_image = self._to_pil(image)
        width, height = pil_image.size
        processor = self._processor
        processor.confidence_threshold = float(confidence_threshold)
        processor.need_masks = bool(need_masks)
        processor.max_detections = int(max_detections or 0)

        detections: List[Detection] = []
        with torch.inference_mode(), self._autocast(), sdpa_ctx(self.options, self.device):
            state = processor.set_image(pil_image)
            for concept in concepts:
                processor.reset_all_prompts(state)
                state = processor.set_text_prompt(state=state, prompt=concept)
                scores = state["scores"]
                if scores.numel() == 0:
                    continue
                boxes = state["boxes"].float().cpu().numpy()
                masks = state.get("masks_np")
                score_list = scores.float().cpu().tolist()
                for index, (score, box) in enumerate(zip(score_list, boxes)):
                    x1, y1, x2, y2 = (float(v) for v in box)
                    x1 = max(0, min(int(round(x1)), width - 1))
                    y1 = max(0, min(int(round(y1)), height - 1))
                    x2 = max(x1 + 1, min(int(round(x2)), width))
                    y2 = max(y1 + 1, min(int(round(y2)), height))
                    mask = None
                    if need_masks and masks is not None and index < len(masks) and masks.ndim == 3 and masks.shape[1]:
                        mask = masks[index]
                    detections.append(
                        Detection.from_xyxy(score, concept, (x1, y1, x2, y2), mask)
                    )
            state.clear()

        detections.sort(key=lambda d: d.score, reverse=True)
        if max_detections and max_detections > 0:
            detections = detections[:max_detections]
        return detections

    def unload(self) -> None:
        """Release the GPU copy of the model, in RAM and in VRAM."""

        from ..runtime import release_memory

        _drop_from_cache(self)
        # The processor holds its own reference to the model, so both have to go
        # before the weights are unreachable.
        self._processor = None
        self.model = None
        release_memory()


def sdpa_ctx(options: Sam3Options, device: str):
    from ..runtime import PerfSettings

    return sdpa_context(
        PerfSettings(attention_backend=options.attention_backend), device
    )


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
def build_sam3_predictor(
    options: Sam3Options | None = None,
    *,
    device: str = "cuda:0",
    cache: bool = True,
    log=None,
    **overrides: Any,
) -> Sam3Predictor:
    """Build (or reuse) a SAM 3.1 predictor for ``options``."""

    torch = get_torch()
    base = options or Sam3Options(device=device)
    if overrides:
        base = replace(base, **overrides)
    if not torch.cuda.is_available() and str(base.device).startswith("cuda"):
        base = replace(base, device="cpu", dtype="float32", autocast=False)
    if not base.autocast:
        # SAM 3.1's ViT MLP goes through sam3/perflib/fused.addmm_act, which casts its
        # inputs and weights to bfloat16 unconditionally, while its transformer decoder
        # wraps its feed-forward block in autocast(enabled=False).  Those two only line
        # up while an outer autocast is active; without it the model raises a dtype
        # mismatch whatever precision the weights are in.  Autocast is therefore part of
        # this architecture, not an optional accelerator.
        if log:
            log(
                "[SAM 3.1] autocast cannot be disabled for this model (its fused ViT MLP "
                "is hard-wired to bfloat16); running with autocast enabled."
            )
        base = replace(base, autocast=True)
    if not os.path.exists(base.checkpoint):
        raise RuntimeError(
            f"SAM 3.1 checkpoint not found at {base.checkpoint}. "
            "Run the model downloader to fetch it."
        )

    key = base.cache_key()
    with _BUILD_LOCK:
        # Any predictor built with different options is now dead weight: it is
        # dropped *before* the new one is built so the two never share the card.
        release_predictors(keep=key, log=log)
        cached = _PREDICTOR_CACHE.get(key) if cache else None
        if cached is not None:
            cached.options = base
            cached._processor.need_masks = True
            cached._processor.mask_chunk = max(1, int(base.mask_chunk))
            cached._processor.chunked = bool(base.chunked_masks)
            return cached
        model = _build_model(base, log=log)
        predictor = Sam3Predictor(model, base)
        if cache:
            _PREDICTOR_CACHE[key] = predictor
        return predictor


def _drop_from_cache(predictor: "Sam3Predictor") -> None:
    """Forget ``predictor`` so an unloaded object can never be handed out again."""

    for key, value in list(_PREDICTOR_CACHE.items()):
        if value is predictor:
            _PREDICTOR_CACHE.pop(key, None)


def release_predictors(keep: tuple | None = None, *, log=None) -> list[str]:
    """Unload every cached predictor except ``keep``.  Returns what was released.

    Entries are detached from the cache first and unloaded afterwards, so a
    failure part-way through can never leave a half-unloaded predictor reachable.
    """

    from . import eviction_allowed

    doomed = [(key, value) for key, value in _PREDICTOR_CACHE.items() if key != keep]
    if not doomed or not eviction_allowed():
        return []
    for key, _predictor in doomed:
        _PREDICTOR_CACHE.pop(key, None)
    released: list[str] = []
    for key, predictor in doomed:
        try:
            predictor.unload()
        except Exception:
            pass
        if key[6]:  # compile_backbone
            from ..runtime import reset_compiled_graphs

            reset_compiled_graphs()
        released.append(f"{SAM3_DISPLAY_NAME} [{key[1]} @ {key[0]}, res {key[3]}]")
    if log:
        for name in released:
            log(f"[models] released {name}")
    return released


def clear_predictor_cache() -> None:
    """Drop every cached predictor and free the GPU memory it holds."""

    release_predictors()
    from ..runtime import release_memory

    release_memory()
