"""Precision / speed benchmark for SAM 3.1.

Runs the same prompts over the same images under several configurations and
reports, per configuration: load time, resident weight VRAM, peak VRAM, per-image
latency, and agreement with a chosen reference (mask IoU, box IoU, score delta).

Used to answer "is bfloat16 as good as the official float32 checkpoint?" with
numbers rather than a guess, and to produce the images embedded in the HTML
report.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..paths import REPORTS_DIR, SAM3_CHECKPOINT, SAM3_CHECKPOINT_FP32, ensure_dir


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None:
        return float("nan")
    a = a.astype(bool, copy=False)
    b = b.astype(bool, copy=False)
    union = np.count_nonzero(a | b)
    if union == 0:
        return 1.0
    return float(np.count_nonzero(a & b) / union)


def _box_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union else 0.0


def _match_detections(reference: list, candidate: list) -> list[dict]:
    """Greedy match by box IoU so per-instance metrics line up."""

    used: set[int] = set()
    pairs: list[dict] = []
    for ref in reference:
        best_index, best_iou = -1, 0.0
        for index, cand in enumerate(candidate):
            if index in used or cand.label != ref.label:
                continue
            value = _box_iou(ref.box.xyxy, cand.box.xyxy)
            if value > best_iou:
                best_index, best_iou = index, value
        if best_index >= 0:
            used.add(best_index)
            cand = candidate[best_index]
            pairs.append(
                {
                    "label": ref.label,
                    "box_iou": best_iou,
                    "mask_iou": _iou(ref.mask, cand.mask),
                    "score_ref": float(ref.score),
                    "score_new": float(cand.score),
                    "score_delta": float(cand.score - ref.score),
                }
            )
        else:
            pairs.append(
                {
                    "label": ref.label,
                    "box_iou": 0.0,
                    "mask_iou": 0.0,
                    "score_ref": float(ref.score),
                    "score_new": float("nan"),
                    "score_delta": float("nan"),
                    "missing": True,
                }
            )
    return pairs


def _configurations(payload: dict[str, Any]) -> list[dict[str, Any]]:
    requested = payload.get("configs")
    if requested:
        return list(requested)
    configs = [
        {
            "name": "fp32 reference (bf16 ckpt widened)",
            "dtype": "float32",
            "direct_gpu_load": False,
            "checkpoint": str(SAM3_CHECKPOINT),
            "reference": True,
        },
        {
            "name": "bf16 weights (shipped default)",
            "dtype": "bfloat16",
            "direct_gpu_load": True,
            "checkpoint": str(SAM3_CHECKPOINT),
        },
        {
            "name": "fp16 weights",
            "dtype": "float16",
            "direct_gpu_load": True,
            "checkpoint": str(SAM3_CHECKPOINT),
        },
    ]
    if payload.get("include_official_fp32", True) and Path(SAM3_CHECKPOINT_FP32).is_file():
        configs.append(
            {
                "name": "official float32 .pt checkpoint",
                "dtype": "float32",
                "direct_gpu_load": False,
                "checkpoint": str(SAM3_CHECKPOINT_FP32),
            }
        )
    return configs


def run(payload: dict[str, Any], ctx) -> dict[str, Any]:
    from ..detection.sam3 import Sam3Options, build_sam3_predictor, clear_predictor_cache
    from ..imaging import list_images, read_rgb_array
    from ..runtime import PerfSettings, apply_perf_settings, get_torch

    torch = get_torch()
    device = str(payload.get("device") or "cuda:0")
    prompt = str(payload.get("prompt") or "face. person.")
    confidence = float(payload.get("confidence", 0.5))
    warmup = int(payload.get("warmup", 1))
    repeats = max(1, int(payload.get("repeats", 3)))

    images = payload.get("images")
    if not images:
        folder = payload.get("image_folder")
        images = list_images(folder)[: int(payload.get("limit", 8))] if folder else []
    images = [p for p in images if os.path.isfile(p)]
    if not images:
        return {"ok": False, "error": "No benchmark images were provided."}

    perf = PerfSettings.from_dict(payload.get("perf"))
    apply_perf_settings(perf, device)

    arrays = {path: read_rgb_array(path) for path in images}
    configs = _configurations(payload)
    save_previews = bool(payload.get("save_previews", True))
    preview_dir = ensure_dir(Path(payload.get("preview_dir") or (REPORTS_DIR / "precision")))

    reference_detections: dict[str, list] = {}
    report: list[dict[str, Any]] = []

    ctx.set_total(len(configs) * len(images))
    for config in configs:
        ctx.check_cancel()
        name = config["name"]
        ctx.status(f"Loading {name}", force=True)
        clear_predictor_cache()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()

        options = Sam3Options(
            device=device,
            dtype=config.get("dtype", "bfloat16"),
            checkpoint=config.get("checkpoint", str(SAM3_CHECKPOINT)),
            direct_gpu_load=bool(config.get("direct_gpu_load", True)),
            chunked_masks=bool(perf.chunked_mask_upsample),
            mask_chunk=int(perf.mask_chunk_size),
            autocast=bool(config.get("autocast", perf.autocast)),
            attention_backend=perf.attention_backend,
            compile_backbone=bool(config.get("compile", False)),
            compile_mode=perf.compile_mode,
            channels_last=bool(config.get("channels_last", False)),
        )
        load_start = time.time()
        try:
            predictor = build_sam3_predictor(options, cache=False, log=ctx.log)
        except Exception as exc:
            report.append({"name": name, "error": f"{type(exc).__name__}: {exc}"})
            ctx.status(f"{name}: failed to load ({exc})", level="error", force=True)
            continue
        load_seconds = time.time() - load_start
        weights_mb = (torch.cuda.memory_allocated() - baseline) / 1024**2

        for _ in range(max(0, warmup)):
            predictor.predict(arrays[images[0]], prompt, confidence, need_masks=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        per_image: list[dict[str, Any]] = []
        for path in images:
            ctx.check_cancel()
            array = arrays[path]
            timings = []
            detections = []
            for _ in range(repeats):
                start = time.time()
                detections = predictor.predict(array, prompt, confidence, need_masks=True)
                torch.cuda.synchronize()
                timings.append(time.time() - start)
            entry: dict[str, Any] = {
                "image": os.path.basename(path),
                "seconds": min(timings),
                "seconds_mean": sum(timings) / len(timings),
                "detections": len(detections),
                "scores": [round(float(d.score), 5) for d in detections],
                "mask_pixels": [int(d.mask_pixels) for d in detections],
            }
            if config.get("reference"):
                reference_detections[path] = detections
            elif path in reference_detections:
                entry["matches"] = _match_detections(reference_detections[path], detections)

            if save_previews:
                from PIL import Image as PILImage

                from ..detection.annotate import annotate_detections

                slug = "".join(c if c.isalnum() else "_" for c in name)[:40]
                target = preview_dir / f"{Path(path).stem}__{slug}.jpg"
                PILImage.fromarray(annotate_detections(array, detections)).save(
                    target, quality=92, subsampling=0
                )
                entry["preview"] = str(target)
            per_image.append(entry)
            ctx.advance(f"{name}: {os.path.basename(path)} {entry['seconds'] * 1000:.0f} ms")

        peak_mb = torch.cuda.max_memory_allocated() / 1024**2
        latencies = [e["seconds"] for e in per_image]
        mask_ious = [
            m["mask_iou"]
            for e in per_image
            for m in e.get("matches", [])
            if not np.isnan(m["mask_iou"])
        ]
        box_ious = [
            m["box_iou"]
            for e in per_image
            for m in e.get("matches", [])
            if not np.isnan(m["box_iou"])
        ]
        score_deltas = [
            abs(m["score_delta"])
            for e in per_image
            for m in e.get("matches", [])
            if not np.isnan(m["score_delta"])
        ]
        report.append(
            {
                "name": name,
                "dtype": config.get("dtype"),
                "checkpoint": os.path.basename(config.get("checkpoint", "")),
                "reference": bool(config.get("reference")),
                "load_seconds": round(load_seconds, 3),
                "weights_mb": round(weights_mb, 1),
                "peak_mb": round(peak_mb, 1),
                "latency_ms": round(1000 * sum(latencies) / len(latencies), 2),
                "latency_min_ms": round(1000 * min(latencies), 2),
                "detections_total": sum(e["detections"] for e in per_image),
                "mask_iou_mean": round(float(np.mean(mask_ious)), 6) if mask_ious else None,
                "mask_iou_min": round(float(np.min(mask_ious)), 6) if mask_ious else None,
                "box_iou_mean": round(float(np.mean(box_ious)), 6) if box_ious else None,
                "score_delta_max": round(float(np.max(score_deltas)), 6) if score_deltas else None,
                "images": per_image,
            }
        )

        predictor.unload()
        del predictor
        clear_predictor_cache()
        torch.cuda.empty_cache()

    return {
        "ok": True,
        "prompt": prompt,
        "confidence": confidence,
        "device": device,
        "images": [os.path.basename(p) for p in images],
        "image_paths": images,
        "configs": report,
        "preview_dir": str(preview_dir),
        "message": f"Benchmarked {len(report)} configuration(s) over {len(images)} image(s).",
    }
