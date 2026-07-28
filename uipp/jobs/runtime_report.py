"""Runtime probe job: reports GPU / torch / toolchain status without keeping VRAM.

Run in a subprocess so that simply looking at the Performance tab never leaves a
CUDA context behind in the Gradio process.
"""

from __future__ import annotations

from typing import Any


def run(payload: dict[str, Any], ctx) -> dict[str, Any]:
    from ..runtime import describe_runtime

    ctx.status("Importing torch", force=True)
    info = describe_runtime()

    ctx.status("Probing the native build toolchain", force=True)
    try:
        from ..compile_support import toolchain_status

        status = toolchain_status(force=True)
        info["torch_compile"] = {
            "ok": bool(status.ok),
            "detail": status.detail,
            "platform": getattr(status, "platform", ""),
            "cuda_root": getattr(status, "cuda_root", ""),
            "compiler": getattr(status, "compiler_path", ""),
            "ninja": getattr(status, "ninja_path", ""),
            "cache": getattr(status, "cache_root", ""),
        }
    except Exception as exc:  # pragma: no cover
        info["torch_compile"] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}

    if payload.get("check_backends", True):
        from ..detection.status import sam2_status, sam3_status, yolo_status

        info["backends"] = {
            "sam3": sam3_status() or "ready",
            "sam2_gdino": sam2_status() or "ready",
            "yolo": yolo_status() or "ready",
        }

    return {"ok": True, "info": info, "message": "Runtime report complete."}
