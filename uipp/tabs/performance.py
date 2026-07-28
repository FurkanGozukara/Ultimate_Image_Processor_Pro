"""Performance & VRAM tab: execution mode, acceleration switches, diagnostics."""

from __future__ import annotations

import json
from typing import Any

import gradio as gr

from ..paths import CACHE_DIR, PRESETS_DIR, REPO_ROOT
from ..subprocess_runner import run_job
from ..ui.folder_picker import open_in_file_manager
from ..ui.theme import ButtonPalette
from .shared import SharedUI, build_execution_controls, build_performance_controls

TITLE = "Performance & VRAM"


def build(shared: SharedUI) -> None:
    palette = ButtonPalette(start=1)

    gr.Markdown(
        "## Performance & VRAM\n"
        "Everything on this tab applies to **every** other tab, and is saved with your "
        "presets. The shipped defaults are the fastest configuration that still matches "
        "the reference model output — you only need to come here to trade quality for "
        "memory, or to try `torch.compile`.",
        elem_classes=["uipp-help"],
    )

    with gr.Row():
        with gr.Column(scale=1):
            with gr.Group():
                gr.Markdown("### Execution")
                build_execution_controls(shared)
        with gr.Column(scale=1):
            with gr.Group():
                gr.Markdown("### Folders")
                gr.Markdown(
                    f"- Project root: `{REPO_ROOT}`\n"
                    f"- Presets: `{PRESETS_DIR}`\n"
                    f"- Compile / inductor cache: `{CACHE_DIR}`",
                    elem_classes=["uipp-help"],
                )
                with gr.Row():
                    open_presets = gr.Button(
                        "🗂 Open presets folder", elem_classes=palette.next(), size="lg"
                    )
                    open_cache = gr.Button(
                        "🗂 Open cache folder", elem_classes=palette.next(), size="lg"
                    )
                folder_status = gr.Markdown("")

    with gr.Group():
        gr.Markdown("### Acceleration")
        build_performance_controls(shared)

    gr.Markdown("### Diagnostics")
    with gr.Row():
        probe_button = gr.Button(
            "🔍 Probe runtime (torch, GPU, Triton, compiler)",
            elem_classes=palette.next(),
            size="lg",
        )
        free_button = gr.Button(
            "🧹 Unload models and release VRAM", elem_classes=palette.next(), size="lg"
        )
    report = gr.Markdown(
        "Press **Probe runtime** to import torch in a throw-away subprocess and report "
        "what this machine can do. The Gradio process itself stays free of CUDA."
    )

    open_presets.click(
        fn=lambda: open_in_file_manager(str(PRESETS_DIR)),
        outputs=[folder_status],
        api_visibility="private",
    )
    open_cache.click(
        fn=lambda: open_in_file_manager(str(CACHE_DIR)),
        outputs=[folder_status],
        api_visibility="private",
    )

    def probe(use_subprocess: bool):
        yield "⏳ Importing torch and probing the toolchain…"
        result = run_job("runtime_report", {}, use_subprocess=bool(use_subprocess))
        if not result.get("ok"):
            yield f"❌ {result.get('error', 'probe failed')}"
            return
        yield _format_report(result.get("info") or {})

    probe_button.click(
        fn=probe,
        inputs=[shared.get("use_subprocess")],
        outputs=[report],
        api_name="runtime_report",
    )

    def free_vram(gpu_text: str):
        from ..runtime import (
            allocated_vram_mb,
            reserved_vram_mb,
            torch_is_loaded,
        )

        if not torch_is_loaded():
            return (
                "✅ Nothing to release: torch has never been imported in the Gradio "
                "process, so it holds no CUDA context at all. This is what subprocess "
                "mode buys you."
            )

        from ..detection.manager import unload_all
        from ..jobs import other_jobs_running

        if other_jobs_running():
            return (
                "⏳ A task is running in this process right now. Its model is left "
                "alone so the run does not fail — press this again once it finishes."
            )

        device = (str(gpu_text or "0").split(",")[0] or "0").strip()
        before_alloc = allocated_vram_mb(device)
        before_reserved = reserved_vram_mb(device)
        released = unload_all()
        after_alloc = allocated_vram_mb(device)
        after_reserved = reserved_vram_mb(device)

        lines = ["#### Released"]
        if released:
            lines += [f"- {name}" for name in released]
        else:
            lines.append("- No model was loaded in this process.")
        lines += [
            "",
            f"- Model weights on GPU {device}: **{before_alloc:.0f} MB → {after_alloc:.0f} MB**",
            f"- Allocator reserve on GPU {device}: **{before_reserved:.0f} MB → "
            f"{after_reserved:.0f} MB**",
        ]
        if after_reserved > 1.0:
            lines.append(
                "\nThe remaining reserve is the CUDA context and torch's own buffers, "
                "which only a process exit returns — that is what subprocess mode does."
            )
        return "\n".join(lines)

    free_button.click(
        fn=free_vram,
        inputs=[shared.get("gpu_ids")],
        outputs=[report],
        api_visibility="private",
    )


def _format_report(info: dict[str, Any]) -> str:
    lines = [
        "#### Runtime",
        f"- Python `{info.get('python')}` on `{info.get('platform')}`",
        f"- torch `{info.get('torch')}` (CUDA `{info.get('torch_cuda')}`)",
        f"- CUDA available: **{info.get('cuda_available')}**",
    ]
    for device in info.get("devices") or []:
        lines.append(
            f"  - GPU {device['index']}: **{device['name']}** — "
            f"compute {device['capability']}, {device['total_gb']} GB"
        )
    lines.append("")
    lines.append("#### Optional accelerators")
    for key in ("triton", "flash_attn", "xformers", "sageattention", "torchao"):
        if key in info:
            lines.append(f"- `{key}`: {info[key]}")

    compile_info = info.get("torch_compile") or {}
    lines.append("")
    lines.append("#### torch.compile toolchain")
    lines.append(f"- Usable: **{compile_info.get('ok')}** — {compile_info.get('detail', '')}")
    for label, key in (
        ("CUDA root", "cuda_root"),
        ("Host compiler", "compiler"),
        ("ninja", "ninja"),
        ("Cache", "cache"),
    ):
        value = compile_info.get(key)
        if value:
            lines.append(f"- {label}: `{value}`")

    backends = info.get("backends") or {}
    if backends:
        lines.append("")
        lines.append("#### Model backends")
        for key, value in backends.items():
            mark = "✅" if value == "ready" else "⚠️"
            lines.append(f"- {mark} `{key}`: {value}")
    return "\n".join(lines)
