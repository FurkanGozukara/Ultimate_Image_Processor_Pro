"""Assemble the whole Gradio application.

Nothing in this module (or anything it imports at module scope) touches torch,
so starting the UI costs no VRAM at all.  The first CUDA context in the whole
system is created inside a job - usually inside a throw-away subprocess.
"""

from __future__ import annotations

import gradio as gr

from . import __version__
from .paths import FAVICON_PATH
from .presets import PresetRegistry
from .tabs import (
    extract_faces,
    find_duplicates,
    image_cropper,
    image_resizer,
    move_lowres,
    performance,
    rename_files,
    segmentation,
    tiled_images,
)
from .tabs.shared import SharedUI
from .ui.preset_bar import build_preset_bar, wire_presets
from .ui.theme import APP_CSS

APP_TITLE = "Ultimate Image Processing Toolkit by SECourses"

# Gradio's page template ships no <link rel="icon">, so browsers only guess at
# /favicon.ico - and Chrome ignores an SVG served that way unless the type is
# declared.  Stating it explicitly is what makes the icon show up everywhere.
FAVICON_HEAD = '<link rel="icon" type="image/svg+xml" href="/favicon.ico">'


def build_app() -> gr.Blocks:
    """Build the Blocks graph.  Call ``.launch()`` on the result."""

    registry = PresetRegistry.empty("uipp")
    shared = SharedUI(registry=registry)

    with gr.Blocks(title=APP_TITLE) as demo:
        gr.Markdown(
            f"# {APP_TITLE} - V{__version__}\n"
            "SAM 3.1 concept segmentation, YOLO detection, smart cropping, resizing, "
            "tiling and duplicate removal in one place. "
            "<https://www.patreon.com/posts/120352012>",
            elem_classes=["uipp-title"],
        )
        preset_bar = build_preset_bar()

        wires = []
        with gr.Tabs():
            with gr.Tab("Image Cropper"):
                wires.append(image_cropper.build(shared))
            with gr.Tab("Segmentation"):
                wires.append(segmentation.build(shared))
            with gr.Tab("Extract Faces"):
                wires.append(extract_faces.build(shared))
            with gr.Tab("Image Resizer"):
                wires.append(image_resizer.build(shared))
            with gr.Tab("Generate Tiled Images"):
                wires.append(tiled_images.build(shared))
            with gr.Tab("Find Duplicates"):
                wires.append(find_duplicates.build(shared))
            with gr.Tab("Move Low-Res Files"):
                wires.append(move_lowres.build(shared))
            with gr.Tab("Rename Files"):
                wires.append(rename_files.build(shared))
            with gr.Tab("Performance & VRAM"):
                # Built last but referenced by every other tab: the global
                # execution/acceleration controls live here, which is why the
                # other tabs defer their event wiring.
                performance.build(shared)

        for wire in wires:
            if callable(wire):
                wire()

        on_startup, startup_outputs = wire_presets(preset_bar, registry)
        # show_progress="hidden": this event writes to ~150 components at once and
        # the per-component progress overlay would otherwise be left frozen on
        # every control that lives in a tab which is not currently visible.
        demo.load(
            fn=on_startup,
            outputs=startup_outputs,
            api_visibility="private",
            show_progress="hidden",
        )

    return demo


def launch(
    *,
    share: bool = False,
    inbrowser: bool = True,
    server_port: int | None = None,
    server_name: str | None = None,
    quiet: bool = False,
) -> None:
    """Build and launch the app with the project theme and CSS."""

    demo = build_app()
    # Gradio routes its own start-up banner through logging, which this app turns
    # down to WARNING so third-party chatter does not bury the progress lines.
    # Print the URL ourselves so it is always visible.
    _, local_url, share_url = demo.launch(
        share=share,
        inbrowser=inbrowser,
        server_port=server_port,
        server_name=server_name,
        theme=gr.themes.Ocean(),
        css=APP_CSS,
        # Gradio 404s on a missing favicon instead of falling back, so only pass
        # ours when it is actually on disk.
        favicon_path=str(FAVICON_PATH) if FAVICON_PATH.is_file() else None,
        head=FAVICON_HEAD if FAVICON_PATH.is_file() else None,
        quiet=True,
        show_error=True,
        prevent_thread_lock=True,
    )
    if not quiet:
        print(flush=True)
        print(f"  {APP_TITLE} V{__version__}")
        print(f"  Local URL:  {local_url}", flush=True)
        if share_url:
            print(f"  Public URL: {share_url}")
        print("  Press Ctrl+C to stop.")
        print(flush=True)
    try:
        demo.block_thread()
    except (KeyboardInterrupt, OSError):
        print("\nShutting down.")
        demo.close()
