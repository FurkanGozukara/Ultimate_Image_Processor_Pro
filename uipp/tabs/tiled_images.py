"""Generate Tiled Images tab."""

from __future__ import annotations

from typing import Callable

import gradio as gr

from ..constants import RESAMPLE_CHOICES
from ..jobs.tiles import TOO_SMALL_CHOICES, TOO_SMALL_SKIP
from ..paths import normalize_user_path
from ..runtime import cpu_count
from ..ui.folder_picker import folder_input, open_folder_button
from ..ui.helpers import scan_folder, scanning_card
from ..ui.run_panel import build_run_panel, early_error, stream_into_panel
from ..ui.theme import ButtonPalette
from .common import output_format_controls, scan_options
from .shared import SharedUI

TITLE = "Generate Tiled Images"


def build(shared: SharedUI) -> Callable[[], None]:
    palette = ButtonPalette(start=5)
    cancel = shared.cancel_token("tiles")

    gr.Markdown(
        "## Generate Tiled Images\n"
        "Slices each photo into an overlapping N×N grid of fixed-size tiles. Because the "
        "tiles are cut at native resolution (never upscaled) this is a good way to turn "
        "a handful of very large photos into a high-detail training set.",
        elem_classes=["uipp-help"],
    )

    with gr.Row():
        with gr.Column(scale=1):
            with gr.Group():
                input_folder = shared.track(
                    "tiles_input_folder",
                    folder_input("Input folder", info="Photos to slice."),
                )
                input_scan = gr.HTML(value=scan_folder(None), padding=False)
                recursive, include_exotic = scan_options(shared, "tiles")
                output_folder = shared.track(
                    "tiles_output_folder",
                    folder_input("Output folder", info="Must differ from the input folder."),
                )

            def _scan(folder, recurse, exotic):
                yield scanning_card(folder or "")
                yield scan_folder(
                    normalize_user_path(folder),
                    recursive=bool(recurse),
                    include_exotic=bool(exotic),
                )

            for trigger in (input_folder.change, recursive.change, include_exotic.change):
                trigger(
                    fn=_scan,
                    inputs=[input_folder, recursive, include_exotic],
                    outputs=[input_scan],
                    api_visibility="private",
                    trigger_mode="always_last",
                    show_progress="hidden",
                )

            with gr.Group():
                with gr.Row():
                    grid_count = shared.track(
                        "tiles_grid_count",
                        gr.Dropdown(
                            choices=["1", "4", "9", "16", "25", "36"],
                            value="9",
                            label="Tiles per image",
                            info=(
                                "Must be a perfect square: 9 means a 3×3 grid. Tiles "
                                "overlap automatically so the whole image is covered."
                            ),
                        ),
                    )
                    tile_resolution = shared.track(
                        "tiles_resolution",
                        gr.Textbox(
                            label="Tile size",
                            value="1024x1024",
                            placeholder="1024x1024",
                            info="Exact pixel size of each tile, cut at native resolution.",
                        ),
                    )
                with gr.Row():
                    too_small = shared.track(
                        "tiles_too_small",
                        gr.Dropdown(
                            choices=TOO_SMALL_CHOICES,
                            value=TOO_SMALL_SKIP,
                            label="If the image is smaller than one tile",
                            info=(
                                "'Skip' keeps quality intact. 'Upscale' guarantees output "
                                "for every image but invents pixels. 'Shrink the tile' "
                                "produces smaller tiles for those images only."
                            ),
                        ),
                    )
                    resample = shared.track(
                        "tiles_resample",
                        gr.Dropdown(
                            choices=RESAMPLE_CHOICES,
                            value="lanczos",
                            label="Upscaling filter",
                            info="Only used by the 'Upscale' policy.",
                        ),
                    )

            save_as_png, jpeg_quality, png_compress = output_format_controls(
                shared, "tiles", default_jpeg_quality=92
            )
            with gr.Row():
                overwrite = shared.track(
                    "tiles_overwrite",
                    gr.Checkbox(label="Overwrite existing tiles", value=False),
                )
                workers = shared.track(
                    "tiles_workers",
                    gr.Slider(
                        minimum=1,
                        maximum=max(2, cpu_count()),
                        step=1,
                        value=min(8, max(2, cpu_count() // 2)),
                        label="Parallel workers",
                        info="Tiling is CPU and disk bound; more workers help until the disk saturates.",
                    ),
                )

        with gr.Column(scale=1):
            panel = build_run_panel(
                TITLE,
                cancel,
                palette,
                start_label="▶ Generate tiles",
                idle_message="Ready to tile.",
            )
            open_folder_button(
                "Open output folder", output_folder, panel.log, elem_classes=palette.next()
            )


    def wire() -> None:
        run_inputs = [
            input_folder,
            output_folder,
            grid_count,
            tile_resolution,
            too_small,
            resample,
            save_as_png,
            jpeg_quality,
            png_compress,
            overwrite,
            workers,
            recursive,
            include_exotic,
            shared.get("use_subprocess"),
        ]

        def run(
            in_folder,
            out_folder,
            grid,
            resolution,
            small_policy,
            resample_name,
            png,
            quality,
            compress,
            do_overwrite,
            worker_count,
            recurse,
            exotic,
            use_subprocess,
        ):
            in_folder = normalize_user_path(in_folder)
            out_folder = normalize_user_path(out_folder)
            if not in_folder:
                yield early_error(panel, "Please choose an input folder.")
                return
            if not out_folder:
                yield early_error(panel, "Please choose an output folder.")
                return

            payload = {
                "input_folder": in_folder,
                "output_folder": out_folder,
                "grid_count": int(grid),
                "tile_resolution": resolution,
                "too_small": small_policy,
                "resample": resample_name,
                "save_as_png": bool(png),
                "jpeg_quality": int(quality),
                "png_compress_level": int(compress),
                "overwrite": bool(do_overwrite),
                "workers": int(worker_count),
                "recursive": bool(recurse),
                "include_exotic": bool(exotic),
            }
            yield from stream_into_panel(
                panel, "tiles", payload, use_subprocess=bool(use_subprocess), console_label="tiles"
            )

        panel.start.click(
            fn=run, inputs=run_inputs, outputs=panel.outputs, api_name="generate_tiled_images"
        )

    return wire
