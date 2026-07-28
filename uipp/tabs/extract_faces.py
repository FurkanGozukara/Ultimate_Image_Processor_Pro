"""Extract Faces tab: cut every detected instance out of a folder of photos."""

from __future__ import annotations

from typing import Callable, Any

import gradio as gr

from ..constants import PADDING_UNITS, REGION_BEST
from ..paths import normalize_user_path
from ..runtime import parse_gpu_ids
from ..ui.folder_picker import folder_input, open_folder_button
from ..ui.helpers import scan_folder, scanning_card
from ..ui.run_panel import build_run_panel, early_error, stream_into_panel
from ..ui.theme import ButtonPalette
from .common import (
    build_detection_controls,
    detector_payload_from_values,
    output_format_controls,
    scan_options,
)
from .shared import SharedUI, perf_from_values

TITLE = "Extract Faces"


def build(shared: SharedUI) -> Callable[[], None]:
    palette = ButtonPalette(start=4)
    cancel = shared.cancel_token("extract")

    gr.Markdown(
        "## Extract Faces / Objects\n"
        "Cuts the detected region out of each photo and saves it as its own image — "
        "ideal for building a face dataset. Unlike the Image Cropper this does **not** "
        "force an aspect ratio: you get the detection box plus whatever padding you ask "
        "for.",
        elem_classes=["uipp-help"],
    )

    with gr.Row():
        with gr.Column(scale=1):
            with gr.Group():
                input_folder = shared.track(
                    "extract_input_folder",
                    folder_input("Input folder", info="Photos to extract from."),
                )
                input_scan = gr.HTML(value=scan_folder(None), padding=False)
                recursive, include_exotic = scan_options(shared, "extract")
                output_folder = shared.track(
                    "extract_output_folder",
                    folder_input("Output folder", info="Where the crops are written."),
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
                detection = build_detection_controls(
                    shared,
                    "extract",
                    default_prompt="face.",
                    default_class="yolov12l-face.pt",
                    default_region=REGION_BEST,
                )
                save_every = shared.track(
                    "extract_save_every_instance",
                    gr.Checkbox(
                        label="Save every detected instance as its own file",
                        value=True,
                        info=(
                            "On: a group photo of five people yields five crops "
                            "(`photo_1.png` … `photo_5.png`). Off: one crop, chosen by "
                            "the 'Which detections to use' setting above."
                        ),
                    ),
                )

            with gr.Group():
                with gr.Row():
                    padding_value = shared.track(
                        "extract_padding_value",
                        gr.Slider(
                            minimum=-50,
                            maximum=500,
                            step=1,
                            value=0,
                            label="Padding",
                            info=(
                                "Extra room around the detection. Faces usually look "
                                "better with 15–30% of padding; negative values crop in."
                            ),
                        ),
                    )
                    padding_unit = shared.track(
                        "extract_padding_unit",
                        gr.Dropdown(
                            choices=PADDING_UNITS,
                            value="percent",
                            label="Padding unit",
                            info="`percent` scales with the face size — safer across mixed photos.",
                        ),
                    )
                    min_size = shared.track(
                        "extract_min_size",
                        gr.Slider(
                            minimum=0,
                            maximum=1024,
                            step=8,
                            value=0,
                            label="Minimum crop size (px)",
                            info=(
                                "Drops crops smaller than this on either axis — a quick way "
                                "to filter out tiny background faces. 0 keeps everything."
                            ),
                        ),
                    )

            save_as_png, jpeg_quality, png_compress = output_format_controls(shared, "extract")
            overwrite = shared.track(
                "extract_overwrite",
                gr.Checkbox(
                    label="Overwrite existing files",
                    value=False,
                    info="Off skips crops that already exist.",
                ),
            )

        with gr.Column(scale=1):
            panel = build_run_panel(
                TITLE,
                cancel,
                palette,
                start_label="▶ Extract",
                idle_message="Ready to extract.",
            )
            open_folder_button(
                "Open output folder", output_folder, panel.log, elem_classes=palette.next()
            )


    def wire() -> None:
        detection_inputs = detection.inputs()
        run_inputs = [
            input_folder,
            output_folder,
            save_every,
            padding_value,
            padding_unit,
            min_size,
            save_as_png,
            jpeg_quality,
            png_compress,
            overwrite,
            recursive,
            include_exotic,
            *detection_inputs,
            *shared.execution_components,
            shared.get("workers_per_device"),
            *shared.perf_components,
        ]

        def run(*values: Any):
            index = 0

            def take(count: int = 1):
                nonlocal index
                chunk = values[index : index + count]
                index += count
                return chunk[0] if count == 1 else list(chunk)

            in_folder = normalize_user_path(take())
            out_folder = normalize_user_path(take())
            every = take()
            pad_value = take()
            pad_unit = take()
            minimum = take()
            png = take()
            quality = take()
            compress = take()
            do_overwrite = take()
            recurse = take()
            exotic = take()
            detection_values = take(len(detection_inputs))
            use_subprocess = take()
            gpu_text = take()
            workers = take()
            perf_values = take(len(shared.perf_components))

            if not in_folder:
                yield early_error(panel, "Please choose an input folder.")
                return
            if not out_folder:
                yield early_error(panel, "Please choose an output folder.")
                return

            perf = perf_from_values(perf_values)
            devices = (
                ["cpu"]
                if str(gpu_text).strip().lower() == "cpu"
                else [f"cuda:{i}" for i in parse_gpu_ids(gpu_text)]
            )
            detector_payload, prompt, region, pick = detector_payload_from_values(
                detection_values, perf, devices[0]
            )

            payload = {
                "input_folder": in_folder,
                "output_folder": out_folder,
                "save_every_instance": bool(every),
                "padding_value": float(pad_value),
                "padding_unit": pad_unit,
                "min_size": int(minimum),
                "save_as_png": bool(png),
                "jpeg_quality": int(quality),
                "png_compress_level": int(compress),
                "overwrite": bool(do_overwrite),
                "recursive": bool(recurse),
                "include_exotic": bool(exotic),
                "region_mode": region,
                "pick_strategy": pick,
                "prompt": prompt,
                "detector": detector_payload,
                "devices": devices,
                "workers_per_device": int(workers),
            }
            yield from stream_into_panel(
                panel,
                "extract_faces",
                payload,
                use_subprocess=bool(use_subprocess),
                compile_requested=bool(perf.torch_compile),
                console_label="extract",
            )

        panel.start.click(
            fn=run, inputs=run_inputs, outputs=panel.outputs, api_name="extract_faces"
        )

    return wire
