"""Image Resizer tab: scale images to exact pixel sizes."""

from __future__ import annotations

from typing import Callable, Any

import gradio as gr

from ..constants import RESAMPLE_CHOICES
from ..jobs.resize import CENTER_CHOICES, CENTER_FACE, CENTER_IMAGE, FIT_CHOICES, FIT_CROP, FIT_PAD
from ..paths import normalize_user_path
from ..runtime import cpu_count, parse_gpu_ids
from ..ui.folder_picker import folder_input, open_folder_button
from ..ui.helpers import idle_status, scan_resize_input, scanning_card
from ..ui.run_panel import build_run_panel, early_error, stream_into_panel
from ..ui.theme import ButtonPalette
from .common import build_detection_controls, detector_payload_from_values, output_format_controls
from .shared import SharedUI, perf_from_values

TITLE = "Image Resizer"


def build(shared: SharedUI) -> Callable[[], None]:
    palette = ButtonPalette(start=2)
    cancel = shared.cancel_token("resize")

    gr.Markdown(
        "## Image Resizer\n"
        "Writes every input image at one or more exact pixel sizes. Point it at a plain "
        "folder of pictures **or** at an Image Cropper output folder — the layout is "
        "detected automatically and shown below the input box, so you always know what "
        "will be read before you press start.",
        elem_classes=["uipp-help"],
    )

    with gr.Row():
        with gr.Column(scale=1):
            with gr.Group():
                resolutions = shared.track(
                    "resize_resolutions",
                    gr.Textbox(
                        label="Output resolutions",
                        value="1024x1024",
                        placeholder="1024x1024, 1280x720",
                        info=(
                            "Comma-separated `WIDTHxHEIGHT`. Each input image is written "
                            "once per resolution into `<output>/<WxH>/`."
                        ),
                    ),
                )
                input_folder = shared.track(
                    "resize_input_folder",
                    folder_input(
                        "Input folder",
                        info=(
                            "Either a folder of images, or an Image Cropper output folder "
                            "containing `1024x1024`-style sub-folders."
                        ),
                    ),
                )
                input_scan = gr.HTML(value=scan_resize_input(None, None), padding=False)
                output_folder = shared.track(
                    "resize_output_folder",
                    folder_input("Output folder", info="Created if missing."),
                )

            def _scan(folder, res_text):
                yield scanning_card(folder or "")
                yield scan_resize_input(normalize_user_path(folder), res_text)

            for trigger in (input_folder.change, resolutions.change):
                trigger(
                    fn=_scan,
                    inputs=[input_folder, resolutions],
                    outputs=[input_scan],
                    api_visibility="private",
                    trigger_mode="always_last",
                    show_progress="hidden",
                )

            with gr.Group():
                fit_mode = shared.track(
                    "resize_fit_mode",
                    gr.Radio(
                        choices=FIT_CHOICES,
                        value=FIT_CROP,
                        label="How to reach the target size",
                        info=(
                            "**Crop to fill** keeps the aspect ratio and trims the "
                            "overflow (no bars, some content lost). **Fit inside** keeps "
                            "everything and pads with a background colour. **Stretch** "
                            "distorts the image and is almost never what you want."
                        ),
                    ),
                )
                with gr.Row():
                    center_mode = shared.track(
                        "resize_center_mode",
                        gr.Dropdown(
                            choices=CENTER_CHOICES,
                            value=CENTER_IMAGE,
                            label="Centre the crop on",
                            info=(
                                "'Detected face / subject' runs a detector first and keeps "
                                "the subject in frame — much better for portraits, but "
                                "slower because it loads a model."
                            ),
                        ),
                    )
                    pad_color = shared.track(
                        "resize_pad_color",
                        gr.ColorPicker(
                            value="#ffffff",
                            label="Background colour",
                            info="Used by 'Fit inside'.",
                        ),
                    )
                    resample = shared.track(
                        "resize_resample",
                        gr.Dropdown(
                            choices=RESAMPLE_CHOICES,
                            value="lanczos",
                            label="Resampling filter",
                            info="Lanczos gives the sharpest downscale for photos.",
                        ),
                    )

            with gr.Accordion(
                "Subject detection (only used by 'Detected face / subject')", open=False
            ):
                detection = build_detection_controls(
                    shared,
                    "resize",
                    default_prompt="face.",
                    default_class="yolov12l-face.pt",
                    with_region=False,
                )

            save_as_png, jpeg_quality, png_compress = output_format_controls(shared, "resize")

            with gr.Row():
                overwrite = shared.track(
                    "resize_overwrite",
                    gr.Checkbox(
                        label="Overwrite existing files",
                        value=False,
                        info="Off makes re-runs cheap: existing outputs are skipped.",
                    ),
                )
                recursive = shared.track(
                    "resize_recursive",
                    gr.Checkbox(
                        label="Search sub-folders",
                        value=False,
                        info="Only applies to a plain input folder.",
                    ),
                )
                include_exotic = shared.track(
                    "resize_include_exotic",
                    gr.Checkbox(label="Include RAW / HEIC / PSD extensions", value=False),
                )
            workers = shared.track(
                "resize_workers",
                gr.Slider(
                    minimum=1,
                    maximum=max(2, cpu_count()),
                    step=1,
                    value=min(8, max(2, cpu_count() // 2)),
                    label="Parallel workers",
                    info=(
                        "Resizing is CPU-bound, so more workers help right up to your core "
                        "count. When 'Detected face / subject' is on, each worker also "
                        "loads its own detector, so keep this small in that mode."
                    ),
                ),
            )

        with gr.Column(scale=1):
            panel = build_run_panel(
                TITLE,
                cancel,
                palette,
                start_label="▶ Resize images",
                idle_message="Ready to resize.",
            )
            open_folder_button(
                "Open output folder", output_folder, panel.log, elem_classes=palette.next()
            )


    def wire() -> None:
        detection_inputs = detection.inputs()
        run_inputs = [
            input_folder,
            output_folder,
            resolutions,
            fit_mode,
            center_mode,
            pad_color,
            resample,
            save_as_png,
            jpeg_quality,
            png_compress,
            overwrite,
            recursive,
            include_exotic,
            workers,
            *detection_inputs,
            *shared.execution_components,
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
            res_text = take()
            mode = take()
            centre = take()
            color = take()
            resample_name = take()
            png = take()
            quality = take()
            compress = take()
            do_overwrite = take()
            recurse = take()
            exotic = take()
            worker_count = take()
            detection_values = take(len(detection_inputs))
            use_subprocess = take()
            gpu_text = take()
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
            detector_payload, prompt, _region, _pick = detector_payload_from_values(
                detection_values, perf, devices[0], with_region=False
            )

            payload = {
                "input_folder": in_folder,
                "output_folder": out_folder,
                "resolutions": res_text,
                "fit_mode": mode,
                "center_mode": centre,
                "pad_color": color,
                "resample": resample_name,
                "save_as_png": bool(png),
                "jpeg_quality": int(quality),
                "png_compress_level": int(compress),
                "overwrite": bool(do_overwrite),
                "recursive": bool(recurse),
                "include_exotic": bool(exotic),
                "workers": int(worker_count),
                "prompt": prompt,
                "detector": detector_payload,
                "devices": devices,
            }
            yield from stream_into_panel(
                panel,
                "resize",
                payload,
                use_subprocess=bool(use_subprocess),
                compile_requested=bool(perf.torch_compile),
                console_label="resizer",
            )

        panel.start.click(
            fn=run, inputs=run_inputs, outputs=panel.outputs, api_name="resize_images"
        )

    return wire
