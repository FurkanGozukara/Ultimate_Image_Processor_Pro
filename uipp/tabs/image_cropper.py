"""Image Cropper tab: detect a subject and crop it to one or more aspect ratios."""

from __future__ import annotations

from typing import Any, Callable

import gradio as gr

from ..constants import PADDING_UNITS, REGION_UNION, RESAMPLE_CHOICES
from ..paths import normalize_user_path
from ..runtime import parse_gpu_ids
from ..ui.folder_picker import folder_input, open_folder_button
from ..ui.helpers import format_errors, idle_status, scan_folder, scanning_card, status_card
from ..ui.runner import progress_to_card, result_to_card, stream_job
from ..ui.theme import STOP_COLOR, ButtonPalette
from .common import (
    build_detection_controls,
    detector_payload_from_values,
    output_format_controls,
    scan_options,
)
from .shared import SharedUI, perf_from_values

TITLE = "Image Cropper"


def build(shared: SharedUI) -> Callable[[], None]:
    palette = ButtonPalette()
    cancel = shared.cancel_token("crop")

    gr.Markdown(
        "## Image Cropper\n"
        "Finds a subject in every photo of a folder and crops the **tightest box that "
        "matches each aspect ratio you ask for**, so the subject is never squashed and "
        "never cut off. Output goes to one sub-folder per aspect ratio "
        "(`1024x1024/`, `1280x720/`, …), which is exactly the layout the **Image "
        "Resizer** tab reads.",
        elem_classes=["uipp-help"],
    )

    with gr.Row():
        with gr.Column(scale=1):
            with gr.Group():
                input_folder = shared.track(
                    "crop_input_folder",
                    folder_input(
                        "Input folder",
                        info="Folder of photos to crop. Nothing in it is modified.",
                    ),
                )
                input_scan = gr.HTML(value=scan_folder(None), padding=False)
                recursive, include_exotic = scan_options(shared, "crop")
                output_folder = shared.track(
                    "crop_output_folder",
                    folder_input(
                        "Output folder",
                        info="Created if it does not exist. One sub-folder per aspect ratio.",
                    ),
                )

            def _scan(folder, recurse, exotic):
                yield scanning_card(folder or "")
                yield scan_folder(
                    normalize_user_path(folder), recursive=bool(recurse), include_exotic=bool(exotic)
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
                    shared, "crop", default_prompt="person.", default_class="person",
                    default_region=REGION_UNION,
                )

            with gr.Group():
                with gr.Row():
                    padding_value = shared.track(
                        "crop_padding_value",
                        gr.Slider(
                            minimum=-50,
                            maximum=400,
                            step=0.5,
                            value=0,
                            label="Padding around the subject",
                            info=(
                                "Breathing room added to the detected box **before** the "
                                "aspect ratio is applied, so the ratio is always exact. "
                                "Negative values crop in tighter."
                            ),
                        ),
                    )
                    padding_unit = shared.track(
                        "crop_padding_unit",
                        gr.Dropdown(
                            choices=PADDING_UNITS,
                            value="percent",
                            label="Padding unit",
                            info=(
                                "`percent` scales with the subject (safe for mixed image "
                                "sizes); `pixel` adds a fixed amount."
                            ),
                        ),
                    )

            save_as_png, jpeg_quality, png_compress = output_format_controls(shared, "crop")

            with gr.Row():
                overwrite = shared.track(
                    "crop_overwrite",
                    gr.Checkbox(
                        label="Overwrite existing files",
                        value=False,
                        info="Off skips any image whose crops already exist - safe to re-run.",
                    ),
                )
                skip_no_detection = shared.track(
                    "crop_skip_no_detection",
                    gr.Checkbox(
                        label="Silently skip images with no detection",
                        value=False,
                        info="Off reports them as failures so you can see what was missed.",
                    ),
                )

            with gr.Accordion("Save annotated previews", open=False):
                save_detected = shared.track(
                    "crop_save_detected",
                    gr.Checkbox(
                        label="Also save a preview with the detections drawn on it",
                        value=False,
                        info=(
                            "Useful for checking prompts. Costs extra time because the "
                            "masks then have to be upsampled to full resolution."
                        ),
                    ),
                )
                detected_folder = shared.track(
                    "crop_detected_folder",
                    folder_input(
                        "Preview folder",
                        info="Where annotated previews are written.",
                    ),
                )

        with gr.Column(scale=1):
            status = gr.HTML(value=idle_status("Ready to crop."), padding=False)
            with gr.Group():
                aspect_ratios = shared.track(
                    "crop_aspect_ratios",
                    gr.Textbox(
                        label="Aspect ratios",
                        value="1024x1024",
                        placeholder="1024x1024, 1280x720, 1920x1080",
                        info=(
                            "Comma-separated `WIDTHxHEIGHT` targets. By default only the "
                            "**ratio** is used - the crop keeps the original pixels, so "
                            "nothing is upscaled. Tick 'Resize crops' below to also scale "
                            "them to that exact size."
                        ),
                    ),
                )
                with gr.Row():
                    resize_to_target = shared.track(
                        "crop_resize_to_target",
                        gr.Checkbox(
                            label="Resize crops to the exact target size",
                            value=False,
                            info=(
                                "Off keeps native resolution (recommended: crop first, "
                                "then resize in the Image Resizer tab so you can pick the "
                                "filter). On writes exactly WIDTHxHEIGHT pixels."
                            ),
                        ),
                    )
                    resample = shared.track(
                        "crop_resample",
                        gr.Dropdown(
                            choices=RESAMPLE_CHOICES,
                            value="lanczos",
                            label="Resampling filter",
                            info="Lanczos is the sharpest for downscaling photos.",
                        ),
                    )
            log = gr.Textbox(
                label="Log",
                lines=10,
                max_lines=18,
                interactive=False,
                buttons=["copy"],
            )
            errors = gr.Textbox(
                label="Problems",
                lines=6,
                interactive=False,
                visible=False,
                elem_classes=["uipp-errors"],
                buttons=["copy"],
            )
            with gr.Row():
                start_button = gr.Button("▶ Start cropping", elem_classes=palette.next(), size="lg")
                stop_button = gr.Button(
                    "■ Stop",
                    elem_classes=[STOP_COLOR, "uipp-big"],
                    size="lg",
                    interactive=False,
                )
            with gr.Row():
                clear_button = gr.Button("🧹 Clear log", elem_classes=palette.next(), size="lg")
                open_button = open_folder_button(
                    "Open output folder", output_folder, log, elem_classes=palette.next()
                )

    # ---------------------------------------------------------------- run --
    # Wiring is deferred: the global execution/performance controls live in a
    # later tab, so their components do not exist until every tab is built.
    def wire() -> None:
        detection_inputs = detection.inputs()
        run_inputs = [
            input_folder,
            output_folder,
            aspect_ratios,
            resize_to_target,
            resample,
            padding_value,
            padding_unit,
            save_as_png,
            jpeg_quality,
            png_compress,
            overwrite,
            skip_no_detection,
            save_detected,
            detected_folder,
            recursive,
            include_exotic,
            *detection_inputs,
            *shared.execution_components,
            shared.get("workers_per_device"),
            *shared.perf_components,
        ]

        def run(*values: Any):
            cancel.reset()
            index = 0

            def take(count: int = 1):
                nonlocal index
                chunk = values[index : index + count]
                index += count
                return chunk[0] if count == 1 else list(chunk)

            in_folder = normalize_user_path(take())
            out_folder = normalize_user_path(take())
            ratios = take()
            do_resize = take()
            resample_name = take()
            pad_value = take()
            pad_unit = take()
            png = take()
            quality = take()
            compress = take()
            do_overwrite = take()
            skip_missing = take()
            want_preview = take()
            preview_folder = normalize_user_path(take())
            recurse = take()
            exotic = take()
            detection_values = take(len(detection_inputs))
            use_subprocess = take()
            gpu_text = take()
            workers = take()
            perf_values = take(len(shared.perf_components))

            if not in_folder:
                yield {
                    status: status_card(
                        "error", f"{TITLE} not started", detail="Please choose an input folder."
                    ),
                    log: "Please choose an input folder.",
                    errors: gr.update(visible=True, value="Please choose an input folder."),
                    start_button: gr.update(interactive=True),
                    stop_button: gr.update(interactive=False),
                }
                return
            if not out_folder:
                yield {
                    status: status_card(
                        "error", f"{TITLE} not started", detail="Please choose an output folder."
                    ),
                    log: "Please choose an output folder.",
                    errors: gr.update(visible=True, value="Please choose an output folder."),
                    start_button: gr.update(interactive=True),
                    stop_button: gr.update(interactive=False),
                }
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
                "aspect_ratios": ratios,
                "resize_to_target": bool(do_resize),
                "resample": resample_name,
                "padding_value": float(pad_value),
                "padding_unit": pad_unit,
                "save_as_png": bool(png),
                "jpeg_quality": int(quality),
                "png_compress_level": int(compress),
                "overwrite": bool(do_overwrite),
                "skip_no_detection": bool(skip_missing),
                "save_detected": bool(want_preview),
                "detected_folder": preview_folder,
                "recursive": bool(recurse),
                "include_exotic": bool(exotic),
                "region_mode": region,
                "pick_strategy": pick,
                "prompt": prompt,
                "detector": detector_payload,
                "devices": devices,
                "workers_per_device": int(workers),
            }

            yield {
                status: status_card(
                    "running", f"Starting {TITLE}…", detail="Loading the detector."
                ),
                log: "",
                errors: gr.update(visible=False, value=""),
                start_button: gr.update(interactive=False),
                stop_button: gr.update(interactive=True),
            }

            lines: list[str] = []
            final: dict[str, Any] = {}
            for kind, event in stream_job(
                "crop",
                payload,
                use_subprocess=bool(use_subprocess),
                cancel=cancel,
                compile_requested=bool(perf.torch_compile),
                console_label="cropper",
            ):
                if kind == "progress":
                    message = str(event.get("message") or "")
                    if message:
                        lines.append(message)
                        del lines[:-400]
                    yield {
                        status: progress_to_card(TITLE, event),
                        log: "\n".join(lines[-40:]),
                    }
                else:
                    final = event

            problems = format_errors(final.get("errors"))
            lines.append(str(final.get("message") or final.get("error") or "Finished."))
            yield {
                status: result_to_card(TITLE, final),
                log: "\n".join(lines[-60:]),
                errors: gr.update(visible=bool(problems), value=problems),
                start_button: gr.update(interactive=True),
                stop_button: gr.update(interactive=False),
            }

        start_button.click(
            fn=run,
            inputs=run_inputs,
            outputs=[status, log, errors, start_button, stop_button],
            api_name="crop_images",
        )

    def stop():
        cancel.cancel()
        return (
            status_card("stopped", "Stopping…", detail="Waiting for the worker to exit."),
            gr.update(interactive=False),
        )

    stop_button.click(fn=stop, outputs=[status, stop_button], api_visibility="private")
    clear_button.click(
        fn=lambda: (idle_status("Ready to crop."), "", gr.update(visible=False, value="")),
        outputs=[status, log, errors],
        api_visibility="private",
    )
    return wire
