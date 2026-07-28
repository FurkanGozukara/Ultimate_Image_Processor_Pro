"""Segmentation tab (merged): single image + batch, sharing one set of settings."""

from __future__ import annotations

import os
import tempfile
from typing import Callable, Any

import gradio as gr
import numpy as np

from ..constants import (
    BACKEND_SAM2,
    BACKEND_SAM3,
    DETECTION_YOLO,
    FACE_MODEL_CHOICE,
    YOLO_CLASSES,
)
from ..detection.manager import DetectorConfig
from ..detection.status import (
    available_segmentation_backends,
    backend_status_html,
    default_segmentation_backend,
)
from ..detection.yolo import format_classes
from ..paths import MASKS_DIR, NEGATIVE_MASKS_DIR, OUTPUTS_DIR, normalize_user_path
from ..runtime import parse_gpu_ids
from ..subprocess_runner import run_job
from ..ui.folder_picker import folder_input, open_folder_button, open_in_file_manager
from ..ui.helpers import idle_status, scan_folder, scanning_card, status_card
from ..ui.run_panel import build_run_panel, early_error, stream_into_panel
from ..ui.runner import stream_job
from ..ui.theme import ButtonPalette
from .common import (
    PROMPT_HELP,
    gdino_threshold_controls,
    sam3_threshold_controls,
    scan_options,
    wire_backend_visibility,
    yolo_threshold_controls,
)
from .shared import SharedUI, perf_from_values

TITLE = "Segmentation"


def build(shared: SharedUI) -> Callable[[], None]:
    palette = ButtonPalette(start=1)
    cancel = shared.cancel_token("segment")
    backends = available_segmentation_backends()
    initial = default_segmentation_backend()

    # ------------------------------------------------------------ settings --
    with gr.Group():
        with gr.Row():
            prompt = shared.track(
                "seg_prompt",
                gr.Textbox(
                    label="Objects to segment",
                    value="face.",
                    placeholder="eye. lips. ear.",
                    visible=initial != DETECTION_YOLO,
                    info=PROMPT_HELP,
                    scale=1,
                    min_width=220,
                ),
            )
            yolo_classes = shared.track(
                "seg_yolo_classes",
                gr.Dropdown(
                    choices=YOLO_CLASSES,
                    value=["person"],
                    multiselect=True,
                    label="YOLO classes to segment",
                    visible=initial == DETECTION_YOLO,
                    info=(
                        "Pick any number of the 80 COCO classes — no prompt wording to "
                        f"get right. Choosing `{FACE_MODEL_CHOICE}` swaps in the "
                        "dedicated face model, which then detects faces only."
                    ),
                    scale=1,
                    min_width=220,
                ),
            )
            negative_prompt = shared.track(
                "seg_negative_prompt",
                gr.Textbox(
                    label="Objects to exclude (negative prompt)",
                    value="",
                    placeholder="hair. glasses.",
                    visible=initial != DETECTION_YOLO,
                    info=(
                        "Same syntax. Anything matched here is subtracted from the final "
                        "mask — handy for carving eyes out of a face mask."
                    ),
                    scale=1,
                    min_width=220,
                ),
            )
            yolo_negative_classes = shared.track(
                "seg_yolo_negative_classes",
                gr.Dropdown(
                    choices=YOLO_CLASSES,
                    value=[],
                    multiselect=True,
                    label="YOLO classes to exclude",
                    visible=initial == DETECTION_YOLO,
                    info=(
                        "Subtracted from the final mask, e.g. segment `car` but cut the "
                        "`person` standing in front of it. Costs one extra YOLO pass."
                    ),
                    scale=1,
                    min_width=220,
                ),
            )
            sam3_confidence, sam3_max_detections = sam3_threshold_controls(
                shared, "seg", visible=initial == BACKEND_SAM3
            )
            mask_alpha = shared.track(
                "seg_mask_alpha",
                gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    step=0.05,
                    value=0.45,
                    label="Overlay opacity",
                    info="How strongly masks are tinted in the preview image.",
                ),
            )

        gdino_group, box_threshold, text_threshold = gdino_threshold_controls(
            shared, "seg", visible=initial == BACKEND_SAM2
        )
        yolo = yolo_threshold_controls(
            shared, "seg", visible=initial == DETECTION_YOLO, with_mask_source=True
        )

    # -------------------------------------------------------- single image --
    gr.Markdown("### Single image")
    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(
                type="numpy", label="Input image", height=430, buttons=["fullscreen"]
            )
            save_mask = shared.track(
                "seg_save_mask",
                gr.Checkbox(
                    label="Save the mask to disk",
                    value=True,
                    info=f"Masks go to `{MASKS_DIR}`, overlays to `{OUTPUTS_DIR}`.",
                ),
            )
            with gr.Row():
                process_button = gr.Button(
                    "🎯 Process Image", elem_classes=palette.next(), size="lg", variant="primary"
                )
                clear_single_button = gr.Button(
                    "🧹 Clear result", elem_classes=palette.next(), size="lg"
                )
            with gr.Row():
                open_outputs = gr.Button(
                    "🗂 Open outputs folder", elem_classes=palette.next(), size="lg"
                )
                open_masks = gr.Button(
                    "🗂 Open masks folder", elem_classes=palette.next(), size="lg"
                )
                open_negative = gr.Button(
                    "🗂 Open negative masks folder", elem_classes=palette.next(), size="lg"
                )
            with gr.Group():
                with gr.Row():
                    backend = shared.track(
                        "seg_backend",
                        gr.Radio(
                            choices=backends,
                            value=initial,
                            label="Segmentation backend",
                            info=(
                                "**SAM 3.1** detects and segments in one model from an "
                                "open-vocabulary text prompt — better and faster. "
                                "**SAM 2.1 + GroundingDINO** is the older two-stage "
                                "pipeline, kept so earlier results can be reproduced."
                            ),
                            scale=1,
                            min_width=220,
                        ),
                    )
                    gr.HTML(
                        value=backend_status_html(compact=True),
                        padding=False,
                        scale=1,
                        min_width=240,
                    )

            wire_backend_visibility(
                backend,
                yolo=[yolo_classes, yolo_negative_classes, yolo.group],
                text=[prompt, negative_prompt],
                sam3=[sam3_confidence, sam3_max_detections],
                sam2=[gdino_group],
            )
        with gr.Column(scale=1):
            output_image = gr.Image(
                type="filepath", label="Segmented overlay", height=430, buttons=["download", "fullscreen"]
            )
            with gr.Row():
                output_mask = gr.Image(
                    type="filepath", label="Mask", height=300, buttons=["download", "fullscreen"]
                )
                output_negative = gr.Image(
                    type="filepath",
                    label="Negative mask",
                    height=300,
                    buttons=["download", "fullscreen"],
                    visible=False,
                )
            single_status = gr.Markdown("")
            detections_table = gr.Dataframe(
                headers=["label", "score", "x1", "y1", "x2", "y2", "mask px"],
                label="Detections",
                column_count=7,
                max_height=260,
                interactive=False,
                buttons=["copy"],
            )

    # --------------------------------------------------------------- batch --
    gr.Markdown("### Batch processing — same backend, prompts and thresholds as above")
    with gr.Row():
        with gr.Column(scale=1):
            with gr.Group():
                batch_input = shared.track(
                    "seg_batch_input_folder",
                    folder_input("Input folder", info="Every image here is segmented."),
                )
                batch_scan = gr.HTML(value=scan_folder(None), padding=False)
                batch_recursive, batch_exotic = scan_options(shared, "seg_batch")
                batch_masks = shared.track(
                    "seg_batch_masks_folder",
                    folder_input(
                        "Output masks folder",
                        value=str(MASKS_DIR),
                        info="White = inside the mask, black = outside.",
                    ),
                )
                batch_segmented = shared.track(
                    "seg_batch_segmented_folder",
                    folder_input(
                        "Output overlay folder (optional)",
                        value=str(OUTPUTS_DIR),
                        info="Leave empty to skip the annotated previews and run faster.",
                    ),
                )
                batch_negative = shared.track(
                    "seg_batch_negative_folder",
                    folder_input(
                        "Negative masks folder (optional)",
                        value=str(NEGATIVE_MASKS_DIR),
                        info="Only used when a negative prompt is set.",
                    ),
                )
            batch_skip = shared.track(
                "seg_batch_skip_existing",
                gr.Checkbox(
                    label="Skip images that already have a mask",
                    value=False,
                    info="Makes an interrupted run cheap to resume.",
                ),
            )

            def _scan(folder, recurse, exotic):
                yield scanning_card(folder or "")
                yield scan_folder(
                    normalize_user_path(folder),
                    recursive=bool(recurse),
                    include_exotic=bool(exotic),
                )

            for trigger in (batch_input.change, batch_recursive.change, batch_exotic.change):
                trigger(
                    fn=_scan,
                    inputs=[batch_input, batch_recursive, batch_exotic],
                    outputs=[batch_scan],
                    api_visibility="private",
                    trigger_mode="always_last",
                    show_progress="hidden",
                )

        with gr.Column(scale=1):
            panel = build_run_panel(
                TITLE,
                cancel,
                ButtonPalette(start=5),
                start_label="▶ Start batch processing",
                idle_message="Ready to segment a folder.",
            )


    def wire() -> None:
        # ----------------------------------------------------------- plumbing ---
        # Kept as one ordered block so both halves of the tab send the identical
        # settings; the names make the unpacking readable on the other side.
        settings_components = {
            "backend": backend,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "yolo_classes": yolo_classes,
            "yolo_negative_classes": yolo_negative_classes,
            "sam3_confidence": sam3_confidence,
            "sam3_max_detections": sam3_max_detections,
            "mask_alpha": mask_alpha,
            "box_threshold": box_threshold,
            "text_threshold": text_threshold,
            "yolo_confidence": yolo.confidence,
            "yolo_iou": yolo.iou,
            "yolo_imgsz": yolo.imgsz,
            "yolo_max_detections": yolo.max_detections,
            "yolo_mask_mode": yolo.mask_mode,
        }
        settings_keys = list(settings_components)
        settings_inputs = list(settings_components.values())

        def _settings(values) -> dict[str, Any]:
            return dict(zip(settings_keys, values))

        def _prompts(settings: dict[str, Any]) -> tuple[str, str]:
            """Positive and negative prompt, whatever the backend calls them."""

            if settings["backend"] == DETECTION_YOLO:
                return (
                    format_classes(settings["yolo_classes"]),
                    format_classes(settings["yolo_negative_classes"]),
                )
            return (
                str(settings["prompt"] or "").strip(),
                str(settings["negative_prompt"] or "").strip(),
            )

        def _missing_prompt_message(settings: dict[str, Any]) -> str:
            if settings["backend"] == DETECTION_YOLO:
                return "Pick at least one YOLO class to segment."
            return "Enter at least one concept to segment, for example `face.`"

        def _detector_payload(settings: dict[str, Any], perf, device: str) -> dict[str, Any]:
            return DetectorConfig(
                method=settings["backend"],
                device=device,
                perf=perf,
                sam3_resolution=int(getattr(perf, "sam3_resolution", 1008) or 1008),
                sam3_confidence=float(settings["sam3_confidence"]),
                sam3_max_detections=int(settings["sam3_max_detections"] or 0),
                box_threshold=float(settings["box_threshold"]),
                text_threshold=float(settings["text_threshold"]),
                selected_class=list(settings["yolo_classes"] or []),
                yolo_confidence=float(settings["yolo_confidence"]),
                yolo_iou=float(settings["yolo_iou"]),
                yolo_imgsz=int(settings["yolo_imgsz"]),
                yolo_max_detections=int(settings["yolo_max_detections"]),
                yolo_mask_mode=str(settings["yolo_mask_mode"]),
            ).to_dict()

        # -- single image --------------------------------------------------------
        busy = gr.update(interactive=False)
        idle = gr.update(interactive=True)

        def run_single(image, save_mask_value, *values: Any):
            settings = _settings(values[: len(settings_inputs)])
            rest = list(values[len(settings_inputs) :])
            use_subprocess, gpu_text = rest[0], rest[1]
            perf = perf_from_values(rest[2:])

            if image is None:
                yield (
                    gr.update(),
                    gr.update(),
                    gr.update(visible=False),
                    [],
                    "⚠️ Upload an image first.",
                    idle,
                )
                return
            prompt_value, negative_value = _prompts(settings)
            if not prompt_value:
                yield (
                    gr.update(),
                    gr.update(),
                    gr.update(visible=False),
                    [],
                    f"⚠️ {_missing_prompt_message(settings)}",
                    idle,
                )
                return

            scratch = os.path.join(tempfile.gettempdir(), "uipp_single")
            os.makedirs(scratch, exist_ok=True)
            from PIL import Image as PILImage

            image_path = os.path.join(scratch, f"input_{os.getpid()}.png")
            PILImage.fromarray(np.asarray(image, dtype=np.uint8)).save(image_path)

            device = (
                "cpu"
                if str(gpu_text).strip().lower() == "cpu"
                else f"cuda:{parse_gpu_ids(gpu_text)[0]}"
            )
            payload = {
                "image_path": image_path,
                "prompt": prompt_value,
                "negative_prompt": negative_value,
                "yolo_negative_classes": list(settings["yolo_negative_classes"] or []),
                "mask_alpha": float(settings["mask_alpha"]),
                "save_mask": bool(save_mask_value),
                "detector": _detector_payload(settings, perf, device),
                "output_dir": str(OUTPUTS_DIR),
                "masks_dir": str(MASKS_DIR),
                "negative_masks_dir": str(NEGATIVE_MASKS_DIR),
            }

            yield (
                gr.update(),
                gr.update(),
                gr.update(visible=False),
                [],
                f"⏳ Loading {settings['backend']} and segmenting…",
                busy,
            )

            final: dict[str, Any] = {}
            for kind, event in stream_job(
                "segment_single",
                payload,
                use_subprocess=bool(use_subprocess),
                compile_requested=bool(perf.torch_compile),
                console_label="segment-single",
            ):
                if kind == "progress":
                    message = str(event.get("message") or "")
                    if message:
                        yield (
                            gr.update(),
                            gr.update(),
                            gr.update(),
                            gr.update(),
                            f"⏳ {message}",
                            busy,
                        )
                else:
                    final = event

            if not final.get("ok"):
                yield (
                    gr.update(),
                    gr.update(),
                    gr.update(visible=False),
                    [],
                    f"❌ {final.get('error', 'Unknown error')}",
                    idle,
                )
                return

            negative_path = final.get("negative_mask_path")
            yield (
                final.get("overlay_path"),
                final.get("mask_path"),
                gr.update(value=negative_path, visible=bool(negative_path)),
                final.get("rows") or [],
                final.get("summary") or "Done.",
                idle,
            )

        process_button.click(
            fn=run_single,
            inputs=[input_image, save_mask, *settings_inputs, *shared.execution_components, *shared.perf_components],
            outputs=[
                output_image,
                output_mask,
                output_negative,
                detections_table,
                single_status,
                process_button,
            ],
            api_name="segment_image",
        )
        clear_single_button.click(
            fn=lambda: (None, None, gr.update(visible=False, value=None), [], ""),
            outputs=[output_image, output_mask, output_negative, detections_table, single_status],
            api_visibility="private",
        )
        open_outputs.click(
            fn=lambda: open_in_file_manager(str(OUTPUTS_DIR)),
            outputs=[single_status],
            api_visibility="private",
        )
        open_masks.click(
            fn=lambda: open_in_file_manager(str(MASKS_DIR)),
            outputs=[single_status],
            api_visibility="private",
        )
        open_negative.click(
            fn=lambda: open_in_file_manager(str(NEGATIVE_MASKS_DIR)),
            outputs=[single_status],
            api_visibility="private",
        )

        # -- batch ---------------------------------------------------------------
        batch_inputs = [
            batch_input,
            batch_masks,
            batch_segmented,
            batch_negative,
            batch_skip,
            batch_recursive,
            batch_exotic,
            *settings_inputs,
            *shared.execution_components,
            shared.get("workers_per_device"),
            *shared.perf_components,
        ]

        def run_batch(*values: Any):
            index = 0

            def take(count: int = 1):
                nonlocal index
                chunk = values[index : index + count]
                index += count
                return chunk[0] if count == 1 else list(chunk)

            in_folder = normalize_user_path(take())
            masks_folder = normalize_user_path(take())
            segmented_folder = normalize_user_path(take())
            negative_folder = normalize_user_path(take())
            skip_existing = take()
            recurse = take()
            exotic = take()
            settings = _settings(take(len(settings_inputs)))
            use_subprocess = take()
            gpu_text = take()
            workers = take()
            perf = perf_from_values(take(len(shared.perf_components)))
            prompt_value, negative_value = _prompts(settings)

            if not in_folder:
                yield early_error(panel, "Please choose an input folder.")
                return
            if not masks_folder:
                yield early_error(panel, "Please choose an output masks folder.")
                return
            if not prompt_value:
                yield early_error(panel, _missing_prompt_message(settings))
                return

            devices = (
                ["cpu"]
                if str(gpu_text).strip().lower() == "cpu"
                else [f"cuda:{i}" for i in parse_gpu_ids(gpu_text)]
            )
            payload = {
                "input_folder": in_folder,
                "masks_folder": masks_folder,
                "segmented_folder": segmented_folder,
                "negative_masks_folder": negative_folder,
                "skip_existing": bool(skip_existing),
                "recursive": bool(recurse),
                "include_exotic": bool(exotic),
                "prompt": prompt_value,
                "negative_prompt": negative_value,
                "yolo_negative_classes": list(settings["yolo_negative_classes"] or []),
                "mask_alpha": float(settings["mask_alpha"]),
                "detector": _detector_payload(settings, perf, devices[0]),
                "devices": devices,
                "workers_per_device": int(workers),
            }
            yield from stream_into_panel(
                panel,
                "segment_batch",
                payload,
                use_subprocess=bool(use_subprocess),
                compile_requested=bool(perf.torch_compile),
                console_label="segment-batch",
            )

        panel.start.click(
            fn=run_batch, inputs=batch_inputs, outputs=panel.outputs, api_name="batch_segment"
        )

    return wire
