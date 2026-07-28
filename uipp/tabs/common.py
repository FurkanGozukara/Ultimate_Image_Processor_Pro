"""Reusable control groups shared by the detection-driven tabs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import gradio as gr

from ..constants import (
    ATTENTION_CHOICES,
    BACKEND_SAM2,
    BACKEND_SAM3,
    DETECTION_PICK_CHOICES,
    DETECTION_YOLO,
    FACE_MODEL_CHOICE,
    GDINO_DEFAULT_BOX_THRESHOLD,
    GDINO_DEFAULT_TEXT_THRESHOLD,
    PADDING_UNITS,
    REGION_BEST,
    REGION_CHOICES,
    REGION_UNION,
    SAM3_DEFAULT_CONFIDENCE,
    YOLO_CLASSES,
)
from ..constants import YOLO_MASK_BOX, YOLO_MASK_CHOICES, YOLO_MASK_SAM
from ..detection.manager import DetectorConfig
from ..detection.status import (
    available_detection_methods,
    default_detection_method,
    sam2_refine_status,
)
from ..runtime import PerfSettings
from .shared import SharedUI

PROMPT_HELP = (
    "One or more concepts separated by periods, e.g. `face. left hand.` "
    "SAM 3.1 runs one query per concept and encodes the image only once, so extra "
    "concepts are cheap. Short lowercase noun phrases work best - "
    "`man wearing a red hat` works, `the guy on the left` usually does not."
)

YOLO_CLASS_HELP = (
    "80 COCO classes plus a dedicated face detector. Selecting "
    f"`{FACE_MODEL_CHOICE}` swaps in the face model automatically, and it then "
    "detects faces only."
)

SAM3_CONFIDENCE_HELP = (
    "Instances below this score are dropped. Lower it when a subject is being "
    "missed; raise it when unrelated objects sneak in."
)

SAM3_MAX_HELP = (
    "Keeps only the N highest-scoring instances. Capping this also caps how much "
    "VRAM the mask upsample needs on very busy scenes."
)


# --------------------------------------------------------------------------- #
# Per-backend threshold groups, shared by every detection-driven tab
# --------------------------------------------------------------------------- #
@dataclass
class YoloControls:
    """The YOLO threshold group, plus its mask source where one is offered."""

    group: gr.Group
    confidence: gr.Slider
    iou: gr.Slider
    imgsz: gr.Slider
    max_detections: gr.Slider
    mask_mode: gr.Radio | None = None


def sam3_threshold_controls(
    shared: SharedUI, prefix: str, *, visible: bool
) -> tuple[gr.Slider, gr.Slider]:
    """SAM 3.1's two knobs. The caller owns the row so it can add its own."""

    confidence = shared.track(
        f"{prefix}_sam3_confidence",
        gr.Slider(
            minimum=0.05,
            maximum=0.95,
            step=0.01,
            value=SAM3_DEFAULT_CONFIDENCE,
            label="SAM 3.1 confidence",
            visible=visible,
            info=SAM3_CONFIDENCE_HELP,
        ),
    )
    max_detections = shared.track(
        f"{prefix}_sam3_max_detections",
        gr.Slider(
            minimum=0,
            maximum=100,
            step=1,
            value=0,
            label="Max instances (0 = unlimited)",
            visible=visible,
            info=SAM3_MAX_HELP,
        ),
    )
    return confidence, max_detections


def gdino_threshold_controls(
    shared: SharedUI, prefix: str, *, visible: bool
) -> tuple[gr.Group, gr.Slider, gr.Slider]:
    """GroundingDINO's two score thresholds, in their own hideable group."""

    with gr.Group(visible=visible) as group:
        with gr.Row():
            box_threshold = shared.track(
                f"{prefix}_box_threshold",
                gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    step=0.01,
                    value=GDINO_DEFAULT_BOX_THRESHOLD,
                    label="GroundingDINO box threshold",
                    info="Minimum score for a proposed box.",
                ),
            )
            text_threshold = shared.track(
                f"{prefix}_text_threshold",
                gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    step=0.01,
                    value=GDINO_DEFAULT_TEXT_THRESHOLD,
                    label="GroundingDINO text threshold",
                    info="Minimum score for a word to be attached to a box.",
                ),
            )
    return group, box_threshold, text_threshold


def yolo_threshold_controls(
    shared: SharedUI, prefix: str, *, visible: bool, with_mask_source: bool = False
) -> YoloControls:
    """YOLO's four thresholds, plus the mask source when the tab needs masks."""

    with gr.Group(visible=visible) as group:
        with gr.Row():
            confidence = shared.track(
                f"{prefix}_yolo_confidence",
                gr.Slider(
                    minimum=0.01,
                    maximum=0.95,
                    step=0.01,
                    value=0.25,
                    label="YOLO confidence",
                    info="Detections below this score are discarded.",
                ),
            )
            iou = shared.track(
                f"{prefix}_yolo_iou",
                gr.Slider(
                    minimum=0.1,
                    maximum=0.95,
                    step=0.05,
                    value=0.7,
                    label="YOLO NMS IoU",
                    info="Higher keeps more overlapping boxes.",
                ),
            )
            imgsz = shared.track(
                f"{prefix}_yolo_imgsz",
                gr.Slider(
                    minimum=320,
                    maximum=1536,
                    step=32,
                    value=640,
                    label="YOLO inference size",
                    info="Larger finds smaller objects but costs more time.",
                ),
            )
            max_detections = shared.track(
                f"{prefix}_yolo_max_detections",
                gr.Slider(
                    minimum=1,
                    maximum=1000,
                    step=1,
                    value=300,
                    label="YOLO max detections per image",
                    info="Hard cap on how many boxes one image may return.",
                ),
            )
        mask_mode = yolo_mask_source_control(shared, prefix) if with_mask_source else None
    return YoloControls(
        group=group,
        confidence=confidence,
        iou=iou,
        imgsz=imgsz,
        max_detections=max_detections,
        mask_mode=mask_mode,
    )


def yolo_mask_source_control(shared: SharedUI, prefix: str) -> gr.Radio:
    """Where a YOLO mask comes from - SAM 2.1 refinement or the filled box."""

    problem = sam2_refine_status()
    return shared.track(
        f"{prefix}_yolo_mask_mode",
        gr.Radio(
            choices=[YOLO_MASK_BOX] if problem else YOLO_MASK_CHOICES,
            value=YOLO_MASK_BOX if problem else YOLO_MASK_SAM,
            label="YOLO mask source",
            info=(
                f"SAM 2.1 refinement is unavailable ({problem}), so masks are the "
                "detection boxes filled in."
                if problem
                else (
                    "YOLO returns boxes. **SAM 2.1 refined** turns each box into a "
                    "pixel-accurate mask (loads a second model, still fast); "
                    "**filled boxes** is instant and enough for rectangular crops "
                    "or inpainting blocks."
                )
            ),
        ),
    )


@dataclass
class DetectionControls:
    """Handles to the controls that describe *what* to detect."""

    method: gr.Radio
    yolo_class: gr.Dropdown
    prompt: gr.Textbox
    sam3_confidence: gr.Slider
    sam3_max_detections: gr.Slider
    gdino_group: gr.Group
    box_threshold: gr.Slider
    text_threshold: gr.Slider
    yolo_group: gr.Group
    yolo_confidence: gr.Slider
    yolo_iou: gr.Slider
    yolo_imgsz: gr.Slider
    yolo_max_detections: gr.Slider
    region_mode: gr.Radio | None
    pick_strategy: gr.Dropdown | None

    def inputs(self) -> list[Any]:
        controls = [
            self.method,
            self.yolo_class,
            self.prompt,
            self.sam3_confidence,
            self.sam3_max_detections,
            self.box_threshold,
            self.text_threshold,
            self.yolo_confidence,
            self.yolo_iou,
            self.yolo_imgsz,
            self.yolo_max_detections,
        ]
        if self.region_mode is not None:
            controls.append(self.region_mode)
        if self.pick_strategy is not None:
            controls.append(self.pick_strategy)
        return controls

    @property
    def count(self) -> int:
        return len(self.inputs())


def build_detection_controls(
    shared: SharedUI,
    prefix: str,
    *,
    default_prompt: str = "person.",
    default_class: str = "person",
    default_region: str = REGION_UNION,
    with_region: bool = True,
) -> DetectionControls:
    """Render the detector picker plus every backend's own thresholds."""

    methods = available_detection_methods()
    initial = default_detection_method()

    method = shared.track(
        f"{prefix}_method",
        gr.Radio(
            choices=methods,
            value=initial,
            label="Detection method",
            info=(
                "SAM 3.1 understands free text and returns pixel-accurate masks - the "
                "best choice for anything that is not a COCO class. YOLO is the fastest "
                "and needs no prompt. SAM 2.1 + GroundingDINO is the older two-stage "
                "pipeline, kept for reproducing previous results."
            ),
        ),
    )
    with gr.Row():
        yolo_class = shared.track(
            f"{prefix}_yolo_class",
            gr.Dropdown(
                choices=YOLO_CLASSES,
                value=default_class,
                label="YOLO class",
                interactive=True,
                visible=initial == DETECTION_YOLO,
                info=YOLO_CLASS_HELP,
            ),
        )
        prompt = shared.track(
            f"{prefix}_prompt",
            gr.Textbox(
                label="Text prompt",
                value=default_prompt,
                placeholder="face. hand.",
                interactive=True,
                visible=initial != DETECTION_YOLO,
                info=PROMPT_HELP,
            ),
        )

    with gr.Row():
        sam3_confidence, sam3_max_detections = sam3_threshold_controls(
            shared, prefix, visible=initial == BACKEND_SAM3
        )

    gdino_group, box_threshold, text_threshold = gdino_threshold_controls(
        shared, prefix, visible=initial == BACKEND_SAM2
    )
    yolo = yolo_threshold_controls(shared, prefix, visible=initial == DETECTION_YOLO)

    region_mode = None
    pick_strategy = None
    if with_region:
        with gr.Row():
            region_mode = shared.track(
                f"{prefix}_region_mode",
                gr.Radio(
                    choices=REGION_CHOICES,
                    value=default_region,
                    label="Which detections to use",
                    info=(
                        "'Best instance' uses a single match; 'All instances (union)' "
                        "spans every match so nothing is cut off in a group photo."
                    ),
                ),
            )
            pick_strategy = shared.track(
                f"{prefix}_pick_strategy",
                gr.Dropdown(
                    choices=DETECTION_PICK_CHOICES,
                    value="Highest confidence",
                    label="'Best instance' means",
                    info=(
                        "How the single instance is chosen. Confidence is usually right; "
                        "'Largest area' is better when you want the closest subject."
                    ),
                ),
            )

    controls = DetectionControls(
        method=method,
        yolo_class=yolo_class,
        prompt=prompt,
        sam3_confidence=sam3_confidence,
        sam3_max_detections=sam3_max_detections,
        gdino_group=gdino_group,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        yolo_group=yolo.group,
        yolo_confidence=yolo.confidence,
        yolo_iou=yolo.iou,
        yolo_imgsz=yolo.imgsz,
        yolo_max_detections=yolo.max_detections,
        region_mode=region_mode,
        pick_strategy=pick_strategy,
    )

    wire_backend_visibility(
        method,
        yolo=[yolo_class, yolo.group],
        text=[prompt],
        sam3=[sam3_confidence, sam3_max_detections],
        sam2=[gdino_group],
    )
    return controls


def wire_backend_visibility(
    selector: gr.Radio,
    *,
    yolo: Sequence[Any] = (),
    text: Sequence[Any] = (),
    sam3: Sequence[Any] = (),
    sam2: Sequence[Any] = (),
) -> None:
    """Show each backend's own controls when that backend is picked.

    ``text`` holds the controls the two SAM backends share - the prompt boxes,
    which YOLO replaces with its class pickers.
    """

    sections = [
        (DETECTION_YOLO, list(yolo)),
        (None, list(text)),  # anything but YOLO
        (BACKEND_SAM3, list(sam3)),
        (BACKEND_SAM2, list(sam2)),
    ]
    outputs = [component for _, members in sections for component in members]
    if not outputs:
        return

    def on_change(selected: str):
        updates = []
        for owner, members in sections:
            visible = selected != DETECTION_YOLO if owner is None else selected == owner
            updates.extend(gr.update(visible=visible) for _ in members)
        return tuple(updates) if len(updates) > 1 else updates[0]

    selector.change(
        fn=on_change, inputs=[selector], outputs=outputs, api_visibility="private"
    )


def detector_payload_from_values(
    values: list[Any],
    perf: PerfSettings,
    device: str,
    *,
    with_region: bool = True,
) -> tuple[dict[str, Any], str, str, str]:
    """Turn detection control values into ``(payload, prompt, region, pick)``."""

    (
        method,
        yolo_class,
        prompt,
        sam3_confidence,
        sam3_max_detections,
        box_threshold,
        text_threshold,
        yolo_confidence,
        yolo_iou,
        yolo_imgsz,
        yolo_max_detections,
        *rest,
    ) = values

    region = rest[0] if with_region and rest else REGION_BEST
    pick = rest[1] if with_region and len(rest) > 1 else "Highest confidence"

    config = DetectorConfig(
        method=method,
        device=device,
        perf=perf,
        sam3_resolution=int(getattr(perf, "sam3_resolution", 1008) or 1008),
        sam3_confidence=float(sam3_confidence),
        sam3_max_detections=int(sam3_max_detections or 0),
        box_threshold=float(box_threshold),
        text_threshold=float(text_threshold),
        selected_class=str(yolo_class),
        yolo_confidence=float(yolo_confidence),
        yolo_iou=float(yolo_iou),
        yolo_imgsz=int(yolo_imgsz),
        yolo_max_detections=int(yolo_max_detections),
    )
    return config.to_dict(), str(prompt or ""), str(region), str(pick)


def output_format_controls(
    shared: SharedUI,
    prefix: str,
    *,
    default_png: bool = True,
    default_jpeg_quality: int = 95,
) -> tuple[gr.Checkbox, gr.Slider, gr.Slider]:
    """PNG/JPEG switch plus the two quality knobs."""

    with gr.Row():
        save_as_png = shared.track(
            f"{prefix}_save_as_png",
            gr.Checkbox(
                label="Save as PNG",
                value=default_png,
                info=(
                    "PNG is lossless and the right choice for training data or further "
                    "editing. Untick for JPEG, which is far smaller."
                ),
            ),
        )
        jpeg_quality = shared.track(
            f"{prefix}_jpeg_quality",
            gr.Slider(
                minimum=60,
                maximum=100,
                step=1,
                value=default_jpeg_quality,
                label="JPEG quality",
                info=(
                    "Only used when PNG is off. 95 with 4:4:4 chroma is visually "
                    "lossless; 100 mostly just makes bigger files."
                ),
            ),
        )
        png_compress = shared.track(
            f"{prefix}_png_compress",
            gr.Slider(
                minimum=0,
                maximum=9,
                step=1,
                value=4,
                label="PNG compression effort",
                info=(
                    "Lossless either way - higher only means smaller files and slower "
                    "saving. 4 is a good balance for batch runs."
                ),
            ),
        )
    return save_as_png, jpeg_quality, png_compress


def scan_options(shared: SharedUI, prefix: str, *, recursive_default: bool = False):
    """The two switches that decide which files a folder scan picks up."""

    with gr.Row():
        recursive = shared.track(
            f"{prefix}_recursive",
            gr.Checkbox(
                label="Search sub-folders",
                value=recursive_default,
                info="Walk the whole tree below the input folder instead of just its top level.",
            ),
        )
        include_exotic = shared.track(
            f"{prefix}_include_exotic",
            gr.Checkbox(
                label="Include RAW / HEIC / PSD extensions",
                value=False,
                info=(
                    "Off by default because these need extra decoders (pillow-heif, "
                    "rawpy, ...) that are not installed here; turning it on lists them "
                    "and reports a clear error per file if they cannot be read."
                ),
            ),
        )
    return recursive, include_exotic
