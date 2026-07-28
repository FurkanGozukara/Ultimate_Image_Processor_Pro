"""Move Low-Res Files tab."""

from __future__ import annotations

from typing import Callable

import gradio as gr

from ..jobs.move_lowres import MATCH_CHOICES, MATCH_STEM
from ..paths import normalize_user_path
from ..ui.folder_picker import folder_input
from ..ui.helpers import scan_pair_folders
from ..ui.run_panel import build_run_panel, early_error, stream_into_panel
from ..ui.theme import ButtonPalette
from .shared import SharedUI

TITLE = "Move Low-Res Files"


def build(shared: SharedUI) -> Callable[[], None]:
    palette = ButtonPalette(start=6)
    cancel = shared.cancel_token("lowres")

    gr.Markdown(
        "## Move Low-Res Files\n"
        "Quality control for a crop run: any **processed** image smaller than your "
        "threshold is moved out of the way *together with the original it came from*, so "
        "the two folders stay in sync. Nothing is deleted — files are moved, so the step "
        "is reversible.",
        elem_classes=["uipp-help"],
    )

    with gr.Row():
        with gr.Column(scale=1):
            with gr.Group():
                folder_a = shared.track(
                    "lowres_folder_a",
                    folder_input(
                        "Folder A — processed images",
                        info="The cropped/resized results whose size is checked.",
                    ),
                )
                folder_b = shared.track(
                    "lowres_folder_b",
                    folder_input(
                        "Folder B — original images",
                        info="The sources those results were produced from.",
                    ),
                )
                pair_scan = gr.HTML(value=scan_pair_folders(None, None), padding=False)
                folder_c = shared.track(
                    "lowres_folder_c",
                    folder_input("Folder C — where rejected originals go", info="From folder B."),
                )
                folder_d = shared.track(
                    "lowres_folder_d",
                    folder_input("Folder D — where rejected results go", info="From folder A."),
                )

            for trigger in (folder_a.change, folder_b.change):
                trigger(
                    fn=lambda a, b: scan_pair_folders(
                        normalize_user_path(a), normalize_user_path(b)
                    ),
                    inputs=[folder_a, folder_b],
                    outputs=[pair_scan],
                    api_visibility="private",
                    trigger_mode="always_last",
                    show_progress="hidden",
                )

            with gr.Group():
                with gr.Row():
                    min_width = shared.track(
                        "lowres_min_width",
                        gr.Number(
                            label="Minimum width (px)",
                            value=1536,
                            info="Processed images narrower than this are rejected.",
                        ),
                    )
                    min_height = shared.track(
                        "lowres_min_height",
                        gr.Number(
                            label="Minimum height (px)",
                            value=1536,
                            info="Processed images shorter than this are rejected.",
                        ),
                    )
                with gr.Row():
                    rule = shared.track(
                        "lowres_rule",
                        gr.Radio(
                            choices=["either", "both"],
                            value="either",
                            label="Reject when",
                            info=(
                                "'either' rejects if width **or** height is under the "
                                "limit (strict). 'both' only rejects images that are small "
                                "in both directions."
                            ),
                        ),
                    )
                    match_mode = shared.track(
                        "lowres_match_mode",
                        gr.Dropdown(
                            choices=MATCH_CHOICES,
                            value=MATCH_STEM,
                            label="Pair files by",
                            info=(
                                "'Same name, any extension' handles the common case where "
                                "the crop is a .png and the original a .jpg."
                            ),
                        ),
                    )
                dry_run = shared.track(
                    "lowres_dry_run",
                    gr.Checkbox(
                        label="Preview only (move nothing)",
                        value=True,
                        info="Leave on for the first run to see exactly what would move.",
                    ),
                )

        with gr.Column(scale=1):
            panel = build_run_panel(
                TITLE,
                cancel,
                palette,
                start_label="▶ Check and move",
                idle_message="Ready.",
            )


    def wire() -> None:
        run_inputs = [
            folder_a,
            folder_b,
            folder_c,
            folder_d,
            min_width,
            min_height,
            rule,
            match_mode,
            dry_run,
            shared.get("use_subprocess"),
        ]

        def run(a, b, c, d, width, height, rule_value, match, preview, use_subprocess):
            a, b, c, d = (normalize_user_path(x) for x in (a, b, c, d))
            if not a or not b:
                yield early_error(panel, "Folders A and B are both required.")
                return
            if not preview and (not c or not d):
                yield early_error(
                    panel, "Folders C and D are required unless 'Preview only' is ticked."
                )
                return

            payload = {
                "folder_a": a,
                "folder_b": b,
                "folder_c": c,
                "folder_d": d,
                "min_width": int(width or 0),
                "min_height": int(height or 0),
                "rule": rule_value,
                "match_mode": match,
                "dry_run": bool(preview),
            }
            yield from stream_into_panel(
                panel, "move_lowres", payload, use_subprocess=bool(use_subprocess), console_label="lowres"
            )

        panel.start.click(
            fn=run, inputs=run_inputs, outputs=panel.outputs, api_name="move_low_res_files"
        )

    return wire
