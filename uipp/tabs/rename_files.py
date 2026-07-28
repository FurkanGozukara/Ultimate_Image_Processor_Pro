"""Rename Files tab."""

from __future__ import annotations

from typing import Callable

import gradio as gr

from ..jobs.rename import SORT_CHOICES, SORT_NAME
from ..paths import normalize_user_path
from ..ui.folder_picker import folder_input, open_folder_button
from ..ui.helpers import scan_folder, scanning_card
from ..ui.run_panel import build_run_panel, early_error, stream_into_panel
from ..ui.theme import ButtonPalette
from .shared import SharedUI

TITLE = "Rename Files"


def build(shared: SharedUI) -> Callable[[], None]:
    palette = ButtonPalette(start=7)
    cancel = shared.cancel_token("rename")

    gr.Markdown(
        "## Rename Files\n"
        "Renames a folder to a clean `prefix + number` sequence. The rename happens in "
        "two passes through temporary names, so a target name that is already taken by "
        "another file in the same folder can never clobber it. Extensions are preserved.",
        elem_classes=["uipp-help"],
    )

    with gr.Row():
        with gr.Column(scale=1):
            with gr.Group():
                folder = shared.track(
                    "rename_folder",
                    folder_input(
                        "Folder",
                        info="Files are renamed in place — make a backup if unsure.",
                    ),
                )
                folder_scan = gr.HTML(value=scan_folder(None), padding=False)
                images_only = shared.track(
                    "rename_images_only",
                    gr.Checkbox(
                        label="Only rename image files",
                        value=True,
                        info="Off renames every file in the folder, including .txt captions.",
                    ),
                )

            def _scan(path, only_images):
                yield scanning_card(path or "")
                yield scan_folder(
                    normalize_user_path(path), what="image" if only_images else "file"
                )

            for trigger in (folder.change, images_only.change):
                trigger(
                    fn=_scan,
                    inputs=[folder, images_only],
                    outputs=[folder_scan],
                    api_visibility="private",
                    trigger_mode="always_last",
                    show_progress="hidden",
                )

            with gr.Group():
                with gr.Row():
                    prefix = shared.track(
                        "rename_prefix",
                        gr.Textbox(
                            label="Prefix",
                            value="img",
                            info="Text placed before the number, e.g. `img` → `img10001.png`.",
                        ),
                    )
                    start_number = shared.track(
                        "rename_start_number",
                        gr.Number(
                            label="Starting number",
                            value=10001,
                            precision=0,
                            info="A high start keeps names the same length as the count grows.",
                        ),
                    )
                    padding = shared.track(
                        "rename_padding",
                        gr.Slider(
                            minimum=0,
                            maximum=10,
                            step=1,
                            value=0,
                            label="Zero padding",
                            info="0 = no padding. 5 turns 42 into 00042 so names sort correctly.",
                        ),
                    )
                with gr.Row():
                    sort_by = shared.track(
                        "rename_sort_by",
                        gr.Dropdown(
                            choices=SORT_CHOICES,
                            value=SORT_NAME,
                            label="Numbering order",
                            info="Which file becomes number 1.",
                        ),
                    )
                    dry_run = shared.track(
                        "rename_dry_run",
                        gr.Checkbox(
                            label="Preview only (rename nothing)",
                            value=True,
                            info="Shows the first 50 planned renames without touching disk.",
                        ),
                    )

        with gr.Column(scale=1):
            panel = build_run_panel(
                TITLE,
                cancel,
                palette,
                start_label="▶ Rename",
                idle_message="Ready.",
            )
            open_folder_button("Open folder", folder, panel.log, elem_classes=palette.next())


    def wire() -> None:
        run_inputs = [
            folder,
            prefix,
            start_number,
            padding,
            sort_by,
            images_only,
            dry_run,
            shared.get("use_subprocess"),
        ]

        def run(path, prefix_value, start, pad, sort_rule, only_images, preview, use_subprocess):
            path = normalize_user_path(path)
            if not path:
                yield early_error(panel, "Please choose a folder.")
                return
            payload = {
                "folder": path,
                "prefix": str(prefix_value or "img"),
                "start_number": int(start or 1),
                "padding": int(pad or 0),
                "sort_by": sort_rule,
                "images_only": bool(only_images),
                "dry_run": bool(preview),
            }
            for update in stream_into_panel(
                panel, "rename", payload, use_subprocess=bool(use_subprocess), console_label="rename"
            ):
                yield update

        panel.start.click(fn=run, inputs=run_inputs, outputs=panel.outputs, api_name="rename_files")

    return wire
