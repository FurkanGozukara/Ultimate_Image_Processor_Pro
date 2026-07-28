"""Find Duplicates tab."""

from __future__ import annotations

from typing import Callable, Any

import gradio as gr

from ..constants import HASH_ALGORITHMS
from ..paths import normalize_user_path
from ..runtime import cpu_count
from ..ui.folder_picker import folder_input, open_folder_button
from ..ui.helpers import scan_folder, scanning_card
from ..ui.run_panel import build_run_panel, early_error, stream_into_panel
from ..ui.theme import ButtonPalette
from .common import scan_options
from .shared import SharedUI

TITLE = "Find Duplicates"

KEEP_RULES = [
    "First alphabetically",
    "Largest file size",
    "Highest resolution",
    "Oldest file",
]

def algorithm_help() -> str:
    from ..jobs.duplicates import feature_backend_name

    backend = feature_backend_name()
    feature_row = (
        f"| **kaze** (local features) | keypoint matching via **{backend}** | rotation, "
        "perspective, big crops | slow: quadratic in image count | 40 matches |"
        if backend != "unavailable"
        else "| **kaze** (local features) | *unavailable in this OpenCV build* | — | — | — |"
    )
    return f"""
| Algorithm | What it measures | Good at | Weak at | Typical cutoff |
|---|---|---|---|---|
| **aHash** | average brightness per cell | exact / near-exact copies | brightness or contrast changes | 5 |
| **dHash** | brightness gradient between cells | re-compressed and resized copies | heavy edits | 5 |
| **pHash** | low-frequency DCT coefficients | the best general-purpose choice | rotations, big crops | 8 |
| **wHash** | wavelet coefficients | resizes and mild crops | colour changes | 3 |
| **ColorHash** | 3-D colour histogram | same palette, same scene | different photos sharing a palette | 50 |
{feature_row}
| **Multi-hash** | all of the above | recall | more false positives — raise *agreement* | — |

Cutoffs for the four bit hashes are **Hamming distances**: the number of bits that
differ out of `hash size²`. Smaller = stricter. This is a genuine perceptual
distance — earlier versions compared the hashes as big integers, which is not a
similarity measure at all and both missed real duplicates and invented fake ones.
"""


def build(shared: SharedUI) -> Callable[[], None]:
    palette = ButtonPalette(start=3)
    cancel = shared.cancel_token("duplicates")

    gr.Markdown(
        "## Find Duplicates\n"
        "Groups visually identical or near-identical images and moves the extras out of "
        "the way, keeping one copy per group. Every comparison uses a true perceptual "
        "distance, and a full report is written next to the moved files.",
        elem_classes=["uipp-help"],
    )

    with gr.Row():
        with gr.Column(scale=1):
            with gr.Group():
                source_folder = shared.track(
                    "dup_source_folder",
                    folder_input("Source folder", info="Searched for duplicates."),
                )
                source_scan = gr.HTML(value=scan_folder(None), padding=False)
                recursive, include_exotic = scan_options(shared, "dup", recursive_default=True)
                destination_folder = shared.track(
                    "dup_destination_folder",
                    folder_input(
                        "Destination folder for duplicates",
                        info=(
                            "Duplicates are **moved** here, keeping their relative folder "
                            "structure, so nothing is deleted and the move is reversible."
                        ),
                    ),
                )

            def _scan(folder, recurse, exotic):
                yield scanning_card(folder or "")
                yield scan_folder(
                    normalize_user_path(folder),
                    recursive=bool(recurse),
                    include_exotic=bool(exotic),
                )

            for trigger in (source_folder.change, recursive.change, include_exotic.change):
                trigger(
                    fn=_scan,
                    inputs=[source_folder, recursive, include_exotic],
                    outputs=[source_scan],
                    api_visibility="private",
                    trigger_mode="always_last",
                    show_progress="hidden",
                )

            with gr.Group():
                with gr.Row():
                    algorithm = shared.track(
                        "dup_algorithm",
                        gr.Dropdown(
                            choices=HASH_ALGORITHMS,
                            value="phash",
                            label="Algorithm",
                            info="pHash is the best default. See the table below.",
                        ),
                    )
                    hash_size = shared.track(
                        "dup_hash_size",
                        gr.Slider(
                            minimum=4,
                            maximum=32,
                            step=1,
                            value=16,
                            label="Hash size",
                            info=(
                                "Side length of the hash grid: 16 means a 256-bit hash. "
                                "Bigger is more discriminating but needs a bigger cutoff."
                            ),
                        ),
                    )
                    min_agreement = shared.track(
                        "dup_min_agreement",
                        gr.Slider(
                            minimum=1,
                            maximum=6,
                            step=1,
                            value=1,
                            label="Algorithms that must agree",
                            info=(
                                "Only meaningful with multi-hash. 1 = any single algorithm "
                                "can declare a duplicate (most matches, most false "
                                "positives); 2–3 is much safer."
                            ),
                        ),
                    )
                with gr.Row():
                    move_duplicates = shared.track(
                        "dup_move",
                        gr.Checkbox(
                            label="Move duplicates to the destination folder",
                            value=True,
                            info="Untick for a dry run: the report is still written.",
                        ),
                    )
                    keep_rule = shared.track(
                        "dup_keep_rule",
                        gr.Dropdown(
                            choices=KEEP_RULES,
                            value="Highest resolution",
                            label="Keep which copy",
                            info="The chosen file stays put; every other member of the group moves.",
                        ),
                    )

            with gr.Accordion("Algorithm reference and cutoffs", open=False):
                gr.Markdown(algorithm_help())
                with gr.Row():
                    cutoff_ahash = shared.track(
                        "dup_cutoff_ahash",
                        gr.Slider(minimum=0, maximum=64, step=1, value=5, label="aHash cutoff"),
                    )
                    cutoff_dhash = shared.track(
                        "dup_cutoff_dhash",
                        gr.Slider(minimum=0, maximum=64, step=1, value=5, label="dHash cutoff"),
                    )
                    cutoff_phash = shared.track(
                        "dup_cutoff_phash",
                        gr.Slider(minimum=0, maximum=64, step=1, value=8, label="pHash cutoff"),
                    )
                with gr.Row():
                    cutoff_whash = shared.track(
                        "dup_cutoff_whash",
                        gr.Slider(minimum=0, maximum=64, step=1, value=3, label="wHash cutoff"),
                    )
                    cutoff_colorhash = shared.track(
                        "dup_cutoff_colorhash",
                        gr.Slider(
                            minimum=0, maximum=200, step=1, value=50, label="ColorHash cutoff"
                        ),
                    )
                    cutoff_kaze = shared.track(
                        "dup_cutoff_kaze",
                        gr.Slider(
                            minimum=5, maximum=200, step=5, value=40, label="KAZE minimum matches"
                        ),
                    )
                with gr.Row():
                    color_bins = shared.track(
                        "dup_color_bins",
                        gr.Slider(
                            minimum=4,
                            maximum=32,
                            step=4,
                            value=8,
                            label="ColorHash bins per channel",
                            info=(
                                "8 bins gives a 512-value histogram — accurate and fast. "
                                "32 bins is 32 768 values per image and makes comparison "
                                "hundreds of times slower for no real gain."
                            ),
                        ),
                    )
                    max_images = shared.track(
                        "dup_max_images",
                        gr.Slider(
                            minimum=0,
                            maximum=50000,
                            step=500,
                            value=0,
                            label="Safety cap on image count (0 = no cap)",
                            info=(
                                "Comparison is quadratic. The cap stops a 100 000-image "
                                "folder from running for hours; anything dropped is "
                                "reported explicitly."
                            ),
                        ),
                    )
            workers = shared.track(
                "dup_workers",
                gr.Slider(
                    minimum=1,
                    maximum=max(2, cpu_count()),
                    step=1,
                    value=min(8, max(2, cpu_count() // 2)),
                    label="Hashing workers",
                    info="Hashing is CPU-bound and scales almost linearly with cores.",
                ),
            )

        with gr.Column(scale=1):
            panel = build_run_panel(
                TITLE,
                cancel,
                palette,
                start_label="▶ Find duplicates",
                idle_message="Ready to scan for duplicates.",
            )
            open_folder_button(
                "Open destination folder",
                destination_folder,
                panel.log,
                elem_classes=palette.next(),
            )


    def wire() -> None:
        run_inputs = [
            source_folder,
            destination_folder,
            algorithm,
            hash_size,
            min_agreement,
            move_duplicates,
            keep_rule,
            cutoff_ahash,
            cutoff_dhash,
            cutoff_phash,
            cutoff_whash,
            cutoff_colorhash,
            cutoff_kaze,
            color_bins,
            max_images,
            workers,
            recursive,
            include_exotic,
            shared.get("use_subprocess"),
        ]

        def run(
            source,
            destination,
            algorithm_value,
            hash_size_value,
            agreement,
            move_value,
            keep_value,
            ahash,
            dhash,
            phash,
            whash,
            colorhash,
            kaze,
            bins,
            cap,
            worker_count,
            recurse,
            exotic,
            use_subprocess,
        ):
            source = normalize_user_path(source)
            destination = normalize_user_path(destination)
            if not source:
                yield early_error(panel, "Please choose a source folder.")
                return
            if not destination:
                yield early_error(panel, "Please choose a destination folder for the duplicates.")
                return

            payload = {
                "source_folder": source,
                "destination_folder": destination,
                "algorithm": algorithm_value,
                "hash_size": int(hash_size_value),
                "min_agreement": int(agreement),
                "move_duplicates": bool(move_value),
                "keep_rule": keep_value,
                "cutoffs": {
                    "ahash": int(ahash),
                    "dhash": int(dhash),
                    "phash": int(phash),
                    "whash": int(whash),
                    "colorhash": float(colorhash),
                    "kaze": int(kaze),
                },
                "color_bins": int(bins),
                "max_images": int(cap),
                "workers": int(worker_count),
                "recursive": bool(recurse),
                "include_exotic": bool(exotic),
            }
            yield from stream_into_panel(
                panel,
                "duplicates",
                payload,
                use_subprocess=bool(use_subprocess),
                console_label="duplicates",
            )

        panel.start.click(
            fn=run, inputs=run_inputs, outputs=panel.outputs, api_name="find_duplicates"
        )

    return wire
