"""The status / log / errors / buttons panel every batch tab shares."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

import gradio as gr

from ..subprocess_runner import CancelToken
from .helpers import format_errors, idle_status, status_card
from .runner import progress_to_card, result_to_card, stream_job
from .theme import STOP_COLOR, ButtonPalette


@dataclass
class RunPanel:
    """Handles for a tab's run controls."""

    status: gr.HTML
    log: gr.Textbox
    errors: gr.Textbox
    start: gr.Button
    stop: gr.Button
    clear: gr.Button
    title: str
    cancel: CancelToken

    @property
    def outputs(self) -> list[Any]:
        return [self.status, self.log, self.errors, self.start, self.stop]


def build_run_panel(
    title: str,
    cancel: CancelToken,
    palette: ButtonPalette,
    *,
    start_label: str | None = None,
    idle_message: str | None = None,
    log_lines: int = 10,
    extra_buttons: Callable[[ButtonPalette], None] | None = None,
) -> RunPanel:
    status = gr.HTML(value=idle_status(idle_message or "Ready."), padding=False)
    log = gr.Textbox(
        label="Log", lines=log_lines, max_lines=20, interactive=False, buttons=["copy"]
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
        start = gr.Button(start_label or f"▶ Start {title}", elem_classes=palette.next(), size="lg")
        stop = gr.Button(
            "■ Stop",
            elem_classes=[STOP_COLOR, "uipp-big"],
            size="lg",
            interactive=False,
        )
    with gr.Row():
        clear = gr.Button("🧹 Clear log", elem_classes=palette.next(), size="lg")
        if extra_buttons is not None:
            extra_buttons(palette)

    panel = RunPanel(
        status=status,
        log=log,
        errors=errors,
        start=start,
        stop=stop,
        clear=clear,
        title=title,
        cancel=cancel,
    )
    _wire_static(panel, idle_message or "Ready.")
    return panel


def _wire_static(panel: RunPanel, idle_message: str) -> None:
    def stop():
        panel.cancel.cancel()
        return (
            status_card("stopped", "Stopping…", detail="Waiting for the worker to exit."),
            gr.update(interactive=False),
        )

    panel.stop.click(
        fn=stop, outputs=[panel.status, panel.stop], api_visibility="private"
    )
    panel.clear.click(
        fn=lambda: (idle_status(idle_message), "", gr.update(visible=False, value="")),
        outputs=[panel.status, panel.log, panel.errors],
        api_visibility="private",
    )


def stream_into_panel(
    panel: RunPanel,
    job: str,
    payload: dict[str, Any],
    *,
    use_subprocess: bool,
    compile_requested: bool = False,
    console_label: str = "",
) -> Iterable[dict[str, Any]]:
    """Generator of Gradio update dicts for one job run."""

    panel.cancel.reset()
    yield {
        panel.status: status_card("running", f"Starting {panel.title}…", detail="Preparing."),
        panel.log: "",
        panel.errors: gr.update(visible=False, value=""),
        panel.start: gr.update(interactive=False),
        panel.stop: gr.update(interactive=True),
    }

    lines: list[str] = []
    final: dict[str, Any] = {}
    for kind, event in stream_job(
        job,
        payload,
        use_subprocess=use_subprocess,
        cancel=panel.cancel,
        compile_requested=compile_requested,
        console_label=console_label or panel.title.lower().replace(" ", "-"),
    ):
        if kind == "progress":
            message = str(event.get("message") or "")
            if message:
                lines.append(message)
                del lines[:-400]
            yield {
                panel.status: progress_to_card(panel.title, event),
                panel.log: "\n".join(lines[-40:]),
            }
        else:
            final = event

    problems = format_errors(final.get("errors"))
    tail = final.get("message") or final.get("error") or "Finished."
    preview = final.get("preview")
    if preview:
        lines.append("Planned changes:")
        lines.extend(f"  {line}" for line in preview)
    lines.append(str(tail))
    yield {
        panel.status: result_to_card(panel.title, final),
        panel.log: "\n".join(lines[-60:]),
        panel.errors: gr.update(visible=bool(problems), value=problems),
        panel.start: gr.update(interactive=True),
        panel.stop: gr.update(interactive=False),
    }


def early_error(panel: RunPanel, message: str) -> dict[str, Any]:
    """Update dict for a validation failure before the job even starts."""

    return {
        panel.status: status_card("error", f"{panel.title} not started", detail=message),
        panel.log: message,
        panel.errors: gr.update(visible=True, value=message),
        panel.start: gr.update(interactive=True),
        panel.stop: gr.update(interactive=False),
    }
