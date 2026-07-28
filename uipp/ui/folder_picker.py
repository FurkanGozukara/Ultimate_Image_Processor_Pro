"""Folder / file textboxes with a native "browse" button.

The app runs on the same machine as the browser, so a native directory dialog is
by far the fastest way to pick a folder.  On a headless host (no DISPLAY, no
tkinter) the button is simply hidden and typing still works.

Whatever the user types, pastes or drops is normalised by
:func:`uipp.paths.normalize_user_path`, so quoted Windows paths, ``file://``
URIs, ``~`` and ``%USERPROFILE%`` all resolve to a real path on both platforms.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Callable

import gradio as gr

from ..paths import normalize_user_path

FOLDER_SYMBOL = "\U0001f4c2"  # 📂
FILE_SYMBOL = "\U0001f4c4"  # 📄
OPEN_SYMBOL = "\U0001f5c2"  # 🗂

_DISPLAY_CHECKED: bool | None = None


def display_available() -> bool:
    """Whether a native dialog can be shown from this process."""

    global _DISPLAY_CHECKED
    if _DISPLAY_CHECKED is not None:
        return _DISPLAY_CHECKED

    if os.environ.get("UIPP_HEADLESS", "").strip().lower() in {"1", "true", "yes"}:
        _DISPLAY_CHECKED = False
        return False
    try:
        import tkinter  # noqa: F401,PLC0415
    except Exception:
        _DISPLAY_CHECKED = False
        return False
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        _DISPLAY_CHECKED = False
        return False
    _DISPLAY_CHECKED = True
    return True


def pick_folder(current: str | None = "") -> str:
    """Open a native directory chooser; return the current value if cancelled."""

    current = normalize_user_path(current)
    if not display_available():
        return current
    try:
        from tkinter import Tk, filedialog

        root = Tk()
        root.withdraw()
        root.wm_attributes("-topmost", 1)
        initial = current if current and os.path.isdir(current) else os.getcwd()
        chosen = filedialog.askdirectory(initialdir=initial)
        root.destroy()
    except Exception:
        return current
    return normalize_user_path(chosen) if chosen else current


def pick_file(current: str | None = "", filetypes: tuple[tuple[str, str], ...] | None = None) -> str:
    """Open a native file chooser; return the current value if cancelled."""

    current = normalize_user_path(current)
    if not display_available():
        return current
    try:
        from tkinter import Tk, filedialog

        root = Tk()
        root.withdraw()
        root.wm_attributes("-topmost", 1)
        initial = os.path.dirname(current) if current else os.getcwd()
        chosen = filedialog.askopenfilename(
            initialdir=initial if os.path.isdir(initial) else os.getcwd(),
            filetypes=list(filetypes or (("All files", "*.*"),)),
        )
        root.destroy()
    except Exception:
        return current
    return normalize_user_path(chosen) if chosen else current


def open_in_file_manager(path: str | None) -> str:
    """Reveal a folder in Explorer / Finder / the Linux file manager."""

    target = normalize_user_path(path)
    if not target:
        return "Nothing to open: the path is empty."
    if os.path.isfile(target):
        target = os.path.dirname(target)
    if not os.path.isdir(target):
        try:
            os.makedirs(target, exist_ok=True)
        except OSError as exc:
            return f"Could not open `{target}`: {exc}"
    try:
        if sys.platform == "win32":
            os.startfile(target)  # noqa: S606
        elif sys.platform == "darwin":
            import subprocess

            subprocess.Popen(["open", target])
        else:
            import shutil
            import subprocess

            for candidate in ("xdg-open", "gio", "nautilus", "dolphin", "thunar", "wslview"):
                exe = shutil.which(candidate)
                if exe:
                    args = [exe, "open", target] if candidate == "gio" else [exe, target]
                    subprocess.Popen(
                        args,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    break
            else:
                return f"No file manager found. The folder is at `{target}`."
    except Exception as exc:
        return f"Could not open `{target}`: {exc}"
    return f"Opened `{target}`"


def folder_input(
    label: str,
    *,
    value: str = "",
    info: str = "",
    placeholder: str = "",
    on_change: Callable[..., Any] | None = None,
    on_change_outputs: Any = None,
    extra_inputs: list[Any] | None = None,
    scale: int = 6,
) -> gr.Textbox:
    """A folder textbox plus a 📂 browse button, already wired together.

    ``on_change`` (if given) is called with ``(path, *extra_inputs)`` whenever the
    path changes - used by the tabs to show "N images will be processed".
    """

    with gr.Row(equal_height=True):
        box = gr.Textbox(
            label=label,
            value=value,
            placeholder=placeholder or "Paste or browse to a folder",
            info=info,
            scale=scale,
            interactive=True,
        )
        browse = gr.Button(
            FOLDER_SYMBOL,
            scale=0,
            min_width=58,
            size="lg",
            visible=display_available(),
            elem_classes=["uipp-slate"],
        )

    browse.click(fn=pick_folder, inputs=[box], outputs=[box], api_visibility="private")

    # Normalise whatever the user typed as soon as they leave the field.
    box.blur(fn=normalize_user_path, inputs=[box], outputs=[box], api_visibility="private")

    if on_change is not None and on_change_outputs is not None:
        inputs = [box, *(extra_inputs or [])]
        box.change(
            fn=on_change,
            inputs=inputs,
            outputs=on_change_outputs,
            api_visibility="private",
            trigger_mode="always_last",
            show_progress="hidden",
        )
        browse.click(
            fn=on_change,
            inputs=inputs,
            outputs=on_change_outputs,
            api_visibility="private",
        )
        for component in extra_inputs or []:
            if hasattr(component, "change"):
                component.change(
                    fn=on_change,
                    inputs=inputs,
                    outputs=on_change_outputs,
                    api_visibility="private",
                    trigger_mode="always_last",
                    show_progress="hidden",
                )
    return box


def open_folder_button(
    label: str,
    path_component: gr.Textbox,
    status_component: Any,
    *,
    elem_classes: list[str] | None = None,
) -> gr.Button:
    """A button that reveals ``path_component``'s folder in the OS file manager."""

    button = gr.Button(
        f"{OPEN_SYMBOL} {label}", size="lg", elem_classes=elem_classes or ["uipp-slate", "uipp-big"]
    )
    button.click(
        fn=open_in_file_manager,
        inputs=[path_component],
        outputs=[status_component],
        api_visibility="private",
    )
    return button
