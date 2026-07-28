"""Preset bar: save / load / delete configurations, with last-used memory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gradio as gr

from ..presets import (
    DEFAULT_PRESET_NAME,
    PresetRegistry,
    clear_last_used_preset_name,
    delete_preset,
    is_default_name,
    list_preset_names,
    load_preset_values,
    preset_path,
    sanitize_name,
    save_preset_values,
    set_last_used_preset_name,
    startup_preset_name,
)
from .theme import STOP_COLOR, ButtonPalette


@dataclass
class PresetBar:
    """Handles to the preset controls so they can be wired after the tabs exist."""

    dropdown: gr.Dropdown
    name_box: gr.Textbox
    save_button: gr.Button
    load_button: gr.Button
    delete_button: gr.Button
    refresh_button: gr.Button
    status: gr.Markdown


def build_preset_bar() -> PresetBar:
    """Render the preset controls (wiring happens later, in :func:`wire_presets`)."""

    palette = ButtonPalette(start=2)
    with gr.Accordion("⭐ Presets — save, load and auto-remember every setting", open=False):
        gr.Markdown(
            "Presets capture **every** control in this app, across all tabs. The preset "
            "you last saved or loaded is restored automatically the next time the app "
            f"starts. `{DEFAULT_PRESET_NAME}` holds the shipped best-practice values; it "
            "lives in code, not in your presets folder, so it can never be overwritten "
            "or deleted.",
            elem_classes=["uipp-help"],
        )
        with gr.Row():
            dropdown = gr.Dropdown(
                choices=list_preset_names(),
                value=DEFAULT_PRESET_NAME,
                label="Preset",
                interactive=True,
                allow_custom_value=False,
                scale=3,
                info=(
                    "Pick a saved preset, then press **Load preset**. Selecting one here "
                    "does not change anything until you press Load, so you can never lose "
                    "the settings you are editing by mis-clicking."
                ),
            )
            name_box = gr.Textbox(
                label="Save as",
                placeholder="my-portrait-crops",
                scale=3,
                info="Leave empty to overwrite the preset selected on the left.",
            )
        with gr.Row():
            load_button = gr.Button("📂 Load preset", elem_classes=palette.next())
            save_button = gr.Button("💾 Save preset", elem_classes=palette.next())
            delete_button = gr.Button("🗑️ Delete preset", elem_classes=[STOP_COLOR, "uipp-big"])
            refresh_button = gr.Button("🔄 Refresh list", elem_classes=palette.next())
        status = gr.Markdown("")
    return PresetBar(
        dropdown=dropdown,
        name_box=name_box,
        save_button=save_button,
        load_button=load_button,
        delete_button=delete_button,
        refresh_button=refresh_button,
        status=status,
    )


def wire_presets(bar: PresetBar, registry: PresetRegistry) -> None:
    """Attach the preset handlers once every tracked component exists."""

    registry.finalize()
    tracked = registry.components_in_order()

    def _updates(values: dict[str, Any]) -> list[Any]:
        return [gr.update(value=values.get(key)) for key in registry.keys]

    def do_load(selected: str | None):
        name, values, existed = load_preset_values(registry, selected)
        if existed and not is_default_name(name):
            set_last_used_preset_name(name)
            message = f"✅ Loaded preset **{name}** and set it as the one to restore next start-up."
        elif is_default_name(name) and existed:
            clear_last_used_preset_name()
            message = f"✅ Loaded **{DEFAULT_PRESET_NAME}** — the shipped best-practice settings."
        else:
            clear_last_used_preset_name()
            message = (
                f"⚠️ Preset `{selected}` no longer exists on disk. "
                f"Loaded **{DEFAULT_PRESET_NAME}** instead."
            )
        return (
            *_updates(values),
            gr.update(choices=list_preset_names(), value=name),
            message,
        )

    def do_save(name_input: str | None, selected: str | None, *values: Any):
        requested = str(name_input or "").strip()
        if not requested:
            requested = "" if is_default_name(selected) else str(selected or "").strip()
        if not requested:
            return (
                gr.update(choices=list_preset_names(), value=selected),
                gr.update(),
                (
                    f"⚠️ Type a name in **Save as** — `{DEFAULT_PRESET_NAME}` is read-only "
                    "so it cannot be overwritten."
                ),
            )
        payload = registry.values_to_payload(values)
        saved = save_preset_values(registry, requested, payload)
        note = ""
        if sanitize_name(requested) != requested.strip():
            note = f" (name cleaned up to `{saved}`)"
        elif is_default_name(requested):
            note = f" (the built-in name is reserved, saved as `{saved}`)"
        return (
            gr.update(choices=list_preset_names(), value=saved),
            gr.update(value=""),
            f"💾 Saved **{saved}**{note}. It will be restored automatically next start-up.",
        )

    def do_delete(selected: str | None):
        name = str(selected or "").strip()
        if not name or is_default_name(name):
            return (
                *[gr.update() for _ in registry.keys],
                gr.update(choices=list_preset_names(), value=DEFAULT_PRESET_NAME),
                f"⚠️ `{DEFAULT_PRESET_NAME}` cannot be deleted. Select one of your own presets.",
            )
        existed = preset_path(name).is_file()
        delete_preset(name)
        remaining = list_preset_names()
        follow_up = remaining[1] if len(remaining) > 1 else DEFAULT_PRESET_NAME
        loaded_name, values, _ = load_preset_values(registry, follow_up)
        if is_default_name(loaded_name):
            clear_last_used_preset_name()
        else:
            set_last_used_preset_name(loaded_name)
        message = (
            f"🗑️ Deleted **{name}**. Loaded **{loaded_name}**."
            if existed
            else f"⚠️ `{name}` was already gone. Loaded **{loaded_name}**."
        )
        return (*_updates(values), gr.update(choices=remaining, value=loaded_name), message)

    def do_refresh(selected: str | None):
        names = list_preset_names()
        value = selected if selected in names else DEFAULT_PRESET_NAME
        return gr.update(choices=names, value=value), f"🔄 {len(names) - 1} saved preset(s)."

    def on_startup():
        name = startup_preset_name(registry)
        loaded_name, values, existed = load_preset_values(registry, name)
        if is_default_name(loaded_name):
            message = (
                f"Using **{DEFAULT_PRESET_NAME}** (shipped best-practice settings)."
                if existed
                else f"⚠️ Remembered preset `{name}` is missing. Using **{DEFAULT_PRESET_NAME}**."
            )
        else:
            message = f"↩️ Restored your last used preset: **{loaded_name}**."
        return (
            *_updates(values),
            gr.update(choices=list_preset_names(), value=loaded_name),
            message,
        )

    load_outputs = [*tracked, bar.dropdown, bar.status]

    # Loading is deliberately explicit (button, not dropdown.change):
    #  * selecting a preset by accident must never silently discard the settings
    #    the user is in the middle of editing, and
    #  * a change handler that also writes the dropdown re-triggers itself, which
    #    left every one of the ~150 tracked components stuck showing a spinner.
    bar.load_button.click(
        fn=do_load,
        inputs=[bar.dropdown],
        outputs=load_outputs,
        api_name="load_preset",
        show_progress="hidden",
    )
    bar.save_button.click(
        fn=do_save,
        inputs=[bar.name_box, bar.dropdown, *tracked],
        outputs=[bar.dropdown, bar.name_box, bar.status],
        api_name="save_preset",
        show_progress="hidden",
    )
    bar.delete_button.click(
        fn=do_delete,
        inputs=[bar.dropdown],
        outputs=load_outputs,
        api_name="delete_preset",
        show_progress="hidden",
    )
    bar.refresh_button.click(
        fn=do_refresh,
        inputs=[bar.dropdown],
        outputs=[bar.dropdown, bar.status],
        api_visibility="private",
    )
    return on_startup, load_outputs
