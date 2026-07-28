"""User preset storage: save / load / delete / remember-last-used.

Design rules
------------
* **The built-in default is not a file.**  ``DEFAULT_PRESET_NAME`` is a virtual
  entry that always sits first in the dropdown, always reflects the shipped
  "best settings", and can never be overwritten or deleted by a user.
* **Forward and backward compatible.**  A preset stores a flat ``{key: value}``
  map.  Keys the running build does not know are kept verbatim and written back
  on the next save, so adding a parameter never invalidates old presets and
  removing one never loses a user's data for other apps sharing the folder.
* **Every save and every load becomes "last used".**  The next start-up restores
  it automatically.
* **Atomic writes.**  A crash mid-save can never leave a truncated JSON file.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from .paths import PRESETS_DIR, ensure_dir
from .preset_value_safety import ComponentSpecs, coerce_preset_value, component_specs

DEFAULT_PRESET_NAME = "Default (built-in)"
LAST_USED_FILE = ".last_used_preset.txt"
PRESET_FORMAT = "uipp_preset"
PRESET_VERSION = 1

_RESERVED_NAMES = {DEFAULT_PRESET_NAME.casefold(), "default (built-in)", "default"}


# --------------------------------------------------------------------------- #
# Paths and names
# --------------------------------------------------------------------------- #
def preset_dir() -> Path:
    return ensure_dir(PRESETS_DIR)


def _last_used_path() -> Path:
    return preset_dir() / LAST_USED_FILE


def sanitize_name(name: str | None) -> str:
    """Turn arbitrary user text into a safe, cross-platform file stem."""

    cleaned = re.sub(r"[^A-Za-z0-9._ ()\-]+", "_", str(name or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ._")
    return cleaned[:120] or "preset"


def is_default_name(name: str | None) -> bool:
    return str(name or "").strip().casefold() in _RESERVED_NAMES


def preset_path(name: str | None) -> Path:
    return preset_dir() / f"{sanitize_name(name)}.json"


def list_preset_names(include_default: bool = True) -> list[str]:
    """Saved preset names, alphabetical, with the built-in default first."""

    names: list[str] = []
    try:
        for path in sorted(preset_dir().glob("*.json"), key=lambda p: p.stem.casefold()):
            if is_default_name(path.stem):
                continue
            names.append(path.stem)
    except OSError:
        names = []
    if include_default:
        return [DEFAULT_PRESET_NAME, *names]
    return names


# --------------------------------------------------------------------------- #
# Last-used bookkeeping
# --------------------------------------------------------------------------- #
def get_last_used_preset_name() -> str | None:
    path = _last_used_path()
    try:
        if not path.exists():
            return None
        value = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return value or None


def set_last_used_preset_name(name: str | None) -> None:
    text = str(name or "").strip()
    try:
        _atomic_write_text(_last_used_path(), text)
    except OSError:
        pass


def clear_last_used_preset_name() -> None:
    try:
        path = _last_used_path()
        if path.exists():
            path.unlink()
    except OSError:
        pass


# --------------------------------------------------------------------------- #
# Reading and writing
# --------------------------------------------------------------------------- #
def _atomic_write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    handle = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=str(path.parent), delete=False, suffix=".tmp"
    )
    try:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    finally:
        handle.close()
    os.replace(handle.name, path)


def read_preset_file(name: str | None) -> dict[str, Any]:
    """Return the raw ``{key: value}`` map stored for ``name`` ({} if missing)."""

    path = preset_path(name)
    try:
        if not path.is_file():
            return {}
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, dict):
        return {}
    values = payload.get("values", payload)
    return dict(values) if isinstance(values, dict) else {}


def write_preset_file(name: str, values: Mapping[str, Any]) -> str:
    """Persist ``values`` under ``name`` and mark it as last used."""

    stem = sanitize_name(name)
    if is_default_name(stem):
        stem = f"{stem} copy"
    path = preset_path(stem)
    document = {
        "_meta": {
            "name": stem,
            "format": PRESET_FORMAT,
            "version": PRESET_VERSION,
        },
        "values": dict(values),
    }
    _atomic_write_text(path, json.dumps(document, indent=2, ensure_ascii=False, default=str))
    set_last_used_preset_name(stem)
    return stem


def delete_preset(name: str | None) -> bool:
    """Delete a user preset.  The built-in default is never touched."""

    if is_default_name(name):
        return False
    path = preset_path(name)
    try:
        if path.is_file():
            path.unlink()
            return True
    except OSError:
        return False
    return False


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
@dataclass
class PresetRegistry:
    """Maps preset keys to the live Gradio components of one app."""

    app_id: str
    components: dict[str, Any]
    order: list[str]
    defaults: dict[str, Any]
    specs: ComponentSpecs

    @classmethod
    def empty(cls, app_id: str) -> "PresetRegistry":
        return cls(app_id=app_id, components={}, order=[], defaults={}, specs={})

    # -- construction ------------------------------------------------------
    def register(self, key: str, component: Any) -> Any:
        """Track ``component`` under ``key`` and return it unchanged."""

        if key in self.components:
            raise KeyError(f"Duplicate preset key: {key!r}")
        self.components[key] = component
        self.order.append(key)
        return component

    def register_many(self, mapping: Mapping[str, Any]) -> None:
        for key, component in mapping.items():
            self.register(key, component)

    def finalize(self) -> None:
        """Snapshot component constraints and the shipped default values."""

        self.specs = component_specs(self.components)
        self.defaults = {}
        for key, component in self.components.items():
            value = getattr(component, "value", None)
            if callable(value):  # gradio allows callables as default factories
                try:
                    value = value()
                except Exception:
                    value = None
            self.defaults[key] = value

    # -- access ------------------------------------------------------------
    @property
    def keys(self) -> list[str]:
        return list(self.order)

    def components_in_order(self) -> list[Any]:
        return [self.components[key] for key in self.order]

    def values_to_payload(self, values: Iterable[Any]) -> dict[str, Any]:
        return {key: value for key, value in zip(self.order, values)}

    def default_payload(self) -> dict[str, Any]:
        return dict(self.defaults)

    def resolve_payload(self, stored: Mapping[str, Any]) -> dict[str, Any]:
        """Merge a stored preset over the shipped defaults, coercing values.

        Missing keys fall back to the built-in default, so a preset written by
        an older build stays valid when new parameters are added.
        """

        resolved: dict[str, Any] = {}
        for key in self.order:
            if key in stored:
                resolved[key] = coerce_preset_value(key, stored[key], self.specs)
            else:
                resolved[key] = self.defaults.get(key)
        return resolved

    def unknown_keys(self, stored: Mapping[str, Any]) -> dict[str, Any]:
        """Keys stored by another app / newer build that we must not drop."""

        known = set(self.order)
        return {key: value for key, value in stored.items() if key not in known}


def load_preset_values(registry: PresetRegistry, name: str | None) -> tuple[str, dict[str, Any], bool]:
    """Resolve ``name`` into ``(resolved_name, values, existed)``.

    ``existed`` is False when the requested preset was missing, in which case the
    built-in defaults are returned so the UI still gets a complete value set.
    """

    requested = str(name or "").strip()
    if not requested or is_default_name(requested):
        return DEFAULT_PRESET_NAME, registry.default_payload(), True

    stored = read_preset_file(requested)
    if not stored:
        return DEFAULT_PRESET_NAME, registry.default_payload(), False
    return sanitize_name(requested), registry.resolve_payload(stored), True


def save_preset_values(
    registry: PresetRegistry,
    name: str,
    values: Mapping[str, Any],
) -> str:
    """Write ``values`` (plus any foreign keys already on disk) under ``name``."""

    stem = sanitize_name(name)
    if is_default_name(stem):
        stem = f"{stem} copy"
    merged = dict(registry.unknown_keys(read_preset_file(stem)))
    merged.update(values)
    return write_preset_file(stem, merged)


def startup_preset_name(registry: PresetRegistry) -> str:
    """Which preset the app should auto-apply on start-up."""

    remembered = get_last_used_preset_name()
    if remembered and not is_default_name(remembered) and preset_path(remembered).is_file():
        return sanitize_name(remembered)
    return DEFAULT_PRESET_NAME
