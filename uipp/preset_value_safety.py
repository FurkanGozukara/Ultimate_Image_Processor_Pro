"""Sanitise stored preset values before they are pushed back into Gradio.

A preset file is user data that can be older than the running build: choices may
have been renamed, sliders re-ranged, a checkbox may have become a dropdown.
Everything here answers one question - *given the component that exists today,
what is the closest legal value to what the user saved?* - so a stale preset
degrades to sensible values instead of raising.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from typing import Any

ComponentSpec = dict[str, Any]
ComponentSpecs = dict[str, ComponentSpec]


def component_spec(component: Any) -> ComponentSpec:
    """Extract the preset-relevant constraints of one Gradio component."""

    spec: ComponentSpec = {"component_type": type(component).__name__}
    for attribute in ("value", "minimum", "maximum", "step", "allow_custom_value", "multiselect"):
        if hasattr(component, attribute):
            try:
                spec[attribute] = getattr(component, attribute)
            except Exception:
                pass
    if hasattr(component, "choices"):
        try:
            spec["choices"] = _choice_values(getattr(component, "choices"))
        except Exception:
            spec["choices"] = []
    if spec["component_type"] == "CheckboxGroup":
        spec["multiselect"] = True
    return spec


def component_specs(mapping: Mapping[str, Any]) -> ComponentSpecs:
    """Build ``{key: spec}`` for a whole component map."""

    return {key: component_spec(component) for key, component in mapping.items()}


def coerce_preset_value(key: str, value: Any, specs: Mapping[str, Mapping[str, Any]] | None) -> Any:
    """Return a value the target component can legally accept."""

    spec = dict((specs or {}).get(key, {}))
    if not spec:
        return value

    fallback = spec.get("value")
    kind = spec.get("component_type", "")
    choices = list(spec.get("choices") or [])
    allow_custom = bool(spec.get("allow_custom_value", False))

    if choices:
        return _coerce_choice(
            value,
            choices,
            allow_custom,
            fallback,
            multiselect=bool(spec.get("multiselect", False)),
        )

    if kind == "Checkbox":
        return _coerce_bool(value, fallback)

    lower = spec.get("minimum")
    upper = spec.get("maximum")
    if kind in {"Slider", "Number"} or lower is not None or upper is not None:
        return _coerce_number(value, lower, upper, fallback, integer_hint=spec.get("step"))

    if kind in {"Textbox", "Code", "Markdown", "HTML"}:
        if value is None:
            return "" if fallback is None else fallback
        if isinstance(value, (str, int, float)):
            return str(value)
        return fallback if fallback is not None else ""

    return value


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _choice_values(choices: Any) -> list[Any]:
    if not choices:
        return []
    return [_choice_value(choice) for choice in choices]


def _choice_value(choice: Any) -> Any:
    if isinstance(choice, (list, tuple)) and len(choice) >= 2:
        return choice[1]
    return choice


def _coerce_choice(
    value: Any,
    choices: Sequence[Any],
    allow_custom_value: bool,
    default: Any,
    *,
    multiselect: bool = False,
) -> Any:
    if multiselect:
        return _coerce_multiselect(value, choices, allow_custom_value, default)

    matched = _match_choice(value, choices)
    if matched is not None:
        return matched
    if allow_custom_value and value not in (None, ""):
        return value
    matched_default = _match_choice(default, choices)
    if matched_default is not None:
        return matched_default
    return choices[0] if choices else default


def _coerce_multiselect(
    value: Any,
    choices: Sequence[Any],
    allow_custom_value: bool,
    default: Any,
) -> list[Any]:
    normalized: list[Any] = []
    for item in _as_list(value):
        matched = _match_choice(item, choices)
        if matched is not None:
            normalized.append(matched)
        elif allow_custom_value:
            normalized.append(item)
    if normalized:
        return normalized
    for item in _as_list(default):
        matched = _match_choice(item, choices)
        if matched is not None:
            normalized.append(matched)
    # An empty selection is legal: never silently re-enable something the user
    # explicitly saved as unselected.
    return normalized


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return list(value)
    if value in (None, ""):
        return []
    return [value]


def _match_choice(value: Any, choices: Sequence[Any]) -> Any:
    for choice in choices:
        if value == choice:
            return choice
    text = str(value).casefold()
    for choice in choices:
        if text == str(choice).casefold():
            return choice
    return None


def _coerce_number(
    value: Any,
    minimum: Any,
    maximum: Any,
    default: Any,
    *,
    integer_hint: Any = None,
) -> Any:
    number = _first_number(value, default, minimum, maximum)
    if number is None:
        return default
    lower = _to_float(minimum)
    upper = _to_float(maximum)
    if lower is not None:
        number = max(number, lower)
    if upper is not None:
        number = min(number, upper)
    if _wants_integer(value, default, integer_hint):
        return int(round(number))
    return number


def _wants_integer(value: Any, default: Any, step: Any) -> bool:
    step_value = _to_float(step)
    if step_value is not None and step_value == int(step_value) and step_value >= 1:
        return True
    for candidate in (default, value):
        if isinstance(candidate, bool):
            continue
        if isinstance(candidate, int):
            return True
        if isinstance(candidate, float):
            return False
    return False


def _to_float(value: Any) -> float | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def _first_number(*values: Any) -> float | None:
    for value in values:
        number = _to_float(value)
        if number is not None:
            return number
    return None


def _coerce_bool(value: Any, default: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"1", "true", "yes", "on", "y"}:
            return True
        if normalized in {"", "0", "false", "no", "off", "none", "n"}:
            return False
    return bool(default)
