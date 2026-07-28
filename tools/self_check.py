"""Fast, torch-free self-check of the pure logic the whole app depends on.

    python tools/self_check.py

Covers the pieces where a silent regression would be expensive: path handling,
preset forward/backward compatibility, aspect-ratio fitting, resolution parsing
and mask geometry.  Runs in well under a second and needs no GPU.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FAILURES: list[str] = []
CHECKS = 0


def check(condition: bool, description: str, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(f"{description}{f'  [{detail}]' if detail else ''}")


def section(name: str) -> None:
    print(f"\n--- {name} ---")


# --------------------------------------------------------------------------- #
def test_paths() -> None:
    from uipp.paths import normalize_user_path

    section("path normalisation")
    home = os.path.expanduser("~")
    cases = [
        ("", ""),
        ('  "C:\\photos\\in"  ', "C:\\photos\\in" if os.name == "nt" else "C:/photos/in"),
        ("& 'C:\\photos\\in'", "C:\\photos\\in" if os.name == "nt" else "C:/photos/in"),
        ("~", home),
    ]
    for raw, expected in cases:
        got = normalize_user_path(raw)
        if os.name != "nt" and expected.startswith("C:"):
            # A Windows path on Linux stays literal; just assert the quotes went.
            check("\"" not in got and "'" not in got, f"quotes stripped from {raw!r}", got)
            continue
        check(got == expected, f"normalize({raw!r}) == {expected!r}", got)

    trailing = normalize_user_path(str(ROOT) + os.sep)
    check(trailing == str(ROOT), "trailing separator removed", trailing)

    doubled = normalize_user_path(str(ROOT) + os.sep + os.sep + "uipp")
    check(doubled == str(ROOT / "uipp"), "duplicate separators collapsed", doubled)

    uri = normalize_user_path(Path(ROOT).as_uri())
    check(Path(uri) == ROOT, "file:// URI resolved", uri)

    if os.name == "nt":
        unc = normalize_user_path("\\\\server\\share\\folder\\")
        check(unc == "\\\\server\\share\\folder", "UNC prefix preserved", unc)
    print(f"  {CHECKS} checks so far")


def test_geometry() -> None:
    from uipp.geometry import bbox_from_detections, fit_box_to_aspect, pad_box

    section("aspect-ratio fitting")
    for target in [(1024, 1024), (1280, 720), (1080, 1920), (3, 7)]:
        want = target[0] / target[1]
        for box in ([100, 100, 400, 300], [0, 0, 20, 900], [500, 500, 505, 505]):
            for pad, unit in ((0, "percent"), (25, "percent"), (150, "pixel"), (-10, "percent")):
                fitted = fit_box_to_aspect(
                    box, *target, 1920, 1080, padding_value=pad, padding_unit=unit
                )
                if fitted is None:
                    continue
                width = fitted[2] - fitted[0]
                height = fitted[3] - fitted[1]
                error = abs(width / height - want) / want
                # Integer pixel coordinates cannot express every ratio exactly; the
                # achievable error scales with 1/size, so allow one pixel of slack.
                tolerance = max(0.005, 1.0 / min(width, height))
                check(
                    error <= tolerance,
                    f"aspect kept for {target} box={box} pad={pad}{unit}",
                    f"got {width}x{height} ({width / height:.4f} vs {want:.4f})",
                )
                check(
                    0 <= fitted[0] < fitted[2] <= 1920 and 0 <= fitted[1] < fitted[3] <= 1080,
                    "fitted box stays inside the image",
                    str(fitted),
                )

    # padding must never invert a box
    padded = pad_box([100, 100, 110, 110], 500, 500, padding_value=-99, padding_unit="percent")
    check(padded[2] > padded[0] and padded[3] > padded[1], "negative padding cannot invert a box")

    class _Box:
        def __init__(self, xyxy):
            self.xyxy = xyxy

    class _Det:
        def __init__(self, score, xyxy):
            self.score = score
            self.box = _Box(xyxy)

    dets = [_Det(0.2, [10, 10, 20, 20]), _Det(0.9, [100, 100, 300, 400])]
    best = bbox_from_detections(dets, "Best instance", 1000, 1000)
    check(best == [100, 100, 300, 400], "best instance picks the highest score", str(best))
    union = bbox_from_detections(dets, "All instances (union)", 1000, 1000)
    check(union == [10, 10, 300, 400], "union spans every detection", str(union))
    print(f"  {CHECKS} checks so far")


def test_resolutions() -> None:
    from uipp.imaging import parse_resolutions

    section("resolution parsing")
    check(parse_resolutions("1024x1024") == [(1024, 1024)], "single resolution")
    check(
        parse_resolutions(" 1024X1024 , 1280*720 ,1920×1080 ")
        == [(1024, 1024), (1280, 720), (1920, 1080)],
        "separators, case and unicode multiplication sign",
    )
    check(parse_resolutions("512x512,512x512") == [(512, 512)], "duplicates removed")
    for bad in ("", "abc", "1024", "0x100", "-4x4"):
        try:
            parse_resolutions(bad)
        except ValueError:
            continue
        FAILURES.append(f"parse_resolutions({bad!r}) should have raised")
    print(f"  {CHECKS} checks so far")


def test_mask_geometry() -> None:
    import numpy as np

    from uipp.imaging import mask_bbox

    section("mask geometry")
    mask = np.zeros((100, 200), dtype=bool)
    mask[10:40, 50:150] = True
    check(mask_bbox(mask) == [50, 10, 150, 40], "tight box around a rectangle")
    check(mask_bbox(np.zeros((10, 10), dtype=bool)) is None, "empty mask returns None")
    single = np.zeros((10, 10), dtype=bool)
    single[5, 5] = True
    check(mask_bbox(single) == [5, 5, 6, 6], "single pixel gives a 1x1 box")
    print(f"  {CHECKS} checks so far")


def test_presets() -> None:
    section("preset compatibility")
    with tempfile.TemporaryDirectory(prefix="uipp_presets_") as temp:
        os.environ["UIPP_PRESETS_DIR"] = temp
        for module in [m for m in list(sys.modules) if m.startswith("uipp")]:
            del sys.modules[module]
        from uipp.presets import (  # noqa: PLC0415
            DEFAULT_PRESET_NAME,
            PresetRegistry,
            delete_preset,
            get_last_used_preset_name,
            list_preset_names,
            load_preset_values,
            read_preset_file,
            save_preset_values,
            startup_preset_name,
        )

        class Fake:
            """Stands in for a Gradio component."""

            def __init__(self, value, minimum=None, maximum=None, choices=None, kind="Slider"):
                self.value = value
                if minimum is not None:
                    self.minimum = minimum
                if maximum is not None:
                    self.maximum = maximum
                if choices is not None:
                    self.choices = choices
                self.__class__ = type(kind, (Fake,), {}) if kind != "Slider" else Fake

        registry = PresetRegistry.empty("test")
        registry.register("folder", Fake("", kind="Textbox"))
        registry.register("count", Fake(4, minimum=1, maximum=16))
        registry.register("mode", Fake("fast", choices=["fast", "slow"], kind="Dropdown"))
        registry.register("flag", Fake(True, kind="Checkbox"))
        registry.finalize()

        saved = save_preset_values(
            registry, "My Preset!", {"folder": "/tmp/x", "count": 9, "mode": "slow", "flag": False}
        )
        check(saved in list_preset_names(), "saved preset appears in the list", saved)
        check(get_last_used_preset_name() == saved, "saving sets last-used")
        check(startup_preset_name(registry) == saved, "start-up restores the last-used preset")

        name, values, existed = load_preset_values(registry, saved)
        check(existed and values["count"] == 9 and values["mode"] == "slow", "round-trip", str(values))

        # A NEW parameter added by a later build must fall back to its default.
        registry.register("brand_new", Fake(0.5, minimum=0.0, maximum=1.0))
        registry.finalize()
        _n, values, _e = load_preset_values(registry, saved)
        check(values["brand_new"] == 0.5, "unknown-to-the-preset key uses the shipped default")

        # An out-of-range / renamed value must be coerced, not crash.
        save_preset_values(registry, "stale", {"count": 999, "mode": "removed-option", "flag": "yes"})
        _n, values, _e = load_preset_values(registry, "stale")
        check(values["count"] == 16, "out-of-range number clamped", str(values["count"]))
        check(values["mode"] == "fast", "removed choice falls back", str(values["mode"]))
        check(values["flag"] is True, "string boolean parsed", str(values["flag"]))

        # Keys belonging to another app / a newer build survive a save.
        save_preset_values(registry, "shared", {"folder": "/a", "future_key": 123})
        registry_small = PresetRegistry.empty("test")
        registry_small.register("folder", Fake("", kind="Textbox"))
        registry_small.finalize()
        save_preset_values(registry_small, "shared", {"folder": "/b"})
        stored = read_preset_file("shared")
        check(stored.get("future_key") == 123, "foreign keys preserved across saves", str(stored))
        check(stored.get("folder") == "/b", "own key updated")

        # The built-in default is virtual and immutable.
        check(list_preset_names()[0] == DEFAULT_PRESET_NAME, "default preset is listed first")
        check(delete_preset(DEFAULT_PRESET_NAME) is False, "built-in default cannot be deleted")
        renamed = save_preset_values(registry, DEFAULT_PRESET_NAME, {"folder": "/x"})
        check(renamed != DEFAULT_PRESET_NAME, "saving over the built-in name is renamed", renamed)

        _n, values, existed = load_preset_values(registry, "does-not-exist")
        check(not existed and values["count"] == 4, "missing preset falls back to defaults")
    os.environ.pop("UIPP_PRESETS_DIR", None)
    print(f"  {CHECKS} checks so far")


def test_jobs_registry() -> None:
    section("job registry")
    for module in [m for m in list(sys.modules) if m.startswith("uipp")]:
        del sys.modules[module]
    from uipp.jobs import JOBS, load_job

    for name in JOBS:
        try:
            check(callable(load_job(name)), f"job {name!r} is importable")
        except Exception as exc:  # noqa: BLE001
            FAILURES.append(f"job {name!r} failed to import: {exc}")
    check("torch" not in sys.modules, "importing every job did not pull in torch")
    print(f"  {CHECKS} checks so far")


def test_ui_builds_without_torch() -> None:
    section("UI construction")
    for module in [m for m in list(sys.modules) if m.startswith("uipp")]:
        del sys.modules[module]
    from uipp.app_ui import build_app

    demo = build_app()
    check(demo is not None, "the Gradio app builds")
    check("torch" not in sys.modules, "building the UI does not import torch")
    check("ultralytics" not in sys.modules, "building the UI does not import ultralytics")
    print(f"  {CHECKS} checks so far")


def main() -> int:
    test_paths()
    test_geometry()
    test_resolutions()
    test_mask_geometry()
    test_presets()
    test_jobs_registry()
    test_ui_builds_without_torch()

    print()
    if FAILURES:
        print(f"FAILED  {len(FAILURES)} of {CHECKS} checks:")
        for failure in FAILURES:
            print(f"  - {failure}")
        return 1
    print(f"PASSED  all {CHECKS} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
