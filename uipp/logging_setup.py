"""Console hygiene: silence third-party noise we cannot fix at the source.

Every entry here is a warning that is emitted by a *dependency* about that
dependency's own internals, is not actionable by a user of this app, and would
otherwise be printed on every start-up.  Warnings that point at our own code are
deliberately left visible.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import warnings

_APPLIED = False

# (logger name, regex that must match the *unformatted* message)
_LOG_FILTERS: tuple[tuple[str, str], ...] = (
    # torchao registers its Enum config classes with torch.utils._pytree.
    # torch >= 2.13 supports Enums natively and logs a deprecation for every
    # single class.  Nothing in this repository calls register_constant().
    ("torch.utils._pytree", r"is an Enum subclass and is now natively supported"),
    # Dynamo/inductor chatter that only matters when debugging a compile.
    ("torch._dynamo", r"torch\.compile is not supported"),
)

_WARNING_FILTERS: tuple[tuple[str, str], ...] = (
    # torchvision's v2 transforms emit this from inside their own __init__.
    ("ignore", r"The torchvision\.datapoints and torchvision\.transforms\.v2"),
    ("ignore", r"Failed to load image Python extension"),
    # timm renamed a kwarg it still passes to itself.
    ("ignore", r"Argument\(s\) 'pretrained_cfg' .* deprecated"),
    # hydra 1.3 warns about its own default config-search-path behaviour.
    ("ignore", r"The version_base parameter is not specified"),
    # GroundingDINO / SAM2 vendored code uses torch.meshgrid without indexing=.
    ("ignore", r"torch\.meshgrid: in an upcoming release, it will be required"),
    # torch.load in vendored SAM2 checkpoints.
    ("ignore", r"You are using `torch\.load` with `weights_only=False`"),
    # Pillow tells us a huge image *could* be a decompression bomb; we set
    # MAX_IMAGE_PIXELS deliberately because users batch-process 8K photos.
    ("ignore", r"Image size \(\d+ pixels\) exceeds limit"),
)


class _MessageRegexFilter(logging.Filter):
    """Drop log records whose raw message matches a pattern."""

    def __init__(self, pattern: str) -> None:
        super().__init__()
        self._pattern = re.compile(pattern)

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: D102
        try:
            raw = str(record.msg)
        except Exception:
            return True
        if self._pattern.search(raw):
            return False
        try:
            return not self._pattern.search(record.getMessage())
        except Exception:
            return True


def quiet_third_party_warnings() -> None:
    """Install the log/warning filters.  Safe to call more than once."""

    global _APPLIED
    if _APPLIED:
        return
    _APPLIED = True

    for logger_name, pattern in _LOG_FILTERS:
        logging.getLogger(logger_name).addFilter(_MessageRegexFilter(pattern))

    for action, pattern in _WARNING_FILTERS:
        warnings.filterwarnings(action, message=pattern)  # type: ignore[arg-type]


def configure_environment() -> None:
    """Set the process-wide environment before any heavy import happens."""

    quiet_third_party_warnings()

    # Ultralytics must never try to pip-install anything on a user machine.
    os.environ.setdefault("YOLO_AUTOINSTALL", "0")
    os.environ.setdefault("YOLO_VERBOSE", "False")
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    # Keeps allocator fragmentation low across the long-lived worker loops.
    # expandable_segments is a Linux-only allocator feature; asking for it on
    # Windows only produces a UserWarning on the first allocation.
    if sys.platform != "win32":
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # torchvision >= 0.15 prints a banner unless the beta transforms are opted in.
    os.environ.setdefault("TORCHVISION_DISABLE_BETA_TRANSFORMS_WARNING", "1")


# Libraries that log every HTTP call / every internal step at INFO level.  None of
# it is actionable, and it drowns the progress lines users actually need.
_CHATTY_LOGGERS = (
    "httpx",
    "httpcore",
    "urllib3",
    "huggingface_hub",
    "filelock",
    "matplotlib",
    "PIL",
    "sam2",
    "sam2.sam2_image_predictor",
    "asyncio",
)


def configure_console_logging(level: int = logging.WARNING) -> None:
    """Attach a single stdout handler with a compact format.

    Also forces line buffering: Python block-buffers stdout whenever it is not a
    terminal, so a user piping the app to a log file (or launching it from a .bat
    that does) would otherwise see nothing at all until the process exits -
    including the progress and ETA lines.
    """

    quiet_third_party_warnings()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)  # type: ignore[union-attr]
        except (AttributeError, ValueError, OSError):
            pass
    for name in _CHATTY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    root = logging.getLogger()
    if not any(getattr(h, "_uipp_handler", False) for h in root.handlers):
        handler = logging.StreamHandler(sys.__stdout__)
        handler.setFormatter(logging.Formatter("%(message)s"))
        handler._uipp_handler = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    root.setLevel(level)
