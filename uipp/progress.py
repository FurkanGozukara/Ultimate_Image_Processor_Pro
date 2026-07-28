"""Line protocol used to stream progress out of a job (in-process or child)."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .constants import PROGRESS_PREFIX

ProgressCallback = Callable[[dict], None]


@dataclass
class ProgressEvent:
    """One progress update."""

    message: str = ""
    fraction: float = 0.0
    done: int = 0
    total: int = 0
    speed: float = 0.0
    eta: float = 0.0
    level: str = "info"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "message": self.message,
            "fraction": round(float(self.fraction), 5),
            "done": int(self.done),
            "total": int(self.total),
            "speed": round(float(self.speed), 4),
            "eta": round(float(self.eta), 2),
            "level": self.level,
        }
        payload.update(self.extra)
        return payload

    def human(self) -> str:
        """One compact status line for the textbox."""

        bits = []
        if self.total:
            bits.append(f"{self.done}/{self.total}")
        if self.speed:
            bits.append(f"{self.speed:.2f} img/s")
        if self.eta:
            bits.append(f"ETA {format_eta(self.eta)}")
        prefix = " | ".join(bits)
        if prefix and self.message:
            return f"{prefix} | {self.message}"
        return self.message or prefix


def format_eta(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    return time.strftime("%H:%M:%S", time.gmtime(seconds))


def emit(event: ProgressEvent | dict) -> None:
    """Write one progress line on stdout (parsed by the parent process)."""

    payload = event.to_dict() if isinstance(event, ProgressEvent) else dict(event)
    sys.stdout.write(f"{PROGRESS_PREFIX} {json.dumps(payload, ensure_ascii=False)}\n")
    sys.stdout.flush()


def parse_progress_line(line: str) -> Optional[dict]:
    """Return the payload of a progress line, or None for ordinary output."""

    text = line.strip()
    if not text.startswith(PROGRESS_PREFIX):
        return None
    try:
        return json.loads(text[len(PROGRESS_PREFIX) :].strip())
    except ValueError:
        return None


class ProgressReporter:
    """Rate-limited progress emitter shared by in-process and child jobs."""

    def __init__(
        self,
        total: int = 0,
        *,
        callback: ProgressCallback | None = None,
        min_interval: float = 0.15,
        emit_to_stdout: bool = False,
    ) -> None:
        self.total = int(total)
        self.done = 0
        self.callback = callback
        self.min_interval = float(min_interval)
        self.emit_to_stdout = bool(emit_to_stdout)
        self.start = time.time()
        self._last = 0.0

    def advance(self, message: str = "", step: int = 1, force: bool = False, **extra: Any) -> None:
        self.done += int(step)
        self.report(message, force=force, **extra)

    def report(self, message: str = "", *, force: bool = False, **extra: Any) -> None:
        now = time.time()
        if not force and (now - self._last) < self.min_interval:
            return
        self._last = now
        elapsed = max(1e-6, now - self.start)
        speed = self.done / elapsed
        remaining = max(0, self.total - self.done)
        event = ProgressEvent(
            message=message,
            fraction=(self.done / self.total) if self.total else 0.0,
            done=self.done,
            total=self.total,
            speed=speed,
            eta=(remaining / speed) if speed > 0 else 0.0,
            extra=dict(extra),
        )
        if self.emit_to_stdout:
            emit(event)
        if self.callback is not None:
            self.callback(event.to_dict())

    def finish(self, message: str = "", **extra: Any) -> None:
        self.report(message, force=True, **extra)
