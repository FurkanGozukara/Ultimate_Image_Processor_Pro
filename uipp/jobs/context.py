"""Execution context handed to every job."""

from __future__ import annotations

import sys
import time
from typing import Any, Callable, Optional

from ..progress import ProgressEvent, emit
from ..subprocess_runner import CancelToken, JobCancelled


class JobContext:
    """Progress reporting + cancellation, identical in-process and in a child."""

    def __init__(
        self,
        *,
        emit_to_stdout: bool = False,
        callback: Callable[[dict], None] | None = None,
        cancel: CancelToken | None = None,
        min_interval: float = 0.12,
    ) -> None:
        self.emit_to_stdout = bool(emit_to_stdout)
        self.callback = callback
        self.cancel_token = cancel
        self.min_interval = float(min_interval)
        self.total = 0
        self.done = 0
        self.start = time.time()
        self._last_emit = 0.0

    # -- cancellation ------------------------------------------------------
    @property
    def cancelled(self) -> bool:
        return bool(self.cancel_token is not None and self.cancel_token.cancelled)

    def check_cancel(self) -> None:
        if self.cancelled:
            raise JobCancelled("Cancelled by user.")

    # -- progress ----------------------------------------------------------
    def set_total(self, total: int) -> None:
        self.total = int(total)
        self.done = 0
        self.start = time.time()

    def advance(self, message: str = "", step: int = 1, **extra: Any) -> None:
        self.done += int(step)
        self.progress(message, **extra)

    def progress(self, message: str = "", *, force: bool = False, **extra: Any) -> None:
        now = time.time()
        if not force and (now - self._last_emit) < self.min_interval:
            return
        self._last_emit = now
        elapsed = max(1e-6, now - self.start)
        speed = self.done / elapsed if self.done else 0.0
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
        self._dispatch(event)

    def status(self, message: str, level: str = "info", **extra: Any) -> None:
        """Send a message without touching the counters."""

        event = ProgressEvent(
            message=message,
            fraction=(self.done / self.total) if self.total else 0.0,
            done=self.done,
            total=self.total,
            level=level,
            extra=dict(extra),
        )
        self._dispatch(event)

    def log(self, message: str) -> None:
        """Write a plain console line (forwarded verbatim by the parent)."""

        sys.stdout.write(f"{message}\n")
        sys.stdout.flush()

    def _dispatch(self, event: ProgressEvent) -> None:
        if self.emit_to_stdout:
            emit(event)
        if self.callback is not None:
            try:
                self.callback(event.to_dict())
            except Exception:
                pass


def make_child_context() -> JobContext:
    return JobContext(emit_to_stdout=True)


def make_inprocess_context(
    callback: Optional[Callable[[dict], None]] = None,
    cancel: CancelToken | None = None,
) -> JobContext:
    return JobContext(emit_to_stdout=False, callback=callback, cancel=cancel)
