"""Drive a job from a Gradio handler while streaming progress.

The job itself runs on a worker thread (it blocks either on a child process or on
a local pool), progress events land on a queue, and the Gradio generator drains
that queue.  Every event is mirrored to the console with the same speed/ETA
figures the UI shows, so a user watching the terminal sees exactly what the
browser shows.
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from typing import Any, Iterator

from ..subprocess_runner import CancelToken, JobCancelled, run_job
from .helpers import format_seconds, status_card

_CONSOLE_MIN_INTERVAL = 0.75


class ConsoleEcho:
    """Throttled console mirror of the progress stream."""

    def __init__(self, label: str) -> None:
        self.label = label
        self._last = 0.0

    def event(self, payload: dict[str, Any], *, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self._last) < _CONSOLE_MIN_INTERVAL:
            return
        self._last = now
        total = int(payload.get("total") or 0)
        done = int(payload.get("done") or 0)
        bits = [f"[{self.label}]"]
        if total:
            percent = 100.0 * done / total
            bits.append(f"{done}/{total} ({percent:5.1f}%)")
        speed = float(payload.get("speed") or 0.0)
        if speed:
            bits.append(f"{speed:.2f} img/s")
        eta = float(payload.get("eta") or 0.0)
        if eta:
            bits.append(f"ETA {format_seconds(eta)}")
        message = str(payload.get("message") or "").strip()
        if message:
            bits.append(f"| {message}")
        sys.stdout.write(" ".join(bits) + "\n")
        sys.stdout.flush()

    def line(self, text: str) -> None:
        sys.stdout.write(f"[{self.label}] {text}\n")
        sys.stdout.flush()


def stream_job(
    job: str,
    payload: dict[str, Any],
    *,
    use_subprocess: bool = True,
    cancel: CancelToken | None = None,
    compile_requested: bool = False,
    console_label: str = "job",
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``("progress", event)`` items, then a final ``("result", result)``."""

    events: "queue.Queue[dict | None]" = queue.Queue()
    box: dict[str, Any] = {}
    echo = ConsoleEcho(console_label)
    started = time.time()
    mode = "subprocess" if use_subprocess else "in-process"
    echo.line(f"started ({mode})")

    def worker() -> None:
        try:
            box["result"] = run_job(
                job,
                payload,
                use_subprocess=use_subprocess,
                on_progress=events.put,
                cancel=cancel,
                compile_requested=compile_requested,
            )
        except JobCancelled as exc:
            box["result"] = {"ok": False, "cancelled": True, "error": str(exc)}
        except Exception as exc:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            box["result"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            events.put(None)

    thread = threading.Thread(target=worker, name=f"uipp-{job}", daemon=True)
    thread.start()

    while True:
        try:
            item = events.get(timeout=0.25)
        except queue.Empty:
            if not thread.is_alive() and events.empty():
                break
            continue
        if item is None:
            break
        item.setdefault("elapsed", time.time() - started)
        echo.event(item)
        yield "progress", item

    thread.join(timeout=5)
    result = box.get("result") or {"ok": False, "error": "Job produced no result."}
    result.setdefault("elapsed", time.time() - started)
    echo.event(
        {
            "message": result.get("message") or result.get("error") or "finished",
            "done": result.get("processed", 0),
            "total": result.get("processed", 0),
        },
        force=True,
    )
    yield "result", result


def progress_to_card(title: str, event: dict[str, Any]) -> str:
    return status_card(
        "running",
        title,
        detail=str(event.get("message") or ""),
        fraction=float(event.get("fraction") or 0.0),
        done=int(event.get("done") or 0),
        total=int(event.get("total") or 0),
        speed=float(event.get("speed") or 0.0),
        eta=float(event.get("eta") or 0.0),
        elapsed=float(event.get("elapsed") or 0.0),
    )


def result_to_card(title: str, result: dict[str, Any]) -> str:
    if result.get("cancelled"):
        return status_card(
            "stopped",
            f"{title} stopped",
            detail="Cancelled by user. Partial results were kept.",
            elapsed=float(result.get("elapsed") or 0.0),
        )
    if not result.get("ok"):
        return status_card(
            "error",
            f"{title} failed",
            detail=str(result.get("error") or "Unknown error."),
            elapsed=float(result.get("elapsed") or 0.0),
        )
    processed = int(result.get("processed") or 0)
    total = processed + int(result.get("skipped") or 0) + int(result.get("failed") or 0)
    seconds = float(result.get("seconds") or result.get("elapsed") or 0.0)
    state = "error" if result.get("failed") else "done"
    return status_card(
        state if result.get("failed") else "done",
        f"{title} complete",
        detail=str(result.get("message") or ""),
        fraction=1.0,
        done=processed,
        total=total or processed,
        speed=(processed / seconds) if seconds else 0.0,
        elapsed=seconds,
    )
