"""Run a job in a throw-away child process.

Why this exists
---------------
CUDA context, cuDNN workspaces, the Inductor cache and every model the job
touched live for as long as the process does.  Running each task in its own
interpreter and letting it exit is the only way to guarantee the VRAM and RAM go
back to zero between tasks - which is exactly what "0 VRAM/RAM leak" means in
practice.  The Gradio process itself never imports torch, so it holds no CUDA
context at all.

Protocol
--------
``python -m uipp.jobs <job> <request.json> <result.json>``

* the child streams ``##UIPP_PROGRESS## {...}`` lines on stdout,
* anything else on stdout/stderr is forwarded to the console verbatim,
* the final result is written to ``result.json`` so it survives a noisy stdout.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Queue
from typing import Any, Callable, Optional

from .paths import REPO_DIR
from .progress import parse_progress_line

ProgressCallback = Callable[[dict], None]


class JobCancelled(RuntimeError):
    """Raised when the user stopped a job."""


@dataclass
class CancelToken:
    """Cooperative cancel flag shared between the UI thread and a running job."""

    _event: threading.Event = field(default_factory=threading.Event)
    _process: Any = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def cancel(self) -> None:
        self._event.set()
        with self._lock:
            process = self._process
        if process is not None:
            terminate_process_tree(process)

    def reset(self) -> None:
        self._event.clear()
        with self._lock:
            self._process = None

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def attach(self, process) -> None:
        with self._lock:
            self._process = process
        if self._event.is_set():
            terminate_process_tree(process)

    def detach(self) -> None:
        with self._lock:
            self._process = None

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise JobCancelled("Cancelled by user.")


def terminate_process_tree(process) -> None:
    """Kill a child process *and its descendants* on Windows and POSIX."""

    if process is None or process.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                capture_output=True,
                check=False,
            )
        else:
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                process.terminate()
    except Exception:
        try:
            process.kill()
        except Exception:
            pass


def child_environment(*, compile_requested: bool = False) -> dict[str, str]:
    """Environment for the worker: repo on PYTHONPATH + compile toolchain."""

    env = dict(os.environ)
    repo = str(REPO_DIR)
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if repo not in parts:
        parts.insert(0, repo)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("UIPP_PROJECT_ROOT", repo)
    try:
        from .compile_support import prepare_subprocess_env

        env = prepare_subprocess_env(env, compile_requested=compile_requested)
    except Exception:
        pass
    return env


def run_job_subprocess(
    job: str,
    payload: dict[str, Any],
    *,
    on_progress: ProgressCallback | None = None,
    cancel: CancelToken | None = None,
    compile_requested: bool = False,
    python_executable: str | None = None,
) -> dict[str, Any]:
    """Run ``job`` in a child interpreter and return its result dict."""

    if cancel is not None:
        cancel.raise_if_cancelled()

    with tempfile.TemporaryDirectory(prefix="uipp_job_") as temp_dir:
        root = Path(temp_dir)
        request_path = root / "request.json"
        result_path = root / "result.json"
        request_path.write_text(
            json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8"
        )

        command = [
            python_executable or sys.executable,
            "-m",
            "uipp.jobs",
            job,
            str(request_path),
            str(result_path),
        ]
        popen_kwargs: dict[str, Any] = {
            "cwd": str(REPO_DIR),
            "env": child_environment(compile_requested=compile_requested),
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "bufsize": 1,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            popen_kwargs["start_new_session"] = True

        process = subprocess.Popen(command, **popen_kwargs)
        if cancel is not None:
            cancel.attach(process)
        try:
            stderr_tail = _pump_output(process, on_progress, cancel)
            return_code = process.wait()
        finally:
            if cancel is not None:
                cancel.detach()

        if cancel is not None and cancel.cancelled:
            raise JobCancelled("Cancelled by user.")

        if result_path.is_file():
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except ValueError:
                result = {"ok": False, "error": "Worker produced an unreadable result file."}
        else:
            result = {
                "ok": False,
                "error": stderr_tail or f"Worker exited with code {return_code} and no result.",
            }
        if return_code != 0 and result.get("ok"):
            result["ok"] = False
            result.setdefault("error", f"Worker exited with code {return_code}")
        return result


def _pump_output(
    process,
    on_progress: ProgressCallback | None,
    cancel: CancelToken | None,
) -> str:
    """Forward child output, extracting progress lines.  Returns stderr tail."""

    queue: "Queue[tuple[str, str]]" = Queue()
    threads = [
        threading.Thread(target=_reader, args=(process.stdout, "out", queue), daemon=True),
        threading.Thread(target=_reader, args=(process.stderr, "err", queue), daemon=True),
    ]
    for thread in threads:
        thread.start()

    stderr_lines: list[str] = []
    while True:
        alive = process.poll() is None or any(t.is_alive() for t in threads)
        try:
            stream, line = queue.get(timeout=0.1)
        except Empty:
            if not alive and queue.empty():
                break
            if cancel is not None and cancel.cancelled:
                terminate_process_tree(process)
            continue
        if stream == "out":
            payload = parse_progress_line(line)
            if payload is not None:
                if on_progress is not None:
                    on_progress(payload)
                continue
            sys.stdout.write(line)
            sys.stdout.flush()
        else:
            stderr_lines.append(line)
            sys.stderr.write(line)
            sys.stderr.flush()
    for thread in threads:
        thread.join(timeout=1.0)
    tail = "".join(stderr_lines[-40:]).strip()
    return tail


def _reader(stream, name: str, queue: "Queue[tuple[str, str]]") -> None:
    if stream is None:
        return
    try:
        for line in iter(stream.readline, ""):
            queue.put((name, line))
    except (ValueError, OSError):
        pass
    finally:
        try:
            stream.close()
        except Exception:
            pass


def run_job(
    job: str,
    payload: dict[str, Any],
    *,
    use_subprocess: bool = True,
    on_progress: ProgressCallback | None = None,
    cancel: CancelToken | None = None,
    compile_requested: bool = False,
) -> dict[str, Any]:
    """Run ``job`` either in a child process or inline in this interpreter."""

    if use_subprocess:
        return run_job_subprocess(
            job,
            payload,
            on_progress=on_progress,
            cancel=cancel,
            compile_requested=compile_requested,
        )

    from .jobs import run_job_inprocess

    return run_job_inprocess(job, payload, on_progress=on_progress, cancel=cancel)
