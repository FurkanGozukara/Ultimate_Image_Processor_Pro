"""Job registry.

Every long-running operation lives here as ``run(payload, ctx) -> dict`` so it
can execute unchanged in the Gradio process *or* in a throw-away child
interpreter.  Jobs are imported lazily so that listing them does not import
torch.
"""

from __future__ import annotations

import importlib
import threading
from typing import Any, Callable, Optional

# In-process jobs from different tabs can overlap: Gradio serialises each event
# handler against itself, not against the others.  Model eviction has to know
# about that, or a second job could unload the model the first one is still
# running on.  See :func:`other_jobs_running`.
_ACTIVE_LOCK = threading.Lock()
_ACTIVE_JOBS = 0
# Set on the thread a job runs on, so "is anyone else busy?" can discount the
# caller's own job.  A job asking is one of the count; the Performance tab's
# unload button, which is not a job, is not.
_IN_JOB = threading.local()

JOBS: dict[str, str] = {
    "crop": "uipp.jobs.crop",
    "extract_faces": "uipp.jobs.extract_faces",
    "resize": "uipp.jobs.resize",
    "tiles": "uipp.jobs.tiles",
    "duplicates": "uipp.jobs.duplicates",
    "move_lowres": "uipp.jobs.move_lowres",
    "rename": "uipp.jobs.rename",
    "segment_single": "uipp.jobs.segment_single",
    "segment_batch": "uipp.jobs.segment_batch",
    "runtime_report": "uipp.jobs.runtime_report",
    "precision_benchmark": "uipp.jobs.precision_benchmark",
}


def job_names() -> list[str]:
    return sorted(JOBS)


def load_job(name: str) -> Callable[..., dict]:
    """Import and return the ``run`` callable of a job."""

    module_path = JOBS.get(name)
    if module_path is None:
        raise KeyError(f"Unknown job: {name!r}. Known jobs: {', '.join(job_names())}")
    module = importlib.import_module(module_path)
    run = getattr(module, "run", None)
    if not callable(run):
        raise AttributeError(f"Job module {module_path} has no run() function")
    return run


def other_jobs_running() -> bool:
    """True when a job other than the caller's own is running in this process.

    Unloading a model is only safe while nobody else is mid-forward-pass on it,
    so eviction is skipped while two jobs overlap.  The cost of skipping is the
    old behaviour - both models stay resident until the next switch - which is
    the right trade against tearing a running job's model out from under it.
    """

    mine = 1 if getattr(_IN_JOB, "active", False) else 0
    with _ACTIVE_LOCK:
        return (_ACTIVE_JOBS - mine) > 0


def run_job_inprocess(
    name: str,
    payload: dict[str, Any],
    *,
    on_progress: Optional[Callable[[dict], None]] = None,
    cancel: Any = None,
) -> dict[str, Any]:
    """Execute a job in the current interpreter (subprocess mode disabled)."""

    global _ACTIVE_JOBS

    from ..subprocess_runner import JobCancelled
    from .context import make_inprocess_context

    ctx = make_inprocess_context(on_progress, cancel)
    was_in_job = getattr(_IN_JOB, "active", False)
    _IN_JOB.active = True
    with _ACTIVE_LOCK:
        _ACTIVE_JOBS += 1
    try:
        result = load_job(name)(payload, ctx)
    except JobCancelled as exc:
        return {"ok": False, "cancelled": True, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - surfaced to the user verbatim
        import traceback

        traceback.print_exc()
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE_JOBS -= 1
        _IN_JOB.active = was_in_job
    if not isinstance(result, dict):
        return {"ok": True, "result": result}
    result.setdefault("ok", True)
    return result
