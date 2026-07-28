"""Worker entry point: ``python -m uipp.jobs <job> <request.json> <result.json>``."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) < 4:
        sys.stderr.write(
            "usage: python -m uipp.jobs <job> <request.json> <result.json>\n"
        )
        return 2

    job_name, request_path, result_path = argv[1], Path(argv[2]), Path(argv[3])

    from uipp.logging_setup import configure_console_logging, configure_environment

    configure_environment()
    configure_console_logging()

    from uipp.jobs import load_job
    from uipp.jobs.context import make_child_context

    result: dict
    try:
        payload = json.loads(request_path.read_text(encoding="utf-8"))
    except Exception as exc:
        result = {"ok": False, "error": f"Could not read job request: {exc}"}
        _write(result_path, result)
        return 1

    ctx = make_child_context()
    try:
        outcome = load_job(job_name)(payload, ctx)
        result = outcome if isinstance(outcome, dict) else {"ok": True, "result": outcome}
        result.setdefault("ok", True)
    except KeyboardInterrupt:
        result = {"ok": False, "cancelled": True, "error": "Cancelled."}
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    _write(result_path, result)

    # Release CUDA before the interpreter tears down so a hung driver cannot
    # keep the process (and its VRAM) alive.
    try:
        from uipp.runtime import empty_cuda_cache

        empty_cuda_cache()
    except Exception:
        pass
    return 0 if result.get("ok") else 1


def _write(path: Path, payload: dict) -> None:
    try:
        path.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")
    except Exception as exc:  # pragma: no cover
        sys.stderr.write(f"Could not write job result: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
