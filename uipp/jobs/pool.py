"""Worker pools for batch jobs.

The key fix over the previous implementation: a detector is loaded **once per
worker process** through a pool initializer.  The old Extract Faces path called
``initialize_detection_models`` inside the per-image task, so SAM 3.1 (or YOLO)
was rebuilt from disk for every single photo.
"""

from __future__ import annotations

import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Callable, Iterable, Sequence

from ..subprocess_runner import JobCancelled

_WORKER_DETECTOR: Any = None
_WORKER_EXTRA: dict[str, Any] = {}


# --------------------------------------------------------------------------- #
# Worker-side helpers
# --------------------------------------------------------------------------- #
def init_detector_worker(detector_payload: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    """Pool initializer: build the detector once for this worker process."""

    global _WORKER_DETECTOR, _WORKER_EXTRA
    from ..logging_setup import configure_environment
    from ..detection.manager import DetectorConfig, load_detector

    configure_environment()
    _WORKER_EXTRA = dict(extra or {})
    _WORKER_DETECTOR = load_detector(DetectorConfig.from_dict(detector_payload))


def init_plain_worker(extra: dict[str, Any] | None = None) -> None:
    """Pool initializer for CPU-only jobs."""

    global _WORKER_EXTRA
    from ..logging_setup import configure_environment

    configure_environment()
    _WORKER_EXTRA = dict(extra or {})


def worker_detector() -> Any:
    if _WORKER_DETECTOR is None:
        raise RuntimeError("Worker detector was not initialised")
    return _WORKER_DETECTOR


def worker_extra() -> dict[str, Any]:
    return _WORKER_EXTRA


# --------------------------------------------------------------------------- #
# Pool driver
# --------------------------------------------------------------------------- #
def spawn_context():
    """Always use spawn: fork + CUDA is unsafe, and Windows has no fork."""

    return multiprocessing.get_context("spawn")


def map_pool(
    fn: Callable[..., Any],
    items: Sequence[Any],
    *,
    ctx,
    workers: int = 1,
    initializer: Callable[..., None] | None = None,
    initargs: tuple = (),
    label: str = "",
    on_result: Callable[[Any], None] | None = None,
    inline_threshold: int = 1,
) -> list[Any]:
    """Run ``fn`` over ``items``, reporting progress and honouring cancellation.

    With ``workers <= inline_threshold`` the work runs in this process, which
    avoids paying a spawn + model-load cost for a single-worker run.
    """

    results: list[Any] = []
    total = len(items)
    ctx.set_total(total)
    if total == 0:
        return results

    workers = max(1, min(int(workers), total))
    if workers <= inline_threshold:
        if initializer is not None:
            initializer(*initargs)
        for item in items:
            ctx.check_cancel()
            outcome = fn(item)
            results.append(outcome)
            if on_result is not None:
                on_result(outcome)
            ctx.advance(_describe(outcome, item, label))
        ctx.progress(f"{label} finished".strip(), force=True)
        return results

    executor = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=spawn_context(),
        initializer=initializer,
        initargs=initargs,
    )
    try:
        futures = {executor.submit(fn, item): item for item in items}
        for future in as_completed(futures):
            if ctx.cancelled:
                for pending in futures:
                    pending.cancel()
                executor.shutdown(wait=False, cancel_futures=True)
                raise JobCancelled("Cancelled by user.")
            item = futures[future]
            try:
                outcome = future.result()
            except Exception as exc:  # noqa: BLE001
                outcome = {"ok": False, "item": str(item), "error": f"{type(exc).__name__}: {exc}"}
            results.append(outcome)
            if on_result is not None:
                on_result(outcome)
            ctx.advance(_describe(outcome, item, label))
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    ctx.progress(f"{label} finished".strip(), force=True)
    return results


def map_pool_devices(
    fn: Callable[..., Any],
    items: Sequence[Any],
    *,
    ctx,
    detector_payload: dict[str, Any],
    devices: Sequence[str],
    workers_per_device: int = 1,
    extra: dict[str, Any] | None = None,
    label: str = "",
    on_result: Callable[[Any], None] | None = None,
) -> list[Any]:
    """Fan ``items`` out over several GPUs, one pool per device.

    A single device with a single worker runs inline, so the common case never
    pays for an extra process spawn or a second model load.
    """

    devices = [str(d) for d in devices] or ["cuda:0"]
    workers_per_device = max(1, int(workers_per_device))
    total_workers = len(devices) * workers_per_device

    if total_workers <= 1 or len(items) <= 1:
        payload = dict(detector_payload)
        payload["device"] = devices[0]
        return map_pool(
            fn,
            items,
            ctx=ctx,
            workers=1,
            initializer=init_detector_worker,
            initargs=(payload, extra or {}),
            label=label,
            on_result=on_result,
        )

    if len(devices) == 1:
        payload = dict(detector_payload)
        payload["device"] = devices[0]
        return map_pool(
            fn,
            items,
            ctx=ctx,
            workers=workers_per_device,
            initializer=init_detector_worker,
            initargs=(payload, extra or {}),
            label=label,
            on_result=on_result,
        )

    ctx.set_total(len(items))
    shards = shard(items, len(devices))
    executors = []
    futures: dict[Any, Any] = {}
    try:
        for device, bucket in zip(devices, shards):
            if not bucket:
                continue
            payload = dict(detector_payload)
            payload["device"] = device
            executor = ProcessPoolExecutor(
                max_workers=min(workers_per_device, len(bucket)),
                mp_context=spawn_context(),
                initializer=init_detector_worker,
                initargs=(payload, extra or {}),
            )
            executors.append(executor)
            for item in bucket:
                futures[executor.submit(fn, item)] = item

        results: list[Any] = []
        for future in as_completed(futures):
            if ctx.cancelled:
                for executor in executors:
                    executor.shutdown(wait=False, cancel_futures=True)
                raise JobCancelled("Cancelled by user.")
            item = futures[future]
            try:
                outcome = future.result()
            except Exception as exc:  # noqa: BLE001
                outcome = {"ok": False, "item": str(item), "error": f"{type(exc).__name__}: {exc}"}
            results.append(outcome)
            if on_result is not None:
                on_result(outcome)
            ctx.advance(_describe(outcome, item, label))
        return results
    finally:
        for executor in executors:
            executor.shutdown(wait=True, cancel_futures=True)


def _describe(outcome: Any, item: Any, label: str) -> str:
    if isinstance(outcome, dict):
        name = outcome.get("name") or os.path.basename(str(outcome.get("path") or item))
        if not outcome.get("ok", True):
            return f"{name}: {outcome.get('error', 'failed')}"
        note = outcome.get("note")
        return f"{name}{f' - {note}' if note else ''}"
    return os.path.basename(str(item))


def shard(items: Sequence[Any], count: int) -> list[list[Any]]:
    """Split ``items`` round-robin into ``count`` shards."""

    count = max(1, int(count))
    buckets: list[list[Any]] = [[] for _ in range(count)]
    for index, item in enumerate(items):
        buckets[index % count].append(item)
    return buckets
