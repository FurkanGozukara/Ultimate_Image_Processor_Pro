"""Lazy torch runtime: imports, device probing and performance switches.

Importing this module is cheap - it does *not* import torch.  Torch is only
pulled in when :func:`get_torch` is first called, which happens inside a worker
(or inside a subprocess), never while Gradio is merely rendering the UI.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field, asdict
from typing import Any

from .constants import (
    ATTENTION_AUTO,
    PRECISION_BF16,
    PRECISION_TO_TORCH,
)
from .logging_setup import configure_environment

_TORCH = None
_PERF_APPLIED: dict[str, Any] = {}


# --------------------------------------------------------------------------- #
# Lazy imports
# --------------------------------------------------------------------------- #
def get_torch():
    """Import torch on first use and return the module."""

    global _TORCH
    if _TORCH is None:
        configure_environment()
        import torch  # noqa: PLC0415  (deliberately lazy)

        _TORCH = torch
    return _TORCH


def torch_is_loaded() -> bool:
    """True when torch has already been imported in this process."""

    import sys

    return "torch" in sys.modules


def module_available(name: str) -> bool:
    """Whether ``name`` can be imported, without executing it."""

    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, ModuleNotFoundError, AttributeError):
        return False


# --------------------------------------------------------------------------- #
# Device information (torch-free where possible)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GpuInfo:
    """One CUDA device as reported by nvidia-smi or torch."""

    index: int
    name: str
    total_mb: int
    free_mb: int

    @property
    def total_gb(self) -> float:
        return round(self.total_mb / 1024, 2)

    @property
    def free_gb(self) -> float:
        return round(self.free_mb / 1024, 2)


def probe_gpus_without_torch() -> list[GpuInfo]:
    """Query nvidia-smi so the UI can show GPUs without initialising CUDA."""

    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [
                exe,
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    gpus: list[GpuInfo] = []
    for line in (out.stdout or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            gpus.append(
                GpuInfo(
                    index=int(parts[0]),
                    name=parts[1],
                    total_mb=int(float(parts[2])),
                    free_mb=int(float(parts[3])),
                )
            )
        except ValueError:
            continue
    return gpus


def cuda_memory_mb(device: str | int = 0) -> tuple[float, float]:
    """Return ``(allocated_mb, reserved_mb)`` for a live CUDA device."""

    torch = get_torch()
    if not torch.cuda.is_available():
        return 0.0, 0.0
    idx = int(str(device).rsplit(":", 1)[-1]) if not isinstance(device, int) else device
    return (
        torch.cuda.memory_allocated(idx) / (1024**2),
        torch.cuda.memory_reserved(idx) / (1024**2),
    )


def peak_cuda_memory_mb(device: str | int = 0) -> float:
    """Peak allocated VRAM in MB since the last reset."""

    torch = get_torch()
    if not torch.cuda.is_available():
        return 0.0
    idx = int(str(device).rsplit(":", 1)[-1]) if not isinstance(device, int) else device
    return torch.cuda.max_memory_allocated(idx) / (1024**2)


def reset_peak_memory(device: str | int = 0) -> None:
    torch = get_torch()
    if torch.cuda.is_available():
        idx = int(str(device).rsplit(":", 1)[-1]) if not isinstance(device, int) else device
        torch.cuda.reset_peak_memory_stats(idx)


def empty_cuda_cache() -> None:
    """Release cached blocks (no-op when torch was never imported)."""

    if not torch_is_loaded():
        return
    torch = get_torch()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def release_memory() -> None:
    """Free a just-dropped model from RAM *and* VRAM.

    Dropping the last reference to a torch module is not enough on its own:
    ``nn.Module`` graphs are full of reference cycles (parent/child links, hooks,
    the autograd metadata on every parameter), so the objects sit in the
    collector's cycle queue until a collection runs.  While they sit there the
    parameters are still alive, their CUDA blocks are still owned, and
    ``empty_cache`` therefore returns nothing to the driver.  Collecting first
    and emptying second is what actually gives the memory back.
    """

    import gc

    gc.collect()
    empty_cuda_cache()


def clear_cublas_workspaces() -> None:
    """Return the per-stream cuBLAS workspaces (~32 MB) to the allocator.

    cuBLAS keeps a scratch buffer per stream from the first matmul until the
    process exits, so it survives dropping every model.  Worth reclaiming when
    the user explicitly asks for the memory back; not worth it between two
    models, where the next matmul would simply allocate it again.
    """

    if not torch_is_loaded():
        return
    torch = get_torch()
    try:
        torch._C._cuda_clearCublasWorkspaces()
    except Exception:
        pass


def reset_compiled_graphs() -> None:
    """Forget every ``torch.compile`` graph built in this process.

    Dynamo keeps compiled code (and the guards that reference the module it was
    traced from) in a process-wide cache.  Those guards are a live reference to
    the model, so a compiled model that is merely dereferenced stays in VRAM.
    Only worth calling when a compiled model is actually being dropped: the new
    model gets its own cache entries either way, and the on-disk Inductor cache
    under ``.cache/uipp`` survives this, so a rebuild is still warm.
    """

    if not torch_is_loaded():
        return
    try:
        import torch._dynamo as dynamo

        dynamo.reset()
    except Exception:
        pass


def allocated_vram_mb(device: str | int = 0) -> float:
    """Bytes torch currently has live on ``device``, in MB (0.0 without CUDA)."""

    if not torch_is_loaded():
        return 0.0
    torch = get_torch()
    try:
        if not torch.cuda.is_available():
            return 0.0
        idx = int(str(device).rsplit(":", 1)[-1]) if not isinstance(device, int) else device
        return torch.cuda.memory_allocated(idx) / (1024**2)
    except Exception:
        return 0.0


def reserved_vram_mb(device: str | int = 0) -> float:
    """Bytes the caching allocator holds from the driver on ``device``, in MB."""

    if not torch_is_loaded():
        return 0.0
    torch = get_torch()
    try:
        if not torch.cuda.is_available():
            return 0.0
        idx = int(str(device).rsplit(":", 1)[-1]) if not isinstance(device, int) else device
        return torch.cuda.memory_reserved(idx) / (1024**2)
    except Exception:
        return 0.0


def resolve_device(requested: str | int | None) -> str:
    """Normalise a UI GPU id into a torch device string, falling back to CPU."""

    torch = get_torch()
    if requested is None or str(requested).strip() == "":
        requested = 0
    text = str(requested).strip()
    if text.lower() in {"cpu", "-1"}:
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    if text.lower().startswith("cuda"):
        return text
    try:
        index = int(text)
    except ValueError:
        index = 0
    count = torch.cuda.device_count()
    if count == 0:
        return "cpu"
    return f"cuda:{max(0, min(index, count - 1))}"


def set_current_device(device: str | int | None) -> None:
    """Make ``device`` the process-wide default CUDA device.

    Vendored model code sometimes creates helper tensors with a bare
    ``device="cuda"`` (SAM 3.1's decoder does this for its reference-point grid),
    which resolves to whatever the *current* device is - GPU 0 by default. On a
    multi-GPU run that lands the tensor on the wrong card and the forward pass
    dies with "indices should be either on cpu or on the same device as the
    indexed tensor". Pinning the current device makes those bare references
    resolve correctly.
    """

    torch = get_torch()
    if not torch.cuda.is_available():
        return
    text = str(device or "")
    if not text.startswith("cuda"):
        return
    try:
        index = int(text.rsplit(":", 1)[-1]) if ":" in text else 0
        torch.cuda.set_device(index)
    except (ValueError, RuntimeError):
        pass


def parse_gpu_ids(text: str | None) -> list[int]:
    """Parse the ``0,1`` style GPU id textbox into a de-duplicated int list."""

    ids: list[int] = []
    for chunk in str(text or "0").replace(";", ",").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            value = int(chunk)
        except ValueError:
            continue
        if value not in ids:
            ids.append(value)
    return ids or [0]


# --------------------------------------------------------------------------- #
# Performance settings
# --------------------------------------------------------------------------- #
@dataclass
class PerfSettings:
    """User-controlled acceleration switches shared by every backend."""

    precision: str = PRECISION_BF16
    autocast: bool = True
    tf32: bool = True
    matmul_precision: str = "high"
    cudnn_benchmark: bool = True
    channels_last: bool = False
    attention_backend: str = ATTENTION_AUTO
    direct_gpu_load: bool = True
    torch_compile: bool = False
    compile_mode: str = "default"
    compile_target_backbone: bool = True
    compile_target_segmentation: bool = False
    chunked_mask_upsample: bool = True
    mask_chunk_size: int = 4
    empty_cache_between_images: bool = False
    sam3_resolution: int = 1008
    max_detections: int = 0

    # Fields the UI does not expose but jobs may set.
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def torch_dtype_name(self) -> str:
        return PRECISION_TO_TORCH.get(self.precision, "bfloat16")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "PerfSettings":
        payload = dict(payload or {})
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        extra = payload.pop("extra", {}) or {}
        kwargs = {k: v for k, v in payload.items() if k in known}
        settings = cls(**kwargs)  # type: ignore[arg-type]
        settings.extra = dict(extra)
        return settings


def torch_dtype(settings: PerfSettings):
    """Resolve the configured precision to a torch dtype."""

    torch = get_torch()
    return getattr(torch, settings.torch_dtype_name, torch.bfloat16)


def apply_perf_settings(settings: PerfSettings, device: str = "cuda:0") -> dict[str, Any]:
    """Apply global torch switches.  Returns a report of what was set."""

    torch = get_torch()
    report: dict[str, Any] = {}

    try:
        torch.set_float32_matmul_precision(settings.matmul_precision)
        report["matmul_precision"] = settings.matmul_precision
    except Exception as exc:  # pragma: no cover - torch version dependent
        report["matmul_precision_error"] = str(exc)

    if torch.cuda.is_available():
        try:
            torch.backends.cuda.matmul.allow_tf32 = bool(settings.tf32)
            torch.backends.cudnn.allow_tf32 = bool(settings.tf32)
            report["tf32"] = bool(settings.tf32)
        except Exception as exc:  # pragma: no cover
            report["tf32_error"] = str(exc)
        try:
            torch.backends.cudnn.benchmark = bool(settings.cudnn_benchmark)
            report["cudnn_benchmark"] = bool(settings.cudnn_benchmark)
        except Exception as exc:  # pragma: no cover
            report["cudnn_benchmark_error"] = str(exc)

    _PERF_APPLIED.update(report)
    return report


def autocast_context(settings: PerfSettings, device: str):
    """Return the autocast context manager for ``device``, or a null context."""

    torch = get_torch()
    device_type = "cuda" if str(device).startswith("cuda") else "cpu"
    if not settings.autocast or device_type != "cuda":
        return _NullContext()
    dtype = torch_dtype(settings)
    if dtype == torch.float32:
        return _NullContext()
    return torch.autocast(device_type, dtype=dtype)


def sdpa_context(settings: PerfSettings, device: str):
    """Select an SDPA kernel when the user pinned one, else a null context."""

    backend = (settings.attention_backend or ATTENTION_AUTO).lower()
    if backend == ATTENTION_AUTO or not str(device).startswith("cuda"):
        return _NullContext()
    torch = get_torch()
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except Exception:
        return _NullContext()
    mapping = {
        "flash": SDPBackend.FLASH_ATTENTION,
        "mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
        "math": SDPBackend.MATH,
    }
    selected = mapping.get(backend)
    if selected is None:
        return _NullContext()
    try:
        return sdpa_kernel(selected)
    except Exception:
        return _NullContext()


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def cast_module_floating(module, dtype) -> None:
    """Cast only real floating-point params/buffers, leaving complex ones alone.

    ``Module.to(dtype)`` also rewrites complex tensors, and there is no complex
    counterpart for bfloat16, so SAM 3.1's RoPE ``freqs_cis`` tables must be
    skipped explicitly.
    """

    torch = get_torch()
    with torch.no_grad():
        for submodule in module.modules():
            for name, param in list(submodule._parameters.items()):
                if param is None or not param.is_floating_point():
                    continue
                submodule._parameters[name] = torch.nn.Parameter(
                    param.data.to(dtype), requires_grad=param.requires_grad
                )
            for name, buffer in list(submodule._buffers.items()):
                if buffer is None or not buffer.is_floating_point():
                    continue
                submodule._buffers[name] = buffer.to(dtype)


def describe_runtime() -> dict[str, Any]:
    """Summarise the runtime for the Settings tab (imports torch)."""

    torch = get_torch()
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()}",
        "torch": torch.__version__,
        "torch_cuda": getattr(getattr(torch, "version", None), "cuda", None) or "n/a",
        "cuda_available": bool(torch.cuda.is_available()),
        "devices": [],
    }
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            info["devices"].append(
                {
                    "index": i,
                    "name": props.name,
                    "capability": f"{props.major}.{props.minor}",
                    "total_gb": round(props.total_memory / 1024**3, 2),
                }
            )
    try:
        import triton  # noqa: PLC0415

        info["triton"] = getattr(triton, "__version__", "unknown")
    except Exception as exc:
        info["triton"] = f"unavailable ({type(exc).__name__})"
    for optional in ("flash_attn", "xformers", "sageattention", "torchao"):
        info[optional] = "installed" if module_available(optional) else "not installed"
    return info


def cpu_count(default: int = 4) -> int:
    try:
        return os.cpu_count() or default
    except Exception:
        return default
