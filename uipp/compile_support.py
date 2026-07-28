"""Optional ``torch.compile`` support with automatic toolchain discovery.

Wraps the vendored, dependency-free :mod:`torch_compile_toolchain` package so
every call site in this app gets the same behaviour:

* the native toolchain (MSVC / gcc, CUDA, ninja) is located automatically,
* a failed *cold* compiled call silently falls back to eager execution,
* the Inductor cache lives inside the repository so it survives restarts and can
  be wiped by deleting one folder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .paths import CACHE_DIR, REPO_ROOT

_TOOLCHAIN_CACHE: dict[str, Any] = {}


@dataclass
class CompileReport:
    """What happened to one compile request."""

    requested: bool
    compiled: bool
    detail: str
    label: str = ""

    def line(self) -> str:
        state = "compiled" if self.compiled else ("failed" if self.requested else "off")
        return f"[torch.compile] {self.label or 'model'}: {state} - {self.detail}"


def compile_cache_dir() -> str:
    return str(CACHE_DIR / "torch_compile")


def toolchain_status(force: bool = False) -> Any:
    """Discover (and cache) the native build toolchain status."""

    if not force and "status" in _TOOLCHAIN_CACHE:
        return _TOOLCHAIN_CACHE["status"]
    from torch_compile_toolchain import compile_environment_report

    status = compile_environment_report(
        project_root=REPO_ROOT,
        cache_dir=compile_cache_dir(),
    )
    _TOOLCHAIN_CACHE["status"] = status
    return status


def prepare_subprocess_env(env: dict[str, str], *, compile_requested: bool) -> dict[str, str]:
    """Return a child-process environment primed for ``torch.compile``."""

    from torch_compile_toolchain import prepare_compile_subprocess_env

    return prepare_compile_subprocess_env(
        env,
        project_root=REPO_ROOT,
        cache_dir=compile_cache_dir(),
        compile_requested=compile_requested,
    )


def compile_module(
    module: Any,
    *,
    label: str,
    enabled: bool,
    mode: str | None = "default",
    fullgraph: bool = False,
    dynamic: bool | None = None,
    attribute: str = "forward",
    log: Callable[[str], None] | None = None,
) -> CompileReport:
    """Compile ``module.<attribute>`` in place, guarded by eager fallback."""

    if not enabled:
        report = CompileReport(False, False, "disabled by user option", label)
        if log:
            log(report.line())
        return report

    if module is None:
        return CompileReport(True, False, "module is None", label)

    from torch_compile_toolchain import compile_module_callable

    try:
        result = compile_module_callable(
            module,
            attribute,
            enabled=True,
            backend="inductor",
            mode=mode or None,
            fullgraph=fullgraph,
            dynamic=dynamic,
            project_root=REPO_ROOT,
            cache_dir=compile_cache_dir(),
        )
    except Exception as exc:  # pragma: no cover - depends on local toolchain
        report = CompileReport(True, False, f"compile setup failed: {exc}", label)
        if log:
            log(report.line())
        return report

    report = CompileReport(True, bool(result.compiled), result.detail or "ready", label)
    if log:
        log(report.line())
    return report
