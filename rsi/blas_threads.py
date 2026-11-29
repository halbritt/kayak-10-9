"""Raise the OpenBLAS thread count around a host (numpy) panel solve, then restore it.

Evaluation workers pin BLAS to one thread so that many of them can mesh at once. A hull that
passes the cheap gates then solved its dense systems on that one thread while the other cores
idled: on a 64-core host with no GPU a solve took about 350 s in a worker and 51 s alone
(2026-11-29).

This lives outside ``rsi/panel_solver.py`` on purpose. The SHA-256 and the last-commit hash of
that file are stored in ``rsi/panel_wave_reference.json`` and in every campaign checkpoint, so
any edit to it makes the reference stale and stops running campaigns from resuming. The thread
count is run-time environment, like ``OPENBLAS_NUM_THREADS``, and is applied by the caller.

The count is process-wide: do not use this from two threads of one process at the same time.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
import ctypes
import os
from pathlib import Path

PANEL_THREADS_ENV = "KAYAK109_PANEL_THREADS"

_SYMBOL_STEMS = ("scipy_openblas_{}_num_threads64_", "scipy_openblas_{}_num_threads", "openblas_{}_num_threads")
_CONTROLS: dict[str, tuple[Callable[[], int], Callable[[int], None]]] = {}


def blas_thread_controls() -> list[tuple[Callable[[], int], Callable[[int], None]]]:
    """(get, set) thread-count functions of every OpenBLAS loaded in this process."""
    try:
        maps_text = Path("/proc/self/maps").read_text(encoding="utf-8")
    except OSError:  # pragma: no cover - not Linux
        return []
    libs = sorted({ln.split()[-1] for ln in maps_text.splitlines() if "openblas" in ln.rsplit("/", 1)[-1].lower()})
    for lib_path in libs:
        if lib_path in _CONTROLS:
            continue
        try:
            lib = ctypes.CDLL(lib_path)
        except OSError:  # pragma: no cover
            continue
        for stem in _SYMBOL_STEMS:
            getter = getattr(lib, stem.format("get"), None)
            setter = getattr(lib, stem.format("set"), None)
            if getter is not None and setter is not None:
                getter.argtypes = []
                getter.restype = ctypes.c_int
                setter.argtypes = [ctypes.c_int]
                setter.restype = None
                _CONTROLS[lib_path] = (getter, setter)
                break
    return [_CONTROLS[p] for p in libs if p in _CONTROLS]


def panel_solve_threads() -> int | None:
    """``KAYAK109_PANEL_THREADS`` when it asks for more than one thread, else None."""
    val = os.environ.get(PANEL_THREADS_ENV, "").strip()
    if val.isdigit() and int(val) > 1:
        return int(val)
    return None


@contextlib.contextmanager
def host_solve_threads(backend: str) -> Iterator[None]:
    """Give a numpy panel solve ``KAYAK109_PANEL_THREADS`` BLAS threads, then restore the count.

    Does nothing unless ``backend`` is ``"numpy"`` and the variable is an integer above 1, so
    every other caller keeps the thread count it had.
    """
    threads = panel_solve_threads()
    if backend != "numpy" or threads is None:
        yield
        return
    controls = blas_thread_controls()
    before = [get() for get, _ in controls]
    try:
        for _, setter in controls:
            setter(threads)
        yield
    finally:
        for (_, setter), n in zip(controls, before, strict=True):
            setter(n)
