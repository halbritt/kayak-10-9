"""A GPU failure of the wave term that is not a refusal: one more try on the GPU, then the host.

No GPU and no solver is used: the backend call is replaced by one that fails as told.
"""

from __future__ import annotations

import contextlib
import gc
import weakref

import numpy as np
import pytest

import rsi.evaluator as ev
from rsi.panel_solver import KN


def _record(backend: str, n: int) -> dict:
    drag = [1.0 + 0.1 * i for i in range(n)]
    running = {"pose_converged": [True] * n, "value_N": drag, "wide_box_N": drag, "close_box_N": drag, "wave_cut_N": drag}
    return {"backend": backend, "running": running, "level": {}}


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    made: list[str] = []
    monkeypatch.setattr(ev, "_cupy_usable", lambda dev=0: True)
    monkeypatch.setattr(ev, "_cupy_device_scope", lambda dev: contextlib.nullcontext())
    monkeypatch.setattr(ev, "_free_cupy_pool", lambda dev=None: made.append("free"))
    return made


class _Ballast:
    """Stands for the arrays a solve holds on the card."""


def _solve(monkeypatch: pytest.MonkeyPatch, calls: list[str], gpu_errors: list[Exception], backend: str = "auto"):
    left = list(gpu_errors)

    def fake(V, F, volume, u_arr, cfg, bk, **kw):  # noqa: ANN001, ANN003
        calls.append(bk)
        if bk == "cupy" and left:
            raise left.pop(0)
        return _record(bk, len(u_arr))

    monkeypatch.setattr(ev, "_wave_term_on_backend", fake)
    detail: dict = {}
    u = np.array([4.5, 5.5]) * KN
    vals, used = ev.solve_panel_wave_curve(np.zeros((3, 3)), np.zeros((1, 3), dtype=int), 225.0, u, backend=backend, detail=detail)
    return vals, used, detail


def test_no_failure_leaves_the_record_as_it_was(monkeypatch, calls, capsys):
    vals, used, detail = _solve(monkeypatch, calls, [])
    assert used == {"cupy"} and [c for c in calls if c != "free"] == ["cupy"]
    assert "gpu_failures" not in detail
    assert capsys.readouterr().err == ""
    np.testing.assert_allclose(vals, [1.0, 1.1])


def test_one_gpu_failure_is_tried_again_on_the_gpu_not_sent_to_the_host(monkeypatch, calls, capsys):
    vals, used, detail = _solve(monkeypatch, calls, [MemoryError("no room on the card")])
    assert used == {"cupy"} and detail["backend"] == "cupy"
    assert [c for c in calls if c != "free"] == ["cupy", "cupy"]
    # the memory of the failed attempt is given back before the second attempt starts
    assert calls.index("free", calls.index("cupy") + 1) < len(calls) - 1 - calls[::-1].index("cupy")
    assert detail["gpu_failures"] == ["MemoryError: no room on the card"]
    err = capsys.readouterr().err
    assert "GPU attempt 1 failed (MemoryError: no room on the card); trying the GPU again" in err


def test_two_gpu_failures_go_to_the_host_and_say_so(monkeypatch, calls, capsys):
    vals, used, detail = _solve(monkeypatch, calls, [RuntimeError("cuda error"), MemoryError("still no room")])
    assert used == {"numpy"} and detail["backend"] == "numpy"
    assert [c for c in calls if c != "free"] == ["cupy", "cupy", "numpy"]
    assert detail["gpu_failures"] == ["RuntimeError: cuda error", "MemoryError: still no room"]
    err = capsys.readouterr().err
    assert "GPU attempt 2 failed (MemoryError: still no room); solving on the host, which takes much longer" in err


def test_a_refusal_is_a_result_and_is_not_tried_again(monkeypatch, calls):
    with pytest.raises(ValueError, match="panel_wave_refused"):
        _solve(monkeypatch, calls, [ValueError("the hull does not close")])
    assert [c for c in calls if c != "free"] == ["cupy"]


def test_backend_cupy_alone_still_fails_on_the_first_gpu_failure(monkeypatch, calls):
    with pytest.raises(ValueError, match="panel_wave_refused"):
        _solve(monkeypatch, calls, [MemoryError("no room on the card")], backend="cupy")
    assert [c for c in calls if c != "free"] == ["cupy"]


def test_the_failed_attempts_memory_is_released_before_the_second_attempt(monkeypatch, calls):
    """What the failed solve held must be gone when the GPU is tried again: its frame's locals,
    which a kept exception would keep alive, and garbage in a reference cycle, which only the
    collector frees. The real pool release is used here; CuPy itself is not needed for it."""
    monkeypatch.undo()
    monkeypatch.setattr(ev, "_cupy_usable", lambda dev=0: True)
    monkeypatch.setattr(ev, "_cupy_device_scope", lambda dev: contextlib.nullcontext())
    held: list[weakref.ref] = []
    seen_at_second_attempt: list[bool] = []
    was_enabled = gc.isenabled()
    gc.disable()  # as when the collector has not run yet: nothing frees the cycle by chance

    def fake(V, F, volume, u_arr, cfg, bk, **kw):  # noqa: ANN001, ANN003
        if not held:
            in_frame = _Ballast()
            in_cycle = _Ballast()
            in_cycle.me = in_cycle
            held.extend([weakref.ref(in_frame), weakref.ref(in_cycle)])
            del in_cycle
            raise MemoryError("no room on the card")
        seen_at_second_attempt.extend(r() is None for r in held)
        return _record(bk, len(u_arr))

    monkeypatch.setattr(ev, "_wave_term_on_backend", fake)
    try:
        u = np.array([4.5, 5.5]) * KN
        _, used = ev.solve_panel_wave_curve(np.zeros((3, 3)), np.zeros((1, 3), dtype=int), 225.0, u, backend="auto")
    finally:
        if was_enabled:
            gc.enable()
    assert used == {"cupy"}
    assert seen_at_second_attempt == [True, True]
