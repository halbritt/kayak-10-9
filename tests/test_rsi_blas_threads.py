"""KAYAK109_PANEL_THREADS raises the OpenBLAS thread count around a numpy panel solve only."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace

import numpy as np
import pytest

from rsi import blas_threads as bt
from rsi import evaluator as ev
from rsi import panel_solver as ps


def _counts() -> list[int]:
    return [get() for get, _ in bt.blas_thread_controls()]


@pytest.fixture
def pinned() -> Iterator[int]:
    """Pin every loaded OpenBLAS to one thread, as an evaluation worker does; restore afterwards."""
    np.linalg.solve(np.eye(2), np.ones(2))  # make sure numpy's BLAS is loaded
    controls = bt.blas_thread_controls()
    if not controls:
        pytest.skip("no OpenBLAS thread controls in this process")
    saved = [get() for get, _ in controls]
    for _, setter in controls:
        setter(1)
    try:
        yield len(controls)
    finally:
        for (_, setter), n in zip(controls, saved, strict=True):
            setter(n)


def test_the_count_is_raised_inside_and_restored_after(monkeypatch, pinned) -> None:
    monkeypatch.setenv(bt.PANEL_THREADS_ENV, "3")
    with bt.host_solve_threads("numpy"):
        assert _counts() == [3] * pinned
    assert _counts() == [1] * pinned


def test_the_count_is_restored_when_the_solve_raises(monkeypatch, pinned) -> None:
    monkeypatch.setenv(bt.PANEL_THREADS_ENV, "3")
    with pytest.raises(RuntimeError, match="singular"), bt.host_solve_threads("numpy"):
        assert _counts() == [3] * pinned
        raise RuntimeError("singular")
    assert _counts() == [1] * pinned


@pytest.mark.parametrize("value", [None, "", "1", "0", "-4", "many", "2.5"])
def test_nothing_changes_unless_more_than_one_thread_is_asked_for(monkeypatch, pinned, value) -> None:
    if value is None:
        monkeypatch.delenv(bt.PANEL_THREADS_ENV, raising=False)
    else:
        monkeypatch.setenv(bt.PANEL_THREADS_ENV, value)
    assert bt.panel_solve_threads() is None
    with bt.host_solve_threads("numpy"):
        assert _counts() == [1] * pinned
    assert _counts() == [1] * pinned


def test_nothing_changes_for_the_gpu_backend(monkeypatch, pinned) -> None:
    monkeypatch.setenv(bt.PANEL_THREADS_ENV, "3")
    with bt.host_solve_threads("cupy"):
        assert _counts() == [1] * pinned
    assert _counts() == [1] * pinned


@pytest.mark.parametrize(("value", "inside"), [(None, 1), ("3", 3)])
def test_the_evaluator_solves_on_the_host_inside_the_raised_count(monkeypatch, pinned, value, inside) -> None:
    if value is None:
        monkeypatch.delenv(bt.PANEL_THREADS_ENV, raising=False)
    else:
        monkeypatch.setenv(bt.PANEL_THREADS_ENV, value)
    seen: list[list[int]] = []

    # The wave term of gates version 17 solves the level pose once (solve_wave_field) and the
    # running pose through running_wave_drag; both run on the host inside the raised count.
    def fake_solve_wave_field(_tris, speeds, _cfg, **kwargs):
        assert kwargs["backend"] == "numpy"
        seen.append(_counts())
        return SimpleNamespace(speeds=speeds)

    def fake_running_wave_drag(_v, _f, speeds, _cfg, **kwargs):
        assert kwargs["backend"] == "numpy"
        seen.append(_counts())
        return [
            ev.RunningWave(
                speed_mps=u, pose_converged=True, pose_iterations=3, h_m=0.0, trim_rad=0.0, sinkage_m=0.0,
                drag=ps.WaveDrag.from_readings(u, 1.0, 1.0, 1.0, 1.0),
            )
            for u in speeds
        ]

    monkeypatch.setattr(ev.ps, "static_pose", lambda *_a, **_k: 0.0)
    monkeypatch.setattr(ev.ps, "pose_triangles", lambda *_a, **_k: np.zeros((1, 3, 3)))
    monkeypatch.setattr(ev.ps, "solve_wave_field", fake_solve_wave_field)
    monkeypatch.setattr(ev.ps, "wave_drag", lambda case, **_k: [ps.WaveDrag.from_readings(u, 2.0, 2.0, 2.0, 2.0) for u in case.speeds])
    monkeypatch.setattr(ev, "running_wave_drag", fake_running_wave_drag)
    rw, used = ev.solve_panel_wave_curve(np.zeros((3, 3)), np.zeros((1, 3), dtype=int), 225.0, np.array([2.0, 3.0]), backend="numpy")
    assert used == {"numpy"} and rw == pytest.approx([1.0, 1.0])
    assert seen == [[inside] * pinned] * 2
    assert _counts() == [1] * pinned


def test_a_threaded_solve_gives_the_one_thread_answer(monkeypatch, pinned) -> None:
    """Same case and tolerance as test_same_inputs_give_the_same_answer: a threaded LU may differ
    in the last bits, and no more."""
    v, f = ps.wigley_mesh()
    tris = ps.pose_triangles(v, f, 0.0)
    cfg = ps.PanelConfig(nx_hull=20, ny_fs=8, nz_hull=6)
    a = ps.solve_fixed(tris, 1.2, cfg, backend="numpy")[0]
    monkeypatch.setenv(bt.PANEL_THREADS_ENV, "4")
    with bt.host_solve_threads("numpy"):
        assert _counts() == [4] * pinned
        b = ps.solve_fixed(tris, 1.2, cfg, backend="numpy")[0]
    assert b.rw_N == pytest.approx(a.rw_N, rel=1e-10)
    assert b.fz_dyn_N == pytest.approx(a.fz_dyn_N, rel=1e-10)
