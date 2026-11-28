"""KAYAK_RSI_PANEL_IN_WORKERS moves the panel solve from the parent into each worker."""

from __future__ import annotations

from pathlib import Path

import pytest

import rsi.loop as loop
from rsi.baseline import load_baseline_reference


@pytest.mark.parametrize(
    ("value", "backend"),
    [(None, None), ("", None), ("0", None), ("1", "numpy"), ("YES", "numpy"), ("numpy", "numpy"), ("CuPy", "cupy")],
)
def test_worker_defers_the_panel_solve_unless_asked_to_solve_it(monkeypatch, tmp_path: Path, value, backend) -> None:
    seen: dict = {}

    def fake_prepare(hull, cand_dir, baseline, **kwargs):
        seen.update(kwargs)
        return "metrics", None

    monkeypatch.setattr(loop, "prepare_tier0_tier1_cpu", fake_prepare)
    if value is None:
        monkeypatch.delenv(loop.PANEL_IN_WORKERS_ENV, raising=False)
    else:
        monkeypatch.setenv(loop.PANEL_IN_WORKERS_ENV, value)
    ref = load_baseline_reference()
    monkeypatch.setitem(loop._WORKER_BASELINES, "repo", ref)

    out = loop._prescreen_and_evaluate_cpu(ref.hull.model_dump_json(), str(tmp_path / "cand"), "repo", False, True)

    assert out == ("metrics", None)
    assert seen["defer_panel_wave"] is (backend is None)
    assert seen.get("panel_backend") == backend
    assert seen["fast_tier0"] is True and seen["skip_resistance"] is False


def test_unknown_mode_is_refused(monkeypatch) -> None:
    monkeypatch.setenv(loop.PANEL_IN_WORKERS_ENV, "gpu")
    with pytest.raises(ValueError, match="must be numpy or cupy"):
        loop._panel_in_workers_mode()


@pytest.mark.parametrize(("value", "hidden"), [(None, True), ("numpy", True), ("cupy", False)])
def test_workers_keep_the_gpu_visible_only_to_solve_on_it(monkeypatch, value, hidden) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.setenv(var, "1")
    if value is None:
        monkeypatch.delenv(loop.PANEL_IN_WORKERS_ENV, raising=False)
    else:
        monkeypatch.setenv(loop.PANEL_IN_WORKERS_ENV, value)
    loop._init_eval_worker()
    import os

    assert os.environ["CUDA_VISIBLE_DEVICES"] == ("" if hidden else "0")
