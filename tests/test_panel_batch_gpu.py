"""Running-pose wave drag with the speeds solved side by side (rsi.panel_batch), on the GPU backend.

The batched path must give the bits of the solver's own functions called one speed after
another, with several flow solves in flight on separate CUDA streams. Skipped where CuPy or a
CUDA device is missing, and where the device has less than 4 GiB free (36 stations in single
precision with up to three solves in flight). A skip is not a pass; run these on a GPU with room.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import unittest

import numpy as np
import pytest

from rsi import panel_batch as pb
from rsi import panel_solver as ps
from rsi.panel_hull import hull_mesh

cupy = pytest.importorskip("cupy")
NEEDED_FREE_BYTES = 4 * 2**30
try:
    cupy.cuda.Device(0).compute_capability
    _free_bytes = cupy.cuda.Device(0).mem_info[0]
except Exception as exc:  # noqa: BLE001 - any driver failure means there is no usable device
    raise unittest.SkipTest(f"no usable CUDA device: {exc}") from exc
if _free_bytes < NEEDED_FREE_BYTES:
    raise unittest.SkipTest(
        f"the GPU has {_free_bytes / 2**30:.1f} GiB free; these tests need {NEEDED_FREE_BYTES / 2**30:.0f}"
    )

BASELINE_HULL = Path(__file__).resolve().parents[1] / "hull" / "kayak-10-9.hull.json"
RHO = 1025.0
VOLUME = 225.0 * 0.45359237 / RHO
CFG = ps.PanelConfig(
    nx_hull=36, ny_fs=22, nz_hull=6, end_cluster=0.8, precision="single", wave_field=True, lowpass=ps.LOWPASS_RATE
)
SPEEDS = np.array([4.5, 5.5, 6.25]) * ps.KN
TIMINGS = {"assembly_s", "solve_s", "farfield_s"}


@pytest.fixture(autouse=True)
def _release_gpu_memory():
    yield
    cupy.get_default_memory_pool().free_all_blocks()


@pytest.fixture(scope="module")
def kayak() -> tuple[np.ndarray, np.ndarray, float]:
    v, f = hull_mesh(BASELINE_HULL)
    return v, f, float(v[:, 2].min()) + 0.25


def _numbers(result: ps.PanelResult) -> dict[str, object]:
    return {k: (v.hex() if isinstance(v, float) else v) for k, v in result.to_dict().items() if k not in TIMINGS}


@pytest.mark.parametrize("streams", ["1", "3"])
def test_batched_speeds_on_the_gpu_give_the_bits_of_the_calls_one_speed_after_another(kayak, monkeypatch, streams):
    v, f, vcg = kayak
    monkeypatch.setenv("KAYAK109_PANEL_GPU_STREAMS", streams)
    kw = dict(volume_m3=VOLUME, vcg_m=vcg, rho=RHO, backend="cupy")
    curve = pb.running_wave_drag(v, f, SPEEDS, CFG, max_iterations=30, **kw)
    for u, row in zip(SPEEDS, curve.rows, strict=True):
        r = ps.solve_free(v, f, float(u), CFG, max_iterations=30, **kw)
        tris = ps.pose_triangles(v, f, r.h_m, r.trim_rad)
        case = ps.solve_wave_field(tris, [float(u)], CFG, rho=RHO, backend="cupy", h=r.h_m, trim=r.trim_rad)
        drag = ps.wave_drag(case)[0]
        assert r.pose_converged and row.result.pose_converged
        assert _numbers(row.result) == _numbers(r)
        assert row.drag is not None and asdict(row.drag) == asdict(drag)
    assert curve.flow_solves == sum(row.result.pose_iterations for row in curve.rows)


def test_the_device_balance_agrees_with_the_host_balance(kayak):
    v, f, vcg = kayak
    host = ps._FreeHull(v, f, volume_m3=VOLUME, vcg_m=vcg, rho=RHO)
    device = ps._FreeHull(v, f, volume_m3=VOLUME, vcg_m=vcg, rho=RHO, device=cupy)
    rng = np.random.default_rng(5)
    for _ in range(10):
        pose = host.pose_static + rng.uniform(-1, 1, 2) * np.array([0.01, 0.01])
        a = host.balance(pose, -40.0, 3.0, 2.0)
        b = device.balance(pose, -40.0, 3.0, 2.0)
        np.testing.assert_allclose(b, a, rtol=0.0, atol=1e-12)


def test_running_wave_drag_with_the_device_balance_reaches_the_same_poses(kayak):
    v, f, vcg = kayak
    kw = dict(volume_m3=VOLUME, vcg_m=vcg, rho=RHO, backend="cupy", max_iterations=30)
    host = pb.running_wave_drag(v, f, SPEEDS, CFG, **kw)
    device = pb.running_wave_drag(v, f, SPEEDS, CFG, device_balance=True, **kw)
    for a, b in zip(host.rows, device.rows, strict=True):
        assert a.result.pose_converged and b.result.pose_converged
        # each pose within tol_m (1e-6 m, and trim times half the waterline length) of the fixed point
        assert b.result.h_m == pytest.approx(a.result.h_m, abs=4e-6)
        assert b.result.trim_rad == pytest.approx(a.result.trim_rad, abs=4e-6)
        assert b.drag is not None and a.drag is not None
        assert b.drag.value_N == pytest.approx(a.drag.value_N, rel=2e-3)


def test_reused_lu_factors_solve_the_matrix_of_each_pose(kayak):
    v, f, vcg = kayak
    kw = dict(volume_m3=VOLUME, vcg_m=vcg, rho=RHO, backend="cupy", max_iterations=30)
    fresh = pb.running_wave_drag(v, f, SPEEDS, CFG, **kw)
    reused = pb.running_wave_drag(v, f, SPEEDS, CFG, reuse_lu=True, **kw)
    assert reused.seconds["lu_refined"] > 0
    assert reused.seconds["lu_fresh"] + reused.seconds["lu_refined"] == reused.flow_solves
    for a, b in zip(fresh.rows, reused.rows, strict=True):
        assert a.result.pose_converged and b.result.pose_converged
        assert b.result.h_m == pytest.approx(a.result.h_m, abs=4e-6)
        assert b.result.trim_rad == pytest.approx(a.result.trim_rad, abs=4e-6)
        assert b.drag is not None and a.drag is not None
        assert b.drag.value_N == pytest.approx(a.drag.value_N, rel=2e-3)


def test_a_reused_factorisation_that_does_not_fit_is_replaced():
    rng = np.random.default_rng(2)
    n = 300
    a0 = cupy.asarray(rng.standard_normal((n, n)) + n * np.eye(n), dtype=cupy.float32)
    rhs = cupy.asarray(rng.standard_normal(n), dtype=cupy.float32)
    store: dict = {}
    x0 = ps._reused_lu_solve(cupy, a0, rhs, store)
    assert store["fresh"] == 1 and "refined" not in store
    near = a0 + cupy.asarray(1e-3 * rng.standard_normal((n, n)), dtype=cupy.float32)
    x1 = ps._reused_lu_solve(cupy, near, rhs, store)
    assert store["fresh"] == 1 and store["refined"] == 1
    cupy.testing.assert_allclose(x1, cupy.linalg.solve(near, rhs), rtol=1e-4, atol=1e-6)
    other = cupy.asarray(rng.standard_normal((n, n)) + 0.5 * np.sqrt(n) * np.eye(n), dtype=cupy.float32)
    x2 = ps._reused_lu_solve(cupy, other, rhs, store)
    assert store["fresh"] == 2
    cupy.testing.assert_allclose(other @ x2, rhs, rtol=0, atol=1e-3)
    assert not cupy.allclose(x0, x2)
