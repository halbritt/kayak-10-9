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
