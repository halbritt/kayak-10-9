"""Low-pass term and wave-field readings of the panel solver on the GPU backend (CuPy), at working grids.

Skipped where CuPy or a CUDA device is missing, and where the device has less than 8 GiB free:
the largest cases here are 64 stations in single precision and 60 in double, which take about
6 GiB, and a card that other work has filled would fail them for lack of room, not for a defect.
A skip is not a pass; run these on a GPU with room.
"""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np
import pytest

from panel_wave_cases import BROAD_TWIN, NARROW_TWIN, thin_twin
from rsi import panel_solver as ps
from rsi.panel_hull import hull_mesh

cupy = pytest.importorskip("cupy")
NEEDED_FREE_BYTES = 8 * 2**30
try:
    cupy.cuda.Device(0).compute_capability
    _free_bytes = cupy.cuda.Device(0).mem_info[0]
except Exception as exc:  # noqa: BLE001 - any driver failure means there is no usable device
    # unittest.SkipTest, not pytest.skip: `unittest discover` imports this file too, and both
    # runners skip a module that raises it at import.
    raise unittest.SkipTest(f"no usable CUDA device: {exc}") from exc
if _free_bytes < NEEDED_FREE_BYTES:
    raise unittest.SkipTest(
        f"the GPU has {_free_bytes / 2**30:.1f} GiB free; these tests need {NEEDED_FREE_BYTES / 2**30:.0f}"
    )

BASELINE_HULL = Path(__file__).resolve().parents[1] / "hull" / "kayak-10-9.hull.json"
SPEEDS_KN = (5.0, 5.5, 6.2)


@pytest.fixture(autouse=True)
def _release_gpu_memory():
    yield
    cupy.get_default_memory_pool().free_all_blocks()


@pytest.fixture(scope="module")
def kayak_pair() -> tuple[np.ndarray, np.ndarray]:
    """The repository hull at its 225 lb waterplane and a twin 3 % fuller at the forward shoulder."""
    v, f = hull_mesh(BASELINE_HULL)
    h = ps.static_pose(v, f, 225.0 * 0.45359237 / 1025.0)
    length = float(np.ptp(v[:, 0]))
    centre = float(v[:, 0].min()) + 0.25 * length
    twin = v.copy()
    twin[:, 1] *= 1.0 + 0.03 * np.exp(-(((v[:, 0] - centre) / (0.10 * length)) ** 2))
    return ps.pose_triangles(v, f, h), ps.pose_triangles(twin, f, h)


def _kayak_cfg(nx: int, **kw: object) -> ps.PanelConfig:
    base: dict[str, object] = dict(
        nx_hull=nx, ny_fs=round(0.6 * nx), nz_hull=8, precision="single", wave_field=True, lowpass=ps.LOWPASS_RATE
    )
    return ps.PanelConfig(**{**base, **kw})


def _scatter(x: list[int], y: np.ndarray) -> float:
    """Root mean square of ``y`` about a quadratic in ``x``."""
    xa = np.asarray(x, dtype=float)
    return float(np.sqrt(((y - np.polyval(np.polyfit(xa, y, 2), xa)) ** 2).mean()))


def test_gpu_readings_match_numpy_and_single_precision_is_close() -> None:
    v, f = ps.wigley_mesh()
    tris = ps.pose_triangles(v, f, 0.0)
    speeds = [0.35 * math.sqrt(ps.G), 0.45 * math.sqrt(ps.G)]

    def read(backend: str, precision: str) -> list[ps.WaveDrag]:
        cfg = ps.PanelConfig(
            nx_hull=20, ny_fs=12, nz_hull=4, wave_field=True, lowpass=ps.LOWPASS_RATE, precision=precision,
            ff_ny=24, ff_nz=10, pair_budget=60_000,
        )
        case = ps.solve_wave_field(tris, speeds, cfg, rho=1000.0, backend=backend)
        return ps.wave_drag(case, close_ny=24, close_nz=10)

    host = read("numpy", "double")
    for a, b in zip(host, read("cupy", "double")):
        assert b.pressure_N == pytest.approx(a.pressure_N, rel=1e-9)
        for name in ("wide_box_N", "close_box_N", "wave_cut_N"):
            assert getattr(b, name) == pytest.approx(getattr(a, name), rel=1e-7), name
    for backend in ("numpy", "cupy"):
        for a, b in zip(host, read(backend, "single")):
            for name in ("pressure_N", "wide_box_N", "close_box_N", "wave_cut_N"):
                assert getattr(b, name) == pytest.approx(getattr(a, name), rel=2e-3), (backend, name)


def test_low_pass_term_removes_the_swing_of_a_paired_difference_with_station_count(
    kayak_pair: tuple[np.ndarray, np.ndarray],
) -> None:
    """Twin minus hull on 40, 44, ... 64 stations, by hull pressure and by the far field.

    Without the term both swing with the station count as the row-to-row saw-tooth fits one more
    wave along the hull; with it they follow a smooth curve. Scatter about a quadratic at 5.0,
    5.5 and 6.2 kn, measured: hull pressure 0.3, 0.7 and 0.2 mN with the term and 2.0, 2.9 and
    3.9 mN without; far field 0.2, 1.0 and 0.6 mN with and 1.5, 3.4 and 3.5 mN without. Asserted:
    with the term under 1.0 mN (pressure) and 1.5 mN (far field); without it the pressure
    scatter is at least three times larger, and the far-field scatter above 2.5 mN at the upper
    two speeds. This mild twin swings a tenth as much as a search winner does (21 to 36 mN,
    docs/panel-solver/README.md).
    """
    stations = list(range(40, 68, 4))
    speeds = np.array(SPEEDS_KN) * ps.KN
    scatter: dict[bool, dict[str, list[float]]] = {}
    for on in (True, False):
        rows = []
        for nx in stations:
            cfg = _kayak_cfg(nx, farfield=True, lowpass=ps.LOWPASS_RATE if on else 0.0)
            a, b = (ps.solve_fixed(t, speeds, cfg, backend="cupy") for t in kayak_pair)
            rows.append([y.rw_N - x.rw_N for x, y in zip(a, b)] + [y.rw_farfield_N - x.rw_farfield_N for x, y in zip(a, b)])
            cupy.get_default_memory_pool().free_all_blocks()
        d = np.array(rows)
        scatter[on] = {
            "pressure": [_scatter(stations, d[:, i]) for i in range(3)],
            "far field": [_scatter(stations, d[:, 3 + i]) for i in range(3)],
        }
    for i in range(3):
        assert scatter[True]["pressure"][i] < 1.0e-3, (SPEEDS_KN[i], scatter)
        assert scatter[True]["far field"][i] < 1.5e-3, (SPEEDS_KN[i], scatter)
        assert scatter[False]["pressure"][i] > 3.0 * scatter[True]["pressure"][i], (SPEEDS_KN[i], scatter)
    for i in (1, 2):
        assert scatter[False]["far field"][i] > 2.5e-3, (SPEEDS_KN[i], scatter)


def test_three_readings_agree_on_a_difference_between_two_hulls_and_between_two_grids(
    kayak_pair: tuple[np.ndarray, np.ndarray],
) -> None:
    """Twin minus hull, read three ways on 60 stations with 48 as the second grid.

    Measured at 5.0, 5.5 and 6.2 kn: difference +0.019, +0.009 and -0.006 N; half range of the
    three readings 0.001, 0.002 and 0.005 N; change of their mean between the two grids 0.001,
    0.001 and 0.014 N. Asserted: half range under 0.01 N, change between grids under 0.02 N, and
    the reported error is the root sum of squares of the two. The readings of one hull's own
    wave resistance agree less well (half range 1.3 to 2.6 %, asserted under 5 %), which is why
    a difference is formed reading by reading.
    """
    speeds = np.array(SPEEDS_KN) * ps.KN
    readings = []
    for tris in kayak_pair:
        fine = ps.solve_wave_field(tris, speeds, _kayak_cfg(60), backend="cupy")
        coarse = ps.solve_wave_field(tris, speeds, _kayak_cfg(48), backend="cupy")
        readings.append(ps.wave_drag(fine, coarse))
        del fine, coarse
        cupy.get_default_memory_pool().free_all_blocks()
    for hull, twin in zip(*readings):
        diff = twin.minus(hull)
        assert diff.spread_N < 0.01 and diff.grid_N is not None and diff.grid_N < 0.02
        assert diff.error_N == pytest.approx(math.hypot(diff.spread_N, diff.grid_N))
        assert hull.spread_N < 0.05 * hull.value_N
        assert hull.grid_N is not None and hull.grid_N > diff.grid_N  # the difference converges first
    assert readings[1][0].minus(readings[0][0]).value_N > 0.01  # at 5.0 kn the twin makes more waves


def test_thin_hull_differences_against_michell_at_60_stations() -> None:
    """The exact check of the wave-field readings: thin twins, uniform-stream linearisation.

    Michell's integral is exact here. Narrow twin (the design study's: a hollow 0.035 lengths
    wide), difference 0.9 to 3.2 % of the wave resistance: the wide box returns 0.98, 1.02, 0.94
    and 0.86 of the exact difference at Fn 0.30, 0.35, 0.392 and 0.45. Asserted: every wave-field
    reading within 20 %, and the wide box within 10 % below Fn 0.40. Why not tighter: 60 stations
    lose a tenth to a fifth of a thin hull's wave resistance (its steepest waves), and the share
    of a narrow hollow in those waves grows with speed. The close box returns 0.93, 0.99, 0.94
    and 0.89, the wave cuts 0.96, 0.98, 0.90 and 0.89, hull pressure 0.93 to 0.99. Broad twin at
    Fn 0.45, which the host test uses on 24 stations: wide box 1.05, close box 0.99, wave cuts
    1.09, hull pressure 0.95; asserted within 15 %.
    """
    cfg = ps.PanelConfig(
        nx_hull=60, ny_fs=36, linearisation="kelvin", wave_field=True, lowpass=ps.LOWPASS_RATE
    )

    def ratios(shape: dict[str, float], froude: tuple[float, ...]) -> dict[str, np.ndarray]:
        pair = thin_twin(**shape, mesh_nx=480)
        speeds = np.array(froude) * math.sqrt(ps.G)
        _, exact = pair["michell"](speeds)
        hull = ps.wave_drag(ps.solve_wave_field(pair["hull"], speeds, cfg, rho=1000.0, backend="cupy"))
        cupy.get_default_memory_pool().free_all_blocks()
        twin = ps.wave_drag(ps.solve_wave_field(pair["twin"], speeds, cfg, rho=1000.0, backend="cupy"))
        diff = [t.minus(h) for t, h in zip(twin, hull)]
        return {
            name: np.array([getattr(d, name) for d in diff]) / exact
            for name in ("pressure_N", "wide_box_N", "close_box_N", "wave_cut_N", "value_N")
        }

    narrow = ratios(NARROW_TWIN, (0.30, 0.35, 0.392, 0.45))
    for name in ("wide_box_N", "close_box_N", "wave_cut_N", "value_N"):
        assert np.all(np.abs(narrow[name] - 1.0) < 0.20), (name, narrow)
    assert np.all(np.abs(narrow["wide_box_N"][:3] - 1.0) < 0.10), narrow
    assert np.all(np.abs(narrow["pressure_N"] - 1.0) < 0.10), narrow
    broad = ratios(BROAD_TWIN, (0.45,))
    for name in ("wide_box_N", "close_box_N", "wave_cut_N", "value_N", "pressure_N"):
        assert abs(broad[name][0] - 1.0) < 0.15, (name, broad)
