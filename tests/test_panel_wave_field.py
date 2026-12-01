"""Panel solver: the lateral low-pass term and the wave-field readings (rsi.panel_solver).

Small grids on the host: these tests check that the options do what they say and that leaving
them off changes nothing. The figures for real grids are in docs/panel-solver/README.md, and
tests/test_panel_wave_field_gpu.py asserts tighter bounds at 60 stations where a GPU is present.
"""

from __future__ import annotations

from dataclasses import asdict, replace
import importlib.util
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from panel_wave_cases import BROAD_TWIN, thin_twin
from rsi import panel_solver as ps
from rsi.panel_hull import hull_mesh

ROOT = Path(__file__).resolve().parents[1]
BASELINE_HULL = ROOT / "hull" / "kayak-10-9.hull.json"
PREVIOUS_SOLVER_COMMIT = "c195d9a"  # the last commit before the options were added
TIMINGS = {"assembly_s", "solve_s", "farfield_s"}
# Fewer quadrature points on the control planes than the defaults: the planes are cheap on a GPU
# and are most of the cost of these tests on the host.
PLANES = dict(ff_ny=24, ff_nz=10)
CLOSE = dict(close_ny=24, close_nz=10)


def _numbers(result: ps.PanelResult) -> dict[str, object]:
    """Every field of a result but its timings, floats as their exact hexadecimal text."""
    out: dict[str, object] = {}
    for key, val in result.to_dict(profile=True).items():
        if key in TIMINGS:
            continue
        if isinstance(val, float):
            val = val.hex()
        elif isinstance(val, dict):
            val = {k: [float(x).hex() for x in np.atleast_1d(v)] for k, v in val.items()}
        out[key] = val
    return out


@pytest.fixture(scope="module")
def wigley() -> np.ndarray:
    v, f = ps.wigley_mesh()
    return ps.pose_triangles(v, f, 0.0)


@pytest.fixture(scope="module")
def wigley_case(wigley: np.ndarray) -> ps.WaveField:
    cfg = ps.PanelConfig(nx_hull=24, ny_fs=14, nz_hull=6, wave_field=True, lowpass=ps.LOWPASS_RATE, **PLANES)
    return ps.solve_wave_field(wigley, 0.45 * math.sqrt(ps.G), cfg, rho=1000.0)


@pytest.fixture(scope="module")
def wigley_reading(wigley_case: ps.WaveField) -> ps.WaveDrag:
    return ps.wave_drag(wigley_case, **CLOSE)[0]


# --------------------------------------------------------------------------------------------
# the options are off by default, and off means unchanged
# --------------------------------------------------------------------------------------------


def test_both_options_are_off_by_default() -> None:
    cfg = ps.PanelConfig()
    assert cfg.lowpass == 0.0 and cfg.wave_field is False
    assert cfg.downstream_extent == cfg.downstream == 0.5
    assert ps.PanelConfig(wave_field=True).downstream_extent == ps.WAVE_FIELD_DOWNSTREAM == 1.0
    assert ps.PanelConfig(wave_field=True, downstream=1.25).downstream_extent == 1.25
    assert ps.PanelConfig(wave_field=True).n_panels() == ps.PanelConfig(downstream=1.0).n_panels()


# rw_N, rw_waterline_N, fz_dyn_N, my_dyn_Nm, rw_farfield_N of the solver file of commit c195d9a
# (numpy, this repository's environment), as float.hex(). Another BLAS rounds the dense solve
# differently, so these are compared to 1e-9; test_the_previous_solver_file_gives_the_same_bits
# compares the two files to the last bit on whatever host runs it.
C195D9A = {
    "dawson double": dict(
        cfg=dict(nx_hull=16, ny_fs=8, nz_hull=4),
        values=("0x1.757c24ffdcf1ap-4", "0x1.c036f64af7d9fp-7", "-0x1.c91d0644bca7cp+0", "0x1.341a7bc90dfd0p-4", None),
    ),
    "kelvin single, far field": dict(
        cfg=dict(
            nx_hull=16, ny_fs=8, nz_hull=4, linearisation="kelvin", precision="single", farfield=True,
            downstream=1.0, ff_ny=16, ff_nz=8,
        ),
        values=(
            "0x1.4da932c2aa459p-4", "0x1.e9ecd55e598cbp-8", "-0x1.9467d6642a459p+0", "0x1.60e150fd294fdp-4",
            "0x1.38660cac7a2b5p-5",
        ),
    ),
}


@pytest.mark.parametrize("name", sorted(C195D9A))
def test_options_off_reproduce_the_values_of_the_previous_solver(wigley: np.ndarray, name: str) -> None:
    ref = C195D9A[name]
    r = ps.solve_fixed(wigley, 0.35 * math.sqrt(ps.G), ps.PanelConfig(**ref["cfg"]), rho=1000.0)[0]
    got = (r.rw_N, r.rw_waterline_N, r.fz_dyn_N, r.my_dyn_Nm, r.rw_farfield_N)
    # The stored values are from one host. A double-precision solve repeats them to 1e-9 on another
    # CPU; a single-precision solve only to float32 rounding in the dense solve, which a different
    # CPU's linear-algebra kernels order differently (8e-8 relative seen on a second host). The
    # bit-for-bit comparison against the previous solver file is made on one host by the script
    # that produced these values; this test guards against a real change of the numbers.
    rel = 1e-5 if ref["cfg"].get("precision") == "single" else 1e-9
    for value, text in zip(got, ref["values"]):
        if text is None:
            assert value is None
        else:
            assert value == pytest.approx(float.fromhex(text), rel=rel)


def test_the_previous_solver_file_gives_the_same_bits(wigley: np.ndarray, tmp_path: Path) -> None:
    """With the options off, every number of every result equals that of the solver before them.

    The earlier file is read from the repository's history; without that history (a source
    archive) this comparison cannot be made and the test is skipped, not passed.
    """
    try:
        source = subprocess.run(
            ["git", "show", f"{PREVIOUS_SOLVER_COMMIT}:rsi/panel_solver.py"],
            cwd=ROOT, capture_output=True, check=True, timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f"commit {PREVIOUS_SOLVER_COMMIT} is not readable here: {exc}")
    path = tmp_path / "panel_solver_before.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("panel_solver_before", path)
    assert spec is not None and spec.loader is not None
    old = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old
    try:
        spec.loader.exec_module(old)
        speeds = np.array([0.35, 0.45]) * math.sqrt(ps.G)
        small = dict(nx_hull=14, ny_fs=7, nz_hull=3)
        cases: list[dict[str, object]] = [
            dict(small),
            dict(small, precision="single", linearisation="kelvin", waterline_eta="extrapolated"),
            dict(small, precision="single", farfield=True, downstream=1.0, ff_ny=12, ff_nz=6),
        ]
        for kw in cases:
            before = old.solve_fixed(wigley, speeds, old.PanelConfig(**kw), rho=1000.0, keep_profile=True)
            after = ps.solve_fixed(wigley, speeds, ps.PanelConfig(**kw), rho=1000.0, keep_profile=True)
            assert [_numbers(r) for r in after] == [_numbers(r) for r in before], kw
        v, f = ps.wigley_mesh()
        volume = ps.hydrostatics(wigley)["vol"]
        free = dict(volume_m3=volume, vcg_m=0.0, rho=1000.0)
        before = old.solve_free(v, f, speeds[0], old.PanelConfig(**small), **free)
        after = ps.solve_free(v, f, speeds[0], ps.PanelConfig(**small), **free)
        assert _numbers(after) == _numbers(before)
    finally:
        sys.modules.pop(spec.name, None)


def test_keeping_the_solution_changes_no_result(wigley: np.ndarray) -> None:
    speeds = np.array([0.35, 0.45]) * math.sqrt(ps.G)
    cfg = ps.PanelConfig(nx_hull=14, ny_fs=7, nz_hull=3, farfield=True, downstream=1.0, ff_ny=12, ff_nz=6)
    plain = ps.solve_fixed(wigley, speeds, cfg, rho=1000.0)
    case = ps.solve_wave_field(wigley, speeds, cfg, rho=1000.0)
    assert [_numbers(r) for r in case.results] == [_numbers(r) for r in plain]
    assert case.speeds_mps == [r.speed_mps for r in plain]
    assert case.eta[0].shape == (case.grid.nxf, case.grid.ny)
    assert case.sig[0].shape == (case.grid.hull.n + case.grid.fs.n,)
    # the wide box read from the kept solution is the far-field value of the solve, to the last bit
    for (value, parts), r in zip(ps.momentum_box(case), plain):
        assert value == r.rw_farfield_N and parts == r.farfield_parts_N


# --------------------------------------------------------------------------------------------
# the lateral low-pass term
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("order", [2, 4, 6, 8])
def test_the_lateral_operator_keeps_a_saw_tooth_and_almost_none_of_a_resolved_wave(order: int) -> None:
    rows = 48
    j = np.arange(rows) + 0.5
    for per_wave in (2, 3, 4, 8, 16):
        # even about both edges, so the reflection there is exact for it
        wave = np.cos(2.0 * math.pi * j / per_wave)[None, :, None] * np.ones((3, 1, 2))
        kept = ps._lateral_lowpass(np, wave, order)
        assert kept == pytest.approx(math.sin(math.pi / per_wave) ** order * wave, abs=1e-12)
    assert ps._lateral_lowpass(np, np.ones((3, rows, 2)), order) == pytest.approx(0.0, abs=1e-15)
    # the operator is symmetric and not negative: the term can only damp
    eye = np.eye(rows)[None, :, :]
    matrix = ps._lateral_lowpass(np, eye, order)[0]
    assert matrix == pytest.approx(matrix.T, abs=1e-15)
    assert np.linalg.eigvalsh(matrix).min() > -1e-12


def test_low_pass_settings_are_checked(wigley: np.ndarray) -> None:
    small = dict(nx_hull=12, ny_fs=6, nz_hull=3)
    with pytest.raises(ValueError, match="lowpass must not be negative"):
        ps.solve_fixed(wigley, 1.0, ps.PanelConfig(lowpass=-1.0, **small))
    with pytest.raises(ValueError, match="lowpass_order"):
        ps.solve_fixed(wigley, 1.0, ps.PanelConfig(lowpass=ps.LOWPASS_RATE, lowpass_order=5, **small))


def test_the_low_pass_term_leaves_a_wall_sided_hull_almost_as_it_was(
    wigley: np.ndarray, wigley_case: ps.WaveField
) -> None:
    """The Wigley hull does not raise the saw-tooth, so on it the term has only its side effect.

    That effect grows with the row width. On these 24 stations at Fn 0.45 the hull pressure
    value rises 2.5 % and the far-field value falls 1.0 % (asserted: within 4 %). On the
    60-station grid of the document hull pressure moves by 0.5 % or less and the far field
    falls 1.5 to 4.1 %.
    """
    off = ps.solve_fixed(wigley, wigley_case.speeds_mps, replace(wigley_case.cfg, lowpass=0.0, farfield=True), rho=1000.0)[0]
    on = wigley_case.results[0]
    on_far = ps.momentum_box(wigley_case)[0][0]
    assert on.rw_N != off.rw_N
    assert on.rw_N == pytest.approx(off.rw_N, rel=0.04)
    assert on_far == pytest.approx(off.rw_farfield_N, rel=0.04)


@pytest.fixture(scope="module")
def kayak_pair() -> tuple[np.ndarray, np.ndarray]:
    """The repository hull at its 225 lb waterplane and a twin 3 % fuller at the forward shoulder."""
    v, f = hull_mesh(BASELINE_HULL, (161, 49))
    h = ps.static_pose(v, f, 225.0 * 0.45359237 / 1025.0)
    length = float(np.ptp(v[:, 0]))
    centre = float(v[:, 0].min()) + 0.25 * length
    twin = v.copy()
    twin[:, 1] *= 1.0 + 0.03 * np.exp(-(((v[:, 0] - centre) / (0.10 * length)) ** 2))
    return ps.pose_triangles(v, f, h), ps.pose_triangles(twin, f, h)


def test_far_field_difference_of_two_hulls_runs_smoothly_through_the_station_counts(
    kayak_pair: tuple[np.ndarray, np.ndarray],
) -> None:
    """Grid independence of a paired difference with the low-pass term on.

    Twin minus hull by the far field at 5.5 kn on 22, 24 and 26 stations. With the term the
    three values lie on a straight line to 0.08 mN rms (asserted: 0.5 mN); without it they are
    1.4 mN off one, because the row-to-row saw-tooth swings the two hulls differently. These
    grids are coarse, so the line still slopes (3 mN from one grid to the next): the bound is on
    the scatter, not on convergence. The GPU tests assert both cases on 40 to 64 stations.
    """
    stations = (22, 24, 26)
    speed = 5.5 * ps.KN
    diff = []
    for nx in stations:
        cfg = ps.PanelConfig(
            nx_hull=nx, ny_fs=round(0.6 * nx), nz_hull=4, precision="single", wave_field=True,
            farfield=True, lowpass=ps.LOWPASS_RATE, **PLANES,
        )
        a, b = (ps.solve_fixed(t, speed, cfg)[0].rw_farfield_N for t in kayak_pair)
        diff.append(b - a)
    x, y = np.array(stations, dtype=float), np.array(diff)
    scatter = float(np.sqrt(((y - np.polyval(np.polyfit(x, y, 1), x)) ** 2).mean()))
    assert scatter < 0.5e-3, (diff, scatter)
    assert np.all(np.abs(y) > 5e-3)  # the two hulls do differ: the bound is not met by a zero


# --------------------------------------------------------------------------------------------
# wave resistance read from the wave field
# --------------------------------------------------------------------------------------------


def test_three_readings_of_one_wave_field_agree(wigley_case: ps.WaveField, wigley_reading: ps.WaveDrag) -> None:
    """Wide box, close box and wave cuts read the same waves three ways.

    On this coarse grid (24 stations) they are 4.7 % below, 2.4 % above and 2.3 % above their
    mean at Fn 0.45; asserted within 8 %. The spread falls with refinement: about 3 % for a
    kayak hull at 60 and 80 stations.
    """
    reading = wigley_reading
    three = (reading.wide_box_N, reading.close_box_N, reading.wave_cut_N)
    assert reading.value_N == pytest.approx(sum(three) / 3.0)
    assert reading.spread_N == pytest.approx(0.5 * (max(three) - min(three)))
    assert reading.grid_N is None and reading.error_N == pytest.approx(reading.spread_N)
    assert reading.pressure_N == wigley_case.results[0].rw_N
    for value in three:
        assert value == pytest.approx(reading.value_N, rel=0.08)
    # and they measure the force on the hull: the pressure integral is within 10 % of them here
    assert reading.value_N == pytest.approx(reading.pressure_N, rel=0.10)


def test_wave_cuts_split_the_resistance_by_wave_direction(wigley_case: ps.WaveField) -> None:
    cut = ps.wave_cut(wigley_case)[0]
    bands = [cut["bands_N"][key] for key in ("30", "45", "60", "70", "75")]
    assert all(b >= a >= 0.0 for a, b in zip(bands, bands[1:]))  # cumulative
    assert bands[-1] <= cut["total_N"] * (1.0 + 1e-12)
    assert 0.3 * cut["total_N"] < bands[0]  # at Fn 0.45 the transverse waves carry much of it
    assert cut["unfitted"] < 0.05  # the cuts are free waves of the dispersion relation
    assert cut["modes"] >= 8 and 45.0 < cut["steepest_deg"] < 90.0
    # a window moved aft reads the same wave train
    moved = ps.wave_cut(wigley_case, start=0.20, end=0.70)[0]
    assert moved["total_N"] == pytest.approx(cut["total_N"], rel=0.10)


def test_a_box_can_be_drawn_anywhere_around_the_hull(wigley_case: ps.WaveField) -> None:
    wide = ps.momentum_box(wigley_case)[0]
    close = ps.close_box(wigley_case, ny=24, nz=10)[0]
    assert close[0] == pytest.approx(wide[0], rel=0.10)
    # close to the hull more of the momentum leaves through the side plane
    assert close[1]["side"] / close[0] > wide[1]["side"] / wide[0] + 0.1
    with pytest.raises(ValueError, match="outside the hull"):
        ps.momentum_box(wigley_case, side=0.01)
    with pytest.raises(ValueError, match="behind the stern"):
        ps.momentum_box(wigley_case, behind_stern=0.9)
    with pytest.raises(ValueError, match="ahead of the bow"):
        ps.momentum_box(wigley_case, ahead_bow=0.6)


def test_readings_refuse_a_free_surface_that_is_too_short(wigley: np.ndarray) -> None:
    cfg = ps.PanelConfig(nx_hull=16, ny_fs=8, nz_hull=4)  # 0.5 waterline lengths behind the stern
    case = ps.solve_wave_field(wigley, 1.2, cfg, rho=1000.0)
    assert case.behind_stern == pytest.approx(0.5, abs=0.07)
    for reading in (ps.momentum_box, ps.close_box, ps.wave_cut, ps.wave_drag):
        if reading is ps.close_box:
            continue  # its planes lie within 0.05 lengths of the stern, which this grid covers
        with pytest.raises(ValueError, match="wave_field=True"):
            reading(case)


def test_readings_in_a_running_pose_in_single_precision(wigley_reading: ps.WaveDrag) -> None:
    """Sunk and trimmed bow up, single precision: the readings follow the pose, as the pressure does."""
    v, f = ps.wigley_mesh()
    speed = 0.45 * math.sqrt(ps.G)
    cfg = ps.PanelConfig(
        nx_hull=24, ny_fs=14, nz_hull=6, wave_field=True, lowpass=ps.LOWPASS_RATE, precision="single", **PLANES
    )
    level = wigley_reading  # the same grid at the level pose, in double precision
    sunk = ps.pose_triangles(v, f, 0.003, 0.004)
    case = ps.solve_wave_field(sunk, speed, cfg, rho=1000.0, h=0.003, trim=0.004)
    running = ps.wave_drag(case, **CLOSE)[0]
    assert case.results[0].h_m == 0.003 and case.results[0].trim_rad == 0.004
    assert case.eta[0].dtype == np.float32
    for name in ("pressure_N", "wide_box_N", "close_box_N", "wave_cut_N"):
        assert 1.05 * getattr(level, name) < getattr(running, name) < 1.35 * getattr(level, name), name
    assert running.spread_N < 0.08 * running.value_N


def test_a_second_grid_and_a_second_hull_enter_the_error_estimate(wigley: np.ndarray) -> None:
    speed = 0.45 * math.sqrt(ps.G)

    def solve(tris: np.ndarray, nx: int) -> ps.WaveField:
        cfg = ps.PanelConfig(
            nx_hull=nx, ny_fs=round(0.6 * nx), nz_hull=3, wave_field=True, lowpass=ps.LOWPASS_RATE,
            precision="single", **PLANES,
        )
        return ps.solve_wave_field(tris, speed, cfg, rho=1000.0)

    fuller = wigley * np.array([1.0, 1.05, 1.0])  # 5 % more beam
    fine, coarse = solve(wigley, 18), solve(wigley, 14)
    base = ps.wave_drag(fine, coarse, **CLOSE)[0]
    assert base.second is not None and base.second.grid_N is None
    assert base.value_N == pytest.approx(ps.wave_drag(fine, **CLOSE)[0].value_N)
    assert base.grid_N == pytest.approx(abs(base.value_N - base.second.value_N))
    assert base.error_N == pytest.approx(math.hypot(base.spread_N, base.grid_N))
    other = ps.wave_drag(solve(fuller, 18), solve(fuller, 14), **CLOSE)[0]
    diff = other.minus(base)
    assert diff.wide_box_N == pytest.approx(other.wide_box_N - base.wide_box_N)
    assert diff.second is not None
    assert diff.grid_N == pytest.approx(abs(diff.value_N - diff.second.value_N))
    # 5 % more beam is about 10 % more wave resistance, and the three readings agree on it far
    # better than they agree on the resistance itself
    assert 0.07 * base.value_N < diff.value_N < 0.13 * base.value_N
    assert diff.spread_N < 0.5 * base.spread_N
    assert asdict(diff)["second"]["wave_cut_N"] == diff.second.wave_cut_N
    with pytest.raises(ValueError, match="must differ"):
        ps.wave_drag(fine, fine)
    with pytest.raises(ValueError, match="second grid"):
        other.minus(ps.wave_drag(fine, **CLOSE)[0])


# --------------------------------------------------------------------------------------------
# an exact answer: the thin-hull limit
# --------------------------------------------------------------------------------------------


def test_thin_hull_difference_by_the_wave_field_against_michell() -> None:
    """Twin minus hull at Fn 0.45 against the exact difference, which is 1.8 % of the wave resistance.

    Tolerance, and why. On the 24 stations the host can afford, the wide box returns 0.91, the
    close box 0.90, the wave cuts 0.96 and hull pressure 0.95 of Michell's difference for the
    broad twin; the test asserts within 15 %. The grid loses a quarter of this hull's whole wave
    resistance (its steep waves), but the long waves that make this difference are resolved.
    That is a property of the shape change, not of the method: the narrow twin of the design
    study returns only 0.44 to 0.69 on this grid, and at Fn 0.35 the broad twin's difference is
    not resolved at all. tests/test_panel_wave_field_gpu.py asserts the narrow twin at 60
    stations, where the wide box returns 0.86 to 1.03 over Fn 0.30 to 0.45.
    """
    pair = thin_twin(**BROAD_TWIN)
    speed = np.array([0.45 * math.sqrt(ps.G)])
    exact_base, exact_diff = pair["michell"](speed)
    assert 0.015 < exact_diff[0] / exact_base[0] < 0.02
    cfg = ps.PanelConfig(
        nx_hull=24, ny_fs=14, nz_hull=3, linearisation="kelvin", precision="single", wave_field=True,
        lowpass=ps.LOWPASS_RATE, **PLANES,
    )
    hull = ps.wave_drag(ps.solve_wave_field(pair["hull"], speed, cfg, rho=1000.0), **CLOSE)[0]
    twin = ps.wave_drag(ps.solve_wave_field(pair["twin"], speed, cfg, rho=1000.0), **CLOSE)[0]
    diff = twin.minus(hull)
    for name in ("wide_box_N", "close_box_N", "wave_cut_N", "value_N", "pressure_N"):
        assert getattr(diff, name) == pytest.approx(exact_diff[0], rel=0.15), name
    # the absolute level is not what this grid resolves, and the test does not claim it
    assert 0.6 * exact_base[0] < hull.value_N < 0.85 * exact_base[0]
