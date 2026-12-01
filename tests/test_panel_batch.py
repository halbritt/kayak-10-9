"""Running-pose wave drag with the speeds solved side by side (rsi.panel_batch), on the host.

Small grids. Every comparison here is to the last bit: the batched path must give the numbers
of the solver's own functions called one speed after another, and the faster hydrostatic balance
must give the numbers of ``ps.hydrostatics`` on all triangles.
tests/test_panel_batch_gpu.py makes the same comparison on a GPU.
"""

from __future__ import annotations

from dataclasses import asdict
import math

import numpy as np
import pytest

from rsi import panel_batch as pb
from rsi import panel_solver as ps

RHO = 1000.0
CLOSE = dict(close_ny=16, close_nz=8)
CFG = ps.PanelConfig(
    nx_hull=16, ny_fs=10, nz_hull=4, wave_field=True, lowpass=ps.LOWPASS_RATE, precision="single", ff_ny=16, ff_nz=8
)
SPEEDS = np.array([0.28, 0.32, 0.36]) * math.sqrt(ps.G)  # above Fn 0.40 the trimmed Wigley stem is refused
TIMINGS = {"assembly_s", "solve_s", "farfield_s"}


def _decked_wigley() -> tuple[np.ndarray, np.ndarray]:
    """A Wigley hull with freeboard and its faces in a shuffled order: dry faces among the wet ones."""
    v, f = ps.wigley_mesh(nx=96, nz=28, freeboard_ratio=0.05)
    return v, f[np.random.default_rng(7).permutation(len(f))]


def _numbers(result: ps.PanelResult) -> dict[str, object]:
    return {k: (v.hex() if isinstance(v, float) else v) for k, v in result.to_dict().items() if k not in TIMINGS}


def _one_after_another(v: np.ndarray, f: np.ndarray, volume: float, **kw: object) -> list[tuple[ps.PanelResult, ps.WaveDrag]]:
    """The reference: the solver's own functions, one speed after another."""
    out = []
    for u in SPEEDS:
        r = ps.solve_free(v, f, float(u), CFG, volume_m3=volume, vcg_m=0.0, rho=RHO, **kw)
        tris = ps.pose_triangles(v, f, r.h_m, r.trim_rad)
        case = ps.solve_wave_field(tris, [float(u)], CFG, rho=RHO, h=r.h_m, trim=r.trim_rad)
        out.append((r, ps.wave_drag(case, **CLOSE)[0]))
    return out


@pytest.mark.parametrize(("h", "trim"), [(0.0, 0.0), (0.004, 0.012), (-0.006, -0.02), (0.02, 0.0)])
def test_immersed_triangles_give_the_bits_of_all_triangles(h: float, trim: float) -> None:
    v, f = _decked_wigley()
    every = ps.pose_triangles(v, f, h, trim)
    wet = ps.immersed_triangles(v, f, h, trim)
    assert 0 < len(wet) < 0.9 * len(every)  # the dry faces were left out
    full, lean = ps.hydrostatics(every), ps.hydrostatics(wet)
    for key in ("vol", "wet", "xb", "zb", "wl_x", "x_range", "z_min"):
        assert lean[key] == full[key], key
    assert np.array_equal(lean["tris"], full["tris"])
    assert ps._volume_and_xb(wet) == (full["vol"], full["xb"])
    assert ps._volume_and_xb(every) == (full["vol"], full["xb"])
    assert ps._posed_volume_and_xb(_posed(v, h, trim), f) == (full["vol"], full["xb"])
    grid_full, grid_lean = ps._build_grid(every, CFG), ps._build_grid(wet, CFG)
    for a, b in ((grid_full.hull, grid_lean.hull), (grid_full.fs, grid_lean.fs)):
        assert np.array_equal(a.corners, b.corners) and np.array_equal(a.centre, b.centre)
    assert np.array_equal(grid_full.fs_pts, grid_lean.fs_pts)


def _posed(v: np.ndarray, h: float, trim: float) -> np.ndarray:
    w = v @ ps._rot_trim(trim).T
    w[:, 2] -= h
    return w


def test_volume_and_xb_of_an_inward_mesh_and_of_a_dry_hull() -> None:
    v, f = _decked_wigley()
    inward = ps.pose_triangles(v, f[:, ::-1], 0.003, 0.01)
    full = ps.hydrostatics(inward)
    assert ps._volume_and_xb(inward) == (full["vol"], full["xb"])
    assert ps._posed_volume_and_xb(_posed(v, 0.003, 0.01), f[:, ::-1]) == (full["vol"], full["xb"])
    dry = ps.pose_triangles(v, f, -1.0, 0.0)  # the waterplane a hull length below the keel
    assert "xb" not in ps.hydrostatics(dry)
    assert ps._volume_and_xb(dry) == (0.0, None)
    assert ps._posed_volume_and_xb(_posed(v, -1.0, 0.0), f) == (0.0, None)


def test_posed_volume_and_xb_gives_the_bits_of_the_clipped_triangles_on_many_poses() -> None:
    v, f = _decked_wigley()
    rng = np.random.default_rng(3)
    corner = np.ascontiguousarray(f.T)
    for _ in range(40):
        h, trim = rng.uniform(-0.02, 0.02), rng.uniform(-0.05, 0.05)
        expected = ps._volume_and_xb(ps.immersed_triangles(v, f, h, trim))
        assert ps._posed_volume_and_xb(_posed(v, h, trim), f, corner) == expected, (h, trim)


def test_running_wave_drag_gives_the_bits_of_the_calls_one_speed_after_another() -> None:
    v, f = _decked_wigley()
    volume = ps.hydrostatics(ps.pose_triangles(v, f, 0.0))["vol"]
    reference = _one_after_another(v, f, volume)
    curve = pb.running_wave_drag(v, f, SPEEDS, CFG, volume_m3=volume, vcg_m=0.0, rho=RHO, **CLOSE)
    assert [row.speed_mps for row in curve.rows] == [float(u) for u in SPEEDS]
    for row, (r, drag) in zip(curve.rows, reference, strict=True):
        assert r.pose_converged and row.result.pose_converged
        assert _numbers(row.result) == _numbers(r)
        assert row.drag is not None and asdict(row.drag) == asdict(drag)
    # one flow solve for each pose of each speed, and none for the readings
    assert curve.flow_solves == sum(r.pose_iterations for r, _ in reference)
    assert set(curve.seconds) >= {"static", "grid", "flow", "balance", "readings", "wall"}


def test_a_pose_that_does_not_converge_is_returned_as_solve_free_returns_it() -> None:
    v, f = _decked_wigley()
    volume = ps.hydrostatics(ps.pose_triangles(v, f, 0.0))["vol"]
    reference = _one_after_another(v, f, volume, max_iterations=2)
    curve = pb.running_wave_drag(v, f, SPEEDS, CFG, volume_m3=volume, vcg_m=0.0, rho=RHO, max_iterations=2, **CLOSE)
    for row, (r, drag) in zip(curve.rows, reference, strict=True):
        assert r.pose_converged is False and r.pose_iterations == 2
        assert _numbers(row.result) == _numbers(r)
        assert row.drag is not None and asdict(row.drag) == asdict(drag)


def test_readings_can_be_left_out_and_a_given_centre_of_gravity_is_used() -> None:
    v, f = _decked_wigley()
    volume = ps.hydrostatics(ps.pose_triangles(v, f, 0.0))["vol"]
    kw = dict(volume_m3=volume, vcg_m=0.01, lcg_m=0.004, rho=RHO)
    curve = pb.running_wave_drag(v, f, SPEEDS[:2], CFG, readings=False, **kw)
    for row, u in zip(curve.rows, SPEEDS[:2], strict=True):
        assert row.drag is None
        assert _numbers(row.result) == _numbers(ps.solve_free(v, f, float(u), CFG, **kw))
        assert "value_N" not in row.to_dict() and row.to_dict()["pressure_N"] == row.result.rw_N


def test_a_refused_hull_raises_the_error_of_the_solver() -> None:
    v, f = ps.wigley_mesh()
    cut = v.copy()
    cut[:, 0] = np.minimum(cut[:, 0], 0.3)  # squash the after body onto a flat transom
    volume = ps.hydrostatics(ps.pose_triangles(cut, f, 0.0))["vol"]
    kw = dict(volume_m3=volume, vcg_m=0.0, rho=RHO)
    with pytest.raises(ValueError) as one:
        ps.solve_free(cut, f, float(SPEEDS[0]), CFG, **kw)
    with pytest.raises(ValueError) as batched:
        pb.running_wave_drag(cut, f, SPEEDS, CFG, **kw)
    assert str(batched.value) == str(one.value)


def test_several_hulls_at_once_from_threads_give_the_same_bits() -> None:
    from concurrent.futures import ThreadPoolExecutor

    v, f = _decked_wigley()
    wide = v * np.array([1.0, 1.15, 1.0])
    hulls = [(v, f), (wide, f)]
    volumes = [ps.hydrostatics(ps.pose_triangles(m, f, 0.0))["vol"] for m, _ in hulls]

    def solve(i: int) -> pb.RunningWaveCurve:
        return pb.running_wave_drag(*hulls[i], SPEEDS[1:], CFG, volume_m3=volumes[i], vcg_m=0.0, rho=RHO, **CLOSE)

    alone = [solve(0), solve(1)]
    with ThreadPoolExecutor(2) as pool:
        together = list(pool.map(solve, range(2)))
    for a, b in zip(alone, together, strict=True):
        for x, y in zip(a.rows, b.rows, strict=True):
            assert _numbers(x.result) == _numbers(y.result)
            assert x.drag is not None and y.drag is not None and asdict(x.drag) == asdict(y.drag)
    assert alone[0].rows[0].result.rw_N != alone[1].rows[0].result.rw_N


def test_a_pose_guide_from_a_like_hull_reaches_the_same_pose_in_fewer_flow_solves() -> None:
    v, f = _decked_wigley()
    volume = ps.hydrostatics(ps.pose_triangles(v, f, 0.0))["vol"]
    like = v * np.array([1.0, 1.02, 1.0])  # 2 % more beam at the same displacement
    kw = dict(volume_m3=volume, vcg_m=0.0, rho=RHO)
    guide = pb.pose_guide(v, f, SPEEDS, CFG, **kw)
    assert [g.speed_mps for g in guide] == [float(u) for u in SPEEDS]
    for g in guide:
        assert g.jacobian is not None and 0.0 < g.sinkage_m < 0.01
        assert pb.PoseGuide.from_dict(g.to_dict()) == g
    tight = dict(tol_m=1e-8, max_iterations=40)
    cold = pb.running_wave_drag(like, f, SPEEDS, CFG, **kw, **CLOSE, **tight)
    newton = pb.running_wave_drag(like, f, SPEEDS, CFG, guide=guide, **kw, **CLOSE, **tight)
    started = pb.running_wave_drag(
        like, f, SPEEDS, CFG, guide=[pb.PoseGuide(g.speed_mps, g.sinkage_m, g.trim_rad) for g in guide], **kw, **CLOSE, **tight
    )
    assert newton.flow_solves < started.flow_solves <= cold.flow_solves
    assert newton.flow_solves <= 4 * len(SPEEDS)
    for a, b, c in zip(cold.rows, newton.rows, started.rows, strict=True):
        assert a.result.pose_converged and b.result.pose_converged and c.result.pose_converged
        for other in (b, c):
            # the same fixed point, each within its tolerance of it
            assert other.result.h_m == pytest.approx(a.result.h_m, abs=2e-7)
            assert other.result.trim_rad == pytest.approx(a.result.trim_rad, abs=2e-7)
            assert other.drag is not None and a.drag is not None
            assert other.drag.value_N == pytest.approx(a.drag.value_N, rel=2e-4)
            assert other.result.rw_N == pytest.approx(a.result.rw_N, rel=2e-4)


def test_a_guide_for_other_speeds_is_refused_and_a_bad_derivative_falls_back() -> None:
    v, f = _decked_wigley()
    volume = ps.hydrostatics(ps.pose_triangles(v, f, 0.0))["vol"]
    kw = dict(volume_m3=volume, vcg_m=0.0, rho=RHO, readings=False)
    with pytest.raises(ValueError, match="not for these speeds"):
        pb.running_wave_drag(v, f, SPEEDS, CFG, guide=[pb.PoseGuide(1.0, 0.0, 0.0)] * 3, **kw)
    u = float(SPEEDS[1])
    cold = ps.solve_free(v, f, u, CFG, volume_m3=volume, vcg_m=0.0, rho=RHO)
    # a derivative that sends the Newton step the wrong way: the plain iteration must take over
    wrong = ((3.0, 0.0), (0.0, 3.0))
    r = ps.solve_free(v, f, u, CFG, volume_m3=volume, vcg_m=0.0, rho=RHO, start=(0.02, 0.0), jacobian=wrong, max_iterations=40)
    assert r.pose_converged
    assert r.h_m == pytest.approx(cold.h_m, abs=5e-6) and r.trim_rad == pytest.approx(cold.trim_rad, abs=5e-6)


def test_a_guided_speed_that_reaches_a_refused_pose_starts_again_without_the_guide() -> None:
    v, f = _decked_wigley()
    volume = ps.hydrostatics(ps.pose_triangles(v, f, 0.0))["vol"]
    kw = dict(volume_m3=volume, vcg_m=0.0, rho=RHO, **CLOSE)
    plain = pb.running_wave_drag(v, f, SPEEDS[:2], CFG, **kw)
    # a start a metre below the static waterplane: nothing is immersed there, and the grid refuses it
    lifted = [pb.PoseGuide(float(u), -1.0, 0.0) for u in SPEEDS[:2]]
    guided = pb.running_wave_drag(v, f, SPEEDS[:2], CFG, guide=lifted, **kw)
    assert guided.seconds["guide_restarts"] == 2
    for a, b in zip(plain.rows, guided.rows, strict=True):
        assert _numbers(b.result) == _numbers(a.result)
        assert a.drag is not None and b.drag is not None and asdict(b.drag) == asdict(a.drag)
