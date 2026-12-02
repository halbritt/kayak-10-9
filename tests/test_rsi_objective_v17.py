"""Gates version 17: what the search objective's drag is made of.

- Friction: no credit, full debit (rsi.evaluator.charged_friction).
- Wave term: read from the wave field of one grid, hull at its own running pose
  (rsi.evaluator.solve_panel_wave_curve), here on a small grid with numpy.
- A speed whose running pose did not settle is not measured, and a hull is rejected only when a
  speed the speed table reads is missing.
- The entry hollow is read where it is deepest (cad/inspect_fairness.deepest_entry_hollow).
- Free-surface CFD is reported and fails nothing (rsi.gates, rsi.promote).

The production grid (60 stations) needs a GPU; nothing here uses it.
"""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest
import trimesh

from rsi import panel_solver as ps
from rsi.baseline import BaselineReference, load_baseline_reference
import rsi.evaluator as ev
from rsi.evaluator import (
    ENTRY_HEIGHTS_M,
    ENTRY_HOLLOW_BAND_M,
    POWER_LEVELS_W,
    RESISTANCE_SPEEDS_KN,
    CandidateMetrics,
    charged_friction,
    complete_deferred_panel_wave,
    prepare_tier0_tier1_cpu,
    solve_panel_wave_curve,
)
from rsi.fidelity import CfdMetrics
from rsi.gates import GATES_VERSION, drag_parts_report, evaluate_gates

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "cad"))

SMALL_GRID = ((20, 12, 4),)
SMALL_QUADRATURE = {"ff_ny": 24, "ff_nz": 10, "close_ny": 24, "close_nz": 10, "pair_budget": 60_000}


def test_gates_version_is_18() -> None:
    assert GATES_VERSION == "18"


# --------------------------------------------------------------------------------------------
# Friction: no credit, full debit
# --------------------------------------------------------------------------------------------


def test_charged_friction_gives_no_credit_and_charges_an_increase_in_full() -> None:
    base = np.array([10.0, 20.0, 30.0])
    less = base - np.array([0.5, 0.2, 0.0])
    more = base + np.array([0.5, 0.0, 0.3])
    assert charged_friction(less, base).tolist() == base.tolist()
    assert charged_friction(more, base).tolist() == more.tolist()
    mixed = base + np.array([-0.4, 0.0, 0.3])  # judged speed by speed
    assert charged_friction(mixed, base).tolist() == [10.0, 20.0, 30.3]


@pytest.fixture(scope="module")
def ref() -> BaselineReference:
    out = load_baseline_reference(REPO_ROOT)
    assert out.panel_wave is not None and out.friction_N is not None
    return out


def _prepared(ref: BaselineReference, work: Path) -> tuple[CandidateMetrics, Any]:
    partial, state = prepare_tier0_tier1_cpu(
        ref.hull, work, ref, defer_panel_wave=True, include_michell=False, skip_tier0_hydro_gz=True
    )
    assert partial.valid and state is not None, partial.error
    return partial, state


def _tables_with_baseline_waves(
    monkeypatch: pytest.MonkeyPatch, ref: BaselineReference, prepared: tuple[CandidateMetrics, Any]
) -> CandidateMetrics:
    """Finish a prepared hull with the baseline's own wave drag, so only friction differs."""
    partial, (V, F, rf_by_load) = prepared
    assert ref.panel_wave is not None

    def baseline_waves(_v: Any, _f: Any, load_lb: float, _u: Any, **_kw: Any) -> tuple[np.ndarray, set[str]]:
        return np.asarray(ref.panel_wave.baseline_panel_rw_N[int(load_lb)], dtype=float), {"numpy"}

    monkeypatch.setattr(ev, "solve_panel_wave_curve", baseline_waves)
    out = complete_deferred_panel_wave(partial, V, F, rf_by_load, ref)
    assert out.valid, out.error
    return out


def test_a_hull_with_less_formula_friction_gets_no_speed_gain_from_it(
    monkeypatch: pytest.MonkeyPatch, ref: BaselineReference, tmp_path: Path
) -> None:
    """The repository hull against a reference whose friction is 2 % higher than its own.

    The formula then says this hull has 2 % less friction than its baseline. Under the rule of
    gates version 16 that was a speed gain. Under version 17 the hull is charged the baseline's
    friction and, with the same wave drag, is exactly as fast as that baseline.
    """
    assert ref.friction_N is not None and ref.panel_wave is not None
    heavier = replace(ref, friction_N={lb: tuple(1.02 * x for x in vals) for lb, vals in ref.friction_N.items()})
    prepared = _prepared(heavier, tmp_path / "less")
    partial, (_, _, rf_by_load) = prepared
    assert partial.friction_change_N is not None and partial.friction_debit_N is not None
    assert max(partial.friction_change_N[225]) < 0.0, "the formula reports the decrease"
    assert partial.friction_debit_N[225] == (0.0,) * len(RESISTANCE_SPEEDS_KN), "and nothing is credited"
    assert rf_by_load[225].tolist() == list(heavier.friction_N[225]), "the hull is charged the baseline's friction"

    out = _tables_with_baseline_waves(monkeypatch, heavier, prepared)
    u_arr = RESISTANCE_SPEEDS_KN * ps.KN
    rw = np.asarray(ref.panel_wave.baseline_panel_rw_N[225])
    _, as_baseline = ev._speed_tables_from_waves(np.asarray(heavier.friction_N[225]), rw, u_arr, 225)
    _, by_formula = ev._speed_tables_from_waves(np.asarray(partial.friction_formula_N[225]), rw, u_arr, 225)
    assert out.kn_225_exact == as_baseline, "no gain: the speeds of the baseline it is compared with"
    for p in POWER_LEVELS_W:
        assert by_formula[int(p)] > as_baseline[int(p)] + 0.005, "the formula alone would have paid a gain"

    # The gates see no gain either, against a baseline that has these speeds.
    at_par = replace(heavier, kn_225_exact=as_baseline, kn_225={k: round(v, 2) for k, v in as_baseline.items()})
    report = evaluate_gates(out, at_par)
    assert report.objectives["speed_gain_kn"] == 0.0
    parts = drag_parts_report(out, at_par)
    assert parts["friction_change_5.5kn_N"] < 0.0 and parts["friction_debit_5.5kn_N"] == 0.0


def test_a_hull_with_more_formula_friction_is_charged_all_of_it(
    monkeypatch: pytest.MonkeyPatch, ref: BaselineReference, tmp_path: Path
) -> None:
    assert ref.friction_N is not None and ref.panel_wave is not None
    lighter = replace(ref, friction_N={lb: tuple(0.98 * x for x in vals) for lb, vals in ref.friction_N.items()})
    prepared = _prepared(lighter, tmp_path / "more")
    partial, (_, _, rf_by_load) = prepared
    assert partial.friction_change_N is not None and partial.friction_debit_N is not None
    assert min(partial.friction_change_N[225]) > 0.0
    assert partial.friction_debit_N[225] == pytest.approx(partial.friction_change_N[225], rel=1e-12)
    assert rf_by_load[225].tolist() == pytest.approx(list(partial.friction_formula_N[225]), rel=1e-14)

    out = _tables_with_baseline_waves(monkeypatch, lighter, prepared)
    u_arr = RESISTANCE_SPEEDS_KN * ps.KN
    rw = np.asarray(ref.panel_wave.baseline_panel_rw_N[225])
    _, as_baseline = ev._speed_tables_from_waves(np.asarray(lighter.friction_N[225]), rw, u_arr, 225)
    _, by_formula = ev._speed_tables_from_waves(np.asarray(partial.friction_formula_N[225]), rw, u_arr, 225)
    assert out.kn_225_exact == pytest.approx(by_formula, rel=1e-12), "charged its own formula friction"
    for p in POWER_LEVELS_W:
        assert out.kn_225_exact[int(p)] < as_baseline[int(p)] - 0.005, "slower than the baseline by the increase"


# --------------------------------------------------------------------------------------------
# Wave term on a small grid with numpy
# --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def slender_hull() -> tuple[np.ndarray, np.ndarray]:
    """A Wigley hull of kayak size: it floats 225 lb inside its parabolic sections."""
    return ps.wigley_mesh(length=5.4, beam_ratio=0.093, draft_ratio=0.022, freeboard_ratio=0.03, nx=80, nz=24)


def test_wave_term_is_the_wave_field_reading_in_the_running_pose(slender_hull) -> None:
    V, F = slender_hull
    u_arr = np.array([5.0, 5.5]) * ps.KN
    detail: dict[str, Any] = {}
    rw, backends = solve_panel_wave_curve(
        V, F, 225.0, u_arr, grid_family=SMALL_GRID, quadrature=SMALL_QUADRATURE, backend="numpy", detail=detail
    )
    assert backends == {"numpy"} and detail["backend"] == "numpy"
    assert detail["speeds_kn"] == pytest.approx([5.0, 5.5])
    run, level = detail["running"], detail["level"]
    assert run["pose_converged"] == [True, True]
    assert all(2 <= n <= ev.PANEL_WAVE_POSE_MAX_ITERATIONS for n in run["pose_iterations"])
    assert all(s > 0.0 for s in run["sinkage_mm"]), "the hull sinks when it moves"
    for i in range(2):
        three = (run["wide_box_N"][i], run["close_box_N"][i], run["wave_cut_N"][i])
        assert run["value_N"][i] == pytest.approx(sum(three) / 3.0, rel=1e-12)
        assert run["spread_N"][i] == pytest.approx(0.5 * (max(three) - min(three)), rel=1e-12)
        # What is returned is the running-pose wave-field value: not the level-pose value, and
        # not the hull-pressure value, which are recorded beside it.
        assert rw[i] == run["value_N"][i] > 0.0
        assert abs(rw[i] - level["value_N"][i]) > 1e-3 * rw[i]
        assert abs(rw[i] - run["pressure_N"][i]) > 1e-3 * rw[i]

    # The same numbers from the solver, one call after another, at the pose the record states.
    cfg = ev.wave_term_config(SMALL_GRID[0], quadrature=SMALL_QUADRATURE)
    assert cfg.lowpass == ps.LOWPASS_RATE and cfg.wave_field and cfg.precision == "single"
    volume = 225.0 * ev.LB_TO_KG / ev.RHO_SEAWATER
    free = ps.solve_free(
        V, F, float(u_arr[1]), cfg, volume_m3=volume, vcg_m=float(V[:, 2].min()) + ev.KG_M, rho=ev.RHO_SEAWATER,
        max_iterations=ev.PANEL_WAVE_POSE_MAX_ITERATIONS,
    )
    assert math.degrees(free.trim_rad) == pytest.approx(run["trim_deg"][1], abs=1e-12)
    case = ps.solve_wave_field(
        ps.pose_triangles(V, F, free.h_m, free.trim_rad), [float(u_arr[1])], cfg, rho=ev.RHO_SEAWATER,
        h=free.h_m, trim=free.trim_rad,
    )
    assert ps.wave_drag(case, close_ny=24, close_nz=10)[0].value_N == pytest.approx(rw[1], rel=1e-12)


def test_speed_tables_are_made_from_the_running_wave_field_value(slender_hull, ref, tmp_path: Path) -> None:
    """The objective's path: wave term, then friction plus wave drag, then speed at each power."""
    V, F = slender_hull
    assert ref.panel_wave is not None
    small = replace(ref.panel_wave, grid_family=SMALL_GRID, grid_name="test20", quadrature=dict(SMALL_QUADRATURE))
    base = replace(ref, panel_wave=small)
    rf = np.linspace(10.0, 44.0, len(RESISTANCE_SPEEDS_KN))
    seed = CandidateMetrics(
        valid=True, error=None, design_hash="wigley", hull_json_path=str(tmp_path / "none.json"),
        mesh_resolution=(441, 129), elapsed_s=0.0, skip_resistance=False,
    )
    out = complete_deferred_panel_wave(
        seed, V, F, {225: rf, 230: rf, 265: rf}, base, panel_backend="numpy", other_loads="skip"
    )
    assert out.valid, out.error
    assert out.wave_model == "panel_dawson_wave_field_running_test20" and out.wave_backend == "numpy"
    assert out.panel_loads_skipped == (230, 265)
    rec = out.panel_wave_readings[225]
    assert all(rec["running"]["pose_converged"])
    assert list(out.panel_rw_225_N) == rec["running"]["value_N"]
    u_arr = RESISTANCE_SPEEDS_KN * ps.KN
    _, from_running = ev._speed_tables_from_waves(rf, np.asarray(rec["running"]["value_N"]), u_arr, 225)
    _, from_level = ev._speed_tables_from_waves(rf, np.asarray(rec["level"]["value_N"]), u_arr, 225)
    _, from_pressure = ev._speed_tables_from_waves(rf, np.asarray(rec["running"]["pressure_N"]), u_arr, 225)
    assert out.kn_225_exact == from_running
    assert out.kn_225_exact != from_level and out.kn_225_exact != from_pressure
    # The record survives the ledger.
    from rsi.loop import _metrics_from_dict

    back = _metrics_from_dict(out.to_dict())
    assert back.panel_wave_readings == out.panel_wave_readings and back.panel_rw_225_N == out.panel_rw_225_N


def test_one_grid_only() -> None:
    with pytest.raises(ValueError, match="one grid"):
        solve_panel_wave_curve(
            np.zeros((3, 3)), np.zeros((1, 3), dtype=int), 225.0, np.array([2.0]),
            grid_family=((45, 27, 8), (50, 30, 8)), backend="numpy",
        )


# --------------------------------------------------------------------------------------------
# The whole path on the real hull: small grid, numpy, no GPU
# --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_grid_baseline(ref: BaselineReference, tmp_path_factory: pytest.TempPathFactory) -> tuple[BaselineReference, CandidateMetrics]:
    """The repository hull evaluated for real with the wave term on a small grid, and a baseline
    reference made of that evaluation the way scripts/build_rsi_panel_wave_reference.py makes
    the stored one. Only the 225 lb load, which is the load the gates read."""
    assert ref.panel_wave is not None
    settings = replace(ref.panel_wave, grid_family=SMALL_GRID, grid_name="test20", quadrature=dict(SMALL_QUADRATURE))
    unbuilt = replace(ref, panel_wave=settings)
    m = ev.evaluate_tier0_tier1(
        ref.hull, tmp_path_factory.mktemp("small_base"), unbuilt, panel_backend="numpy", panel_other_loads="skip",
        include_michell=False, skip_tier0_hydro_gz=True,
    )
    assert m.valid, m.error
    rec = m.panel_wave_readings[225]
    built = replace(
        unbuilt,
        kn_225=m.kn_225,
        kn_225_exact=m.kn_225_exact,
        panel_wave=replace(
            settings,
            baseline_panel_rw_N={225: tuple(rec["running"]["value_N"])},
            baseline_level_rw_N={225: tuple(rec["level"]["value_N"])},
            baseline_readings={225: rec},
        ),
    )
    return built, m


def test_real_hull_on_a_small_grid_scores_zero_against_itself(small_grid_baseline) -> None:
    base, m = small_grid_baseline
    assert m.wave_model == "panel_dawson_wave_field_running_test20" and m.wave_backend == "numpy"
    assert m.panel_loads_skipped == (230, 265) and m.kn_230 is None
    run = m.panel_wave_readings[225]["running"]
    assert all(run["pose_converged"]) and list(m.panel_rw_225_N) == run["value_N"]
    assert max(m.friction_debit_N[225]) < 1e-9 and max(abs(x) for x in m.friction_change_N[225]) < 1e-9
    report = evaluate_gates(m, base)
    assert report.objectives["speed_gain_kn"] == 0.0
    for p in POWER_LEVELS_W:
        assert report.margins[f"kn_225_{int(p)}w"] == pytest.approx(0.005)
    assert not [v for v in report.violations if v.gate.startswith("kn_225")]
    for name, val in drag_parts_report(m, base).items():
        if name.startswith(("friction_", "net_drag_")):
            # The baseline's friction in newtons comes from the stored reference, computed on
            # another host: equal to about 1e-11 N (3e-11 N on peecee-wsl), and the net drag
            # carries the debit of that difference.
            assert val == pytest.approx(0.0, abs=1e-9), name
        elif "spread" not in name:
            assert val == 0.0, name


def test_real_candidate_on_a_small_grid_is_scored_on_wave_field_drag_and_friction_debit(
    small_grid_baseline, tmp_path: Path
) -> None:
    """A hull with the keel 6 mm deeper at the bow end: more skin, and it is forward.

    The whole objective path with a real solve: wave term in the running pose, friction debit,
    speed tables, objective and the no-loss speed gates, against the small-grid baseline.
    """
    from rsi.genome import DesignSpace, hull_to_vector, vector_to_hull

    base, base_m = small_grid_baseline
    space = DesignSpace.default()
    vec = hull_to_vector(base.hull, space)
    vec[[spec.name for spec in space.params].index("rocker_bow_end_m")] -= 0.006
    cand = ev.evaluate_tier0_tier1(
        vector_to_hull(vec, base.hull, space), tmp_path, base, panel_backend="numpy", panel_other_loads="skip",
        include_michell=False, skip_tier0_hydro_gz=True,
    )
    assert cand.valid, cand.error
    assert min(cand.friction_change_N[225]) > 0.0, "the formula says more friction"
    assert cand.friction_debit_N[225] == pytest.approx(cand.friction_change_N[225], rel=1e-12), "and all of it is charged"

    report = evaluate_gates(cand, base)
    parts = drag_parts_report(cand, base)
    i55 = int(np.flatnonzero(np.isclose(RESISTANCE_SPEEDS_KN, 5.5))[0])
    wave_55 = cand.panel_wave_readings[225]["running"]["value_N"][i55] - base_m.panel_wave_readings[225]["running"]["value_N"][i55]
    assert parts["wave_running_delta_5.5kn_N"] == pytest.approx(wave_55, abs=1e-12) and abs(wave_55) > 1e-4
    assert parts["wave_level_delta_5.5kn_N"] != pytest.approx(wave_55, abs=1e-6), "the pose changes the difference"
    assert parts["friction_debit_5.5kn_N"] == pytest.approx(cand.friction_debit_N[225][i55])
    assert parts["net_drag_delta_5.5kn_N"] == pytest.approx(wave_55 + cand.friction_debit_N[225][i55], abs=1e-12)

    # The speed table is made of the baseline's friction, the debit and the running wave value.
    u_arr = RESISTANCE_SPEEDS_KN * ps.KN
    charged = np.asarray(base.friction_N[225]) + np.asarray(cand.friction_debit_N[225])
    _, expected = ev._speed_tables_from_waves(charged, np.asarray(cand.panel_rw_225_N), u_arr, 225)
    assert cand.kn_225_exact == pytest.approx(expected, rel=1e-12)
    gains = {int(p): cand.kn_225_exact[int(p)] - base.kn_225_exact[int(p)] for p in POWER_LEVELS_W}
    assert report.objectives["speed_gain_kn"] == pytest.approx(sum(gains[p] for p in (40, 60, 90)) / 3.0, abs=1e-12)
    # Every power keeps its no-loss gate with the 0.005 kn tolerance.
    lost = {f"kn_225_{p}w" for p, g in gains.items() if g < -0.005}
    assert {v.gate for v in report.violations if v.gate.startswith("kn_225")} == lost
    for p, g in gains.items():
        assert report.margins[f"kn_225_{p}w"] == pytest.approx(g + 0.005, abs=1e-12)


# --------------------------------------------------------------------------------------------
# A speed whose running pose did not settle is not measured
# --------------------------------------------------------------------------------------------


def _fake_running(unsettled: set[float]):
    def fake(vertices, faces, speeds_mps, cfg, **kw):
        out = []
        for u in speeds_mps:
            kn = round(u / ps.KN, 2)
            ok = kn not in unsettled
            drag = ps.WaveDrag.from_readings(u, 1.2 * kn, 1.00 * kn, 1.02 * kn, 0.98 * kn) if ok else None
            out.append(
                ev.RunningWave(
                    speed_mps=u, pose_converged=ok, pose_iterations=5 if ok else kw["max_iterations"],
                    h_m=0.09, trim_rad=0.001, sinkage_m=0.005, drag=drag,
                )
            )
        return out

    return fake


def _fake_level(monkeypatch: pytest.MonkeyPatch, unsettled: set[float]) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(ev.ps, "static_pose", lambda *_a, **_k: 0.09)
    monkeypatch.setattr(ev.ps, "pose_triangles", lambda *_a, **_k: np.zeros((1, 3, 3)))
    monkeypatch.setattr(ev.ps, "solve_wave_field", lambda _t, speeds, _c, **_k: SimpleNamespace(speeds=speeds))
    monkeypatch.setattr(
        ev.ps,
        "wave_drag",
        lambda case, **_k: [ps.WaveDrag.from_readings(u, 7.0, 7.0, 7.0, 7.0) for u in case.speeds],  # level: 7 N
    )
    monkeypatch.setattr(ev, "running_wave_drag", _fake_running(unsettled))


def test_an_unsettled_speed_is_not_measured_and_nothing_stands_in_for_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_level(monkeypatch, {7.75})
    u_arr = RESISTANCE_SPEEDS_KN * ps.KN
    detail: dict[str, Any] = {}
    rw, _ = solve_panel_wave_curve(np.zeros((3, 3)), np.zeros((1, 3), dtype=int), 225.0, u_arr, backend="numpy", detail=detail)
    assert math.isnan(rw[-1]) and np.all(np.isfinite(rw[:-1]))
    run = detail["running"]
    assert run["pose_converged"] == [True] * 17 + [False]
    assert run["pose_iterations"][-1] == ev.PANEL_WAVE_POSE_MAX_ITERATIONS
    assert run["value_N"][-1] is None and run["pressure_N"][-1] is None
    assert detail["level"]["value_N"][-1] == 7.0, "the level-pose value exists and is not used in its place"


def test_a_hull_is_rejected_only_when_a_speed_the_table_reads_is_not_measured() -> None:
    u_arr = RESISTANCE_SPEEDS_KN * ps.KN
    rf = np.linspace(10.0, 44.0, len(u_arr))
    rw = np.linspace(0.2, 22.0, len(u_arr))
    _, full = ev._speed_tables_from_waves(rf, rw, u_arr, 225)
    # Which speeds the four powers are read from.
    pwr = (rf + rw) * u_arr
    read = sorted({int(i) for p in POWER_LEVELS_W for i in (np.searchsorted(pwr, p) - 1, np.searchsorted(pwr, p))})
    assert 0 not in read and len(u_arr) - 1 not in read

    # The top speed is not read by any power: the hull is scored as before.
    top = rw.copy()
    top[-1] = math.nan
    assert ev._speed_tables_from_waves(rf, top, u_arr, 225)[1] == full
    # A speed that a power is read from: rejected, naming the speed and the power.
    for i in read:
        gap = rw.copy()
        gap[i] = math.nan
        with pytest.raises(ValueError, match=rf"not measured at {RESISTANCE_SPEEDS_KN[i]:.2f} kn .*speed at \d+ W"):
            ev._speed_tables_from_waves(rf, gap, u_arr, 225)


def test_evaluator_rejects_a_hull_with_an_unmeasured_speed_it_needs(monkeypatch: pytest.MonkeyPatch, ref, tmp_path: Path) -> None:
    _fake_level(monkeypatch, {5.5})
    rf = np.linspace(10.0, 44.0, len(RESISTANCE_SPEEDS_KN))
    seed = CandidateMetrics(
        valid=True, error=None, design_hash="x", hull_json_path=str(tmp_path / "none.json"),
        mesh_resolution=(441, 129), elapsed_s=0.0, skip_resistance=False,
    )
    out = complete_deferred_panel_wave(
        seed, np.zeros((3, 3)), np.zeros((1, 3), dtype=int), {225: rf, 230: rf, 265: rf}, ref,
        panel_backend="numpy", other_loads="skip",
    )
    assert out.valid is False and out.rejected_stage == "panel_solve"
    assert "not measured at 5.50 kn" in (out.error or "") and "running pose did not settle" in (out.error or "")
    assert out.kn_225_exact is None and out.panel_rw_225_N is None


# --------------------------------------------------------------------------------------------
# Entry hollow: read where it is deepest
# --------------------------------------------------------------------------------------------


def _dented_side(dent_height_m: float, dent_mm: float = 1.0) -> trimesh.Trimesh:
    """One side of a convex forebody with a smooth dent 4 mm high centred at ``dent_height_m``."""
    x = np.arange(0.0, 2.8001, 0.004)
    z = np.arange(0.040, 0.1101, 0.0005)
    xx, zz = np.meshgrid(x, z, indexing="ij")
    # Nearly straight and slightly convex along x, so the taut string lies on the undented line.
    yy = (0.05 + 0.05 * xx - 0.002 * xx * xx) * (1.0 + zz)
    yy -= 1e-3 * dent_mm * np.exp(-(((xx - 0.50) / 0.08) ** 2)) * np.exp(-(((zz - dent_height_m) / 0.002) ** 2))
    n_x, n_z = xx.shape
    idx = np.arange(n_x * n_z).reshape(n_x, n_z)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return trimesh.Trimesh(vertices=np.stack([xx, yy, zz], axis=-1).reshape(-1, 3), faces=faces, process=False)


def test_hollow_between_the_old_waterlines_is_found() -> None:
    from inspect_fairness import cut_line, deepest_entry_hollow, entry_band_mesh, entry_hollow_heights, entry_readings

    mesh = _dented_side(0.055)
    x = np.arange(0.001, 1.4, 0.002)

    def depth_at(z: float) -> tuple[float, float]:
        return entry_readings(x, cut_line(mesh, x, [0, 1], z), 0.002)[:2]

    six = max(depth_at(z)[0] for z in ENTRY_HEIGHTS_M)
    ladder = entry_hollow_heights(*ENTRY_HOLLOW_BAND_M)
    assert ladder[0] == 0.050 and ladder[-1] == 0.1016 and 0.054 in ladder and 0.056 in ladder and 0.055 not in ladder
    depth, height, aft = deepest_entry_hollow(depth_at, ladder)
    assert six < 0.05, "the six waterlines 10 mm apart read almost nothing of a 1 mm dent at 55 mm"
    assert depth == pytest.approx(1.0, abs=0.08) and height == pytest.approx(0.055) and aft == pytest.approx(0.50, abs=0.02)
    # Without the 1 mm step either side of the deepest rung the ladder alone reads less.
    assert deepest_entry_hollow(depth_at, ladder, refine=0.0)[0] < depth
    # A dent anywhere in the band is found, within 1 mm of its height. This dent is 4 mm high
    # (narrower than one facet of the hull shells), and at worst it lies 0.5 mm from the nearest
    # waterline read, which then shows 94 % of it; the string and the facets take a little more.
    for at in (0.0507, 0.0633, 0.0871, 0.0995):
        found = deepest_entry_hollow(lambda z, m=_dented_side(at): entry_readings(x, cut_line(m, x, [0, 1], z), 0.002)[:2], ladder)
        assert found[0] > 0.85 and abs(found[1] - at) <= 0.001, (at, found)
    # The band of faces gives the same cut as the whole mesh.
    band = entry_band_mesh(mesh, 1.402, ENTRY_HOLLOW_BAND_M[0] - 1e-6, ENTRY_HOLLOW_BAND_M[1] + 1e-6)
    assert len(band.faces) < len(mesh.faces)
    for z in (0.050, 0.055, 0.1016):
        assert np.array_equal(cut_line(band, x, [0, 1], z), cut_line(mesh, x, [0, 1], z), equal_nan=True)


def test_baseline_hollow_is_read_at_its_deepest_and_passes(ref: BaselineReference, tmp_path: Path) -> None:
    """v0.2.6 reads 0.10 mm on the six waterlines and 0.31 mm at its deepest, at 54 mm.

    (v0.2.5: 0.13 mm and 0.35 mm at 55 mm, 0.341 m aft, pinch 0.1548 deg.)
    """
    partial, _ = prepare_tier0_tier1_cpu(ref.hull, tmp_path, ref, skip_resistance=True, skip_tier0_hydro_gz=True)
    assert partial.valid, partial.error
    assert partial.entry_hollow_depth_mm == pytest.approx(0.314, abs=0.002)
    assert partial.entry_hollow_height_m == pytest.approx(0.054) and partial.entry_hollow_aft_m == pytest.approx(0.331, abs=0.004)
    assert partial.entry_pinch_max_deg == pytest.approx(0.1589, abs=5e-4), "the pinch reading is unchanged"
    assert partial.entry_hollow_depth_mm < ref.fairness.entry_hollow_depth_max_mm == 0.75
    report = evaluate_gates(partial, ref)
    assert report.margins["entry_hollow_depth_mm"] == pytest.approx(0.75 - partial.entry_hollow_depth_mm)
    assert "entry_hollow_depth_mm" not in {v.gate for v in report.violations}


# --------------------------------------------------------------------------------------------
# Free-surface CFD is reported and fails nothing
# --------------------------------------------------------------------------------------------


def _bad_paired_cfd() -> CfdMetrics:
    """A paired result that gates versions 14 to 16 failed four ways: +1.0 N at 5.5 kn, still
    moving, a branch change at 6.2 kn, and no record of the solver that built its reference."""
    return CfdMetrics(
        valid=True, error=None, dry_run=False, elapsed_s=1.0, bashrc="", bashrc_exists=True, staging_dir="",
        mode="paired_warm_start",
        mesh_info={"baseline_drift_N": {"5.5kn": 0.02, "6.2kn": 0.9}},
        speeds={
            "5.5kn": {"drag_delta_N": 1.0, "drag_delta_drift_N": 0.4, "branch_change": False},
            "6.2kn": {"drag_delta_N": -0.6, "drag_delta_drift_N": 0.0, "branch_change": True},
        },
    )


def test_gates_report_a_cfd_result_and_do_not_fail_on_it(ref: BaselineReference, tmp_path: Path) -> None:
    partial, _ = prepare_tier0_tier1_cpu(ref.hull, tmp_path, ref, skip_resistance=True, skip_tier0_hydro_gz=True)
    without = evaluate_gates(partial, ref)
    report = evaluate_gates(partial, ref, cfd=_bad_paired_cfd())
    assert report.passed == without.passed
    assert [v.to_dict() for v in report.violations] == [v.to_dict() for v in without.violations]
    assert report.margins == without.margins, "no CFD margin among the gate margins"
    assert [v.gate for v in report.cfd_findings] == [
        "cfd_reference_solver", "cfd_drag_delta_5.5kn", "cfd_settled_5.5kn", "cfd_no_measurement_6.2kn",
    ]
    assert report.cfd_margins["cfd_drag_delta_5.5kn"] == pytest.approx(0.25 - 1.0)
    assert not [k for k in report.margins if k.startswith("cfd_")]
    assert report.reported["cfd_reference_interfoam_sha256"] is None, "the solver identity is still shown"
    assert [f["gate"] for f in report.to_dict()["cfd_findings"]] == [v.gate for v in report.cfd_findings]
    assert without.cfd_findings == () and without.cfd_margins == {}

    broken = replace(_bad_paired_cfd(), valid=False, error="interFoam crashed")
    assert evaluate_gates(partial, ref, cfd=broken).passed == without.passed
    cold = replace(_bad_paired_cfd(), mode="cold_start", speeds={"5.5kn": {"drag_total_N": 99.0}})
    cold_report = evaluate_gates(partial, ref, cfd=cold)
    assert cold_report.passed == without.passed
    assert {v.gate for v in cold_report.cfd_findings} == {"cfd_drag_5.5kn", "cfd_missing_6.2kn"}


# --------------------------------------------------------------------------------------------
# Campaign provenance records the wave term
# --------------------------------------------------------------------------------------------


def test_campaign_provenance_records_the_wave_term(ref: BaselineReference) -> None:
    """The settings a campaign is scored with, as rsi.loop writes them into its state.

    The GPU test test_rsi_panel_wave_tier1.py::test_gates_v10_provenance_and_multiworker_panel_campaign
    reads the same fields from a real campaign.
    """
    from rsi.genome import DesignSpace
    from rsi.loop import _collect_provenance

    prov = _collect_provenance(REPO_ROOT, DesignSpace.default(), ref, seed=1)
    assert prov["gates_version"] == "18"
    assert prov["panel_grid_family"] == [[60, 36, 8]] and prov["panel_grid_name"] == "wf60"
    assert (prov["panel_precision"], prov["panel_linearisation"], prov["panel_lowpass"]) == ("single", "dawson", ps.LOWPASS_RATE)
    assert (prov["panel_wave_reading"], prov["panel_wave_pose"]) == ("wave_field", "running")
