"""Gates version 18: the search's wave term, made faster without changing what it measures.

- rsi.evaluator.running_wave_drag goes through rsi.panel_batch and gives the bits of the
  per-speed solver calls of gates version 17.
- The search's ten speeds (SEARCH_WAVE_SPEEDS_KN) give the speed tables of all eighteen to the
  last bit; a power outside the curve is "not measured", never extrapolated.
- Pose guides from the baseline: a guided hull agrees with the unguided one within the pose
  tolerance; the guides of a campaign are rebuilt when anything that made them changes.
- Verification and promotion use the full, unguided wave term only.

Small grids and numpy throughout; tests/test_panel_batch_gpu.py and
tests/test_rsi_panel_wave_tier1.py cover the production grid on a GPU.
"""

from __future__ import annotations

from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rsi import panel_batch as pb
from rsi import panel_solver as ps
from rsi.baseline import BaselineReference, load_baseline_reference
import rsi.evaluator as ev
from rsi.evaluator import (
    POWER_LEVELS_W,
    RESISTANCE_SPEEDS_KN,
    SEARCH_WAVE_SPEEDS_KN,
    CandidateMetrics,
    complete_deferred_panel_wave,
    wave_term_not_full,
)
from rsi.gates import GATES_VERSION, evaluate_gates

REPO_ROOT = Path(__file__).resolve().parents[1]
SMALL_GRID = ((20, 12, 4),)
SMALL_QUADRATURE = {"ff_ny": 24, "ff_nz": 10, "close_ny": 24, "close_nz": 10, "pair_budget": 60_000}


def test_gates_version_is_18_and_the_search_speeds_are_entries_of_the_full_curve() -> None:
    assert GATES_VERSION == "18"
    assert [float(v) for v in SEARCH_WAVE_SPEEDS_KN] == [4.25 + 0.25 * k for k in range(10)]
    idx = ev._speed_indices(SEARCH_WAVE_SPEEDS_KN)
    assert np.array_equal(RESISTANCE_SPEEDS_KN[idx], SEARCH_WAVE_SPEEDS_KN)
    with pytest.raises(ValueError, match="not one of RESISTANCE_SPEEDS_KN"):
        ev._speed_indices([4.3, 4.5])
    with pytest.raises(ValueError, match="rising"):
        ev._speed_indices([4.5, 4.25])


@pytest.fixture(scope="module")
def ref() -> BaselineReference:
    out = load_baseline_reference(REPO_ROOT)
    assert out.panel_wave is not None and out.friction_N is not None
    return out


# --------------------------------------------------------------------------------------------
# (a) the evaluator's running pose is the batched path, with the bits of the per-speed calls
# --------------------------------------------------------------------------------------------

WIGLEY_CFG = ps.PanelConfig(
    nx_hull=16, ny_fs=10, nz_hull=4, wave_field=True, lowpass=ps.LOWPASS_RATE, precision="single", ff_ny=16, ff_nz=8
)
WIGLEY_SPEEDS = [float(x) for x in np.array([0.28, 0.32, 0.36]) * math.sqrt(ps.G)]


def _wigley() -> tuple[np.ndarray, np.ndarray, float]:
    v, f = ps.wigley_mesh(nx=96, nz=28, freeboard_ratio=0.05)
    return v, f, float(ps.hydrostatics(ps.pose_triangles(v, f, 0.0))["vol"])


@pytest.mark.parametrize("max_iterations", [30, 2])
def test_evaluator_running_wave_drag_gives_the_bits_of_the_gates_17_calls(max_iterations: int) -> None:
    """What rsi.evaluator.running_wave_drag did up to gates version 17, speed by speed, against
    what it does now. With two iterations no speed settles: none is measured, as before."""
    v, f, volume = _wigley()
    kw = dict(volume_m3=volume, vcg_m=0.0, rho=1000.0, max_iterations=max_iterations, close_ny=16, close_nz=8)
    stats: dict[str, Any] = {}
    got = ev.running_wave_drag(v, f, WIGLEY_SPEEDS, WIGLEY_CFG, stats=stats, **kw)
    solves = 0
    for u, row in zip(WIGLEY_SPEEDS, got, strict=True):
        free = ps.solve_free(v, f, u, WIGLEY_CFG, volume_m3=volume, vcg_m=0.0, rho=1000.0, max_iterations=max_iterations)
        solves += int(free.pose_iterations)
        assert row.speed_mps == u
        assert (row.pose_converged, row.pose_iterations) == (bool(free.pose_converged), int(free.pose_iterations))
        assert (row.h_m, row.trim_rad, row.sinkage_m) == (free.h_m, free.trim_rad, free.sinkage_m)
        if not free.pose_converged:
            assert row.drag is None
            continue
        case = ps.solve_wave_field(
            ps.pose_triangles(v, f, free.h_m, free.trim_rad), [u], WIGLEY_CFG, rho=1000.0, h=free.h_m, trim=free.trim_rad
        )
        assert row.drag is not None and asdict(row.drag) == asdict(ps.wave_drag(case, close_ny=16, close_nz=8)[0])
    assert max_iterations == 30 or not any(r.pose_converged for r in got)
    assert stats == {"flow_solves": solves}


# --------------------------------------------------------------------------------------------
# (b) ten speeds: the same tables as eighteen; outside the curve is not measured
# --------------------------------------------------------------------------------------------


def _curve(kn: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A smooth friction and wave curve whose power reaches 40 W near 4.5 kn and 120 W near 6.2 kn."""
    rf = 1.1 * kn**1.8
    rw = 0.0012 * kn**5.2
    return rf, rw, kn * ps.KN


def test_a_power_outside_the_curve_is_not_measured_and_not_extrapolated() -> None:
    kn = np.asarray(SEARCH_WAVE_SPEEDS_KN, dtype=float)
    rf, rw, u = _curve(kn)
    power = (rf + rw) * u
    assert 37.0 < power[0] < 40.0 and 170.0 < power[-1] < 180.0
    _, exact = ev._speed_tables_from_waves(rf, rw, u, 225, kn)
    assert 4.25 < exact[40] < exact[120] < 6.5
    # 40 % less drag: 120 W now lies beyond 6.5 kn
    with pytest.raises(ValueError, match=r"not measured at 225 lb: the speed at 120 W lies above 6\.50 kn"):
        ev._speed_tables_from_waves(0.6 * rf, 0.6 * rw, u, 225, kn)
    # 20 % more drag: 40 W lies below 4.25 kn
    with pytest.raises(ValueError, match=r"not measured at 265 lb: the speed at 40 W lies below 4\.25 kn"):
        ev._speed_tables_from_waves(1.2 * rf, 1.2 * rw, u, 265, kn)
    # a power exactly at the end of the curve is measured, and read there
    at_40 = rw.copy()
    at_40[0] = 40.0 / u[0] - rf[0]
    _, ex = ev._speed_tables_from_waves(rf, at_40, u, 225, kn)
    assert ex[40] == pytest.approx(4.25, abs=1e-9)


def test_an_unsettled_end_speed_is_named_before_the_range() -> None:
    kn = np.asarray(SEARCH_WAVE_SPEEDS_KN, dtype=float)
    rf, rw, u = _curve(kn)
    rf, rw = 0.7 * rf, 0.7 * rw  # 120 W between 6.25 and 6.5 kn
    power = (rf + rw) * u
    assert power[-2] < 120.0 < power[-1]
    rw[-1] = math.nan  # 6.5 kn did not settle
    with pytest.raises(ValueError, match=r"not measured at 6\.50 kn at 225 lb .* speed at 120 W"):
        ev._speed_tables_from_waves(rf, rw, u, 225, kn)


def test_eighteen_and_ten_speeds_give_the_same_tables_from_the_same_curve() -> None:
    rf, rw, u = _curve(np.asarray(RESISTANCE_SPEEDS_KN, dtype=float))
    idx = ev._speed_indices(SEARCH_WAVE_SPEEDS_KN)
    full = ev._speed_tables_from_waves(rf, rw, u, 225)
    ten = ev._speed_tables_from_waves(rf[idx], rw[idx], u[idx], 225, SEARCH_WAVE_SPEEDS_KN)
    assert full == ten  # the bits: the interpolation reads the same two speeds


def _small(ref: BaselineReference) -> BaselineReference:
    assert ref.panel_wave is not None
    pw = replace(ref.panel_wave, grid_family=SMALL_GRID, grid_name="test20", quadrature=dict(SMALL_QUADRATURE))
    return replace(ref, panel_wave=pw)


@pytest.fixture(scope="module")
def prepared_hulls(ref: BaselineReference, tmp_path_factory: pytest.TempPathFactory) -> list[tuple[np.ndarray, np.ndarray, dict]]:
    """The repository hull as the evaluator meshes it, and two like hulls: 2 % more beam, and 1 %
    less length; each with the repository hull's friction curve (what is compared is the speed set)."""
    partial, state = ev.prepare_tier0_tier1_cpu(
        ref.hull, tmp_path_factory.mktemp("v18_prep"), ref, defer_panel_wave=True, include_michell=False,
        skip_tier0_hydro_gz=True,
    )
    assert partial.valid and state is not None, partial.error
    V, F, rf = state
    return [(V, F, rf), (V * np.array([1.0, 1.02, 1.0]), F, rf), (V * np.array([0.99, 1.0, 1.0]), F, rf)]


def _seed(tmp_path: Path) -> CandidateMetrics:
    return CandidateMetrics(
        valid=True, error=None, design_hash="v18", hull_json_path=str(tmp_path / "none.json"),
        mesh_resolution=(441, 129), elapsed_s=0.0, skip_resistance=False,
    )


def test_ten_search_speeds_give_the_objective_of_eighteen_on_three_hulls(ref, prepared_hulls, tmp_path: Path) -> None:
    base = _small(ref)
    for V, F, rf in prepared_hulls:
        full = complete_deferred_panel_wave(_seed(tmp_path), V, F, rf, base, panel_backend="numpy", other_loads="skip")
        ten = complete_deferred_panel_wave(
            _seed(tmp_path), V, F, rf, base, panel_backend="numpy", other_loads="skip", wave_speeds_kn=SEARCH_WAVE_SPEEDS_KN
        )
        assert full.valid and ten.valid, (full.error, ten.error)
        assert ten.kn_225_exact == full.kn_225_exact and ten.kn_225 == full.kn_225
        rec_full, rec_ten = full.panel_wave_readings[225], ten.panel_wave_readings[225]
        assert len(rec_ten["speeds_kn"]) == 10 and len(rec_full["speeds_kn"]) == 18
        idx = ev._speed_indices(SEARCH_WAVE_SPEEDS_KN)
        for key in ("value_N", "pressure_N", "pose_iterations", "trim_deg"):
            assert rec_ten["running"][key] == [rec_full["running"][key][i] for i in idx], key
        assert list(ten.panel_rw_225_N) == [full.panel_rw_225_N[i] for i in idx]
        assert evaluate_gates(ten, base).objectives == evaluate_gates(full, base).objectives
        # how each curve was made is on record, and only the full one is the verification's
        assert (rec_ten["guided"], rec_ten["reuse_lu"]) == (False, False)
        assert wave_term_not_full(full) is None
        assert "search's speeds (4.25 to 6.50 kn, 10 speeds)" in (wave_term_not_full(ten) or "")


# --------------------------------------------------------------------------------------------
# (c) pose guides: within the tolerance of the unguided result; cached under a key
# --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_guides(ref: BaselineReference, tmp_path_factory: pytest.TempPathFactory) -> ev.PoseGuides:
    return ev.build_pose_guides(_small(ref), tmp_path_factory.mktemp("v18_guide"), (225,), SEARCH_WAVE_SPEEDS_KN, backend="numpy")


def test_pose_guides_of_the_baseline(small_guides: ev.PoseGuides, ref: BaselineReference) -> None:
    assert sorted(small_guides.by_load) == [225] and small_guides.backend == "numpy"
    guides = small_guides.by_load[225]
    assert [round(g.speed_mps / ps.KN, 9) for g in guides] == [float(v) for v in SEARCH_WAVE_SPEEDS_KN]
    assert all(g.jacobian is not None and g.sinkage_m > 0.0 for g in guides)
    assert small_guides.key == ev.pose_guide_key(_small(ref), (225,), SEARCH_WAVE_SPEEDS_KN)
    assert ev.PoseGuides.from_dict(json.loads(json.dumps(small_guides.to_dict()))) == small_guides
    with pytest.raises(ValueError, match="no pose guide for 265 lb"):
        small_guides.for_load(265, SEARCH_WAVE_SPEEDS_KN)
    with pytest.raises(ValueError, match="no pose guide for 7.00 kn"):
        small_guides.for_load(225, [7.0])


def test_a_guided_hull_agrees_with_the_unguided_one_within_the_pose_tolerance(
    ref, prepared_hulls, small_guides, tmp_path: Path
) -> None:
    """Gates version 18 states: wave drag within 1.3e-3 N and the objective within 4.5e-6 kn on
    57 searched hulls at the production grid. On this small grid the same bounds hold."""
    base = _small(ref)
    for V, F, rf in prepared_hulls[1:]:
        kw = dict(panel_backend="numpy", other_loads="skip", wave_speeds_kn=SEARCH_WAVE_SPEEDS_KN)
        cold = complete_deferred_panel_wave(_seed(tmp_path), V, F, rf, base, **kw)
        warm = complete_deferred_panel_wave(_seed(tmp_path), V, F, rf, base, pose_guides=small_guides, **kw)
        assert cold.valid and warm.valid, (cold.error, warm.error)
        rc, rw = cold.panel_wave_readings[225], warm.panel_wave_readings[225]
        assert rw["guided"] is True and rc["guided"] is False
        assert rw["flow_solves"] < rc["flow_solves"]
        assert all(rw["running"]["pose_converged"])
        diff = np.abs(np.asarray(rw["running"]["value_N"]) - np.asarray(rc["running"]["value_N"]))
        assert float(diff.max()) <= 1.3e-3
        obj_c = evaluate_gates(cold, base).objectives["speed_gain_kn"]
        obj_w = evaluate_gates(warm, base).objectives["speed_gain_kn"]
        assert abs(obj_w - obj_c) <= 4.5e-6
        # Each speed at power, including 120 W outside the objective: within 2 % of the no-loss
        # gates' tolerance (KN_TOL_KN, 0.005 kn). Measured on this grid: up to 1.4e-5 kn at 120 W.
        for p in POWER_LEVELS_W:
            assert abs(warm.kn_225_exact[int(p)] - cold.kn_225_exact[int(p)]) <= 1e-4
        assert "pose guide" in (wave_term_not_full(warm) or "")


def test_the_guide_file_is_kept_and_rebuilt_when_its_key_changes(
    ref: BaselineReference, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    built: list[tuple[int, ...]] = []

    def fake_build(baseline, work_dir, loads, speeds_kn, **_kw):
        built.append(tuple(loads))
        guides = {
            int(lb): tuple(pb.PoseGuide(float(kn) * ps.KN, 0.004, 0.001, ((0.1, 0.0), (0.0, 0.1))) for kn in speeds_kn)
            for lb in loads
        }
        return ev.PoseGuides(key=ev.pose_guide_key(baseline, loads, speeds_kn), by_load=guides, backend="fake")

    monkeypatch.setattr(ev, "build_pose_guides", fake_build)
    path = tmp_path / "pose_guides.json"
    args = (ref, tmp_path / "w", (225,), SEARCH_WAVE_SPEEDS_KN)
    first, status = ev.load_or_build_pose_guides(path, *args)
    assert status == "built: no guide file" and path.is_file() and len(built) == 1
    again, status = ev.load_or_build_pose_guides(path, *args)
    assert status == "loaded" and again == first and len(built) == 1
    # another load set, another speed set, another baseline hull, another solver file
    _, status = ev.load_or_build_pose_guides(path, ref, tmp_path / "w", (225, 230), SEARCH_WAVE_SPEEDS_KN)
    assert status == "rebuilt: loads changed" and len(built) == 2
    _, status = ev.load_or_build_pose_guides(path, ref, tmp_path / "w", (225, 230), SEARCH_WAVE_SPEEDS_KN[:-1])
    assert status == "rebuilt: speeds_kn changed"
    other = replace(ref, design_hash="other")
    _, status = ev.load_or_build_pose_guides(path, other, tmp_path / "w", (225, 230), SEARCH_WAVE_SPEEDS_KN[:-1])
    assert status == "rebuilt: baseline_design_hash changed"
    real_sha = ev._file_sha256
    monkeypatch.setattr(ev, "_file_sha256", lambda p: "0" * 64 if Path(p).name == "panel_batch.py" else real_sha(p))
    _, status = ev.load_or_build_pose_guides(path, other, tmp_path / "w", (225, 230), SEARCH_WAVE_SPEEDS_KN[:-1])
    assert status == "rebuilt: panel_batch_sha256 changed"
    _, status = ev.load_or_build_pose_guides(path, other, tmp_path / "w", (225, 230), SEARCH_WAVE_SPEEDS_KN[:-1])
    assert status == "loaded" and len(built) == 5
    path.write_text("{not json", encoding="utf-8")
    _, status = ev.load_or_build_pose_guides(path, other, tmp_path / "w", (225, 230), SEARCH_WAVE_SPEEDS_KN[:-1])
    assert status.startswith("rebuilt: the guide file could not be read") and len(built) == 6


# --------------------------------------------------------------------------------------------
# (f) the search guides; verification and promotion do not
# --------------------------------------------------------------------------------------------


def _record_wave_calls(monkeypatch: pytest.MonkeyPatch, ref: BaselineReference) -> list[dict[str, Any]]:
    """Stand in for the wave term with the baseline's own curve at the speeds asked for, and
    record how each call was made. The guides are faked: nothing is solved."""
    assert ref.panel_wave is not None
    calls: list[dict[str, Any]] = []

    def fake_curve(_v, _f, load_lb, u_arr, *, detail=None, guide=None, reuse_lu=False, **_kw):
        kn = np.asarray(u_arr, dtype=float) / ps.KN
        idx = ev._speed_indices(kn)
        calls.append({"load": int(load_lb), "speeds": len(kn), "guided": guide is not None})
        stored = ref.panel_wave.baseline_readings[int(load_lb)]
        if detail is not None:
            detail.update(
                speeds_kn=[float(x) for x in kn], backend="fake", guided=guide is not None, reuse_lu=bool(reuse_lu),
                running={k: [v[i] for i in idx] for k, v in stored["running"].items()},
                level={k: [v[i] for i in idx] for k, v in stored["level"].items()},
            )
        return np.asarray(ref.panel_wave.baseline_panel_rw_N[int(load_lb)], dtype=float)[idx], {"fake"}

    def fake_build(baseline, work_dir, loads, speeds_kn, **_kw):
        guides = {int(lb): tuple(pb.PoseGuide(float(kn) * ps.KN, 0.004, 0.001) for kn in speeds_kn) for lb in loads}
        return ev.PoseGuides(key=ev.pose_guide_key(baseline, loads, speeds_kn), by_load=guides, backend="fake")

    monkeypatch.setattr(ev, "solve_panel_wave_curve", fake_curve)
    monkeypatch.setattr(ev, "build_pose_guides", fake_build)
    return calls


def _near_proposals(monkeypatch: pytest.MonkeyPatch, ref: BaselineReference) -> None:
    """Every iteration proposes two candidates 0.01 and 0.02 mm wider than the baseline: both pass
    the gates that come before the wave term and reach it."""
    import rsi.loop as loop
    from rsi.genome import DesignSpace, hull_to_vector

    space = DesignSpace.default()
    base_vec = list(hull_to_vector(ref.hull, space))
    i_beam = [p.name for p in space.params].index("target_beam_m")

    def near(k: int) -> list[float]:
        vec = list(base_vec)
        vec[i_beam] += k * 1.0e-5
        return vec

    monkeypatch.setattr(loop, "_propose_candidate_vectors", lambda *_a, **_kw: [(near(1), "test"), (near(2), "test")])


def test_the_campaign_guides_its_candidates_and_not_its_baseline(
    ref: BaselineReference, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from rsi.loop import CampaignConfig, run_campaign

    _near_proposals(monkeypatch, ref)
    calls = _record_wave_calls(monkeypatch, ref)
    work = tmp_path / "camp"
    res = run_campaign(
        CampaignConfig(iterations=1, population=2, workers=1, seed=5, work_dir=work, pre_screen=False, search_loads="gated"),
        repo_root=REPO_ROOT,
    )
    assert res.status == "completed"
    # the baseline gets every load, unguided; the candidates the gated load, guided
    base_calls, cand_calls = calls[:3], calls[3:]
    assert base_calls == [{"load": lb, "speeds": 10, "guided": False} for lb in (225, 230, 265)]
    assert cand_calls == [{"load": 225, "speeds": 10, "guided": True}] * 2
    stored = json.loads((work / "pose_guides.json").read_text())
    assert stored["key"]["loads"] == [225] and stored["key"]["speeds_kn"] == [float(v) for v in SEARCH_WAVE_SPEEDS_KN]
    prov = res.provenance
    assert prov["wave_speeds_kn"] == [float(v) for v in SEARCH_WAVE_SPEEDS_KN]
    assert (prov["wave_guide"], prov["reuse_lu"]) == (True, True)
    rows = [json.loads(ln) for ln in (work / "ledger.jsonl").read_text().splitlines() if ln.strip()]
    base_row = next(r for r in rows if r["candidate_id"] == "baseline")
    # The baseline's stored speed table was computed on another host: the same stored curve and
    # friction give it to the bit on peecee-wsl and 2.1e-12 kn away on proximal (both at 10 and at
    # 18 speeds, which agree to the bit there), as the friction parts do in test_rsi_objective_v17.
    assert base_row["gate_report"]["objectives"]["speed_gain_kn"] == pytest.approx(0.0, abs=1e-9)

    # --no-wave-guide: nothing is guided
    calls.clear()
    assert not calls
    run_campaign(
        CampaignConfig(
            iterations=1, population=2, workers=1, seed=5, work_dir=tmp_path / "cold", pre_screen=False,
            search_loads="gated", wave_guide=False,
        ),
        repo_root=REPO_ROOT,
    )
    assert len(calls) == 5 and not any(c["guided"] for c in calls)
    assert not (tmp_path / "cold" / "pose_guides.json").exists()


def test_the_stages_of_a_deep_search_share_one_guide_file(
    ref: BaselineReference, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from rsi.loop import CampaignConfig, run_campaign
    from wave_gpu import fake_pose_guides

    _near_proposals(monkeypatch, ref)
    calls = _record_wave_calls(monkeypatch, ref)
    asked = fake_pose_guides(monkeypatch)
    shared = tmp_path / "pose_guides.json"
    for k in (1, 2):
        run_campaign(
            CampaignConfig(
                iterations=1, population=1, workers=1, seed=k, work_dir=tmp_path / f"stage{k}", pre_screen=False,
                search_loads="gated", pose_guides_path=shared,
            ),
            repo_root=REPO_ROOT,
        )
    assert asked == [(225,)], "made once, read by the second stage"
    assert shared.is_file() and not (tmp_path / "stage1" / "pose_guides.json").exists()
    assert any(c["guided"] for c in calls)


def test_a_load_the_guides_do_not_hold_is_solved_unguided(
    ref: BaselineReference, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A campaign that searches the gated load has guides for 225 lb only; its seed hull still gets
    every load (rsi.loop), and the other loads are solved without a guide instead of failing."""
    calls = _record_wave_calls(monkeypatch, ref)
    partial, (V, F, rf) = ev.prepare_tier0_tier1_cpu(
        ref.hull, tmp_path / "prep", ref, defer_panel_wave=True, include_michell=False, skip_tier0_hydro_gz=True
    )
    guides = ev.build_pose_guides(ref, tmp_path, (225,), SEARCH_WAVE_SPEEDS_KN)
    m = complete_deferred_panel_wave(partial, V, F, rf, ref, wave_speeds_kn=SEARCH_WAVE_SPEEDS_KN, pose_guides=guides)
    assert m.valid, m.error
    assert calls == [
        {"load": 225, "speeds": 10, "guided": True},
        {"load": 230, "speeds": 10, "guided": False},
        {"load": 265, "speeds": 10, "guided": False},
    ]


def _guided_metrics(ref: BaselineReference, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CandidateMetrics:
    _record_wave_calls(monkeypatch, ref)
    partial, (V, F, rf) = ev.prepare_tier0_tier1_cpu(
        ref.hull, tmp_path / "prep", ref, defer_panel_wave=True, include_michell=False, skip_tier0_hydro_gz=True
    )
    guides = ev.build_pose_guides(ref, tmp_path, (225, 230, 265), SEARCH_WAVE_SPEEDS_KN)
    m = complete_deferred_panel_wave(partial, V, F, rf, ref, wave_speeds_kn=SEARCH_WAVE_SPEEDS_KN, pose_guides=guides)
    assert m.valid, m.error
    assert "pose guide" in (wave_term_not_full(m) or "")
    return m


def test_verification_computes_a_guided_ledger_row_again_unguided(
    ref: BaselineReference, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import rsi.finalists as fin

    guided = _guided_metrics(ref, tmp_path, monkeypatch)
    entry = {"candidate_id": "c1", "metrics": guided.to_dict()}
    assert "pose guide" in (fin.ledger_metrics_search_wave(entry) or "")
    assert fin.ledger_metrics_search_wave({"metrics": None}) is None
    seen: list[dict[str, Any]] = []

    def fake_eval(hull, work, baseline, **kwargs):
        seen.append(kwargs)
        return replace(guided, panel_wave_readings={225: {**guided.panel_wave_readings[225], "guided": False}})

    import rsi.evaluator

    monkeypatch.setattr(rsi.evaluator, "evaluate_tier0_tier1", fake_eval)
    hull_path = tmp_path / "c1.hull.json"
    hull_path.write_text(ref.hull.model_dump_json())
    fin._default_gate_fn(
        {"metrics": guided.to_dict(), "hull_path": str(hull_path), "tier01_work_dir": str(tmp_path / "t1")}, ref, None
    )
    assert seen == [{}], "evaluated again with the defaults: every speed, no guide"


def test_promotion_computes_a_guided_hull_again_unguided(
    ref: BaselineReference, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import rsi.promote as promote

    guided = _guided_metrics(ref, tmp_path, monkeypatch)
    seen: list[dict[str, Any]] = []

    def fake_eval(hull, work, baseline, **kwargs):
        seen.append(kwargs)
        return replace(guided, panel_wave_readings=None)

    monkeypatch.setattr(promote, "evaluate_tier0_tier1", fake_eval)
    promote.compare_candidate(ref.hull, ref, tmp_path / "cmp", tier2=False, metrics=guided)
    assert len(seen) == 1 and set(seen[0]) <= {"skip_resistance", "mesh_resolution"}
