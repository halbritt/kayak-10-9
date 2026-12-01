"""Which loads get a panel-wave curve: the search may leave out the loads that no gate reads.

rsi.evaluator.complete_deferred_panel_wave(other_loads=...): "solve" (default) solves every load;
"if_gates_pass" solves the gated load first, evaluates the Tier 0/1 gates on it, and solves the
other loads (230, 265 lb) only when they pass; "skip" solves only the gated load. Only candidate
evaluation in rsi.loop.run_campaign asks for anything but "solve": "if_gates_pass" under
CampaignConfig.search_loads="all" (default) and "skip" under "gated".
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rsi.baseline import BaselineReference, load_baseline_reference
import rsi.evaluator as ev_mod
from rsi.evaluator import (
    SPEED_LOADS_LB,
    CandidateMetrics,
    complete_deferred_panel_wave,
    evaluate_tier0_tier1,
    prepare_tier0_tier1_cpu,
)
from rsi.gates import GATED_LOADS_LB, L_OA_MAX_M, GateRelaxation, evaluate_gates
import rsi.loop as loop
from rsi.loop import CampaignConfig, _metrics_from_dict, run_campaign
from wave_gpu import fake_pose_guides, stored_curve_at

REPO_ROOT = Path(__file__).resolve().parents[1]
OTHER_LOADS = tuple(lb for lb in SPEED_LOADS_LB if lb not in GATED_LOADS_LB)
TIMING_FIELDS = ("elapsed_s", "stage_seconds")


@pytest.fixture(scope="module")
def ref() -> BaselineReference:
    out = load_baseline_reference(REPO_ROOT)
    assert out.panel_wave is not None
    return out


@pytest.fixture(scope="module")
def prepared(ref: BaselineReference, tmp_path_factory: pytest.TempPathFactory) -> tuple[CandidateMetrics, Any]:
    """The baseline hull's real CPU stage, with the panel solve left to do."""
    partial, state = prepare_tier0_tier1_cpu(
        ref.hull,
        tmp_path_factory.mktemp("prep"),
        ref,
        defer_panel_wave=True,
        include_michell=False,
        skip_tier0_hydro_gz=True,
    )
    assert partial.valid and state is not None
    return partial, state


class FakeSolver:
    """Stands in for solve_panel_wave_curve: the baseline's own wave curve of each load, times
    ``scale[load]``; raises the solver's refusal for a load in ``refuse``."""

    def __init__(
        self,
        ref: BaselineReference,
        *,
        scale: dict[int, float] | None = None,
        refuse: tuple[int, ...] = (),
    ) -> None:
        self.ref = ref
        self.scale = scale or {}
        self.refuse = refuse
        self.loads: list[int] = []

    def __call__(self, V: Any, F: Any, load_lb: float, u_arr: Any, **_kw: Any) -> tuple[np.ndarray, set[str]]:
        lb = int(load_lb)
        self.loads.append(lb)
        if lb in self.refuse:
            raise ValueError(f"panel_wave_refused (lb={lb}, nx=72): fake refusal")
        assert self.ref.panel_wave is not None
        rw = np.asarray(self.ref.panel_wave.baseline_panel_rw_N[lb], dtype=float)
        return rw * self.scale.get(lb, 1.0), {"cupy"}


def _solve(
    monkeypatch: pytest.MonkeyPatch,
    ref: BaselineReference,
    prepared: tuple[CandidateMetrics, Any],
    *,
    metrics: CandidateMetrics | None = None,
    scale: dict[int, float] | None = None,
    refuse: tuple[int, ...] = (),
    **kwargs: Any,
) -> tuple[CandidateMetrics, list[int]]:
    partial, (V, F, rf_by_load) = prepared
    fake = FakeSolver(ref, scale=scale, refuse=refuse)
    monkeypatch.setattr(ev_mod, "solve_panel_wave_curve", fake)
    out = complete_deferred_panel_wave(metrics or partial, V, F, rf_by_load, ref, **kwargs)
    return out, fake.loads


def _without_timing(m: CandidateMetrics) -> dict[str, Any]:
    d = m.to_dict()
    for key in TIMING_FIELDS:
        d.pop(key)
    return d


def test_default_order_solves_every_load(monkeypatch, ref, prepared) -> None:
    out, loads = _solve(monkeypatch, ref, prepared)
    assert loads == list(SPEED_LOADS_LB)
    assert out.valid and out.panel_loads_skipped is None
    assert out.kn_225_exact and out.kn_230_exact and out.kn_265_exact
    assert "panel_loads_skipped" not in out.to_dict()
    assert evaluate_gates(out, ref).passed


def test_default_order_solves_every_load_of_a_hull_that_fails_a_gate(monkeypatch, ref, prepared) -> None:
    out, loads = _solve(monkeypatch, ref, prepared, scale={225: 3.0})
    assert loads == list(SPEED_LOADS_LB)
    assert out.valid and out.panel_loads_skipped is None
    assert out.kn_230_exact and out.kn_265_exact
    assert not evaluate_gates(out, ref).passed


def test_hull_that_passes_the_gates_gets_the_default_result(monkeypatch, ref, prepared) -> None:
    default, _ = _solve(monkeypatch, ref, prepared)
    gated, loads = _solve(monkeypatch, ref, prepared, other_loads="if_gates_pass")
    # The gated load first, then the others in the default order.
    assert loads == list(GATED_LOADS_LB) + list(OTHER_LOADS) == list(SPEED_LOADS_LB)
    assert _without_timing(gated) == _without_timing(default)
    assert gated.panel_loads_skipped is None and "panel_loads_skipped" not in gated.to_dict()
    assert set(gated.to_dict()) == set(default.to_dict())


def test_hull_that_fails_a_gate_skips_the_other_loads_and_says_so(monkeypatch, ref, prepared) -> None:
    default, _ = _solve(monkeypatch, ref, prepared, scale={225: 3.0})
    gated, loads = _solve(monkeypatch, ref, prepared, scale={225: 3.0}, other_loads="if_gates_pass")
    assert loads == list(GATED_LOADS_LB)

    # Not computed is not a failure: the hull stays valid, with no rejected stage, and names the
    # loads that were skipped.
    assert gated.valid and gated.error is None and gated.rejected_stage is None
    assert gated.panel_loads_skipped == OTHER_LOADS
    assert gated.kn_230 is None and gated.kn_230_exact is None
    assert gated.kn_265 is None and gated.kn_265_exact is None

    # Everything the gates and the objective read is what the default order gives.
    assert gated.kn_225 == default.kn_225 and gated.kn_225_exact == default.kn_225_exact
    assert gated.panel_rw_225_N == default.panel_rw_225_N
    assert gated.wave_model == default.wave_model and gated.wave_backend == default.wave_backend
    rep_gated, rep_default = evaluate_gates(gated, ref), evaluate_gates(default, ref)
    assert not rep_gated.passed
    assert rep_gated.to_dict() == rep_default.to_dict()
    assert {v.gate for v in rep_gated.violations} >= {"kn_225_90w", "kn_225_120w"}

    # The marker is in the ledger form and survives the round trip.
    as_dict = json.loads(json.dumps(gated.to_dict()))
    assert as_dict["panel_loads_skipped"] == list(OTHER_LOADS)
    assert _metrics_from_dict(as_dict).panel_loads_skipped == OTHER_LOADS
    assert _metrics_from_dict(json.loads(json.dumps(default.to_dict()))).panel_loads_skipped is None


def test_stage_seconds_count_only_the_solves_that_ran(monkeypatch, ref, prepared) -> None:
    import time

    partial, (V, F, rf_by_load) = prepared
    fake = FakeSolver(ref, scale={225: 3.0})

    def slow(*a: Any, **kw: Any) -> tuple[np.ndarray, set[str]]:
        time.sleep(0.05)
        return fake(*a, **kw)

    monkeypatch.setattr(ev_mod, "solve_panel_wave_curve", slow)
    skipped = complete_deferred_panel_wave(partial, V, F, rf_by_load, ref, other_loads="if_gates_pass")
    full = complete_deferred_panel_wave(partial, V, F, rf_by_load, ref)
    assert skipped.stage_seconds is not None and full.stage_seconds is not None
    assert 0.05 <= skipped.stage_seconds["panel_solve"] < 0.10
    assert 0.15 <= full.stage_seconds["panel_solve"] < 0.30
    for m in (skipped, full):
        assert m.stage_seconds is not None and partial.stage_seconds is not None
        # Totals are kept to 1 ms (elapsed_s), so allow for the rounding.
        assert m.stage_seconds["total"] >= partial.stage_seconds["total"] + m.stage_seconds["panel_solve"] - 0.002
        assert m.elapsed_s >= partial.elapsed_s + m.stage_seconds["panel_solve"] - 0.002
        for key in ("mesh", "geometric_gates", "hydrostatics", "gz", "friction"):
            assert m.stage_seconds[key] == partial.stage_seconds[key]


@pytest.mark.parametrize("refused_load", OTHER_LOADS)
def test_refusal_at_another_load_still_invalidates_a_hull_that_passes_the_gates(
    monkeypatch, ref, prepared, refused_load: int
) -> None:
    default, loads_default = _solve(monkeypatch, ref, prepared, refuse=(refused_load,))
    gated, loads_gated = _solve(monkeypatch, ref, prepared, refuse=(refused_load,), other_loads="if_gates_pass")
    assert loads_gated == loads_default
    assert not default.valid and default.rejected_stage == "panel_solve"
    assert f"panel_wave_refused (lb={refused_load}" in (default.error or "")
    assert _without_timing(gated) == _without_timing(default)
    assert gated.kn_225 is None and gated.panel_rw_225_N is None and gated.panel_loads_skipped is None
    assert evaluate_gates(gated, ref).to_dict() == evaluate_gates(default, ref).to_dict()


def test_refusal_at_the_gated_load_is_the_same_in_both_orders(monkeypatch, ref, prepared) -> None:
    default, loads_default = _solve(monkeypatch, ref, prepared, refuse=(225,))
    gated, loads_gated = _solve(monkeypatch, ref, prepared, refuse=(225,), other_loads="if_gates_pass")
    assert loads_gated == loads_default == [225]
    assert not gated.valid and _without_timing(gated) == _without_timing(default)


def test_hull_that_fails_a_gate_is_rejected_in_both_orders_when_another_load_is_refused(
    monkeypatch, ref, prepared
) -> None:
    # The one case where the two orders record a different reason: the hull is rejected either
    # way, by the refusal in the default order and by its gate violations in the new one.
    default, _ = _solve(monkeypatch, ref, prepared, scale={225: 3.0}, refuse=(230,))
    gated, loads = _solve(monkeypatch, ref, prepared, scale={225: 3.0}, refuse=(230,), other_loads="if_gates_pass")
    assert loads == [225]
    assert not default.valid and "panel_wave_refused (lb=230" in (default.error or "")
    assert gated.valid and gated.panel_loads_skipped == OTHER_LOADS
    rep_default, rep_gated = evaluate_gates(default, ref), evaluate_gates(gated, ref)
    assert not rep_default.passed and not rep_gated.passed
    assert [v.gate for v in rep_default.violations] == ["valid"]
    assert "valid" not in {v.gate for v in rep_gated.violations}


def test_the_gates_are_evaluated_under_the_campaign_relaxation(monkeypatch, ref, prepared) -> None:
    partial, _ = prepared
    too_long = replace(partial, l_oa_m=L_OA_MAX_M + 0.001)
    strict, loads_strict = _solve(monkeypatch, ref, prepared, metrics=too_long, other_loads="if_gates_pass")
    assert loads_strict == [225] and strict.panel_loads_skipped == OTHER_LOADS

    relax = GateRelaxation("l_oa_m_max", 0.01)
    relaxed, loads_relaxed = _solve(
        monkeypatch, ref, prepared, metrics=too_long, other_loads="if_gates_pass", gate_relaxation=relax
    )
    assert loads_relaxed == list(SPEED_LOADS_LB)
    assert relaxed.panel_loads_skipped is None and relaxed.kn_265_exact
    assert evaluate_gates(relaxed, ref, gate_relaxation=relax).passed


def test_nothing_is_skipped_without_a_panel_solve(ref, prepared) -> None:
    partial, (V, F, rf_by_load) = prepared
    skip_res = replace(partial, skip_resistance=True)
    assert complete_deferred_panel_wave(skip_res, V, F, rf_by_load, ref, other_loads="if_gates_pass") is skip_res
    invalid = replace(partial, valid=False, error="x")
    assert complete_deferred_panel_wave(invalid, V, F, rf_by_load, ref, other_loads="if_gates_pass") is invalid


# --- other_loads="skip": only the gated load, for every hull ------------------------------------


def test_skip_solves_only_the_gated_load_of_a_feasible_hull(monkeypatch, ref, prepared) -> None:
    default, _ = _solve(monkeypatch, ref, prepared)
    skip, loads = _solve(monkeypatch, ref, prepared, other_loads="skip")
    assert loads == list(GATED_LOADS_LB)
    assert skip.valid and skip.error is None and skip.rejected_stage is None
    assert skip.panel_loads_skipped == OTHER_LOADS
    assert skip.kn_230 is None and skip.kn_230_exact is None
    assert skip.kn_265 is None and skip.kn_265_exact is None

    # Everything but the other loads' tables is what solving every load gives.
    d_default, d_skip = _without_timing(default), _without_timing(skip)
    differing = {k for k in set(d_default) | set(d_skip) if d_default.get(k, "<absent>") != d_skip.get(k, "<absent>")}
    assert differing == {"kn_230", "kn_230_exact", "kn_265", "kn_265_exact", "panel_loads_skipped"}
    rep_default, rep_skip = evaluate_gates(default, ref), evaluate_gates(skip, ref)
    assert rep_skip.passed and rep_skip.to_dict() == rep_default.to_dict()
    assert loop._composite_utility(rep_skip.objectives) == loop._composite_utility(rep_default.objectives)

    from rsi.diagnose import diagnose_candidate

    assert diagnose_candidate(skip, rep_skip).to_dict() == diagnose_candidate(default, rep_default).to_dict()
    back = _metrics_from_dict(json.loads(json.dumps(skip.to_dict())))
    assert back.panel_loads_skipped == OTHER_LOADS and back.kn_265_exact is None
    assert back.kn_225_exact == skip.kn_225_exact


def test_skip_does_not_find_a_refusal_at_another_load(monkeypatch, ref, prepared) -> None:
    # The one difference from solving every load: this hull is invalid there, and feasible here
    # until verification solves its other loads.
    default, _ = _solve(monkeypatch, ref, prepared, refuse=(265,))
    skip, loads = _solve(monkeypatch, ref, prepared, refuse=(265,), other_loads="skip")
    assert not default.valid and "panel_wave_refused (lb=265" in (default.error or "")
    assert loads == [225] and skip.valid and skip.panel_loads_skipped == OTHER_LOADS
    assert evaluate_gates(skip, ref).passed and not evaluate_gates(default, ref).passed


def test_skip_keeps_a_refusal_at_the_gated_load(monkeypatch, ref, prepared) -> None:
    default, _ = _solve(monkeypatch, ref, prepared, refuse=(225,))
    skip, loads = _solve(monkeypatch, ref, prepared, refuse=(225,), other_loads="skip")
    assert loads == [225] and not skip.valid
    assert _without_timing(skip) == _without_timing(default)


def test_unknown_mode_is_refused(ref, prepared) -> None:
    partial, (V, F, rf_by_load) = prepared
    with pytest.raises(ValueError, match="other_loads must be one of"):
        complete_deferred_panel_wave(partial, V, F, rf_by_load, ref, other_loads="gated")


def test_surrogate_data_set_does_not_read_the_other_loads(monkeypatch, ref, prepared) -> None:
    from rsi.genome import DesignSpace, hull_to_vector

    default, _ = _solve(monkeypatch, ref, prepared)
    skip, _ = _solve(monkeypatch, ref, prepared, other_loads="skip")
    space = DesignSpace.default()
    base_vec = list(hull_to_vector(ref.hull, space))

    def rows(m: CandidateMetrics) -> list[dict[str, Any]]:
        out = []
        for i in range(len(base_vec) + 14):
            vec = list(base_vec)
            vec[i % len(vec)] += 1.0e-4 * (i + 1)
            out.append({"status": "evaluated", "design_hash": f"h{i}", "vector": vec, "metrics": json.loads(json.dumps(m.to_dict()))})
        return out

    ds_default = loop._build_surrogate_dataset(space, ref, rows(default))
    ds_skip = loop._build_surrogate_dataset(space, ref, rows(skip))
    assert ds_default is not None and ds_skip is not None
    assert np.array_equal(ds_default[0], ds_skip[0])
    assert [(n, lo, hi) for n, lo, hi, _ in ds_default[1]] == [(n, lo, hi) for n, lo, hi, _ in ds_skip[1]]
    assert all(np.array_equal(a[3], b[3]) for a, b in zip(ds_default[1], ds_skip[1]))
    assert any(n.startswith("kn_225_") for n, *_ in ds_skip[1])


def test_compare_does_not_reuse_metrics_with_skipped_loads(monkeypatch, ref, prepared, tmp_path) -> None:
    """compare/promote given the partial metrics of a hull from a --search-loads gated campaign:
    the hull is evaluated again with every load, and the 265 lb deltas are complete."""
    import rsi.promote as promote

    partial, state = prepared
    skip, _ = _solve(monkeypatch, ref, prepared, other_loads="skip")
    monkeypatch.setattr(ev_mod, "prepare_tier0_tier1_cpu", lambda *_a, **_kw: (partial, state))
    fake = FakeSolver(ref)
    monkeypatch.setattr(ev_mod, "solve_panel_wave_curve", fake)

    report = promote.compare_candidate(ref.hull, ref, tmp_path / "cmp", metrics=skip)
    assert fake.loads == list(SPEED_LOADS_LB)
    assert report.metrics.panel_loads_skipped is None and report.metrics.kn_230_exact
    kn_265 = report.deltas["kn_265"]
    assert set(kn_265) == {str(p) for p in ref.kn_265} | {"mean_speed_gain_kn"}
    assert all(v is not None for v in kn_265.values())
    assert promote.build_hydro_3load_payload(report.metrics)["kn_265"] is not None

    # Complete metrics are still reused as given.
    fake.loads.clear()
    again = promote.compare_candidate(ref.hull, ref, tmp_path / "cmp2", metrics=report.metrics)
    assert fake.loads == [] and again.metrics is report.metrics


# --- Who asks for the new order -------------------------------------------------------------


def test_evaluate_tier0_tier1_solves_every_load_unless_asked(monkeypatch, ref, prepared, tmp_path) -> None:
    partial, state = prepared
    monkeypatch.setattr(ev_mod, "prepare_tier0_tier1_cpu", lambda *_a, **_kw: (partial, state))

    fake = FakeSolver(ref, scale={225: 3.0})
    monkeypatch.setattr(ev_mod, "solve_panel_wave_curve", fake)
    out = evaluate_tier0_tier1(ref.hull, tmp_path / "a", ref)
    assert fake.loads == list(SPEED_LOADS_LB)
    assert out.panel_loads_skipped is None and out.kn_230_exact and out.kn_265_exact

    fake = FakeSolver(ref, scale={225: 3.0})
    monkeypatch.setattr(ev_mod, "solve_panel_wave_curve", fake)
    out = evaluate_tier0_tier1(ref.hull, tmp_path / "b", ref, panel_other_loads="if_gates_pass")
    assert fake.loads == [225] and out.panel_loads_skipped == OTHER_LOADS

    fake = FakeSolver(ref)
    monkeypatch.setattr(ev_mod, "solve_panel_wave_curve", fake)
    out = evaluate_tier0_tier1(ref.hull, tmp_path / "c", ref, panel_other_loads="skip")
    assert fake.loads == [225] and out.panel_loads_skipped == OTHER_LOADS


def test_prepare_solves_every_load_unless_asked(monkeypatch, ref, tmp_path) -> None:
    seen: list[dict[str, Any]] = []

    def fake_complete(metrics: CandidateMetrics, *_a: Any, **kw: Any) -> CandidateMetrics:
        seen.append(kw)
        return metrics

    monkeypatch.setattr(ev_mod, "complete_deferred_panel_wave", fake_complete)
    common = {"include_michell": False, "skip_tier0_hydro_gz": True}
    prepare_tier0_tier1_cpu(ref.hull, tmp_path / "a", ref, **common)
    relax = GateRelaxation("l_oa_m_max", 0.01)
    prepare_tier0_tier1_cpu(
        ref.hull, tmp_path / "b", ref, panel_other_loads="if_gates_pass", gate_relaxation=relax, **common
    )
    assert [kw["other_loads"] for kw in seen] == ["solve", "if_gates_pass"]
    assert seen[1]["gate_relaxation"] is relax


def _record_evaluate(monkeypatch: pytest.MonkeyPatch, module: Any, result: CandidateMetrics) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []

    def fake_evaluate(*_a: Any, **kw: Any) -> CandidateMetrics:
        seen.append(kw)
        return result

    monkeypatch.setattr(module, "evaluate_tier0_tier1", fake_evaluate)
    return seen


@pytest.fixture(scope="module")
def baseline_full(ref: BaselineReference, prepared: tuple[CandidateMetrics, Any]) -> CandidateMetrics:
    partial, (V, F, rf_by_load) = prepared
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ev_mod, "solve_panel_wave_curve", FakeSolver(ref))
        return complete_deferred_panel_wave(partial, V, F, rf_by_load, ref)


def test_cli_evaluate_does_not_ask_for_the_new_order(monkeypatch, ref, baseline_full, tmp_path) -> None:
    from typer.testing import CliRunner

    import rsi.cli as cli

    seen = _record_evaluate(monkeypatch, cli, baseline_full)
    hull_file = tmp_path / "h.hull.json"
    hull_file.write_text(ref.hull.model_dump_json())
    res = CliRunner().invoke(
        cli.app, ["evaluate", "--hull", str(hull_file), "--work-dir", str(tmp_path / "w"), "--json"]
    )
    assert res.exit_code == 0, res.output
    assert len(seen) == 1 and seen[0].get("panel_other_loads", "solve") == "solve"


def test_compare_does_not_ask_for_the_new_order(monkeypatch, ref, baseline_full, tmp_path) -> None:
    import rsi.promote as promote

    seen = _record_evaluate(monkeypatch, promote, baseline_full)
    promote.compare_candidate(ref.hull, ref, tmp_path / "cmp")
    assert len(seen) == 1 and seen[0].get("panel_other_loads", "solve") == "solve"


def test_verify_finalists_gate_fn_does_not_ask_for_the_new_order(monkeypatch, ref, baseline_full, tmp_path) -> None:
    import rsi.finalists as finalists

    seen = _record_evaluate(monkeypatch, ev_mod, baseline_full)
    hull_file = tmp_path / "h.hull.json"
    hull_file.write_text(ref.hull.model_dump_json())
    entry = {"metrics": None, "hull_path": str(hull_file), "tier01_work_dir": str(tmp_path / "t1")}
    assert finalists._default_gate_fn(entry, ref, None).passed
    # The metrics it computed, with every load, are kept beside the run.
    kept = json.loads((tmp_path / "t1" / finalists.TIER01_METRICS_FILE).read_text())
    assert kept["kn_230_exact"] and kept["kn_265_exact"] and "panel_loads_skipped" not in kept
    assert len(seen) == 1 and seen[0].get("panel_other_loads", "solve") == "solve"


def test_workers_pass_the_mode_on(monkeypatch, ref, tmp_path) -> None:
    monkeypatch.setitem(loop._WORKER_BASELINES, "repo", ref)
    relax = GateRelaxation("l_oa_m_max", 0.01)
    hull_json = ref.hull.model_dump_json()

    # GPU executor worker.
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(loop, "complete_deferred_panel_wave", lambda m, *_a, **kw: seen.append(kw) or m)
    loop._complete_panel_wave_worker("m", None, None, {}, "repo", None)
    loop._complete_panel_wave_worker("m", None, None, {}, "repo", None, relax.to_dict(), "skip")
    assert [kw["other_loads"] for kw in seen] == ["solve", "skip"]
    assert seen[0]["gate_relaxation"] is None and seen[1]["gate_relaxation"] == relax

    # Single-process evaluation.
    seen_eval = _record_evaluate(monkeypatch, loop, "m")  # type: ignore[arg-type]
    loop._prescreen_and_evaluate(hull_json, str(tmp_path / "a"), "repo", False, True)
    loop._prescreen_and_evaluate(hull_json, str(tmp_path / "b"), "repo", False, True, other_loads="skip")
    assert [kw["panel_other_loads"] for kw in seen_eval] == ["solve", "skip"]

    # Evaluation worker that solves in the worker.
    seen_prep: list[dict[str, Any]] = []
    monkeypatch.setattr(loop, "prepare_tier0_tier1_cpu", lambda *_a, **kw: seen_prep.append(kw) or ("m", None))
    monkeypatch.setenv(loop.PANEL_IN_WORKERS_ENV, "numpy")
    loop._prescreen_and_evaluate_cpu(hull_json, str(tmp_path / "c"), "repo", False, True)
    loop._prescreen_and_evaluate_cpu(hull_json, str(tmp_path / "d"), "repo", False, True, None, "if_gates_pass")
    assert [kw["panel_other_loads"] for kw in seen_prep] == ["solve", "if_gates_pass"]


def test_campaign_solves_every_load_of_the_baseline_and_the_seed_and_gates_candidates_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref: BaselineReference
) -> None:
    """workers=1 campaign with the solver replaced, on four hulls that differ from each other by
    0.01 mm of beam (wider, so that no stability floor is lost): the baseline, a seed hull, and two candidates. The fake solver gives the seed
    and the second candidate three times the baseline's 225 lb wave drag, so both fail the speed
    gates. The baseline and the seed get every load; the first candidate (feasible) gets every
    load; the second gets the 225 lb solve only."""
    from rsi.genome import DesignSpace, hull_to_vector, vector_to_hull

    space = DesignSpace.default()
    base_vec = list(hull_to_vector(ref.hull, space))
    i_beam = [p.name for p in space.params].index("target_beam_m")

    def near(k: int) -> list[float]:
        vec = list(base_vec)
        vec[i_beam] += k * 1.0e-5
        return vec

    seed_hull = vector_to_hull(near(1), ref.hull, space, clamp=True)
    assert seed_hull.design_hash() != ref.hull.design_hash()
    seed_file = tmp_path / "seed.hull.json"
    seed_file.write_text(seed_hull.model_dump_json())
    monkeypatch.setattr(
        loop, "_propose_candidate_vectors", lambda *_a, **_kw: [(near(2), "test"), (near(3), "test")]
    )

    slow_hulls = (1, 3)  # in evaluation order: baseline, seed, candidate 0, candidate 1
    calls: list[int] = []
    n_hulls = 0

    def fake_solve(V: Any, F: Any, load_lb: float, u_arr: Any, **_kw: Any) -> tuple[np.ndarray, set[str]]:
        nonlocal n_hulls
        lb = int(load_lb)
        calls.append(lb)
        if lb == 225:
            n_hulls += 1
        assert ref.panel_wave is not None
        rw = stored_curve_at(ref, lb, u_arr)
        return rw * (3.0 if lb == 225 and (n_hulls - 1) in slow_hulls else 1.0), {"cupy"}

    monkeypatch.setattr(ev_mod, "solve_panel_wave_curve", fake_solve)
    fake_pose_guides(monkeypatch)

    work = tmp_path / "camp"
    res = run_campaign(
        CampaignConfig(
            iterations=1,
            population=2,
            workers=1,
            seed=7,
            work_dir=work,
            pre_screen=False,
            frozen_groups=("topsides",),
            seed_hull_path=seed_file,
            proposal_gate_repair=False,
        ),
        repo_root=REPO_ROOT,
    )
    assert res.status == "completed"
    rows = [json.loads(ln) for ln in (work / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [(r["candidate_id"], r["status"]) for r in rows] == [
        ("baseline", "evaluated"),
        ("seed_hull", "evaluated"),
        ("iter001_cand000", "evaluated"),
        ("iter001_cand001", "evaluated"),
    ]
    base_row, seed_row, feasible_row, failed_row = rows
    for row in rows:
        assert row["metrics"]["valid"] and row["rejected_stage"] is None, (row["candidate_id"], row["gate_report"])
        assert row["metrics"]["kn_225_exact"]
    assert [r["gate_report"]["passed"] for r in rows] == [True, False, True, False]

    # Baseline and seed: every load, whether or not the gates pass. Feasible candidate: every load.
    for row in (base_row, seed_row, feasible_row):
        m = row["metrics"]
        assert "panel_loads_skipped" not in m
        assert m["kn_230"] and m["kn_230_exact"] and m["kn_265"] and m["kn_265_exact"]
    assert set(feasible_row["metrics"]) == set(base_row["metrics"])

    # Candidate that fails a gate at 225 lb: the other loads are not solved, and the row says so.
    m = failed_row["metrics"]
    assert m["panel_loads_skipped"] == list(OTHER_LOADS)
    assert m["kn_230"] is None and m["kn_230_exact"] is None
    assert m["kn_265"] is None and m["kn_265_exact"] is None
    assert {v["gate"] for v in failed_row["gate_report"]["violations"]} >= {"kn_225_90w", "kn_225_120w"}
    assert "valid" not in {v["gate"] for v in failed_row["gate_report"]["violations"]}

    assert calls == [225, 230, 265] * 3 + [225]


# --- CampaignConfig.search_loads -----------------------------------------------------------------


def _near_baseline_campaign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref: BaselineReference, search_loads: str, **cfg: Any
) -> tuple[list[dict[str, Any]], list[int], Any, Path]:
    """The campaign of the test above (baseline, seed, one feasible and one speed-gate-failing
    candidate, solver replaced), with Tier 2 on the best hull replaced by stand-ins."""
    from rsi.fidelity import CfdMetrics, SeakeepingMetrics
    from rsi.genome import DesignSpace, hull_to_vector, vector_to_hull

    space = DesignSpace.default()
    base_vec = list(hull_to_vector(ref.hull, space))
    i_beam = [p.name for p in space.params].index("target_beam_m")

    def near(k: int) -> list[float]:
        vec = list(base_vec)
        vec[i_beam] += k * 1.0e-5
        return vec

    tmp_path.mkdir(parents=True, exist_ok=True)
    seed_file = tmp_path / "seed.hull.json"
    seed_file.write_text(vector_to_hull(near(1), ref.hull, space, clamp=True).model_dump_json())
    monkeypatch.setattr(
        loop, "_propose_candidate_vectors", lambda *_a, **_kw: [(near(2), "test"), (near(3), "test")]
    )
    calls: list[int] = []
    n_hulls = 0

    def fake_solve(V: Any, F: Any, load_lb: float, u_arr: Any, **_kw: Any) -> tuple[np.ndarray, set[str]]:
        nonlocal n_hulls
        lb = int(load_lb)
        calls.append(lb)
        if lb == 225:
            n_hulls += 1
        assert ref.panel_wave is not None
        rw = stored_curve_at(ref, lb, u_arr)
        return rw * (3.0 if lb == 225 and (n_hulls - 1) in (1, 3) else 1.0), {"cupy"}

    monkeypatch.setattr(ev_mod, "solve_panel_wave_curve", fake_solve)
    fake_pose_guides(monkeypatch)

    def fake_seak(hull: Any, out_dir: Path, base: BaselineReference) -> SeakeepingMetrics:
        rows = tuple(
            {
                "speed_kn": r.speed_kn,
                "heading": r.heading,
                "sea": r.sea,
                "bow_dips_per_min": r.bow_dips_per_min,
                "pitch_sig_deg": r.pitch_sig_deg,
                "roll_sig_deg": r.roll_sig_deg,
                "seat_acc_rms_ms2": r.seat_acc_rms_ms2,
            }
            for r in base.capytaine.rows_225
        )
        return SeakeepingMetrics(
            valid=True, error=None, quick=False, elapsed_s=0.1, gm_t_cm=base.capytaine.gm_t_cm,
            roll_period_s=base.capytaine.roll_period_s, rows=rows,
        )  # fmt: skip

    def fake_cfd(hull: Any, out_dir: Path, base: BaselineReference) -> CfdMetrics:
        return CfdMetrics(
            valid=True, error=None, dry_run=False, elapsed_s=0.1, bashrc="x", bashrc_exists=True,
            staging_dir=str(out_dir),
            speeds={"5.5kn": base.openfoam.speed_5_5kn.to_dict(), "6.2kn": base.openfoam.speed_6_2kn.to_dict()},
        )  # fmt: skip

    work = tmp_path / "camp"
    config = CampaignConfig(
        **{
            "iterations": 1,
            "population": 2,
            "workers": 1,
            "seed": 7,
            "work_dir": work,
            "pre_screen": False,
            "frozen_groups": ("topsides",),
            "seed_hull_path": seed_file,
            "proposal_gate_repair": False,
            "tier2_top": 1,
            "search_loads": search_loads,
            **cfg,
        }
    )
    res = run_campaign(config, repo_root=REPO_ROOT, seakeeping_fn=fake_seak, cfd_fn=fake_cfd)
    rows = [json.loads(ln) for ln in (work / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows, calls, res, work


OTHER_LOAD_FIELDS = ("kn_230", "kn_230_exact", "kn_265", "kn_265_exact", "panel_loads_skipped")


def test_gated_campaign_solves_only_the_gated_load_of_candidates_and_searches_the_same(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref: BaselineReference
) -> None:
    rows_all, calls_all, res_all, _ = _near_baseline_campaign(tmp_path / "all", monkeypatch, ref, "all")
    rows, calls, res, work = _near_baseline_campaign(tmp_path / "gated", monkeypatch, ref, "gated")

    # Baseline and seed: every load. The two candidates: 225 lb only, feasible or not.
    assert calls_all == [225, 230, 265] * 3 + [225]
    assert calls == [225, 230, 265] * 2 + [225, 225]
    # The fifth row is the Tier 2 record of the feasible candidate.
    assert [r["candidate_id"] for r in rows] == [
        "baseline", "seed_hull", "iter001_cand000", "iter001_cand001", "iter001_cand000",
    ]  # fmt: skip
    assert [r["gate_report"]["passed"] for r in rows] == [True, False, True, False, True]
    assert rows[4]["tier2_passed"] is True and rows[4]["tier2_seakeeping"]["valid"]
    for row in rows[:2]:
        assert "panel_loads_skipped" not in row["metrics"]
        assert row["metrics"]["kn_230_exact"] and row["metrics"]["kn_265_exact"]
    for row in rows[2:]:
        m = row["metrics"]
        assert m["valid"] and row["rejected_stage"] is None
        assert m["panel_loads_skipped"] == list(OTHER_LOADS)
        assert m["kn_225_exact"] and m["panel_rw_225_N"]
        assert all(m[k] is None for k in OTHER_LOAD_FIELDS[:4])
    assert all(r["provenance"]["search_loads"] == "gated" for r in rows)
    assert all(r["provenance"]["search_loads"] == "all" for r in rows_all)
    assert res.provenance["search_loads"] == "gated" and res_all.provenance["search_loads"] == "all"

    # The same search: every row agrees with the campaign that solved every load in everything
    # but the other loads' tables, timing and paths.
    def comparable(row: dict[str, Any]) -> dict[str, Any]:
        out = json.loads(json.dumps(row))
        for key in ("timestamp_utc", "stage_seconds", "hull_path", "provenance"):
            out.pop(key, None)
        for key in ("elapsed_s", "stage_seconds", "hull_json_path", *OTHER_LOAD_FIELDS):
            out["metrics"].pop(key, None)
        for tier2 in ("tier2_seakeeping", "tier2_cfd"):
            if isinstance(out.get(tier2), dict):
                out[tier2] = {k: v for k, v in out[tier2].items() if k not in ("elapsed_s", "staging_dir")}
        return out

    assert [comparable(r) for r in rows] == [comparable(r) for r in rows_all]
    assert rows_all[2]["metrics"]["kn_265_exact"] and "panel_loads_skipped" not in rows_all[2]["metrics"]
    assert rows_all[3]["metrics"]["panel_loads_skipped"] == list(OTHER_LOADS)

    # Tier 2 on the feasible hull, the Pareto front, the best hull and the status all work on a
    # feasible hull without the other loads.
    feasible = rows[2]
    assert res.status == "completed" and res.feasible_count == res_all.feasible_count
    assert res.best_candidate_id == res_all.best_candidate_id == "iter001_cand000"
    assert res.pareto_count == res_all.pareto_count
    assert list(res.tier2_verified) == [feasible["design_hash"]]
    assert (work / "best_candidate.hull.json").is_file()
    status = loop.load_campaign_status(work, repo_root=REPO_ROOT)
    assert status["feasible_count"] == res.feasible_count and status["best_candidate_id"] == "iter001_cand000"
    assert status["wave_summary"] == res_all.wave_summary

    # Resume: the same setting continues; another setting is refused.
    def resume(search_loads: str) -> Any:
        return run_campaign(
            CampaignConfig(
                iterations=1, population=2, workers=1, seed=7, work_dir=work, pre_screen=False,
                frozen_groups=("topsides",), proposal_gate_repair=False, search_loads=search_loads, resume=True,
            ),
            repo_root=REPO_ROOT,
        )  # fmt: skip

    with pytest.raises(loop.ResumeStateError, match="search_loads mismatch"):
        resume("all")
    resumed = resume("gated")
    assert resumed.provenance["search_loads"] == "gated" and resumed.feasible_count == res.feasible_count


def test_resume_of_a_checkpoint_without_the_setting_is_a_campaign_that_solved_every_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref: BaselineReference
) -> None:
    _, _, _, work = _near_baseline_campaign(tmp_path, monkeypatch, ref, "all", tier2_top=0)
    state_file = work / "state.json"
    state = json.loads(state_file.read_text())
    del state["provenance"]["search_loads"]
    state_file.write_text(json.dumps(state))
    common = dict(
        iterations=1, population=2, workers=1, seed=7, work_dir=work, pre_screen=False,
        frozen_groups=("topsides",), proposal_gate_repair=False, resume=True,
    )  # fmt: skip
    with pytest.raises(loop.ResumeStateError, match="search_loads mismatch"):
        run_campaign(CampaignConfig(search_loads="gated", **common), repo_root=REPO_ROOT)
    assert run_campaign(CampaignConfig(**common), repo_root=REPO_ROOT).provenance["search_loads"] == "all"


def test_unknown_search_loads_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="search_loads must be one of all, gated"):
        run_campaign(CampaignConfig(work_dir=tmp_path, search_loads="225"), repo_root=REPO_ROOT)


def test_cli_run_passes_search_loads(monkeypatch, tmp_path) -> None:
    from typer.testing import CliRunner

    import rsi.cli as cli

    seen: list[CampaignConfig] = []

    class Stop(ValueError):
        pass

    def fake_run(cfg: CampaignConfig) -> Any:
        seen.append(cfg)
        raise Stop("stop here")

    monkeypatch.setattr(cli, "run_campaign", fake_run)
    runner = CliRunner()
    runner.invoke(cli.app, ["run", "--work-dir", str(tmp_path)])
    runner.invoke(cli.app, ["run", "--work-dir", str(tmp_path), "--search-loads", "gated"])
    assert [c.search_loads for c in seen] == ["all", "gated"]
    assert CampaignConfig().search_loads == "all" and CampaignConfig().to_dict()["search_loads"] == "all"
    bad = runner.invoke(cli.app, ["run", "--work-dir", str(tmp_path), "--search-loads", "none"])
    assert bad.exit_code == 2 and len(seen) == 2
