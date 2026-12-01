"""Unit tests for v0.2.4 RSI campaign prep: GPU routing, proposal gate repair, and stop rule."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from kayakgen.eval.form_metrics import evaluate_form_metrics
from rsi.baseline import load_baseline_reference
from rsi.cli import app
from rsi.evaluator import (
    PANEL_WAVE_7GRID_FAMILY,
    CandidateMetrics,
    LoadEvalMetrics,
    check_fast_waterline_hollow,
    complete_deferred_panel_wave,
)
from rsi.loop import (
    CampaignConfig,
    _contract_vector,
    parse_gpu_devices,
    run_campaign,
)
from rsi.genome import DesignSpace, hull_to_vector


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_parse_gpu_devices_variants() -> None:
    assert parse_gpu_devices(None) is None
    assert parse_gpu_devices("") is None
    assert parse_gpu_devices("   ") is None
    assert parse_gpu_devices("0") == (0,)
    assert parse_gpu_devices("1, 0") == (1, 0)
    for bad in ("-1", "abc", "0,0", "0,", ",1"):
        with pytest.raises(ValueError):
            parse_gpu_devices(bad)


def test_panel_wave_7grid_family_definition() -> None:
    assert len(PANEL_WAVE_7GRID_FAMILY) == 7
    assert [g[0] for g in PANEL_WAVE_7GRID_FAMILY] == [40, 45, 50, 55, 60, 65, 70]


def test_check_fast_waterline_hollow_matches_full_form_metrics() -> None:
    ref = load_baseline_reference(REPO_ROOT)
    ok, info = check_fast_waterline_hollow(ref.hull)
    full = evaluate_form_metrics(
        ref.hull,
        catch_zone_forward_m=(0.8, 1.2),
        foot_box_width_m=0.28,
        foot_box_height_m=0.25,
    )
    assert ok is True
    assert abs(info["waterline_hollow_max_deg"] - float(full.waterline_hollow_max_deg)) < 1e-12


def test_gpu_device_propagates_through_complete_deferred(monkeypatch: pytest.MonkeyPatch) -> None:
    ref = load_baseline_reference(REPO_ROOT, with_panel_wave_reference=False)
    ref = replace(ref, panel_wave=load_baseline_reference(REPO_ROOT).panel_wave)
    assert ref.panel_wave is not None

    seen_devices: list[int | None] = []

    def fake_solve(
        V: np.ndarray,
        F: np.ndarray,
        load_lb: float,
        u_arr: np.ndarray,
        *,
        grid_family=(),
        precision: str = "single",
        linearisation: str = "dawson",
        backend: str = "auto",
        gpu_device: int | None = None,
        **_wave_term_settings: object,  # gates version 17: low-pass, pose iterations, quadrature, detail
    ) -> tuple[np.ndarray, set[str]]:
        seen_devices.append(gpu_device)
        return np.linspace(1.0, 20.0, len(u_arr)), {"cupy"}

    monkeypatch.setattr("rsi.evaluator.solve_panel_wave_curve", fake_solve)

    rf = np.linspace(10.0, 40.0, 18)
    metrics = CandidateMetrics(
        valid=True,
        error=None,
        design_hash="dummy",
        hull_json_path="/tmp/dummy.json",
        mesh_resolution=(441, 129),
        elapsed_s=0.1,
        skip_resistance=False,
    )
    out = complete_deferred_panel_wave(
        metrics,
        np.zeros((3, 3), dtype=float),
        np.zeros((1, 3), dtype=int),
        {225: rf, 230: rf, 265: rf},
        ref,
        gpu_device=1,
    )
    assert out.valid is True
    assert out.wave_backend == "cupy"
    assert seen_devices == [1, 1, 1]


def _make_dummy_passing_metrics(
    ref,
    hull,
    *,
    gain_kn: float,
) -> CandidateMetrics:
    kn225_ex = {int(k): float(v) + gain_kn for k, v in (ref.kn_225_exact or ref.kn_225).items()}
    kn225_rnd = {k: round(v, 2) for k, v in kn225_ex.items()}
    loads = {
        lb: LoadEvalMetrics(
            load_lb=lb,
            t_cm=val.t_cm,
            draft_mm=val.draft_mm,
            bwl_cm=val.bwl_cm,
            wet_m2=val.wet_m2,
            gm_cm=val.gm_cm,
            gz_mm=val.gz_mm,
            lcg_m=val.lcg_m,
        )
        for lb, val in ref.loads.items()
    }
    return CandidateMetrics(
        valid=True,
        error=None,
        design_hash=hull.design_hash(),
        hull_json_path="cand.json",
        mesh_resolution=(441, 129),
        elapsed_s=0.01,
        skip_resistance=False,
        waterline_hollow_max_deg=ref.fairness.waterline_hollow_max_deg if hasattr(ref.fairness, "waterline_hollow_max_deg") else 0.0,
        foot_clear_height_m=0.30,
        foot_clear_width_m=0.32,
        is_watertight=True,
        is_volume=True,
        n_faces=100,
        z_min_m=0.0,
        l_oa_m=ref.l_oa_m,
        b_oa_cm=ref.b_oa_cm,
        l4_m=5.443,
        b4_m=0.500,
        sr_4in_exact=ref.sr_4in_exact,
        sr_4in=ref.sr_4in,
        usca_4in_pct_exact=ref.usca_4in_pct,
        usca_4in_pct=ref.usca_4in_pct,
        catch_widths_mm=ref.floors.catch_widths_mm if ref.floors else ref.catch_widths_mm,
        catch_widths_own_lcg_mm=ref.catch_widths_mm,
        transition_dB_per_20cm=ref.transition_dB_per_20cm,
        has_surface_fairing=True,
        fwd_wl_max_turn_deg=-0.02,
        entry_zone_max_turn_deg=0.01,
        entry_hollow_depth_mm=0.13,
        entry_pinch_max_deg=0.15,
        buttock_0075_peak_deg=2.5,
        forebody_max_keel_groove_mm=0.0,
        forebody_min_k=0.5,
        forebody_max_abs_dk_ds=10.0,
        loads=loads,
        kn_225=kn225_rnd,
        kn_225_exact=kn225_ex,
        kn_265=dict(ref.kn_265),
        kn_265_exact=dict(ref.kn_265_exact or ref.kn_265),
        kn_230=dict(ref.kn_265),
        kn_230_exact=dict(ref.kn_265_exact or ref.kn_265),
        wave_model="panel_dawson_wave_field_running_wf60",
        wave_backend="cupy",
    )


def test_stop_patience_early_stops_deterministically(tmp_path: Path) -> None:
    def dummy_eval(hull, work_dir: Path, base) -> CandidateMetrics:
        is_base = hull.design_hash() == base.design_hash
        gain = 0.0 if is_base else 0.002
        return _make_dummy_passing_metrics(base, hull, gain_kn=gain)

    cfg = CampaignConfig(
        iterations=10,
        population=2,
        seed=7,
        work_dir=tmp_path / "run_stop",
        tier2_top=0,
        workers=1,
        stop_patience_iters=2,
        stop_min_gain_kn=0.0005,
    )
    res = run_campaign(cfg, repo_root=REPO_ROOT, evaluator_fn=dummy_eval)
    # Iter 1 gains +0.002 (> 0.0005), iter 2 & iter 3 stay at +0.002 -> stops after iter 3.
    assert res.completed_iterations == 3
    assert res.target_iterations == 10
    assert res.provenance.get("stopped_early") is True


def test_contract_vector_preserves_frozen_groups() -> None:
    space = DesignSpace.default()
    ref = load_baseline_reference(REPO_ROOT)
    base_vec = hull_to_vector(ref.hull, space)
    topside_idx = {
        i: base_vec[i] for i, p in enumerate(space.params) if p.group == "topsides"
    }
    perturbed = list(base_vec)
    for i in range(len(perturbed)):
        if i not in topside_idx:
            perturbed[i] += 0.25 * space.params[i].scale
    out = _contract_vector(perturbed, base_vec, 0.5, space, topside_idx)
    for i, val in topside_idx.items():
        assert out[i] == val


def test_cli_rejects_bad_gpu_devices(tmp_path: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(
        app,
        ["run", "--work-dir", str(tmp_path / "w"), "--gpu-devices", "bad"],
    )
    assert res.exit_code == 2


def test_proposal_gate_repair_runs_precheck_and_records_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("rsi.loop.check_fast_waterline_hollow", lambda _h: (True, {}))
    stage2_calls = {"count": 0}

    def fake_geom(hull, base):
        stage2_calls["count"] += 1
        # Fail the initial 4-candidate Stage-2 chunk so contraction repair runs.
        if stage2_calls["count"] <= 4:
            return False, ("entry_pinch_deg",), {}
        return True, (), {}

    monkeypatch.setattr("rsi.loop.check_geometric_proposal_gates", fake_geom)

    def dummy_eval(hull, work_dir: Path, base) -> CandidateMetrics:
        is_base = hull.design_hash() == base.design_hash
        return _make_dummy_passing_metrics(base, hull, gain_kn=(0.0 if is_base else 0.001))

    cfg = CampaignConfig(
        iterations=1,
        population=2,
        seed=11,
        work_dir=tmp_path / "run_repair",
        tier2_top=0,
        workers=1,
        proposal_gate_repair=True,
    )
    res = run_campaign(cfg, repo_root=REPO_ROOT, evaluator_fn=dummy_eval)
    assert res.completed_iterations == 1
    assert res.proposal_summary["stage1_checked"] >= 2
    assert res.proposal_summary["stage2_checked"] >= 2
    assert res.proposal_summary["stage2_repaired"] >= 1
    assert res.proposal_summary["passed_to_full_eval"] == 2


def test_gpu_executor_devices_and_procs_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from rsi.loop import GPU_PANEL_PROCS_ENV, _gpu_executor_devices, _gpu_panel_procs

    # One process on one card: the parent solves by itself, as before.
    assert _gpu_executor_devices(None, 1) == ()
    assert _gpu_executor_devices((0,), 1) == ()
    # Two cards, one process each: unchanged behaviour of --gpu-devices 0,1.
    assert _gpu_executor_devices((0, 1), 1) == (0, 1)
    # Several processes share a card; without --gpu-devices that card is device 0.
    assert _gpu_executor_devices(None, 3) == (0, 0, 0)
    assert _gpu_executor_devices((1,), 2) == (1, 1)
    # one process on a card that is not the default one: it must run there, not in the parent
    assert _gpu_executor_devices((1,), 1) == (1,)
    assert _gpu_executor_devices((3,), 1) == (3,)
    assert _gpu_executor_devices((0, 1), 2) == (0, 0, 1, 1)

    monkeypatch.delenv(GPU_PANEL_PROCS_ENV, raising=False)
    assert _gpu_panel_procs() == 1
    monkeypatch.setenv(GPU_PANEL_PROCS_ENV, "4")
    assert _gpu_panel_procs() == 4
    for bad in ("0", "-1", "two"):
        monkeypatch.setenv(GPU_PANEL_PROCS_ENV, bad)
        with pytest.raises(ValueError):
            _gpu_panel_procs()
