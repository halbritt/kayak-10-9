"""Tests for analysis-only gate-cost probes and promotion refusal."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from rsi.baseline import load_baseline_reference
from rsi.cli import app
from rsi.evaluator import CandidateMetrics, LoadEvalMetrics, prepare_tier0_tier1_cpu
from rsi.fidelity import CfdMetrics, SeakeepingMetrics, resolve_openfoam_bashrc
from rsi.gates import GATES_VERSION, GateRelaxation, evaluate_gates
from rsi.loop import CampaignConfig, ResumeStateError, run_campaign
from rsi.promote import promote_candidate


REPO_ROOT = Path(__file__).resolve().parents[1]


def _passing_metrics(ref, hull, *, gain_kn: float = 0.002) -> CandidateMetrics:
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
        waterline_hollow_max_deg=0.0,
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
        wave_model="panel_dawson_3grid",
        wave_backend="cupy",
    )


def test_gate_relaxation_validation_and_gates_version_unchanged() -> None:
    assert GATES_VERSION == "13"
    r = GateRelaxation(gate="entry_zone_turn_deg", delta=0.03)
    assert r.direction == "upper"
    assert r.unit == "deg"
    assert GateRelaxation.from_dict(r.to_dict()) == r

    for bad_gate, bad_delta in (
        ("nonexistent_gate", 0.1),
        ("entry_zone_turn_deg", 0.0),
        ("entry_zone_turn_deg", -0.01),
        ("entry_zone_turn_deg", float("nan")),
        ("entry_zone_turn_deg", float("inf")),
    ):
        with pytest.raises(ValueError):
            GateRelaxation(gate=bad_gate, delta=bad_delta)


def test_evaluate_gates_relaxes_only_named_gate() -> None:
    ref = load_baseline_reference(REPO_ROOT)
    base_ok = _passing_metrics(ref, ref.hull)

    # Check unrelaxed passes and reports no probe marker when gate_relaxation is None
    g_ctrl = evaluate_gates(base_ok, ref)
    assert g_ctrl.passed is True
    assert "probe_unrelaxed_passed" not in g_ctrl.reported

    base_gm = float(ref.floors.gm_225_cm_exact)
    loads_low_gm = {
        **base_ok.loads,
        225: replace(base_ok.loads[225], gm_cm=base_gm - 0.03),
    }

    cases = [
        ("entry_zone_turn_deg", 0.03, replace(base_ok, entry_zone_max_turn_deg=0.045)),
        ("kayakgen_waterline_hollow", 0.02, replace(base_ok, waterline_hollow_max_deg=0.032)),
        ("gm_225_cm", 0.05, replace(base_ok, loads=loads_low_gm)),
        ("forebody_keel_groove_mm", 0.05, replace(base_ok, forebody_max_keel_groove_mm=0.03)),
        ("l4_m_min", 0.015, replace(base_ok, l4_m=5.430)),
    ]

    for gate_name, delta, cand in cases:
        strict = evaluate_gates(cand, ref)
        assert [v.gate for v in strict.violations] == [gate_name]

        relaxed = evaluate_gates(
            cand, ref, gate_relaxation=GateRelaxation(gate=gate_name, delta=delta)
        )
        assert relaxed.passed is True
        assert relaxed.reported["probe_unrelaxed_passed"] == 0.0

        # Relaxing a different gate must NOT pass this candidate
        other_gate = "l4_m_min" if gate_name != "l4_m_min" else "entry_zone_turn_deg"
        other = evaluate_gates(
            cand, ref, gate_relaxation=GateRelaxation(gate=other_gate, delta=0.02)
        )
        assert [v.gate for v in other.violations] == [gate_name]


def test_fast_tier0_allows_waterline_hollow_up_to_relaxed_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = load_baseline_reference(REPO_ROOT, with_panel_wave_reference=False)

    def fake_form(*_args, **_kwargs):
        return SimpleNamespace(
            class_length_beam_ratio=10.89,
            waterline_hollow_max_deg=0.031,
            plan_hollow_max_deg=0.0,
            upper_hollow_max_deg=0.0,
            upper_knuckle_max_deg=0.0,
            waterline_knuckle_max_deg=0.0,
            foot_clear_height_m=0.30,
            foot_clear_width_m=0.32,
            catch_zone_max_beam_m=0.40,
            catch_zone_max_upper_beam_m=0.38,
        )

    monkeypatch.setattr("rsi.evaluator.evaluate_form_metrics", fake_form)

    m_strict, _ = prepare_tier0_tier1_cpu(
        ref.hull, tmp_path / "strict", ref, skip_resistance=True, fast_tier0=True
    )
    assert m_strict.valid is False
    assert "fast_tier0 waterline_hollow_max_deg=0.0310 >= 0.0250" in str(m_strict.error)

    import sys

    if str(REPO_ROOT / "cad") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "cad"))
    import deck_geometry

    monkeypatch.setattr(
        deck_geometry,
        "SculptedKayakSurface",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("stop_after_fast_tier0")),
    )
    m_rel, _ = prepare_tier0_tier1_cpu(
        ref.hull,
        tmp_path / "relaxed",
        ref,
        skip_resistance=True,
        fast_tier0=True,
        gate_relaxation=GateRelaxation("kayakgen_waterline_hollow", 0.02),
    )
    # Passed fast_tier0 screen and proceeded to SculptedKayakSurface build
    assert "stop_after_fast_tier0" in str(m_rel.error)


def test_probe_campaign_provenance_resume_and_promote_refusal(tmp_path: Path) -> None:
    ref = load_baseline_reference(REPO_ROOT)

    def dummy_eval(hull, _work_dir: Path, base) -> CandidateMetrics:
        is_base = hull.design_hash() == base.design_hash
        return _passing_metrics(base, hull, gain_kn=(0.0 if is_base else 0.002))

    work_dir = tmp_path / "probe_run"
    relax = GateRelaxation("entry_zone_turn_deg", 0.03)
    res = run_campaign(
        CampaignConfig(
            iterations=1,
            population=2,
            seed=19,
            work_dir=work_dir,
            tier2_top=0,
            workers=1,
            frozen_groups=("topsides",),
            gate_relaxation=relax,
        ),
        repo_root=REPO_ROOT,
        evaluator_fn=dummy_eval,
    )
    assert res.provenance["analysis_mode"] == "gate_probe"
    assert res.provenance["promotion_ineligible"] is True
    assert res.provenance["gate_relaxation"] == relax.to_dict()
    assert (work_dir / "probe_provenance.json").is_file()
    assert (work_dir / "candidates" / "iter001_cand000" / "probe_provenance.json").is_file()

    ledger_rows = [
        json.loads(ln)
        for ln in (work_dir / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert all(row["provenance"].get("promotion_ineligible") is True for row in ledger_rows)
    assert all(row["provenance"].get("gate_relaxation") == relax.to_dict() for row in ledger_rows)

    # Mismatched resume (no relaxation on a probe checkpoint) must refuse
    with pytest.raises(ResumeStateError, match="gate_relaxation mismatch"):
        run_campaign(
            CampaignConfig(
                iterations=2,
                population=2,
                seed=19,
                work_dir=work_dir,
                resume=True,
                frozen_groups=("topsides",),
            ),
            repo_root=REPO_ROOT,
            evaluator_fn=dummy_eval,
        )

    # Stage a fake repo and confirm promote refuses both best_candidate and candidate subdir hulls
    staged_repo = tmp_path / "repo"
    (staged_repo / "hull").mkdir(parents=True)
    orig_hull_txt = (REPO_ROOT / "hull" / "kayak-10-9.hull.json").read_text(encoding="utf-8")
    (staged_repo / "hull" / "kayak-10-9.hull.json").write_text(orig_hull_txt, encoding="utf-8")

    rows = tuple(
        {
            "speed_kn": r.speed_kn,
            "heading": r.heading,
            "sea": r.sea,
            "bow_dips_per_min": r.bow_dips_per_min,
            "roll_sig_deg": r.roll_sig_deg,
            "seat_acc_rms_ms2": r.seat_acc_rms_ms2,
            "heave_sig_cm": r.heave_sig_cm,
            "pitch_sig_deg": r.pitch_sig_deg,
        }
        for r in ref.capytaine.rows_225
    )
    seak_pass = SeakeepingMetrics(
        valid=True,
        error=None,
        quick=False,
        elapsed_s=1.0,
        gm_t_cm=ref.capytaine.gm_t_cm,
        roll_period_s=ref.capytaine.roll_period_s,
        rows=rows,
    )
    cfd_pass = CfdMetrics(
        valid=True,
        error=None,
        dry_run=False,
        elapsed_s=1.0,
        bashrc=str(resolve_openfoam_bashrc()),
        bashrc_exists=True,
        staging_dir=str(tmp_path / "cfd"),
        mode="paired_warm_start",
        speeds={
            "5.5kn": {"drag_delta_N": -0.05, "drag_delta_drift_N": 0.01},
            "6.2kn": {"drag_delta_N": -0.05, "drag_delta_drift_N": 0.01},
        },
        mesh_info={"reference": {"design_hash": ref.design_hash}},
    )

    best_path = work_dir / "best_candidate.hull.json"
    cand_path = work_dir / "candidates" / "iter001_cand000" / "candidate.hull.json"
    pass_metrics = _passing_metrics(ref, ref.hull, gain_kn=0.002)

    # Note: compare_candidate loads default repo baseline unless patched; test refusal directly against REPO_ROOT ref
    for target in (best_path, cand_path):
        rep_dry = promote_candidate(
            target,
            tmp_path / "prom_work",
            repo_root=REPO_ROOT,
            dry_run=True,
            apply=False,
            metrics=pass_metrics,
            seakeeping=seak_pass,
            cfd=cfd_pass,
        )
        assert rep_dry.promotion_eligible is False
        assert rep_dry.applied is False
        assert "entry_zone_turn_deg" in rep_dry.reason

        rep_apply = promote_candidate(
            target,
            tmp_path / "prom_work",
            repo_root=REPO_ROOT,
            dry_run=False,
            apply=True,
            metrics=pass_metrics,
            seakeeping=seak_pass,
            cfd=cfd_pass,
        )
        assert rep_apply.promotion_eligible is False
        assert rep_apply.applied is False
        assert rep_apply.passed is False
        assert "ineligible for promotion" in rep_apply.reason


def test_cli_relax_gate_validation(tmp_path: Path) -> None:
    runner = CliRunner()
    for extra in (
        ["--relax-gate", "entry_zone_turn_deg"],
        ["--relax-by", "0.03"],
        ["--relax-gate", "bad_gate", "--relax-by", "0.03"],
        ["--relax-gate", "entry_zone_turn_deg", "--relax-by", "0"],
    ):
        res = runner.invoke(app, ["run", "--work-dir", str(tmp_path / "w"), *extra])
        assert res.exit_code == 2
