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
from rsi.gates import (
    GATES_VERSION,
    PROBEABLE_GATES,
    GateRelaxation,
    evaluate_gates,
    relaxation_usage,
)
from rsi.genome import DesignSpace
from rsi.loop import (
    CampaignConfig,
    ResumeStateError,
    _build_surrogate_dataset,
    _metrics_summary_for_ledger,
    run_campaign,
)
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
    assert GATES_VERSION == "15"
    r = GateRelaxation(gate="entry_zone_turn_deg", delta=0.03)
    assert r.to_dict() == {
        "gates": [{"gate": "entry_zone_turn_deg", "delta": 0.03, "direction": "upper", "unit": "deg"}]
    }
    assert r.gates == ("entry_zone_turn_deg",)
    assert r.delta_for("entry_zone_turn_deg") == 0.03
    assert r.delta_for("gm_225_cm") == 0.0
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


@pytest.mark.parametrize(
    "relaxation",
    [
        GateRelaxation("kayakgen_waterline_hollow", 0.02),
        GateRelaxation(["gm_225_cm", "kayakgen_waterline_hollow", "lcb_225_mm"], [0.1, 0.02, 1.0]),
    ],
    ids=["single", "multi"],
)
def test_fast_tier0_allows_waterline_hollow_up_to_relaxed_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relaxation: GateRelaxation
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
        gate_relaxation=relaxation,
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
        mesh_info={
            "reference": {"design_hash": ref.design_hash},
            "solver_identity": {"reference_interfoam_sha256": "a" * 64, "candidate_interfoam_sha256": "a" * 64},
        },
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
        # lists of unequal length
        ["--relax-gate", "gm_225_cm,gz_225_10_mm", "--relax-by", "0.12"],
        ["--relax-gate", "gm_225_cm", "--relax-by", "0.12,0.3"],
        # a gate named twice
        ["--relax-gate", "gm_225_cm,gm_225_cm", "--relax-by", "0.12,0.3"],
        # empty or non-numeric items
        ["--relax-gate", "gm_225_cm,", "--relax-by", "0.12,0.3"],
        ["--relax-gate", "gm_225_cm,gz_225_10_mm", "--relax-by", "0.12,"],
        ["--relax-gate", "gm_225_cm,gz_225_10_mm", "--relax-by", "0.12,abc"],
        ["--relax-gate", "gm_225_cm,gz_225_10_mm", "--relax-by", "0.12,-0.3"],
    ):
        res = runner.invoke(app, ["run", "--work-dir", str(tmp_path / "w"), *extra])
        assert res.exit_code == 2, extra
    assert not (tmp_path / "w").exists()


STABILITY_GATES = ("gm_225_cm", "gz_225_10_mm", "gz_225_20_mm", "gz_225_30_mm")


def test_cli_relax_gate_lists_reach_the_campaign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[CampaignConfig] = []

    def fake_run(cfg: CampaignConfig) -> None:
        seen.append(cfg)
        raise ValueError("stop after parsing")

    monkeypatch.setattr("rsi.cli.run_campaign", fake_run)
    runner = CliRunner()
    for extra, expected in (
        (
            ["--relax-gate", "entry_zone_turn_deg", "--relax-by", "0.03"],
            GateRelaxation("entry_zone_turn_deg", 0.03),
        ),
        (
            # given out of the canonical order, with spaces after the commas
            ["--relax-gate", "gz_225_30_mm, gm_225_cm,gz_225_10_mm,gz_225_20_mm", "--relax-by", "0.4, 0.12,0.3,0.35"],
            GateRelaxation(STABILITY_GATES, [0.12, 0.3, 0.35, 0.4]),
        ),
    ):
        res = runner.invoke(app, ["run", "--work-dir", str(tmp_path / "w"), *extra])
        assert res.exit_code == 1, res.output
        assert "stop after parsing" in res.output
        assert seen[-1].gate_relaxation == expected
    assert seen[-1].gate_relaxation.deltas == (
        ("gm_225_cm", 0.12),
        ("gz_225_10_mm", 0.3),
        ("gz_225_20_mm", 0.35),
        ("gz_225_30_mm", 0.4),
    )


def test_multi_gate_relaxation_spec_forms_and_errors() -> None:
    multi = GateRelaxation(["gz_225_10_mm", "gm_225_cm", "catch_width_mm"], [0.3, 0.12, 1.5])
    # canonical order is the order of PROBEABLE_GATES, whatever order was written
    assert multi.gates == ("catch_width_mm", "gm_225_cm", "gz_225_10_mm")
    assert list(PROBEABLE_GATES).index("catch_width_mm") < list(PROBEABLE_GATES).index("gm_225_cm")
    assert multi == GateRelaxation(["catch_width_mm", "gm_225_cm", "gz_225_10_mm"], [1.5, 0.12, 0.3])
    assert multi == GateRelaxation({"gm_225_cm": 0.12, "gz_225_10_mm": 0.3, "catch_width_mm": 1.5})
    assert multi != GateRelaxation(["catch_width_mm", "gm_225_cm", "gz_225_10_mm"], [1.5, 0.12, 0.31])
    assert multi != GateRelaxation(["catch_width_mm", "gm_225_cm"], [1.5, 0.12])
    assert (multi.delta_for("catch_width_mm"), multi.delta_for("gm_225_cm")) == (1.5, 0.12)
    assert multi.delta_for("gz_225_10_mm") == 0.3
    assert multi.delta_for("gz_225_20_mm") == 0.0

    raw = multi.to_dict()
    assert raw == {
        "gates": [
            {"gate": "catch_width_mm", "delta": 1.5, "direction": "upper", "unit": "mm"},
            {"gate": "gm_225_cm", "delta": 0.12, "direction": "lower", "unit": "cm"},
            {"gate": "gz_225_10_mm", "delta": 0.3, "direction": "lower", "unit": "mm"},
        ]
    }
    assert GateRelaxation.from_dict(json.loads(json.dumps(raw))) == multi

    # the single-gate form written by the first probe campaigns still reads
    old_form = {"gate": "entry_zone_turn_deg", "delta": 0.03, "direction": "upper", "unit": "deg"}
    assert GateRelaxation.from_dict(old_form) == GateRelaxation("entry_zone_turn_deg", 0.03)
    assert GateRelaxation.from_dict({"gate": "gm_225_cm", "delta": 0.12}).deltas == (("gm_225_cm", 0.12),)

    for bad_args in (
        (["gm_225_cm", "gm_225_cm"], [0.1, 0.2]),  # duplicate
        (["gm_225_cm", "gz_225_10_mm"], [0.1]),  # unequal length
        (["gm_225_cm"], [0.1, 0.2]),
        (["gm_225_cm", "gz_225_10_mm"], 0.1),  # one delta for two gates
        ("gm_225_cm", [0.1]),
        ("gm_225_cm", None),
        ([], []),
        (["gm_225_cm", "nonexistent_gate"], [0.1, 0.2]),
        (["gm_225_cm", "gz_225_10_mm"], [0.1, 0.0]),
        (["gm_225_cm", "gz_225_10_mm"], [0.1, float("nan")]),
        ({"gm_225_cm": 0.1}, [0.1]),
    ):
        with pytest.raises(ValueError):
            GateRelaxation(*bad_args)
    for bad_raw in (
        {},
        {"gates": []},
        {"gates": "gm_225_cm"},
        {"gates": [{"gate": "gm_225_cm"}]},
        {"gates": [{"gate": "gm_225_cm", "delta": 0.1}, {"gate": "gm_225_cm", "delta": 0.1}]},
        {"gate": "gm_225_cm"},
    ):
        with pytest.raises(ValueError):
            GateRelaxation.from_dict(bad_raw)


def _low_stability_metrics(ref, base_ok: CandidateMetrics, drops: dict[str, float]) -> CandidateMetrics:
    """225 lb GM (cm) and GZ (mm) set below the frozen floor by the given amounts."""
    floors = ref.floors
    gz = [float(v) for v in floors.gz_225_mm]
    for idx, deg in enumerate((10, 20, 30)):
        gz[idx] -= drops.get(f"gz_225_{deg}_mm", 0.0)
    load = replace(
        base_ok.loads[225],
        gm_cm=float(floors.gm_225_cm_exact) - drops.get("gm_225_cm", 0.0),
        gz_mm=tuple(gz),
    )
    return replace(base_ok, loads={**base_ok.loads, 225: load})


def test_evaluate_gates_relaxes_every_listed_gate_and_reports_usage() -> None:
    ref = load_baseline_reference(REPO_ROOT)
    base_ok = _passing_metrics(ref, ref.hull)
    drops = {"gm_225_cm": 0.08, "gz_225_10_mm": 0.2, "gz_225_20_mm": 0.25, "gz_225_30_mm": 0.0}
    cand = replace(
        _low_stability_metrics(ref, base_ok, drops),
        entry_zone_max_turn_deg=float(ref.fairness.entry_zone_turn_max_deg) + 0.01,
    )

    strict = evaluate_gates(cand, ref)
    assert sorted(v.gate for v in strict.violations) == [
        "entry_zone_turn_deg",
        "gm_225_cm",
        "gz_225_10_mm",
        "gz_225_20_mm",
    ]
    assert not any(k.startswith("probe_") for k in strict.reported)

    arm = GateRelaxation(
        [*STABILITY_GATES, "entry_zone_turn_deg", "catch_width_mm"],
        [0.12, 0.3, 0.3, 0.4, 0.03, 1.0],
    )
    relaxed = evaluate_gates(cand, ref, gate_relaxation=arm)
    assert relaxed.passed is True
    assert relaxed.reported["probe_unrelaxed_passed"] == 0.0

    # Used = amount beyond the unrelaxed limit (floor minus the gate's own tolerance), 0 if within.
    from rsi.gates import GM_TOL_CM, GZ_TOL_MM

    used = {g: relaxed.reported[f"probe_used_{g}"] for g in arm.gates}
    assert used["gm_225_cm"] == pytest.approx(0.08 - GM_TOL_CM, abs=1e-9)
    assert used["gz_225_10_mm"] == pytest.approx(0.2 - GZ_TOL_MM, abs=1e-9)
    assert used["gz_225_20_mm"] == pytest.approx(0.25 - GZ_TOL_MM, abs=1e-9)
    assert used["gz_225_30_mm"] == 0.0
    assert used["entry_zone_turn_deg"] == pytest.approx(0.01, abs=1e-9)
    assert used["catch_width_mm"] == 0.0
    assert all(0.0 <= used[g] <= arm.delta_for(g) for g in arm.gates)
    # the same figures from the unrelaxed report, and from the relaxed margins (delta - margin)
    assert relaxation_usage(strict, arm) == used
    for g in arm.gates:
        assert max(0.0, arm.delta_for(g) - relaxed.margins[g]) == pytest.approx(used[g], abs=1e-9)
    # they survive serialisation into a ledger record
    assert relaxed.to_dict()["reported"]["probe_used_gm_225_cm"] == used["gm_225_cm"]

    # Leaving one needed gate out of the list leaves exactly that gate violated.
    for left_out in ("gm_225_cm", "gz_225_10_mm", "gz_225_20_mm", "entry_zone_turn_deg"):
        kept = [g for g in arm.gates if g != left_out]
        part = evaluate_gates(
            cand, ref, gate_relaxation=GateRelaxation(kept, [arm.delta_for(g) for g in kept])
        )
        assert [v.gate for v in part.violations] == [left_out]

    # A relaxation that is too small fails, and the usage shows the excess over the delta.
    tight = GateRelaxation(arm.gates, [0.05 if g == "gm_225_cm" else arm.delta_for(g) for g in arm.gates])
    too_far = evaluate_gates(cand, ref, gate_relaxation=tight)
    assert [v.gate for v in too_far.violations] == ["gm_225_cm"]
    assert too_far.reported["probe_used_gm_225_cm"] > 0.05

    # The unrelaxed verdict of a hull that needs none of it is unchanged, and it used nothing.
    idle = evaluate_gates(base_ok, ref, gate_relaxation=arm)
    assert idle.passed is True
    assert idle.reported["probe_unrelaxed_passed"] == 1.0
    assert {idle.reported[f"probe_used_{g}"] for g in arm.gates} == {0.0}
    assert idle.margins["gm_225_cm"] == pytest.approx(evaluate_gates(base_ok, ref).margins["gm_225_cm"] + 0.12)


def test_relaxation_usage_is_none_where_the_gate_was_not_measured() -> None:
    ref = load_baseline_reference(REPO_ROOT)
    base_ok = _passing_metrics(ref, ref.hull)
    arm = GateRelaxation([*STABILITY_GATES, "l4_m_min", "seakeeping_gm_t_cm"], [0.12, 0.3, 0.3, 0.4, 0.01, 0.2])

    # missing GM value: the gate fails with a placeholder margin, which is not a usage
    no_gm = replace(base_ok, loads={**base_ok.loads, 225: replace(base_ok.loads[225], gm_cm=None)})
    rep = evaluate_gates(no_gm, ref, gate_relaxation=arm)
    assert "gm_225_cm" in [v.gate for v in rep.violations]
    assert rep.reported["probe_used_gm_225_cm"] is None
    assert rep.reported["probe_used_gz_225_10_mm"] == 0.0
    # no Tier 2 seakeeping result was given
    assert rep.reported["probe_used_seakeeping_gm_t_cm"] is None

    # a hull stopped before hydrostatics has no stability reading at all
    early = evaluate_gates(replace(base_ok, l4_m=5.435), ref, gate_relaxation=arm, stage_scope="geometric_gates")
    assert early.passed is True
    assert early.reported["probe_unrelaxed_passed"] == 0.0
    assert early.reported["probe_used_l4_m_min"] == pytest.approx(0.007, abs=1e-9)
    assert all(early.reported[f"probe_used_{g}"] is None for g in STABILITY_GATES)

    # an invalid evaluation reports nothing
    invalid = evaluate_gates(replace(base_ok, valid=False, error="boom"), ref, gate_relaxation=arm)
    assert invalid.passed is False
    assert relaxation_usage(invalid, arm) == {g: None for g in arm.gates}


def _seak_pass(ref, *, gm_t_cm: float | None = None) -> SeakeepingMetrics:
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
    return SeakeepingMetrics(
        valid=True,
        error=None,
        quick=False,
        elapsed_s=1.0,
        gm_t_cm=ref.capytaine.gm_t_cm if gm_t_cm is None else gm_t_cm,
        roll_period_s=ref.capytaine.roll_period_s,
        rows=rows,
    )


def _cfd_pass(ref, tmp_path: Path) -> CfdMetrics:
    return CfdMetrics(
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
        mesh_info={
            "reference": {"design_hash": ref.design_hash},
            "solver_identity": {"reference_interfoam_sha256": "a" * 64, "candidate_interfoam_sha256": "a" * 64},
        },
    )


def test_seakeeping_gm_t_is_strict_unless_named() -> None:
    ref = load_baseline_reference(REPO_ROOT)
    base_ok = _passing_metrics(ref, ref.hull)
    seak_ok = _seak_pass(ref)
    assert evaluate_gates(base_ok, ref, seakeeping=seak_ok).passed is True
    seak_low = _seak_pass(ref, gm_t_cm=ref.capytaine.gm_t_cm - 0.15)

    assert [v.gate for v in evaluate_gates(base_ok, ref, seakeeping=seak_low).violations] == [
        "seakeeping_gm_t_cm"
    ]
    # relaxing the hydrostatic GM does not relax the BEM GM
    only_gm = evaluate_gates(
        base_ok, ref, seakeeping=seak_low, gate_relaxation=GateRelaxation("gm_225_cm", 0.5)
    )
    assert [v.gate for v in only_gm.violations] == ["seakeeping_gm_t_cm"]
    both = GateRelaxation(["gm_225_cm", "seakeeping_gm_t_cm"], [0.5, 0.12])
    rep = evaluate_gates(base_ok, ref, seakeeping=seak_low, gate_relaxation=both)
    assert rep.passed is True
    from rsi.gates import CAPYTAINE_GM_T_TOL_CM

    assert rep.reported["probe_used_seakeeping_gm_t_cm"] == pytest.approx(
        0.15 - CAPYTAINE_GM_T_TOL_CM, abs=1e-9
    )
    assert rep.reported["probe_used_gm_225_cm"] == 0.0


def test_surrogate_bounds_move_for_every_relaxed_gate() -> None:
    ref = load_baseline_reference(REPO_ROOT)
    space = DesignSpace.default()
    # as read back from ledger.jsonl
    m_raw = json.loads(json.dumps(_metrics_summary_for_ledger(_passing_metrics(ref, ref.hull))))
    vec = [0.0] * len(space.params)
    ledger = [
        {"status": "evaluated", "design_hash": f"h{i}", "vector": vec, "metrics": m_raw}
        for i in range(len(space.params) + 12)
    ]

    def bounds(relax: GateRelaxation | None) -> dict[str, tuple[float | None, float | None]]:
        ds = _build_surrogate_dataset(space, ref, ledger, gate_relaxation=relax)
        assert ds is not None
        return {name: (lo, hi) for name, lo, hi, _ in ds[1]}

    strict = bounds(None)
    arm = GateRelaxation(
        [*STABILITY_GATES, "catch_width_mm", "lcb_225_mm", "l4_m_min"], [0.12, 0.3, 0.35, 0.4, 1.5, 2.0, 0.01]
    )
    relaxed = bounds(arm)
    lower_moves = {
        "gm_225": 0.12,
        "gz_225_0": 0.3,
        "gz_225_1": 0.35,
        "gz_225_2": 0.4,
        "l4_m": 0.01,
    }
    upper_moves = {"lcb_225_mm": 2.0, **{f"catch_{i}": 1.5 for i in range(len(ref.floors.catch_widths_mm))}}
    assert len(upper_moves) > 1
    for name, (lo, hi) in strict.items():
        r_lo, r_hi = relaxed[name]
        if name in lower_moves:
            assert r_lo == pytest.approx(lo - lower_moves[name], abs=1e-12), name
            assert r_hi == hi
        elif name in upper_moves:
            assert r_hi == pytest.approx(hi + upper_moves[name], abs=1e-12), name
            if name == "lcb_225_mm":
                assert r_lo == pytest.approx(lo - 2.0, abs=1e-12)
        else:
            assert (r_lo, r_hi) == (lo, hi), name
    assert set(lower_moves) | set(upper_moves) <= set(strict)


def test_multi_gate_campaign_ledger_resume_tier2_and_promote_refusal(tmp_path: Path) -> None:
    ref = load_baseline_reference(REPO_ROOT)
    drops = {"gm_225_cm": 0.08, "gz_225_10_mm": 0.2}

    def dummy_eval(hull, _work_dir: Path, base) -> CandidateMetrics:
        is_base = hull.design_hash() == base.design_hash
        ok = _passing_metrics(base, hull, gain_kn=(0.0 if is_base else 0.002))
        # every non-baseline hull spends stability the unrelaxed gates do not allow
        return ok if is_base else _low_stability_metrics(base, ok, drops)

    arm = GateRelaxation(STABILITY_GATES, [0.12, 0.3, 0.3, 0.4])
    work_dir = tmp_path / "arm_run"

    def cfg(**kw) -> CampaignConfig:
        return CampaignConfig(
            **{
                "iterations": 1,
                "population": 2,
                "seed": 19,
                "work_dir": work_dir,
                "tier2_top": 1,
                "workers": 1,
                "frozen_groups": ("topsides",),
                "gate_relaxation": arm,
                **kw,
            }
        )

    fns = {
        "repo_root": REPO_ROOT,
        "evaluator_fn": dummy_eval,
        "seakeeping_fn": lambda _h, _d, base: _seak_pass(base),
        "cfd_fn": lambda _h, _d, base: _cfd_pass(base, tmp_path),
    }
    res = run_campaign(cfg(), **fns)
    assert res.provenance["analysis_mode"] == "gate_probe"
    assert res.provenance["promotion_ineligible"] is True
    assert res.provenance["gate_relaxation"] == arm.to_dict()
    assert json.loads((work_dir / "probe_provenance.json").read_text())["gate_relaxation"] == arm.to_dict()

    rows = [
        json.loads(ln)
        for ln in (work_dir / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    cand_rows = [r for r in rows if r["design_hash"] != ref.design_hash and r.get("gate_report")]
    assert cand_rows
    from rsi.gates import GM_TOL_CM

    for row in rows:
        assert GateRelaxation.from_dict(row["provenance"]["gate_relaxation"]) == arm
    for row in cand_rows:
        rep = row["gate_report"]
        assert rep["passed"] is True
        assert rep["reported"]["probe_unrelaxed_passed"] == 0.0
        assert rep["reported"]["probe_used_gm_225_cm"] == pytest.approx(0.08 - GM_TOL_CM, abs=1e-9)
        assert rep["reported"]["probe_used_gz_225_30_mm"] == 0.0
    # Tier 2 keeps the campaign's relaxation: the verified hull is not failed on the stability
    # gates it was allowed to cross.
    t2_rows = [r for r in rows if r["provenance"].get("stage") == "tier2_verification"]
    assert t2_rows and all(r["tier2_passed"] is True for r in t2_rows)
    assert all(r["gate_report"]["reported"]["probe_unrelaxed_passed"] == 0.0 for r in t2_rows)

    # Resume: the same gates written in another order are the same campaign...
    same = GateRelaxation(list(reversed(STABILITY_GATES)), [0.4, 0.3, 0.3, 0.12])
    res2 = run_campaign(cfg(iterations=2, resume=True, gate_relaxation=same), **fns)
    assert res2.provenance["gate_relaxation"] == arm.to_dict()
    # ...a different delta, a subset, or no relaxation are not.
    for other in (
        GateRelaxation(STABILITY_GATES, [0.12, 0.3, 0.3, 0.5]),
        GateRelaxation(STABILITY_GATES[:3], [0.12, 0.3, 0.3]),
        GateRelaxation("gm_225_cm", 0.12),
        None,
    ):
        with pytest.raises(ResumeStateError, match="gate_relaxation mismatch"):
            run_campaign(cfg(iterations=3, resume=True, gate_relaxation=other), **fns)
        # a refused resume leaves the campaign's own record alone
        stored = json.loads((work_dir / "probe_provenance.json").read_text(encoding="utf-8"))
        assert stored["gate_relaxation"] == arm.to_dict()

    pass_metrics = _passing_metrics(ref, ref.hull, gain_kn=0.002)
    for target in (
        work_dir / "best_candidate.hull.json",
        Path(cand_rows[0]["hull_path"]),
    ):
        for apply in (False, True):
            rep = promote_candidate(
                target,
                tmp_path / "prom_work",
                repo_root=REPO_ROOT,
                dry_run=not apply,
                apply=apply,
                metrics=pass_metrics,
                seakeeping=_seak_pass(ref),
                cfd=_cfd_pass(ref, tmp_path),
            )
            assert rep.promotion_eligible is False
            assert rep.applied is False
            assert "ineligible for promotion" in rep.reason
            assert all(g in rep.reason for g in STABILITY_GATES), rep.reason


def test_resume_reads_single_gate_checkpoint_in_the_old_form(tmp_path: Path) -> None:
    ref = load_baseline_reference(REPO_ROOT)

    def dummy_eval(hull, _work_dir: Path, base) -> CandidateMetrics:
        is_base = hull.design_hash() == base.design_hash
        return _passing_metrics(base, hull, gain_kn=(0.0 if is_base else 0.002))

    relax = GateRelaxation("entry_zone_turn_deg", 0.03)
    old_form = {"gate": "entry_zone_turn_deg", "delta": 0.03, "direction": "upper", "unit": "deg"}
    work_dir = tmp_path / "old_run"

    def cfg(**kw) -> CampaignConfig:
        return CampaignConfig(
            **{
                "iterations": 1,
                "population": 2,
                "seed": 19,
                "work_dir": work_dir,
                "tier2_top": 0,
                "workers": 1,
                "frozen_groups": ("topsides",),
                "gate_relaxation": relax,
                **kw,
            }
        )

    run_campaign(cfg(), repo_root=REPO_ROOT, evaluator_fn=dummy_eval)

    # Rewrite every stored spec to the form the first probe campaigns wrote.
    def downgrade(node):
        if isinstance(node, dict):
            return {
                k: (old_form if k == "gate_relaxation" and v is not None else downgrade(v))
                for k, v in node.items()
            }
        if isinstance(node, list):
            return [downgrade(v) for v in node]
        return node

    n_rewritten = 0
    for path in sorted(work_dir.rglob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        new = downgrade(raw)
        if new != raw:
            path.write_text(json.dumps(new), encoding="utf-8")
            n_rewritten += 1
    ledger = work_dir / "ledger.jsonl"
    ledger.write_text(
        "".join(
            json.dumps(downgrade(json.loads(ln))) + "\n"
            for ln in ledger.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ),
        encoding="utf-8",
    )
    state = json.loads((work_dir / "state.json").read_text(encoding="utf-8"))
    assert state["provenance"]["gate_relaxation"] == old_form
    assert n_rewritten >= 2

    with pytest.raises(ResumeStateError, match="gate_relaxation mismatch"):
        run_campaign(
            cfg(iterations=2, resume=True, gate_relaxation=GateRelaxation("entry_zone_turn_deg", 0.04)),
            repo_root=REPO_ROOT,
            evaluator_fn=dummy_eval,
        )
    res = run_campaign(cfg(iterations=2, resume=True), repo_root=REPO_ROOT, evaluator_fn=dummy_eval)
    assert res.provenance["gate_relaxation"] == relax.to_dict()

    # promote still refuses a hull whose only record is in the old form
    best = work_dir / "best_candidate.hull.json"
    for path in work_dir.rglob("probe_provenance.json"):
        path.write_text(
            json.dumps({"analysis_mode": "gate_probe", "promotion_ineligible": True, "gate_relaxation": old_form}),
            encoding="utf-8",
        )
    rep = promote_candidate(
        best,
        tmp_path / "prom_work",
        repo_root=REPO_ROOT,
        dry_run=True,
        apply=False,
        metrics=_passing_metrics(ref, ref.hull, gain_kn=0.002),
        seakeeping=_seak_pass(ref),
        cfd=_cfd_pass(ref, tmp_path),
    )
    assert rep.promotion_eligible is False
    assert "gate=entry_zone_turn_deg, delta=0.03" in rep.reason


def test_python_m_rsi_cli_runs_the_app() -> None:
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "-m", "rsi.cli", "run", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert out.returncode == 0, out.stderr
    assert "--relax-gate" in out.stdout
