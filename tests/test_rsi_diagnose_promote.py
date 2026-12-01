"""Unit tests for rsi.diagnose and rsi.promote."""

from __future__ import annotations

import atexit
from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile

from kayakgen.model.hull import Hull
from pydantic import ValidationError
import pytest

from rsi.baseline import load_baseline_reference
from rsi import finalists as fin
from rsi.diagnose import (
    aggregate_diagnostics,
    diagnose_candidate,
    diagnose_validation_error,
)
from wave_gpu import baseline_tier01_metrics
from rsi.fidelity import CfdMetrics, SeakeepingMetrics, resolve_openfoam_bashrc
from rsi.gates import evaluate_gates
from rsi.genome import DesignSpace, vector_to_hull
from rsi.promote import (
    REFERENCE_BUILDERS,
    compare_candidate,
    post_promotion_follow_up,
    promote_candidate,
    refresh_references,
    unseen_grid_check,
)

_TEST_WORK_PARENT = Path.home() / ".cache" / "kayak-10-9" / "test-work"
_TEST_WORK_PARENT.mkdir(parents=True, exist_ok=True)
TEST_WORK_ROOT = Path(tempfile.mkdtemp(prefix="diagnose_promote_", dir=_TEST_WORK_PARENT))
atexit.register(shutil.rmtree, TEST_WORK_ROOT, ignore_errors=True)


@pytest.fixture(scope="module")
def baseline_eval() -> tuple:
    ref = load_baseline_reference()
    work_dir = TEST_WORK_ROOT / "baseline_eval"
    # Gates version 17: the real evaluation on a GPU host; without one the wave term of this
    # same hull comes from the stored reference (wave_gpu.baseline_tier01_metrics), so the
    # diagnosis, comparison and promotion logic below still runs on a host with no GPU.
    metrics = baseline_tier01_metrics(ref, work_dir)
    assert metrics.valid is True, metrics.error
    return ref, metrics


def _synthetic_full_tier2(ref) -> tuple[SeakeepingMetrics, CfdMetrics]:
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
    seak = SeakeepingMetrics(
        valid=True,
        error=None,
        quick=False,
        elapsed_s=1.0,
        gm_t_cm=ref.capytaine.gm_t_cm,
        roll_period_s=ref.capytaine.roll_period_s,
        rows=rows,
    )
    cfd = CfdMetrics(
        valid=True,
        error=None,
        dry_run=False,
        elapsed_s=1.0,
        bashrc=str(resolve_openfoam_bashrc()),
        bashrc_exists=True,
        staging_dir=str(TEST_WORK_ROOT / "synthetic_cfd"),
        speeds={
            "5.5kn": ref.openfoam.speed_5_5kn.to_dict(),
            "6.2kn": ref.openfoam.speed_6_2kn.to_dict(),
        },
    )
    return seak, cfd


def _write_verification(
    path: Path, cand_hash: str, base_hash: str, *, gain_running_N: float = -0.08, ranking: bool = False
) -> Path:
    """A verify-finalists result for one hull, built by the code that writes the real one.

    The hull gains 0.08 N at 5.5 kn in the level pose and ``-gain_running_N`` in the running pose
    on both grids and in every wave-field reading; the bar verdict comes from ``fin.judge_hull``.
    """

    def table(wave: list[float]) -> dict[str, dict[str, list[float]]]:
        return {g: {key: list(wave) for key in fin.READING_KEYS} for g in fin.GRID_SPECS}

    base = {pose: table([3.0, 4.0, 6.0]) for pose in fin.POSES}
    hull = {"level": table([3.0, 4.0 - 0.08, 6.0]), "running": table([3.0, 4.0 + gain_running_N, 6.0])}
    stage1 = {
        "campaign_dir": None,
        "baseline": {"design_hash": base_hash, "hull_path": "hull/kayak-10-9.hull.json", "is_repository_baseline": True},
        "bar": fin.bar_definition(),
        "finalists": [
            {"candidate_id": "other", "design_hash": "sha256:" + "0" * 64, "hull_path": "o", "unseen_rank": 2, **fin.judge_hull(base, base, [0.0] * 3)},
            {"candidate_id": "cand", "design_hash": cand_hash, "hull_path": "c", "unseen_rank": 1, **fin.judge_hull(hull, base, [0.0] * 3)},
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stage1 if ranking else fin.build_summary(stage1, None), allow_nan=False))
    return path


def test_unseen_grid_check_reads_a_verify_finalists_result(tmp_path: Path) -> None:
    cand, base = "sha256:" + "c" * 64, "sha256:" + "b" * 64

    none = unseen_grid_check(None, cand, base)
    assert (none["ok"], none["may_apply"], none["status"], none["skipped"]) == (False, False, "missing", False)
    assert "--finalist-verification" in none["detail"] and "--skip-unseen-grid-check" in none["detail"]

    for ranking in (False, True):  # the summary and the stage-1 ranking are both accepted
        ok = unseen_grid_check(_write_verification(tmp_path / f"ok{ranking}.json", cand, base, ranking=ranking), cand, base)
        assert (ok["ok"], ok["may_apply"], ok["status"], ok["skipped"]) == (True, True, "cleared", False)
        assert ok["candidate_id"] == "cand" and ok["verification_baseline_design_hash"] == base
        assert ok["worst_dnet_at_gain_speed_N"] == pytest.approx(-0.08)
        assert ok["bar_checks"] == {"gain_running": True, "no_loss_at_5kn_running": True, "clears": True}
        assert ok["level_pose_flags"] == [] and "running pose" in ok["detail"]
    good = tmp_path / "okFalse.json"

    # A gain in the level pose only: the bar is applied in the running pose.
    one_pose = unseen_grid_check(_write_verification(tmp_path / "one.json", cand, base, gain_running_N=-0.04), cand, base)
    assert (one_pose["ok"], one_pose["may_apply"], one_pose["status"]) == (False, False, "not_cleared")
    assert "running pose" in one_pose["detail"]
    # Measured against a hull that is not the one in the repository now.
    stale = unseen_grid_check(good, cand, "sha256:" + "d" * 64)
    assert (stale["ok"], stale["status"]) == (False, "baseline_mismatch") and base in stale["detail"]
    # Another hull's result does not count for this one.
    other = unseen_grid_check(good, "sha256:" + "e" * 64, base)
    assert (other["ok"], other["status"]) == (False, "candidate_not_found")

    raw = json.loads(good.read_text())
    # A file that says "clears" without the bar checks, or that contradicts itself, is not enough.
    for tag, edit in (
        ("incomplete", lambda h: h.pop("bar_checks")),
        ("not_cleared", lambda h: h["bar_checks"].update(gain_running=False)),
        ("not_cleared", lambda h: h["bar_checks"].update(no_loss_at_5kn_running=False)),
        ("not_cleared", lambda h: h.update(clears_bar=False)),
    ):
        doc = json.loads(json.dumps(raw))
        edit(next(h for h in doc["hulls"] if h["candidate_id"] == "cand"))
        (tmp_path / "edit.json").write_text(json.dumps(doc))
        res = unseen_grid_check(tmp_path / "edit.json", cand, base)
        assert (res["ok"], res["status"]) == (False, tag), tag
    # Judged against a lower bar.
    doc = json.loads(json.dumps(raw))
    doc["bar"]["drag_bar_N"] = 0.01
    (tmp_path / "bar.json").write_text(json.dumps(doc))
    assert unseen_grid_check(tmp_path / "bar.json", cand, base)["status"] == "bar_mismatch"
    # A summary from before design hashes were written, and files that are not results at all.
    doc = json.loads(json.dumps(raw))
    for h in doc["hulls"]:
        del h["design_hash"]
    (tmp_path / "old.json").write_text(json.dumps(doc))
    old = unseen_grid_check(tmp_path / "old.json", cand, base)
    assert old["status"] == "candidate_not_found" and "panel_finalist_ranking.json" in old["detail"]
    (tmp_path / "junk.json").write_text("[1, 2")
    assert unseen_grid_check(tmp_path / "junk.json", cand, base)["status"] == "unreadable"
    (tmp_path / "list.json").write_text("{}")
    assert unseen_grid_check(tmp_path / "list.json", cand, base)["status"] == "unreadable"
    assert unseen_grid_check(tmp_path / "absent.json", cand, base)["status"] == "unreadable"

    # The skip lets --apply go ahead, is recorded, and never reads as a cleared check.
    skipped = unseen_grid_check(None, cand, base, skip=True)
    assert (skipped["ok"], skipped["may_apply"], skipped["status"], skipped["skipped"]) == (False, True, "skipped", True)
    assert skipped["status_without_skip"] == "missing"
    both = unseen_grid_check(good, cand, base, skip=True)
    assert (both["ok"], both["status"], both["skipped"]) == (True, "cleared", True)


def test_diagnose_validation_error_sheer_plan_and_ramp_order() -> None:
    ref = load_baseline_reference()
    space = DesignSpace.default()
    idx = space.index_by_name()

    vec_sheer = space.baseline_vector()
    vec_sheer[idx["sheer_max_hb_m"]] = 0.45
    with pytest.raises(ValidationError) as exc_sheer:
        vector_to_hull(vec_sheer, ref.hull, space, clamp=False)

    rep_sheer = diagnose_validation_error(exc_sheer.value, vector=vec_sheer, space=space)
    assert rep_sheer.feasible is False
    assert "validation_sheer_plan_coupled" in rep_sheer.failure_modes
    assert "topsides" in rep_sheer.primary_groups
    assert "waterline" in rep_sheer.primary_groups
    assert "sheer_max_hb_m" in rep_sheer.hints.avoid_bounds
    assert rep_sheer.hints.group_scales["topsides"] < 1.0
    json.dumps(rep_sheer.to_dict(), allow_nan=False)

    vec_ramp = space.baseline_vector()
    vec_ramp[idx["sec_side_fwd_xi"]] = 0.5
    vec_ramp[idx["sec_side_aft_xi"]] = 0.1
    with pytest.raises(ValidationError) as exc_ramp:
        vector_to_hull(vec_ramp, ref.hull, space, clamp=False)

    rep_ramp = diagnose_validation_error(exc_ramp.value, vector=vec_ramp, space=space)
    assert rep_ramp.feasible is False
    assert "validation_ramp_order" in rep_ramp.failure_modes
    assert rep_ramp.primary_groups[0] == "section"
    assert "sec_side_fwd_xi" in rep_ramp.hints.avoid_bounds
    assert "sec_side_aft_xi" in rep_ramp.hints.avoid_bounds
    json.dumps(rep_ramp.to_dict(), allow_nan=False)


def test_diagnose_draft_a1_z_min_and_fairness_violations(baseline_eval: tuple) -> None:
    ref, metrics = baseline_eval
    space = DesignSpace.default()
    idx = space.index_by_name()
    vec = space.baseline_vector()
    vec[idx["draft_a1"]] = 0.004

    bad = replace(
        metrics,
        z_min_m=-0.002,
        buttock_0075_peak_deg=4.2,
        entry_hollow_depth_mm=1.40,
        waterline_hollow_max_deg=0.05,
    )
    gate_rep = evaluate_gates(bad, ref)
    assert gate_rep.passed is False

    diag = diagnose_candidate(bad, gate_rep, vector=vec, space=space)
    assert diag.feasible is False
    assert {"keel_datum_shift", "buttock_0075_kink", "waterline_entry_hollow"} <= set(diag.failure_modes)
    assert diag.hints.preferred_directions["draft_a1"] < 0.0
    assert diag.hints.group_scales["draft"] < 1.0
    assert diag.hints.group_scales["rocker"] < 1.0
    assert diag.hints.group_scales["waterline"] < 1.0
    assert "draft_a1" in diag.hints.avoid_bounds
    json.dumps(diag.to_dict(), allow_nan=False)


def test_diagnose_stability_losses_at_the_gated_load_and_aggregate(baseline_eval: tuple) -> None:
    ref, metrics = baseline_eval
    assert metrics.loads is not None
    space = DesignSpace.default()

    # 265 and 300 lb are reported loads since gates version 9: a loss there is not a failure.
    for lb in (265, 300):
        ld = metrics.loads[lb]
        m_rep = replace(metrics, loads={**metrics.loads, lb: replace(ld, gm_cm=ld.gm_cm - 0.35)})
        assert evaluate_gates(m_rep, ref).passed is True

    reports = []
    for lb in (225,):
        loads_bad = dict(metrics.loads)
        ld = loads_bad[lb]
        loads_bad[lb] = replace(
            ld,
            gm_cm=ld.gm_cm - 0.35,
            gz_mm=(ld.gz_mm[0] - 0.4, ld.gz_mm[1] - 0.8, ld.gz_mm[2] - 1.2),
        )
        m_bad = replace(metrics, loads=loads_bad)
        g_bad = evaluate_gates(m_bad, ref)
        rep = diagnose_candidate(m_bad, g_bad, vector=space.baseline_vector(), space=space)
        assert rep.feasible is False
        assert f"stability_loss_{lb}" in rep.failure_modes
        assert rep.hints.preferred_directions["wl_a0"] > 0.0
        assert rep.hints.preferred_directions["target_beam_m"] > 0.0
        assert rep.hints.preferred_directions["sheer_max_hb_m"] > 0.0
        reports.append(rep)

    merged = aggregate_diagnostics(reports, space)
    assert merged.preferred_directions["wl_a0"] > 0.0
    assert merged.preferred_directions["target_beam_m"] > 0.0
    assert merged.preferred_directions["sheer_max_hb_m"] > 0.0
    json.dumps(merged.to_dict(), allow_nan=False)


def test_diagnose_tier2_seakeeping_and_cfd_regressions(baseline_eval: tuple) -> None:
    ref, metrics = baseline_eval
    seak, cfd = _synthetic_full_tier2(ref)

    bad_rows = tuple(
        {
            **r,
            "bow_dips_per_min": r["bow_dips_per_min"] * 1.5 + 2.0,
            "seat_acc_rms_ms2": r["seat_acc_rms_ms2"] * 1.4 + 0.3,
        }
        for r in seak.rows
    )
    seak_bad = replace(seak, rows=bad_rows)
    cfd_bad = replace(
        cfd,
        speeds={
            **cfd.speeds,
            "5.5kn": {**cfd.speeds["5.5kn"], "drag_total_N": ref.openfoam.speed_5_5kn.drag_total_N + 1.2},
        },
    )
    gate_rep = evaluate_gates(metrics, ref, seakeeping=seak_bad, cfd=cfd_bad)
    assert gate_rep.passed is False

    diag = diagnose_candidate(metrics, gate_rep, seakeeping=seak_bad, cfd=cfd_bad)
    assert "seakeeping_regression" in diag.failure_modes
    # Gates version 17: the CFD drag over the screen's limit is a reported finding, not a
    # violation, so the diagnosis that steers the search does not call it a drag regression
    # (up to version 16 it did).
    assert [v.gate for v in gate_rep.cfd_findings] == ["cfd_drag_5.5kn"]
    assert "speed_or_drag_regression" not in diag.failure_modes
    assert "topsides" in diag.primary_groups
    assert diag.hints.preferred_directions["deck_fb_fwd_scale"] > 0.0
    json.dumps(diag.to_dict(), allow_nan=False)


def test_compare_candidate_baseline_and_deltas(baseline_eval: tuple) -> None:
    ref, metrics = baseline_eval
    seak, cfd = _synthetic_full_tier2(ref)

    comp_base = compare_candidate(
        ref.hull,
        ref,
        TEST_WORK_ROOT / "compare_base",
        candidate_path=Path("hull/kayak-10-9.hull.json"),
        tier2=True,
        metrics=metrics,
        seakeeping=seak,
        cfd=cfd,
    )
    assert comp_base.passed is True
    assert comp_base.tier01_passed is True
    assert comp_base.tier2_complete is True
    assert comp_base.tier2_passed is True
    # Gates version 17: promotion no longer needs a paired CFD result; the cold screen given here
    # is reported. Up to version 16 a cold screen left the hull not eligible.
    assert comp_base.promotion_eligible is True
    assert comp_base.deltas["class_form"]["sr_4in"] == 0.0
    assert abs(comp_base.deltas["kn_225"]["mean_speed_gain_kn"]) < 1e-3
    fair_deltas = comp_base.deltas["fairness"]
    assert isinstance(fair_deltas["fwd_wl_max_turn_deg"], float)
    wl_keys = (
        "Waterlines 0.05",
        "Waterlines 0.06",
        "Waterlines 0.07",
        "Waterlines 0.08",
        "Waterlines 0.09",
        "Waterlines 0.1016",
    )
    base_fwd_wl_turn = max(
        ref.fairness.cuts[k].max_signed_turn_forward_deg
        for k in wl_keys
        if ref.fairness.cuts[k].max_signed_turn_forward_deg is not None
    )
    # Measured v0.2.3 diff = 0.000025 deg; v0.2.4 diff = 0.001386 deg because inspect_fairness
    # cuts the forward waterline over [0.701, 1.019] m while evaluator cuts [0.695, 1.023] m
    # (+6 mm aft of the bow end adds the sharper turn near x_aft = 0.695 m).
    assert abs(fair_deltas["fwd_wl_max_turn_deg"]) < 2e-3
    assert fair_deltas["fwd_wl_max_turn_deg"] == pytest.approx(
        metrics.fwd_wl_max_turn_deg - base_fwd_wl_turn,
        abs=1e-6,
    )
    fore_secs = [s for s in ref.fairness.sections if 0.11 <= s.fraction <= 0.35]
    base_fore_groove = max(s.keel_groove_mm for s in fore_secs)
    base_fore_dk = max(
        s.peak_abs_dk_ds_per_m2 for s in fore_secs if s.peak_abs_dk_ds_per_m2 is not None
    )
    assert abs(fair_deltas["forebody_max_keel_groove_mm"]) < 1e-6
    assert fair_deltas["forebody_max_keel_groove_mm"] == pytest.approx(
        metrics.forebody_max_keel_groove_mm - base_fore_groove,
        abs=1e-6,
    )
    assert abs(fair_deltas["forebody_max_abs_dk_ds"]) < 0.05
    assert fair_deltas["forebody_max_abs_dk_ds"] == pytest.approx(
        metrics.forebody_max_abs_dk_ds - base_fore_dk,
        abs=1e-4,
    )

    payload = comp_base.to_dict()
    assert "hydro_3load" in payload
    assert {"load_225", "load_265", "load_300", "kn_225"} <= set(payload["hydro_3load"])
    json.dumps(payload, allow_nan=False)

    # Perturbed failing metrics produce exact deltas and diagnostics
    bad_metrics = replace(
        metrics,
        sr_4in=11.05,
        sr_4in_exact=11.05,
        usca_4in_pct=8.40,
        usca_4in_pct_exact=8.40,
        buttock_0075_peak_deg=4.1,
    )
    comp_bad = compare_candidate(
        ref.hull,
        ref,
        TEST_WORK_ROOT / "compare_bad",
        metrics=bad_metrics,
    )
    assert comp_bad.passed is False
    assert comp_bad.promotion_eligible is False
    assert comp_bad.deltas["class_form"]["sr_4in"] == pytest.approx(11.05 - ref.sr_4in, abs=1e-4)
    # The Sound Rowers ratio is reported, not gated; the USCA beam and the fairness limit fail.
    assert {v.gate for v in comp_bad.gate_report.violations} == {"usca_4in_pct_min", "buttock_0075_peak_deg"}
    json.dumps(comp_bad.to_dict(), allow_nan=False)


def test_promote_candidate_dry_run_and_apply_strict_gating(baseline_eval: tuple) -> None:
    ref, metrics = baseline_eval
    seak, cfd = _synthetic_full_tier2(ref)

    # Stage an isolated repository copy on SSD3 so the real repo stays untouched
    staged_repo = TEST_WORK_ROOT / "staged_repo"
    if staged_repo.exists():
        shutil.rmtree(staged_repo)
    for sub in ("hull", "data", "docs"):
        shutil.copytree(Path(__file__).resolve().parents[1] / sub, staged_repo / sub)
    (staged_repo / "rsi").mkdir(parents=True, exist_ok=True)
    shutil.copy(
        Path(__file__).resolve().parents[1] / "rsi" / "panel_wave_reference.json",
        staged_repo / "rsi" / "panel_wave_reference.json",
    )

    target_hull = staged_repo / "hull" / "kayak-10-9.hull.json"
    original_bytes = target_hull.read_bytes()

    space = DesignSpace.default()
    idx = space.index_by_name()
    cand_vec = space.baseline_vector()
    cand_vec[idx["sheer_aft_exp"]] = 2.005
    cand_hull = vector_to_hull(cand_vec, ref.hull, space)
    cand_path = TEST_WORK_ROOT / "cand_promote.hull.json"
    cand_path.parent.mkdir(parents=True, exist_ok=True)
    cand_path.write_text(cand_hull.model_dump_json(indent=2) + "\n")

    # 1. Invalid combination dry_run=True & apply=True
    with pytest.raises(ValueError, match="dry_run=True and apply=True"):
        promote_candidate(
            cand_path,
            TEST_WORK_ROOT / "prom_invalid_flags",
            repo_root=staged_repo,
            dry_run=True,
            apply=True,
            metrics=metrics,
        )

    # 2. Dry-run failing Tier 0/1 gate
    failing_metrics = replace(metrics, usca_4in_pct=8.40, usca_4in_pct_exact=8.40)
    rep_fail_dry = promote_candidate(
        cand_path,
        TEST_WORK_ROOT / "prom_fail_dry",
        repo_root=staged_repo,
        dry_run=True,
        apply=False,
        metrics=failing_metrics,
    )
    assert rep_fail_dry.passed is False
    assert rep_fail_dry.applied is False
    assert target_hull.read_bytes() == original_bytes

    # 3. Dry-run passing Tier 0/1 without Tier 2
    rep_ok_dry = promote_candidate(
        cand_path,
        TEST_WORK_ROOT / "prom_ok_dry",
        repo_root=staged_repo,
        dry_run=True,
        apply=False,
        metrics=metrics,
    )
    assert rep_ok_dry.passed is True
    assert rep_ok_dry.applied is False
    assert rep_ok_dry.promotion_eligible is False
    assert target_hull.read_bytes() == original_bytes

    # 4. --apply refused without Tier 2 seakeeping, and with quick=True Capytaine. Gates version
    # 17: the CFD result is not what refuses. The two cases are refused for their seakeeping with
    # or without a CFD result, and the drag check would let them through.
    base_hash, cand_hash = ref.design_hash, cand_hull.design_hash()
    verification = _write_verification(TEST_WORK_ROOT / "verif" / "finalist_verification.json", cand_hash, base_hash)
    for tag, sk, cf in (
        ("no_tier2", None, None),
        ("quick_seak", replace(seak, quick=True), cfd),
        ("quick_seak_no_cfd", replace(seak, quick=True), None),
    ):
        rep_refused = promote_candidate(
            cand_path,
            TEST_WORK_ROOT / f"prom_refused_{tag}",
            repo_root=staged_repo,
            dry_run=False,
            apply=True,
            metrics=metrics,
            seakeeping=sk,
            cfd=cf,
            finalist_verification=verification,
        )
        assert rep_refused.applied is False, tag
        assert rep_refused.passed is False, tag
        assert rep_refused.promotion_eligible is False and "full seakeeping" in rep_refused.reason, tag
        assert rep_refused.unseen_grid_check["status"] == "cleared", tag
        assert target_hull.read_bytes() == original_bytes, tag

    # 4a. Free-surface CFD is reported and never fails or blocks a hull (gates version 17). Each
    # of these results stopped the promotion up to version 16: no CFD at all, a dry run, the cold
    # screen alone, a cold screen 1 N over the baseline, a paired result 1 N over its limit that
    # had not settled, and a paired run that left the baseline's flow state.
    over = replace(
        cfd,
        speeds={
            **cfd.speeds,
            "5.5kn": {**cfd.speeds["5.5kn"], "drag_total_N": ref.openfoam.speed_5_5kn.drag_total_N + 1.0},
        },
    )
    paired_over = _paired_cfd(+1.0, +1.0)
    paired_over = replace(
        paired_over, speeds={k: {**v, "drag_delta_drift_N": 0.5} for k, v in paired_over.speeds.items()}
    )
    left = _paired_cfd(-0.6, 0.0)
    left = replace(left, speeds={**left.speeds, "5.5kn": {**left.speeds["5.5kn"], "branch_change": True}})
    for tag, cf, findings in (
        ("no_cfd", None, []),
        ("dry_cfd", replace(cfd, dry_run=True), ["cfd_dry_run"]),
        ("passing_cold_screen", cfd, []),
        ("cold_screen_over", over, ["cfd_drag_5.5kn"]),
        (
            "paired_over_and_moving",
            paired_over,
            ["cfd_drag_delta_5.5kn", "cfd_settled_5.5kn", "cfd_drag_delta_6.2kn", "cfd_settled_6.2kn"],
        ),
        ("paired_left_the_flow_state", left, ["cfd_no_measurement_5.5kn"]),
    ):
        rep_cfd = promote_candidate(
            cand_path,
            TEST_WORK_ROOT / f"prom_cfd_{tag}",
            repo_root=staged_repo,
            dry_run=False,
            apply=True,
            metrics=metrics,
            seakeeping=seak,
            cfd=cf,
            finalist_verification=verification,
        )
        assert rep_cfd.applied is True and rep_cfd.passed is True and rep_cfd.promotion_eligible is True, tag
        assert rep_cfd.comparison.tier2_complete is True and rep_cfd.comparison.tier2_passed is True, tag
        assert [v.gate for v in rep_cfd.comparison.gate_report.cfd_findings] == findings, tag
        assert not [v for v in rep_cfd.comparison.gate_report.violations if v.gate.startswith("cfd_")], tag
        cfd_dict = rep_cfd.to_dict()
        assert [f["gate"] for f in cfd_dict["gates"]["cfd_findings"]] == findings, tag
        assert (cfd_dict["comparison"]["candidate"]["cfd"] is None) == (cf is None), tag
        if cf is not None and cf.mode == "paired_warm_start":
            # The solver identity of a paired result is still reported.
            assert cfd_dict["cfd_reference_solver"]["status"] == "match", tag
            assert cfd_dict["gates"]["reported"]["cfd_reference_interfoam_sha256"], tag
        assert Hull.model_validate_json(target_hull.read_text()).design_hash() == cand_hash, tag
        target_hull.write_bytes(original_bytes)  # put the staged repository back for the next case

    # Nothing was applied so far, so nothing is reported as left behind.
    assert rep_ok_dry.follow_up == [] and rep_ok_dry.follow_up_lines() == []
    assert rep_refused.follow_up == [] and rep_refused.to_dict()["reference_refresh"] == []
    with pytest.raises(ValueError, match="requires apply=True"):
        promote_candidate(
            cand_path,
            TEST_WORK_ROOT / "prom_refresh_dry",
            repo_root=staged_repo,
            dry_run=True,
            metrics=metrics,
            refresh_reference_files=True,
        )

    # 4b. Every Tier 0/1/2 gate passes, and --apply still refuses without the unseen-grid drag check.
    refusals = {
        "missing": None,
        "not_cleared": _write_verification(TEST_WORK_ROOT / "verif" / "one_pose.json", cand_hash, base_hash, gain_running_N=-0.04),
        "baseline_mismatch": _write_verification(TEST_WORK_ROOT / "verif" / "old_base.json", cand_hash, "sha256:" + "a" * 64),
        "candidate_not_found": _write_verification(TEST_WORK_ROOT / "verif" / "other.json", "sha256:" + "a" * 64, base_hash),
    }
    for status, verif in refusals.items():
        rep_no_check = promote_candidate(
            cand_path,
            TEST_WORK_ROOT / f"prom_unseen_{status}",
            repo_root=staged_repo,
            dry_run=False,
            apply=True,
            metrics=metrics,
            seakeeping=seak,
            cfd=_paired_cfd(0.0, 0.0),
            finalist_verification=verif,
        )
        assert rep_no_check.applied is False and rep_no_check.passed is False, status
        assert rep_no_check.promotion_eligible is True, status  # the gates themselves passed
        assert rep_no_check.unseen_grid_check["status"] == status and "unseen-grid drag check" in rep_no_check.reason
        assert target_hull.read_bytes() == original_bytes, status
        assert rep_no_check.to_dict()["unseen_grid_check_skipped"] is False
    # A dry run reports the state and refuses nothing.
    rep_dry_state = promote_candidate(
        cand_path, TEST_WORK_ROOT / "prom_unseen_dry", repo_root=staged_repo, dry_run=True,
        metrics=metrics, seakeeping=seak, cfd=_paired_cfd(0.0, 0.0),
    )
    assert rep_dry_state.passed is True and rep_dry_state.promotion_eligible is True
    assert rep_dry_state.unseen_grid_check["status"] == "missing" and rep_dry_state.unseen_grid_check["ok"] is False
    assert rep_dry_state.unseen_grid_line().startswith("unseen-grid drag check: MISSING: ")
    assert rep_dry_state.to_dict()["unseen_grid_check"]["required_for_apply"] is True
    rep_dry_ok = promote_candidate(
        cand_path, TEST_WORK_ROOT / "prom_unseen_dry", repo_root=staged_repo, dry_run=True,
        metrics=metrics, seakeeping=seak, cfd=_paired_cfd(0.0, 0.0), finalist_verification=verification,
    )
    assert rep_dry_ok.unseen_grid_check["status"] == "cleared" and rep_dry_ok.applied is False
    assert target_hull.read_bytes() == original_bytes

    # 4c. The explicit skip applies the hull and is recorded in the summary and the follow-up.
    skip_work = TEST_WORK_ROOT / "prom_unseen_skip"
    rep_skip = promote_candidate(
        cand_path, skip_work, repo_root=staged_repo, dry_run=False, apply=True,
        metrics=metrics, seakeeping=seak, cfd=_paired_cfd(0.0, 0.0), skip_unseen_grid_check=True,
    )
    assert rep_skip.applied is True and "SKIPPED" in rep_skip.reason
    skip_dict = rep_skip.to_dict()
    assert skip_dict["unseen_grid_check_skipped"] is True
    assert skip_dict["unseen_grid_check"]["status"] == "skipped" and skip_dict["unseen_grid_check"]["ok"] is False
    assert skip_dict["unseen_grid_check"]["status_without_skip"] == "missing"
    first = rep_skip.follow_up[0]
    assert first["item"] == "unseen-grid drag check" and first["status"] == "skipped"
    backup = skip_work / "backup.kayak-10-9.hull.json"
    assert backup.read_bytes() == original_bytes
    assert first["commands"] == [
        f"python -m rsi verify-finalists --baseline-hull {backup} --candidate {target_hull.resolve()} "
        f"--out-dir {skip_work / 'unseen_grid_check'}"
    ]
    assert "[SKIPPED] unseen-grid drag check" in "\n".join(rep_skip.follow_up_lines())
    target_hull.write_bytes(original_bytes)  # put the staged repository back for the next case

    # 4d. A paired CFD result against a reference built by another solver binary, or by an unknown
    # one, is reported with both digests and the finding cfd_reference_solver. Up to gates version
    # 16 it stopped the promotion; now the hull is applied. The explicit override is recorded.
    drift = {"baseline_drift_N": {"5.5kn": 0.0, "6.2kn": 0.0}}
    foreign_block = {"reference_interfoam_sha256": "b" * 64, "candidate_interfoam_sha256": "9" * 64}
    foreign = replace(_paired_cfd(0.0, 0.0), mesh_info={**drift, "solver_identity": foreign_block})
    unknown = replace(_paired_cfd(0.0, 0.0), mesh_info=drift)  # stored before identities were recorded
    for status, result in (("mismatch", foreign), ("unknown", unknown)):
        rep_foreign = promote_candidate(
            cand_path, TEST_WORK_ROOT / f"prom_foreign_{status}", repo_root=staged_repo, dry_run=False, apply=True,
            metrics=metrics, seakeeping=seak, cfd=result, finalist_verification=verification,
        )
        assert rep_foreign.applied is True and rep_foreign.passed is True and rep_foreign.promotion_eligible is True
        assert rep_foreign.comparison.gate_report.violations == (), status
        assert [v.gate for v in rep_foreign.comparison.gate_report.cfd_findings] == ["cfd_reference_solver"], status
        assert "cfd_reference_solver" in rep_foreign.reason and "reported, not a gate" in rep_foreign.reason
        foreign_dict = rep_foreign.to_dict()
        assert foreign_dict["cfd_reference_solver"]["status"] == status
        assert foreign_dict["cfd_reference_solver"]["override_requested"] is False
        assert foreign_dict["foreign_cfd_reference_allowed"] is False
        target_hull.write_bytes(original_bytes)
    allowed_work = TEST_WORK_ROOT / "prom_foreign_allowed"
    rep_allowed = promote_candidate(
        cand_path, allowed_work, repo_root=staged_repo, dry_run=False, apply=True,
        metrics=metrics, seakeeping=seak, cfd=foreign, finalist_verification=verification,
        allow_foreign_cfd_reference=True,
    )
    assert rep_allowed.applied is True and "ACCEPTED (--allow-foreign-cfd-reference)" in rep_allowed.reason
    allowed_dict = rep_allowed.to_dict()
    assert allowed_dict["foreign_cfd_reference_allowed"] is True
    assert allowed_dict["comparison"]["foreign_cfd_reference_allowed"] is True
    chk = allowed_dict["cfd_reference_solver"]
    assert (chk["status"], chk["override_requested"], chk["override_used"]) == ("mismatch", True, True)
    assert (chk["reference_interfoam_sha256"], chk["candidate_interfoam_sha256"]) == ("b" * 64, "9" * 64)
    assert allowed_dict["gates"]["reported"]["cfd_foreign_reference_allowed"] == 1.0
    assert allowed_dict["gates"]["reported"]["cfd_reference_interfoam_sha256"] == "b" * 64
    assert allowed_dict["comparison"]["candidate"]["cfd"]["mesh_info"]["solver_identity"]["foreign_reference_allowed"] is True
    first = rep_allowed.follow_up[0]
    assert first["item"] == "paired-CFD reference solver" and first["status"] == "accepted"
    assert "b" * 64 in first["why"] and "9" * 64 in first["why"]
    assert "[ACCEPTED] paired-CFD reference solver" in "\n".join(rep_allowed.follow_up_lines())
    target_hull.write_bytes(original_bytes)
    # Asked for where the binaries match: recorded as requested, not as used.
    rep_same = promote_candidate(
        cand_path, TEST_WORK_ROOT / "prom_foreign_same", repo_root=staged_repo, dry_run=True,
        metrics=metrics, seakeeping=seak, cfd=_paired_cfd(0.0, 0.0), allow_foreign_cfd_reference=True,
    )
    same_chk = rep_same.to_dict()["cfd_reference_solver"]
    assert (same_chk["status"], same_chk["override_requested"], same_chk["override_used"]) == ("match", True, False)
    assert rep_same.to_dict()["foreign_cfd_reference_allowed"] is False

    # 5. A candidate that passes the gates with full seakeeping and has cleared the drag check is
    # applied (a paired CFD result is given here and reported; 4a applies without one).
    builder_calls: list[str] = []

    def failing_builder(argv: list[str], cwd: Path) -> tuple[int, str]:
        builder_calls.append(Path(argv[1]).name)
        assert cwd == staged_repo.resolve()
        return 1, "boom"

    (staged_repo / "scripts").mkdir()
    for _, builder_args in REFERENCE_BUILDERS:
        (staged_repo / builder_args[0]).write_text("")
    prom_work = TEST_WORK_ROOT / "prom_apply_ok"
    rep_applied = promote_candidate(
        cand_path,
        prom_work,
        repo_root=staged_repo,
        dry_run=False,
        apply=True,
        metrics=metrics,
        seakeeping=seak,
        cfd=_paired_cfd(0.0, 0.0),
        refresh_reference_files=True,
        reference_runner=failing_builder,
        finalist_verification=verification,
    )
    assert rep_applied.unseen_grid_check["status"] == "cleared" and rep_applied.unseen_grid_check["ok"] is True
    assert rep_applied.to_dict()["unseen_grid_check_skipped"] is False
    assert "cleared the unseen-grid drag bar (wave field, running pose)" in rep_applied.reason
    assert rep_applied.applied is True
    assert rep_applied.passed is True
    assert rep_applied.promotion_eligible is True
    assert rep_applied.verified_design_hash == cand_hull.design_hash()
    assert rep_applied.backup_path is not None and Path(rep_applied.backup_path).is_file()
    reloaded = Hull.model_validate_json(target_hull.read_text())
    assert reloaded.design_hash() == cand_hull.design_hash()
    json.dumps(rep_applied.to_dict(), allow_nan=False)

    # 6. The applied report names everything the new hull left behind and how to rebuild it.
    by_item = {it["item"]: it for it in rep_applied.follow_up}
    assert set(by_item) == {
        "published data",
        "friction reference",
        "panel-wave reference",
        "genome defaults",
        "paired-CFD reference",
    }
    assert by_item["friction reference"]["status"] == "stale"
    assert by_item["friction reference"]["commands"] == ["python scripts/build_rsi_friction_reference.py"]
    assert by_item["panel-wave reference"]["status"] == "stale"
    assert by_item["panel-wave reference"]["commands"] == [
        "python scripts/build_rsi_panel_wave_reference.py --backend auto"
    ]
    assert by_item["genome defaults"]["status"] == "stale"
    assert by_item["genome defaults"]["set_to"] == {"sheer_aft_exp": pytest.approx(2.005)}
    assert by_item["published data"]["status"] == by_item["paired-CFD reference"]["status"] == "regenerate"
    assert any("cad/build_specs_and_ga.py" in c for c in by_item["published data"]["commands"])
    assert "ensure_cfd_reference" in by_item["paired-CFD reference"]["commands"][0]
    assert rep_applied.to_dict()["follow_up"] == rep_applied.follow_up
    # The failed friction builder is reported and the panel-wave builder, which needs it, is not run.
    assert builder_calls == ["build_rsi_friction_reference.py"]
    assert [(r["name"], r["ok"]) for r in rep_applied.reference_refresh] == [
        ("friction_reference", False),
        ("panel_wave_reference", False),
    ]
    assert rep_applied.reference_refresh[1]["returncode"] is None
    text = "\n".join(rep_applied.follow_up_lines())
    assert "reference refresh: python scripts/build_rsi_friction_reference.py: FAILED (exit 1)" in text
    assert "[STALE] friction reference (data/rsi-friction-reference.json)" in text
    assert "$ python scripts/build_rsi_panel_wave_reference.py --backend auto" in text
    assert "sheer_aft_exp = 2.005" in text
    assert "[STALE] genome defaults (rsi/genome.py)" in text

    # 7. Builders that succeed leave the two references bound to the promoted hull.
    def working_builder(argv: list[str], cwd: Path) -> tuple[int, str]:
        rel = {
            "build_rsi_friction_reference.py": "data/rsi-friction-reference.json",
            "build_rsi_panel_wave_reference.py": "rsi/panel_wave_reference.json",
        }[Path(argv[1]).name]
        raw = json.loads((cwd / rel).read_text())
        raw["design_hash"] = cand_hull.design_hash()
        (cwd / rel).write_text(json.dumps(raw))
        return 0, "WROTE"

    runs = refresh_references(staged_repo, working_builder)
    assert [r["ok"] for r in runs] == [True, True]
    after = {it["item"]: it["status"] for it in post_promotion_follow_up(staged_repo, cand_hull)}
    assert after["friction reference"] == after["panel-wave reference"] == "current"
    assert after["genome defaults"] == "stale"  # only an edit of rsi/genome.py clears this one
    (staged_repo / "scripts" / "build_rsi_friction_reference.py").unlink()
    assert refresh_references(staged_repo, working_builder)[0]["returncode"] == 127


def test_augment_metrics_dict_and_evaluate_subdir_tier2_cache_lookup(
    baseline_eval: tuple,
) -> None:
    from rsi.promote import _lookup_verified_tier2_cache, augment_metrics_dict

    ref, metrics = baseline_eval
    aug = augment_metrics_dict(metrics)
    for key in (
        "max_signed_turn_forward_deg",
        "buttock_075_max_turn_change_deg",
        "keel_groove_mm",
        "bilge_k_min",
        "bilge_dk_ds_max",
        "foot_clear_height_cm",
        "foot_clear_width_at_25cm",
        "b_4in_cm",
        "watertight",
    ):
        assert key in aug and aug[key] is not None
    assert aug["foot_clear_height_cm"] >= 25.0
    assert aug["foot_clear_width_at_25cm"] >= 28.0

    # Verify _lookup_verified_tier2_cache recognizes evaluate/<hash16>/ layout
    seak, cfd = _synthetic_full_tier2(ref)
    d_hash = ref.hull.design_hash()
    hash16 = d_hash.split(":")[-1][:16]
    eval_work = TEST_WORK_ROOT / "lookup_eval_cache"
    cand_dir = eval_work / "evaluate" / hash16
    (cand_dir / "seakeeping").mkdir(parents=True, exist_ok=True)
    (cand_dir / "cfd").mkdir(parents=True, exist_ok=True)
    (cand_dir / "candidate.hull.json").write_text(ref.hull.model_dump_json(indent=2) + "\n")
    seak_dict = seak.to_dict()
    seak_dict["baja_265"] = {
        "gm_t_cm": ref.capytaine.gm_t_cm_265_baja,
        "roll_period_s": ref.capytaine.roll_period_s_265_baja,
        "rows": [],
    }
    (cand_dir / "seakeeping" / "capytaine_seakeeping.json").write_text(json.dumps(seak_dict))
    (cand_dir / "cfd" / "openfoam_cfd_metrics.json").write_text(
        json.dumps({"posed": {}, "mesh_info": {}, "speeds": cfd.speeds})
    )

    found_seak, found_cfd = _lookup_verified_tier2_cache(
        eval_work,
        d_hash,
        require_full_seakeeping=True,
        require_executed_cfd=True,
    )
    assert found_seak is not None and found_seak.valid is True
    assert found_seak.baja_265 is not None
    assert found_seak.baja_265["roll_period_s"] == pytest.approx(ref.capytaine.roll_period_s_265_baja)
    assert found_cfd is not None and found_cfd.valid is True


def _paired_cfd(delta_55: float, delta_62: float) -> CfdMetrics:
    def sp(v: float, d: float) -> dict[str, float]:
        return {
            "speed_kn": v,
            "drag_delta_N": d,
            "drag_delta_pressure_N": d - 0.05,
            "drag_delta_viscous_N": 0.05,
            "drag_delta_drift_N": 0.0,
            "baseline_drag_N": 18.0,
            "drag_total_N": 18.0 + d,
        }

    return CfdMetrics(
        valid=True,
        error=None,
        dry_run=False,
        elapsed_s=1.0,
        bashrc=str(resolve_openfoam_bashrc()),
        bashrc_exists=True,
        staging_dir="",
        mesh_info={
            "baseline_drift_N": {"5.5kn": 0.0, "6.2kn": 0.0},
            # one solver binary built the reference and ran the candidate (gates version 15)
            "solver_identity": {"reference_interfoam_sha256": "a" * 64, "candidate_interfoam_sha256": "a" * 64},
        },
        speeds={"5.5kn": sp(5.5, delta_55), "6.2kn": sp(6.2, delta_62)},
        mode="paired_warm_start",
    )


def test_cached_cfd_of_one_kind_never_stands_in_for_the_other(baseline_eval: tuple, tmp_path: Path) -> None:
    from rsi.promote import _lookup_verified_tier2_cache

    ref, _ = baseline_eval
    d_hash = ref.hull.design_hash()
    cand_dir = tmp_path / "evaluate" / d_hash.split(":")[-1][:16]
    (cand_dir / "cfd").mkdir(parents=True)
    (cand_dir / "candidate.hull.json").write_text(ref.hull.model_dump_json(indent=2) + "\n")
    paired = _paired_cfd(+0.20, +0.20)
    cfd_file = cand_dir / "cfd" / "openfoam_cfd_metrics.json"
    cfd_file.write_text(
        json.dumps({"mode": paired.mode, "posed": {}, "mesh_info": {"reference": "cfdref_old"}, "speeds": paired.speeds})
    )

    def lookup(mode: str | None, reference: str | None = None) -> CfdMetrics | None:
        return _lookup_verified_tier2_cache(
            tmp_path,
            d_hash,
            require_full_seakeeping=True,
            require_executed_cfd=True,
            cfd_result_mode=mode,
            paired_reference=reference,
        )[1]

    # a paired difference counts only against the reference it was taken on
    assert lookup("paired_warm_start", "cfdref_old") is not None
    assert lookup("paired_warm_start", "cfdref_new") is None

    found = lookup("paired_warm_start")
    assert found is not None and found.mode == "paired_warm_start", "a paired file must come back as paired"
    assert lookup("cold_start") is None, "a paired result must not answer a request for a cold-start one"
    assert lookup(None).mode == "paired_warm_start"

    # the same through pareto.json, and a file written before modes existed counts as cold start
    cfd_file.unlink()
    (tmp_path / "pareto.json").write_text(json.dumps({"tier2_verified": {d_hash: {"cfd": paired.to_dict()}}}))
    assert lookup("paired_warm_start") is not None and lookup("cold_start") is None
    (tmp_path / "pareto.json").unlink()
    cfd_file.write_text(json.dumps({"posed": {}, "mesh_info": {}, "speeds": paired.speeds}))
    assert lookup("cold_start") is not None and lookup("paired_warm_start") is None


def test_a_paired_result_is_reused_by_its_branch_change_verdict(
    baseline_eval: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stored paired result that is flagged, or older than the check, goes back to the evaluation."""
    import rsi.promote as promote_mod
    from rsi.promote import _lookup_verified_tier2_cache

    ref, metrics = baseline_eval
    d_hash = ref.hull.design_hash()
    cand_dir = tmp_path / "compare" / d_hash.split(":")[-1][:16]
    (cand_dir / "cfd").mkdir(parents=True)
    (cand_dir / "candidate.hull.json").write_text(ref.hull.model_dump_json(indent=2) + "\n")
    cfd_file = cand_dir / "cfd" / "openfoam_cfd_metrics.json"
    plain = _paired_cfd(-0.10, -0.10)

    def store(verdict_55: bool | None) -> None:
        speeds = {k: dict(v) for k, v in plain.speeds.items()}
        if verdict_55 is not None:
            speeds["5.5kn"]["branch_change"] = verdict_55
            speeds["6.2kn"]["branch_change"] = False
        cfd_file.write_text(json.dumps({"mode": plain.mode, "posed": {}, "mesh_info": plain.mesh_info, "speeds": speeds}))

    def lookup(check: str | None) -> CfdMetrics | None:
        return _lookup_verified_tier2_cache(
            tmp_path,
            d_hash,
            require_full_seakeeping=True,
            require_executed_cfd=True,
            cfd_result_mode="paired_warm_start",
            paired_branch_check=check,
        )[1]

    store(None)  # stored before the check existed
    assert lookup(None) is not None and lookup("checked") is None and lookup("stayed") is None
    store(True)  # flagged: kept where no CFD is run (the gates name it), not where it is
    assert lookup("checked") is not None and lookup("stayed") is None
    store(False)
    assert lookup("checked") is not None and lookup("stayed") is not None

    # compare --tier2 --cfd-mode paired sends a flagged stored result back to the evaluation with
    # the repeat count. Gates version 17: no CFD is run unless a mode is named (cfd_mode=None is
    # the default), so every call here names it.
    store(True)
    asked: list[int] = []

    def fake_cfd(hull, work_dir, baseline, *, mode, dry_run, rerun_flagged, allow_foreign_reference):
        asked.append(rerun_flagged)
        assert allow_foreign_reference is False
        speeds = {k: {**v, "branch_change": False} for k, v in plain.speeds.items()}
        return replace(plain, speeds=speeds, mesh_info={**plain.mesh_info, "reference": "x", "baseline_drift_N": {}})

    monkeypatch.setattr(promote_mod, "evaluate_tier2_cfd_mode", fake_cfd)
    monkeypatch.setattr(promote_mod, "current_reference_key", lambda baseline: None)
    comp = compare_candidate(
        ref.hull, ref, tmp_path, tier2=True, metrics=metrics, seakeeping=_synthetic_full_tier2(ref)[0], cfd_rerun_flagged=2,
        cfd_mode="paired",
    )
    assert asked == [2]
    assert comp.cfd is not None and comp.cfd.speeds["5.5kn"]["branch_change"] is False
    store(False)
    compare_candidate(
        ref.hull, ref, tmp_path, tier2=True, metrics=metrics, seakeeping=_synthetic_full_tier2(ref)[0], cfd_mode="paired"
    )
    assert asked == [2], "a stored result whose speeds all stayed is used as it is"

    # A stored pair that does not show one solver binary goes back to the evaluation too, which
    # decides with the reference as it is now. With the override it is taken as it is, and recorded.
    foreign_info = {"solver_identity": {"reference_interfoam_sha256": "b" * 64, "candidate_interfoam_sha256": "9" * 64}}
    for info in (foreign_info, {}):
        speeds = {k: {**v, "branch_change": False} for k, v in plain.speeds.items()}
        cfd_file.write_text(json.dumps({"mode": plain.mode, "posed": {}, "mesh_info": info, "speeds": speeds}))
        before = len(asked)
        compare_candidate(
            ref.hull, ref, tmp_path, tier2=True, metrics=metrics, seakeeping=_synthetic_full_tier2(ref)[0], cfd_mode="paired"
        )
        assert len(asked) == before + 1
        taken = compare_candidate(
            ref.hull, ref, tmp_path, tier2=True, metrics=metrics, seakeeping=_synthetic_full_tier2(ref)[0],
            allow_foreign_cfd_reference=True, cfd_mode="paired",
        )
        assert len(asked) == before + 1 and taken.cfd_reference_solver["override_used"] is True
        assert taken.to_dict()["foreign_cfd_reference_allowed"] is True
        assert "cfd_reference_solver" not in [v.gate for v in taken.gate_report.cfd_findings]
    # Without a CFD mode nothing is run and no stored CFD result is read (gates version 17).
    before = len(asked)
    none = compare_candidate(ref.hull, ref, tmp_path, tier2=True, metrics=metrics, seakeeping=_synthetic_full_tier2(ref)[0])
    assert len(asked) == before and none.cfd is None and none.promotion_eligible is True


def test_a_stored_paired_result_never_brings_an_earlier_override_with_it(baseline_eval: tuple, tmp_path: Path) -> None:
    from rsi.paired_cfd import allow_foreign_reference
    from rsi.promote import _lookup_verified_tier2_cache, cfd_reference_solver_report

    ref, metrics = baseline_eval
    d_hash = ref.hull.design_hash()
    cand_dir = tmp_path / "compare" / d_hash.split(":")[-1][:16]
    (cand_dir / "cfd").mkdir(parents=True)
    (cand_dir / "candidate.hull.json").write_text(ref.hull.model_dump_json(indent=2) + "\n")
    foreign = replace(
        _paired_cfd(-0.1, -0.1),
        mesh_info={"solver_identity": {"reference_interfoam_sha256": "b" * 64, "candidate_interfoam_sha256": "9" * 64}},
    )
    accepted = allow_foreign_reference(foreign)  # as a run with --allow-foreign-cfd-reference wrote it
    assert accepted.mesh_info["solver_identity"]["foreign_reference_allowed"] is True
    (cand_dir / "cfd" / "openfoam_cfd_metrics.json").write_text(
        json.dumps({"mode": accepted.mode, "posed": {}, "mesh_info": accepted.mesh_info, "speeds": accepted.speeds})
    )

    def lookup(**kw) -> CfdMetrics | None:
        return _lookup_verified_tier2_cache(
            tmp_path, d_hash, require_full_seakeeping=True, require_executed_cfd=True, cfd_result_mode="paired_warm_start", **kw
        )[1]

    found = lookup()
    assert found is not None and found.mesh_info["solver_identity"]["foreign_reference_allowed"] is False
    assert lookup(paired_solver_check=True) is None
    # promote without Tier 2 reads the stored result: the report names it, and only the flag
    # accepts it. Gates version 17: it is a finding, not a violation, and the hull stays eligible.
    seak = _synthetic_full_tier2(ref)[0]
    plain = compare_candidate(ref.hull, ref, tmp_path, metrics=metrics, seakeeping=seak, cfd=found)
    assert [v.gate for v in plain.gate_report.cfd_findings] == ["cfd_reference_solver"]
    assert plain.gate_report.violations == () and plain.promotion_eligible is True
    assert plain.cfd_reference_solver["status"] == "mismatch" and plain.cfd_reference_solver["override_used"] is False
    assert "MISMATCH" in plain.cfd_reference_solver_line() and "b" * 64 in plain.cfd_reference_solver_line()
    # even handed a result that still carries the old override
    carried = compare_candidate(ref.hull, ref, tmp_path, metrics=metrics, seakeeping=seak, cfd=accepted)
    assert [v.gate for v in carried.gate_report.cfd_findings] == ["cfd_reference_solver"]
    allowed = compare_candidate(
        ref.hull, ref, tmp_path, metrics=metrics, seakeeping=seak, cfd=found, allow_foreign_cfd_reference=True
    )
    assert allowed.passed and allowed.promotion_eligible and "ACCEPTED" in allowed.cfd_reference_solver_line()
    assert allowed.gate_report.reported["cfd_reference_interfoam_sha256"] == "b" * 64
    assert allowed.gate_report.reported["cfd_candidate_interfoam_sha256"] == "9" * 64
    assert cfd_reference_solver_report(None, False) is None
    assert cfd_reference_solver_report(replace(found, mode="cold_start"), False) is None


def test_a_paired_result_is_reported_by_its_own_differences(baseline_eval: tuple) -> None:
    from rsi.promote import _compute_deltas

    ref, metrics = baseline_eval
    # The candidate is 0.30 N worse than the baseline on the same mesh. Its absolute drag, 18.3 N at
    # step 4900, is 2.2 N below the published 500-step baseline; that must not be reported as a gain.
    deltas = _compute_deltas(metrics, ref, None, _paired_cfd(+0.30, -0.10))["cfd"]
    assert deltas["5.5kn"]["drag_total_N"] == pytest.approx(0.30)
    assert deltas["5.5kn"]["drag_pressure_N"] == pytest.approx(0.25)
    assert deltas["5.5kn"]["drag_viscous_N"] == pytest.approx(0.05)
    assert deltas["5.5kn"]["effective_power_W"] == pytest.approx(0.30 * 5.5 * 0.514444, abs=1e-3)
    assert deltas["6.2kn"]["drag_total_N"] == pytest.approx(-0.10)

    report = evaluate_gates(metrics, ref, cfd=_paired_cfd(+0.30, -0.10))
    # Gates version 17: reported as a finding; not a violation.
    assert [v.gate for v in report.cfd_findings] == ["cfd_drag_delta_5.5kn"]
    assert not [v for v in report.violations if v.gate.startswith("cfd_")]
