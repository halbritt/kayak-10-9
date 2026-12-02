"""Unit tests for rsi.loop recursive optimization, durability, and resume."""

from __future__ import annotations

import atexit
from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile

from kayakgen.model.hull import Hull
import numpy as np
from pydantic import ValidationError
import pytest

from rsi.baseline import load_baseline_reference
from rsi.evaluator import CandidateMetrics, LoadEvalMetrics, evaluate_tier0_tier1
from rsi.fidelity import CfdMetrics, SeakeepingMetrics, resolve_openfoam_bashrc
from rsi.gates import GATES_VERSION
from rsi.genome import DesignSpace, hull_to_vector, vector_to_hull
from rsi.diagnose import AdaptationHints
from rsi.loop import (
    LP_STEP_FRACTIONS,
    CampaignConfig,
    LedgerEntry,
    ResumeStateError,
    _propose_candidate_vectors,
    _propose_surrogate_lp_vectors,
    append_jsonl_atomic,
    load_campaign_status,
    run_campaign,
    run_smoke,
    write_json_atomic,
)

_TEST_WORK_PARENT = Path.home() / ".cache" / "kayak-10-9" / "test-work"
_TEST_WORK_PARENT.mkdir(parents=True, exist_ok=True)
TEST_WORK_ROOT = Path(tempfile.mkdtemp(prefix="loop_tests_", dir=_TEST_WORK_PARENT))
atexit.register(shutil.rmtree, TEST_WORK_ROOT, ignore_errors=True)


def _clean_dir(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _surrogate_evaluator(hull: Hull, cand_dir: Path, baseline) -> CandidateMetrics:
    """Fast deterministic physics-like surrogate for unit-testing loop mechanics."""
    cand_dir.mkdir(parents=True, exist_ok=True)
    hull_file = cand_dir / "candidate.hull.json"
    hull_file.write_text(hull.model_dump_json(indent=2) + "\n")

    space = DesignSpace.default()
    vec = hull_to_vector(hull, space)
    base_vec = space.baseline_vector()
    idx = space.index_by_name()

    d_beam = vec[idx["target_beam_m"]] - base_vec[idx["target_beam_m"]]
    d_wl0 = vec[idx["wl_a0"]] - base_vec[idx["wl_a0"]]
    d_sec_fwd = vec[idx["sec_side_fwd"]] - base_vec[idx["sec_side_fwd"]]
    d_rock_stern = vec[idx["rocker_stern_end_m"]] - base_vec[idx["rocker_stern_end_m"]]
    d_draft_a1 = vec[idx["draft_a1"]]

    sr_exact = baseline.sr_4in_exact - 22.0 * d_beam - 35.0 * d_wl0
    usca_exact = baseline.usca_4in_pct_exact + 18.0 * d_beam + 30.0 * d_wl0
    z_min = -abs(d_draft_a1) * 0.005
    b75 = 3.376 - 0.1 * d_rock_stern + 2.0 * abs(d_wl0)

    loads = {}
    for lb, base_ld in baseline.loads.items():
        base_gm = base_ld.gm_cm_exact if base_ld.gm_cm_exact is not None else base_ld.gm_cm
        gm = base_gm + 30.0 * d_beam + 40.0 * d_wl0 + 5.0 * d_rock_stern - 0.5 * d_sec_fwd
        gz = tuple(
            base_ld.gz_mm[i] + 150.0 * d_beam + 180.0 * d_wl0 + 20.0 * d_rock_stern - 1.5 * d_sec_fwd
            for i in range(3)
        )
        loads[lb] = LoadEvalMetrics(
            load_lb=lb,
            t_cm=base_ld.t_cm,
            draft_mm=base_ld.draft_mm,
            bwl_cm=base_ld.bwl_cm,
            wet_m2=base_ld.wet_m2,
            gm_cm=gm,
            gz_mm=(gz[0], gz[1], gz[2]),
            lcg_m=(base_ld.lcg_m or 0.0) + 0.02 * d_draft_a1,
        )

    kn_exact = {
        w: v - 1.2 * d_beam - 1.5 * d_wl0 - 0.02 * d_sec_fwd
        for w, v in (baseline.kn_225_exact or baseline.kn_225).items()
    }
    kn_round = {w: round(v, 2) for w, v in kn_exact.items()}
    kn265_exact = {
        w: v - 1.0 * d_beam - 1.2 * d_wl0 - 0.01 * d_sec_fwd
        for w, v in (baseline.kn_265_exact or baseline.kn_265 or {}).items()
    }
    kn265_round = {w: round(v, 2) for w, v in kn265_exact.items()}

    return CandidateMetrics(
        valid=True,
        error=None,
        design_hash=hull.design_hash(),
        hull_json_path=str(hull_file),
        mesh_resolution=(441, 129),
        elapsed_s=0.01,
        skip_resistance=False,
        is_watertight=True,
        is_volume=True,
        n_faces=1000,
        z_min_m=z_min,
        l_oa_m=baseline.l_oa_m,
        b_oa_cm=baseline.b_oa_cm,
        l4_m=baseline.l4_m,
        b4_m=baseline.b4_m,
        sr_4in_exact=sr_exact,
        sr_4in=round(sr_exact, 2),
        usca_4in_pct_exact=usca_exact,
        usca_4in_pct=round(usca_exact, 2),
        transition_dB_per_20cm=baseline.transition_dB_per_20cm,
        catch_widths_mm=baseline.catch_widths_mm,
        has_surface_fairing=True,
        waterline_hollow_max_deg=0.005,
        fwd_wl_max_turn_deg=-0.01,
        entry_zone_max_turn_deg=0.02,
        entry_hollow_depth_mm=0.13,
        entry_pinch_max_deg=0.15,
        buttock_0075_peak_deg=b75,
        forebody_max_keel_groove_mm=0.0,
        forebody_min_k=0.5,
        forebody_max_abs_dk_ds=120.0,
        foot_clear_height_m=0.2608,
        foot_clear_width_m=0.2968,
        loads=loads,
        kn_225=kn_round,
        kn_225_exact=kn_exact,
        kn_265=kn265_round or None,
        kn_265_exact=kn265_exact or None,
        shell_area_m2=baseline.shell_area_m2,
        aft_coaming_above_225wl_cm=baseline.aft_coaming_above_225wl_cm,
        rear_deck_above_225wl_cm=baseline.rear_deck_above_225wl_cm,
    )


def test_atomic_persistence_and_strict_json_no_nan() -> None:
    work = _clean_dir(TEST_WORK_ROOT / "atomic_json")
    json_path = work / "payload.json"
    jsonl_path = work / "events.jsonl"

    write_json_atomic(json_path, {"ok": True, "val": 1.25})
    append_jsonl_atomic(jsonl_path, {"candidate_id": "c1", "val": 2.5})
    assert json.loads(json_path.read_text())["val"] == 1.25
    assert json.loads(jsonl_path.read_text().splitlines()[0])["candidate_id"] == "c1"
    assert not any(p.name.endswith(".tmp") for p in work.iterdir())

    with pytest.raises(ValueError):
        write_json_atomic(work / "nan.json", {"bad": float("nan")})
    with pytest.raises(ValueError):
        append_jsonl_atomic(jsonl_path, {"bad": float("inf")})
    assert not any(p.name.endswith(".tmp") for p in work.iterdir())


def test_validation_error_and_duplicate_hash_handling() -> None:
    work = _clean_dir(TEST_WORK_ROOT / "validation_and_dup")
    ref = load_baseline_reference()
    space = DesignSpace.default()
    idx = space.index_by_name()

    # Start from a near-boundary sheer_max_hb_m so some proposals trigger ValidationError
    # The edge is kayak-gen's sheer-plan rule (1.5 times the waterline half-breadth). Where it
    # lies depends on the baseline (above 0.2915 from v0.2.4, near 0.2899 from v0.2.5), so the
    # seed is found, not typed in: the largest buildable value up to 0.2915.
    bad_seed_vec = space.baseline_vector()
    ok, bad = bad_seed_vec[idx["sheer_max_hb_m"]], 0.2915
    bad_seed_hull = None
    for value in [bad] + [0.0] * 30:
        trial = list(bad_seed_vec)
        trial[idx["sheer_max_hb_m"]] = value or 0.5 * (ok + bad)
        try:
            bad_seed_hull = vector_to_hull(trial, ref.hull, space)
            ok = trial[idx["sheer_max_hb_m"]]
            if value:
                break
        except ValidationError:
            bad = trial[idx["sheer_max_hb_m"]]
    assert bad_seed_hull is not None
    seed_path = work / "near_edge_seed.hull.json"
    seed_path.write_text(bad_seed_hull.model_dump_json(indent=2) + "\n")

    cfg = CampaignConfig(
        iterations=2,
        population=3,
        seed=5,
        work_dir=work / "run",
        seed_hull_path=seed_path,
        pre_screen=False,
    )
    res = run_campaign(cfg, evaluator_fn=_surrogate_evaluator)
    assert res.status == "completed"
    assert res.completed_iterations == 2
    assert res.total_evaluations >= 4
    lines = [json.loads(ln) for ln in (work / "run" / "ledger.jsonl").read_text().splitlines()]
    assert all(isinstance(rec["candidate_id"], str) for rec in lines)
    assert res.provenance["kayak_10_9_sha"]
    assert res.provenance["kayak_gen_sha"]


def test_deterministic_seed_replay_and_distinct_seeds() -> None:
    w_a = _clean_dir(TEST_WORK_ROOT / "seed7_a")
    w_b = _clean_dir(TEST_WORK_ROOT / "seed7_b")
    w_c = _clean_dir(TEST_WORK_ROOT / "seed19")

    res_a = run_campaign(
        CampaignConfig(iterations=2, population=3, seed=7, work_dir=w_a, pre_screen=False),
        evaluator_fn=_surrogate_evaluator,
    )
    res_b = run_campaign(
        CampaignConfig(iterations=2, population=3, seed=7, work_dir=w_b, pre_screen=False),
        evaluator_fn=_surrogate_evaluator,
    )
    run_campaign(
        CampaignConfig(iterations=2, population=3, seed=19, work_dir=w_c, pre_screen=False),
        evaluator_fn=_surrogate_evaluator,
    )

    hashes_a = [
        json.loads(ln)["design_hash"]
        for ln in (w_a / "ledger.jsonl").read_text().splitlines()
    ]
    hashes_b = [
        json.loads(ln)["design_hash"]
        for ln in (w_b / "ledger.jsonl").read_text().splitlines()
    ]
    hashes_c = [
        json.loads(ln)["design_hash"]
        for ln in (w_c / "ledger.jsonl").read_text().splitlines()
    ]
    assert hashes_a == hashes_b
    assert hashes_a != hashes_c
    assert res_a.best_design_hash == res_b.best_design_hash


def test_checkpoint_resume_continuity_and_corrupt_resume_rejection() -> None:
    w_full = _clean_dir(TEST_WORK_ROOT / "resume_full")
    w_split = _clean_dir(TEST_WORK_ROOT / "resume_split")

    res_full = run_campaign(
        CampaignConfig(iterations=4, population=3, seed=13, work_dir=w_full, pre_screen=False),
        evaluator_fn=_surrogate_evaluator,
    )
    run_campaign(
        CampaignConfig(iterations=2, population=3, seed=13, work_dir=w_split, pre_screen=False),
        evaluator_fn=_surrogate_evaluator,
    )
    res_resumed = run_campaign(
        CampaignConfig(
            iterations=4, population=3, seed=42, work_dir=w_split, resume=True, pre_screen=False
        ),
        evaluator_fn=_surrogate_evaluator,
    )

    assert res_resumed.seed == 13
    assert res_resumed.provenance["seed"] == 13
    assert res_resumed.completed_iterations == 4
    assert res_resumed.best_design_hash == res_full.best_design_hash
    st_resumed = json.loads((w_split / "state.json").read_text())
    assert st_resumed["seed"] == 13
    assert st_resumed["completed_iterations"] == 4

    # Resuming with smaller iterations must not downgrade completed_iterations or overwrite seed
    res_smaller = run_campaign(
        CampaignConfig(
            iterations=1, population=3, seed=99, work_dir=w_split, resume=True, pre_screen=False
        ),
        evaluator_fn=_surrogate_evaluator,
    )
    assert res_smaller.seed == 13
    assert res_smaller.completed_iterations == 4
    assert res_smaller.target_iterations == 4
    st_smaller = json.loads((w_split / "state.json").read_text())
    assert st_smaller["seed"] == 13
    assert st_smaller["completed_iterations"] == 4
    full_hashes = [
        json.loads(ln)["design_hash"]
        for ln in (w_full / "ledger.jsonl").read_text().splitlines()
    ]
    split_hashes = [
        json.loads(ln)["design_hash"]
        for ln in (w_split / "ledger.jsonl").read_text().splitlines()
    ]
    assert split_hashes == full_hashes

    # Corrupt resume tests
    w_bad_json = _clean_dir(TEST_WORK_ROOT / "corrupt_state")
    shutil.copytree(w_split, w_bad_json, dirs_exist_ok=True)
    (w_bad_json / "state.json").write_text("{corrupt")
    with pytest.raises(ResumeStateError):
        run_campaign(
            CampaignConfig(iterations=5, population=3, seed=13, work_dir=w_bad_json, resume=True),
            evaluator_fn=_surrogate_evaluator,
        )

    w_nan = _clean_dir(TEST_WORK_ROOT / "corrupt_nan")
    shutil.copytree(w_split, w_nan, dirs_exist_ok=True)
    (w_nan / "state.json").write_text((w_nan / "state.json").read_text().replace('"seed": 13', '"seed": NaN'))
    with pytest.raises(ResumeStateError):
        load_campaign_status(w_nan)

    w_trunc_ledger = _clean_dir(TEST_WORK_ROOT / "corrupt_ledger")
    shutil.copytree(w_split, w_trunc_ledger, dirs_exist_ok=True)
    (w_trunc_ledger / "ledger.jsonl").write_text('{"candidate_id": "x"\n')
    with pytest.raises(ResumeStateError):
        load_campaign_status(w_trunc_ledger)

    w_mismatch = _clean_dir(TEST_WORK_ROOT / "mismatch_base")
    shutil.copytree(w_split, w_mismatch, dirs_exist_ok=True)
    st_data = json.loads((w_mismatch / "state.json").read_text())
    st_data["provenance"]["baseline_design_hash"] = "wrong_hash"
    write_json_atomic(w_mismatch / "state.json", st_data)
    with pytest.raises(ResumeStateError):
        run_campaign(
            CampaignConfig(iterations=5, population=3, seed=13, work_dir=w_mismatch, resume=True),
            evaluator_fn=_surrogate_evaluator,
        )


def test_resume_refuses_a_checkpoint_judged_under_other_gates() -> None:
    work = _clean_dir(TEST_WORK_ROOT / "stale_gates_base")
    run_campaign(
        CampaignConfig(iterations=1, population=3, seed=13, work_dir=work, pre_screen=False),
        evaluator_fn=_surrogate_evaluator,
    )
    provenance = json.loads((work / "state.json").read_text())["provenance"]
    assert provenance["gates_version"] == GATES_VERSION
    assert "kayak_10_9_dirty" in provenance and "kayak_gen_dirty" in provenance

    # A checkpoint from before gates were versioned, or from another version, holds verdicts the
    # current gates may reverse. It stays readable; the search does not continue from it.
    for label, stale in (("unversioned", None), ("older", "1")):
        w_stale = _clean_dir(TEST_WORK_ROOT / f"stale_gates_{label}")
        shutil.copytree(work, w_stale, dirs_exist_ok=True)
        st_data = json.loads((w_stale / "state.json").read_text())
        if stale is None:
            st_data["provenance"].pop("gates_version")
        else:
            st_data["provenance"]["gates_version"] = stale
        write_json_atomic(w_stale / "state.json", st_data)

        assert load_campaign_status(w_stale)["completed_iterations"] == 1
        ledger_before = (w_stale / "ledger.jsonl").read_text()
        with pytest.raises(ResumeStateError, match="gates version"):
            run_campaign(
                CampaignConfig(
                    iterations=2, population=3, seed=13, work_dir=w_stale, resume=True, pre_screen=False
                ),
                evaluator_fn=_surrogate_evaluator,
            )
        assert (w_stale / "ledger.jsonl").read_text() == ledger_before


def test_adaptation_and_diagnostic_steering_on_infeasible_seed() -> None:
    work = _clean_dir(TEST_WORK_ROOT / "infeasible_seed")
    ref = load_baseline_reference()
    space = DesignSpace.default()
    idx = space.index_by_name()

    bad_vec = space.baseline_vector()
    bad_vec[idx["target_beam_m"]] = 0.491
    bad_vec[idx["draft_a1"]] = 0.005
    bad_hull = vector_to_hull(bad_vec, ref.hull, space)
    seed_path = work / "infeasible.hull.json"
    seed_path.write_text(bad_hull.model_dump_json(indent=2) + "\n")

    res = run_campaign(
        CampaignConfig(
            iterations=4,
            population=5,
            seed=21,
            work_dir=work / "run",
            seed_hull_path=seed_path,
            pre_screen=False,
        ),
        evaluator_fn=_surrogate_evaluator,
    )
    records = [json.loads(ln) for ln in (work / "run" / "ledger.jsonl").read_text().splitlines()]
    seed_rec = next(r for r in records if r["candidate_id"] == "seed_hull")
    assert seed_rec["gate_report"]["passed"] is False
    assert seed_rec["violation_deficit"] > 0.0

    later_evals = [r for r in records if r["iteration"] >= 1 and r["status"] == "evaluated"]
    min_later_deficit = min(r["violation_deficit"] for r in later_evals)
    assert min_later_deficit < seed_rec["violation_deficit"]
    assert res.feasible_count >= 1


def test_tier2_top_k_promotion_and_cached_reuse() -> None:
    work = _clean_dir(TEST_WORK_ROOT / "tier2_top_cache")
    calls = {"seak": 0, "cfd": 0}

    def fake_seak(hull: Hull, out_dir: Path, ref) -> SeakeepingMetrics:
        calls["seak"] += 1
        out_dir.mkdir(parents=True, exist_ok=True)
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
            for r in ref.capytaine.rows_225
        )
        return SeakeepingMetrics(
            valid=True,
            error=None,
            quick=False,
            elapsed_s=0.1,
            gm_t_cm=ref.capytaine.gm_t_cm,
            roll_period_s=ref.capytaine.roll_period_s,
            rows=rows,
        )

    def fake_cfd(hull: Hull, out_dir: Path, ref) -> CfdMetrics:
        calls["cfd"] += 1
        out_dir.mkdir(parents=True, exist_ok=True)
        return CfdMetrics(
            valid=True,
            error=None,
            dry_run=False,
            elapsed_s=0.1,
            bashrc=str(resolve_openfoam_bashrc()),
            bashrc_exists=True,
            staging_dir=str(out_dir),
            speeds={
                "5.5kn": ref.openfoam.speed_5_5kn.to_dict(),
                "6.2kn": ref.openfoam.speed_6_2kn.to_dict(),
            },
        )

    res = run_campaign(
        CampaignConfig(iterations=2, population=3, seed=42, work_dir=work, tier2_top=1, pre_screen=False),
        evaluator_fn=_surrogate_evaluator,
        seakeeping_fn=fake_seak,
        cfd_fn=fake_cfd,
    )
    assert calls["seak"] == 1
    assert calls["cfd"] == 1
    assert len(res.tier2_verified) == 1

    # Resume with same target iterations reuses cached Tier 2 without re-running
    run_campaign(
        CampaignConfig(
            iterations=2, population=3, seed=42, work_dir=work, tier2_top=1, resume=True, pre_screen=False
        ),
        evaluator_fn=_surrogate_evaluator,
        seakeeping_fn=fake_seak,
        cfd_fn=fake_cfd,
    )
    assert calls["seak"] == 1
    assert calls["cfd"] == 1

    # Resume with tier2_top=0 and no new iterations preserves tier2_completed=True
    run_campaign(
        CampaignConfig(
            iterations=1, population=3, seed=99, work_dir=work, tier2_top=0, resume=True, pre_screen=False
        ),
        evaluator_fn=_surrogate_evaluator,
    )
    st_t2 = json.loads((work / "state.json").read_text())
    assert st_t2["tier2_completed"] is True
    assert st_t2["completed_iterations"] == 2
    assert st_t2["seed"] == 42


def test_resume_tier2_top_verifies_new_higher_utility_candidates() -> None:
    """Resumed --tier2-top must rank Pareto candidates by utility, not tier2_passed-first."""
    work = _clean_dir(TEST_WORK_ROOT / "tier2_resume_rank")
    seen_hashes: list[str] = []

    def fake_seak(hull: Hull, out_dir: Path, ref) -> SeakeepingMetrics:
        seen_hashes.append(hull.design_hash())
        out_dir.mkdir(parents=True, exist_ok=True)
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
            for r in ref.capytaine.rows_225
        )
        return SeakeepingMetrics(
            valid=True,
            error=None,
            quick=False,
            elapsed_s=0.1,
            gm_t_cm=ref.capytaine.gm_t_cm,
            roll_period_s=ref.capytaine.roll_period_s,
            rows=rows,
        )

    def fake_cfd(hull: Hull, out_dir: Path, ref) -> CfdMetrics:
        out_dir.mkdir(parents=True, exist_ok=True)
        return CfdMetrics(
            valid=True,
            error=None,
            dry_run=False,
            elapsed_s=0.1,
            bashrc=str(resolve_openfoam_bashrc()),
            bashrc_exists=True,
            staging_dir=str(out_dir),
            speeds={
                "5.5kn": ref.openfoam.speed_5_5kn.to_dict(),
                "6.2kn": ref.openfoam.speed_6_2kn.to_dict(),
            },
        )

    res1 = run_campaign(
        CampaignConfig(iterations=1, population=4, seed=42, work_dir=work, tier2_top=1, pre_screen=False),
        evaluator_fn=_surrogate_evaluator,
        seakeeping_fn=fake_seak,
        cfd_fn=fake_cfd,
    )
    assert len(res1.tier2_verified) == 1
    first_hash = next(iter(res1.tier2_verified))

    res2 = run_campaign(
        CampaignConfig(
            iterations=8, population=8, seed=42, work_dir=work, tier2_top=1, resume=True, pre_screen=False
        ),
        evaluator_fn=_surrogate_evaluator,
        seakeeping_fn=fake_seak,
        cfd_fn=fake_cfd,
    )
    assert len(res2.tier2_verified) == 2
    assert len(seen_hashes) == 2
    assert seen_hashes[0] == first_hash
    assert seen_hashes[1] != first_hash


def test_resume_does_not_resurrect_tier2_failed_candidate() -> None:
    """A candidate that passed Tier 0/1 but failed full Tier 2 must stay out of Pareto on resume."""
    work = _clean_dir(TEST_WORK_ROOT / "tier2_no_resurrect")
    rejected_hashes: list[str] = []

    def fake_seak(hull: Hull, out_dir: Path, ref) -> SeakeepingMetrics:
        d_hash = hull.design_hash()
        out_dir.mkdir(parents=True, exist_ok=True)
        fail_this = not rejected_hashes
        if fail_this:
            rejected_hashes.append(d_hash)
        rows = tuple(
            {
                "speed_kn": r.speed_kn,
                "heading": r.heading,
                "sea": r.sea,
                "bow_dips_per_min": r.bow_dips_per_min,
                "pitch_sig_deg": r.pitch_sig_deg,
                "roll_sig_deg": r.roll_sig_deg,
                "seat_acc_rms_ms2": r.seat_acc_rms_ms2 + (0.25 if fail_this else 0.0),
            }
            for r in ref.capytaine.rows_225
        )
        return SeakeepingMetrics(
            valid=True,
            error=None,
            quick=False,
            elapsed_s=0.1,
            gm_t_cm=ref.capytaine.gm_t_cm,
            roll_period_s=ref.capytaine.roll_period_s,
            rows=rows,
        )

    def fake_cfd(hull: Hull, out_dir: Path, ref) -> CfdMetrics:
        out_dir.mkdir(parents=True, exist_ok=True)
        return CfdMetrics(
            valid=True,
            error=None,
            dry_run=False,
            elapsed_s=0.1,
            bashrc=str(resolve_openfoam_bashrc()),
            bashrc_exists=True,
            staging_dir=str(out_dir),
            speeds={
                "5.5kn": ref.openfoam.speed_5_5kn.to_dict(),
                "6.2kn": ref.openfoam.speed_6_2kn.to_dict(),
            },
        )

    res1 = run_campaign(
        CampaignConfig(iterations=1, population=4, seed=42, work_dir=work, tier2_top=1, pre_screen=False),
        evaluator_fn=_surrogate_evaluator,
        seakeeping_fn=fake_seak,
        cfd_fn=fake_cfd,
    )
    assert len(rejected_hashes) == 1
    bad_hash = rejected_hashes[0]
    assert all(e.get("design_hash") != bad_hash for e in res1.pareto_front)

    res2 = run_campaign(
        CampaignConfig(
            iterations=2, population=4, seed=42, work_dir=work, tier2_top=1, resume=True, pre_screen=False
        ),
        evaluator_fn=_surrogate_evaluator,
        seakeeping_fn=fake_seak,
        cfd_fn=fake_cfd,
    )
    assert all(e.get("design_hash") != bad_hash for e in res2.pareto_front)


def test_step5_skips_cfd_when_seakeeping_fails_and_caches_rejection() -> None:
    """When Capytaine fails a hull in Step 5, OpenFOAM must be skipped and cached across resume."""
    work = _clean_dir(TEST_WORK_ROOT / "tier2_skip_cfd_on_seak_fail")
    seen_hashes: list[str] = []
    calls = {"cfd": 0}

    def bad_seak(hull: Hull, out_dir: Path, ref) -> SeakeepingMetrics:
        seen_hashes.append(hull.design_hash())
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = tuple(
            {
                "speed_kn": r.speed_kn,
                "heading": r.heading,
                "sea": r.sea,
                "bow_dips_per_min": r.bow_dips_per_min,
                "pitch_sig_deg": r.pitch_sig_deg,
                "roll_sig_deg": r.roll_sig_deg,
                "seat_acc_rms_ms2": r.seat_acc_rms_ms2 + 0.30,
            }
            for r in ref.capytaine.rows_225
        )
        return SeakeepingMetrics(
            valid=True,
            error=None,
            quick=False,
            elapsed_s=0.1,
            gm_t_cm=ref.capytaine.gm_t_cm,
            roll_period_s=ref.capytaine.roll_period_s,
            rows=rows,
        )

    def counted_cfd(hull: Hull, out_dir: Path, ref) -> CfdMetrics:
        calls["cfd"] += 1
        raise AssertionError("cfd_fn should not be called after seakeeping gate failure")

    res1 = run_campaign(
        CampaignConfig(iterations=1, population=1, seed=42, work_dir=work, tier2_top=1, pre_screen=False),
        evaluator_fn=_surrogate_evaluator,
        seakeeping_fn=bad_seak,
        cfd_fn=counted_cfd,
    )
    assert len(seen_hashes) == 1
    assert calls["cfd"] == 0
    assert len(res1.tier2_verified) == 1
    rec = next(iter(res1.tier2_verified.values()))
    assert rec["seakeeping_rejected"] is True
    assert rec["cfd"] is None
    assert rec["tier2_passed"] is False

    # Rejected iter1 hull drops from Pareto, leaving only baseline; once both are rejected,
    # subsequent resumes make zero additional Tier 2 seakeeping or CFD calls.
    run_campaign(
        CampaignConfig(
            iterations=1, population=1, seed=42, work_dir=work, tier2_top=1, resume=True, pre_screen=False
        ),
        evaluator_fn=_surrogate_evaluator,
        seakeeping_fn=bad_seak,
        cfd_fn=counted_cfd,
    )
    assert len(seen_hashes) == 2
    assert len(set(seen_hashes)) == 2
    run_campaign(
        CampaignConfig(
            iterations=1, population=1, seed=42, work_dir=work, tier2_top=1, resume=True, pre_screen=False
        ),
        evaluator_fn=_surrogate_evaluator,
        seakeeping_fn=bad_seak,
        cfd_fn=counted_cfd,
    )
    assert len(seen_hashes) == 2
    assert calls["cfd"] == 0


def test_sigma_anneals_when_feasible_without_utility_gain() -> None:
    """When feasible candidates stop improving best utility, sigma must decay below initial scale."""
    work = _clean_dir(TEST_WORK_ROOT / "sigma_anneal")
    space = DesignSpace.default()

    def flat_eval(hull: Hull, cand_dir: Path, ref) -> CandidateMetrics:
        return _surrogate_evaluator(ref.hull, cand_dir, ref)

    run_campaign(
        CampaignConfig(iterations=5, population=3, seed=42, work_dir=work, tier2_top=0, pre_screen=False),
        evaluator_fn=flat_eval,
    )
    st = json.loads((work / "state.json").read_text())
    max_rel_sigma = max(float(s) / spec.scale for s, spec in zip(st["sigma"], space.params))
    assert max_rel_sigma < 0.16


def test_tier2_diagnostic_mode_preserves_pareto_candidates() -> None:
    base_work = _clean_dir(TEST_WORK_ROOT / "tier2_diag_base")
    dry_work = _clean_dir(TEST_WORK_ROOT / "tier2_diag_dry")
    quick_work = _clean_dir(TEST_WORK_ROOT / "tier2_diag_quick")

    def fake_seak_quick(hull: Hull, out_dir: Path, ref) -> SeakeepingMetrics:
        out_dir.mkdir(parents=True, exist_ok=True)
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
            for r in ref.capytaine.rows_225
            if r.speed_kn == 4.5 and r.heading == "head"
        )
        return SeakeepingMetrics(
            valid=True,
            error=None,
            quick=True,
            elapsed_s=0.1,
            gm_t_cm=ref.capytaine.gm_t_cm,
            roll_period_s=ref.capytaine.roll_period_s,
            rows=rows,
        )

    def fake_cfd_dry(hull: Hull, out_dir: Path, ref) -> CfdMetrics:
        out_dir.mkdir(parents=True, exist_ok=True)
        return CfdMetrics(
            valid=True,
            error=None,
            dry_run=True,
            elapsed_s=0.1,
            bashrc=str(resolve_openfoam_bashrc()),
            bashrc_exists=True,
            staging_dir=str(out_dir),
            speeds=None,
        )

    def fake_cfd_ok(hull: Hull, out_dir: Path, ref) -> CfdMetrics:
        out_dir.mkdir(parents=True, exist_ok=True)
        return CfdMetrics(
            valid=True,
            error=None,
            dry_run=False,
            elapsed_s=0.1,
            bashrc=str(resolve_openfoam_bashrc()),
            bashrc_exists=True,
            staging_dir=str(out_dir),
            speeds={
                "5.5kn": ref.openfoam.speed_5_5kn.to_dict(),
                "6.2kn": ref.openfoam.speed_6_2kn.to_dict(),
            },
        )

    res_base = run_campaign(
        CampaignConfig(iterations=2, population=3, seed=42, work_dir=base_work, tier2_top=0, pre_screen=False),
        evaluator_fn=_surrogate_evaluator,
    )
    res_dry = run_campaign(
        CampaignConfig(
            iterations=2,
            population=3,
            seed=42,
            work_dir=dry_work,
            tier2_top=1,
            cfd_dry_run=True,
            quick_tier2=True,
            pre_screen=False,
        ),
        evaluator_fn=_surrogate_evaluator,
        seakeeping_fn=fake_seak_quick,
        cfd_fn=fake_cfd_dry,
    )
    assert res_dry.pareto_count == res_base.pareto_count
    assert res_dry.feasible_count == res_base.feasible_count
    assert {e["design_hash"] for e in res_dry.pareto_front} == {
        e["design_hash"] for e in res_base.pareto_front
    }
    top_dry = res_dry.pareto_front[0]
    assert top_dry["gate_report"]["passed"] is True
    assert top_dry["tier2_passed"] is False
    # Gates version 17: the CFD dry run is a reported finding and fails no gate (up to version 16
    # it failed the Tier 2 gate report). The quick seakeeping run still leaves Tier 2 unpassed.
    assert top_dry["tier2_gate_report"]["passed"] is True
    assert [f["gate"] for f in top_dry["tier2_gate_report"]["cfd_findings"]] == ["cfd_dry_run"]
    assert len(res_dry.tier2_verified) == 1

    res_quick = run_campaign(
        CampaignConfig(
            iterations=2,
            population=3,
            seed=42,
            work_dir=quick_work,
            tier2_top=1,
            cfd_dry_run=False,
            quick_tier2=True,
            pre_screen=False,
        ),
        evaluator_fn=_surrogate_evaluator,
        seakeeping_fn=fake_seak_quick,
        cfd_fn=fake_cfd_ok,
    )
    assert res_quick.pareto_count == res_base.pareto_count
    assert res_quick.pareto_front[0]["gate_report"]["passed"] is True
    assert res_quick.pareto_front[0]["tier2_passed"] is False
    assert "tier2_gate_report" in res_quick.pareto_front[0]


def test_real_smoke_on_ssd3() -> None:
    work = _clean_dir(TEST_WORK_ROOT / "real_smoke")
    res = run_smoke(work, seed=42, iterations=1, population=2, skip_resistance=True)
    assert res.status == "completed"
    assert res.feasible_count >= 1
    assert (work / "state.json").is_file()
    assert (work / "pareto.json").is_file()
    assert (work / "ledger.jsonl").is_file()
    assert (work / "best_candidate.hull.json").is_file()
    # Verify real baseline metrics inside ledger: the class ratio is the published one of the
    # active baseline (data/kayak-10-9-specs.json; v0.2.6: 10.88, v0.2.5: 10.89).
    ref = load_baseline_reference()
    first = json.loads((work / "ledger.jsonl").read_text().splitlines()[0])
    assert first["candidate_id"] == "baseline"
    assert first["metrics"]["sr_4in"] == ref.sr_4in
    assert first["gate_report"]["passed"] is True
    # Also verify real evaluator works directly on best_candidate
    best_hull = Hull.model_validate_json((work / "best_candidate.hull.json").read_text())
    m = evaluate_tier0_tier1(best_hull, work / "verify_best", ref, skip_resistance=True)
    assert m.valid is True
    assert replace(m).valid is True


def test_surrogate_lp_proposes_feasible_positive_gain_step() -> None:
    """When enough evaluated points exist, _propose_surrogate_lp_vectors yields feasible higher-speed steps."""
    from rsi.gates import evaluate_gates
    from rsi.loop import _propose_surrogate_lp_vectors

    work = _clean_dir(TEST_WORK_ROOT / "surrogate_lp_step")
    run_campaign(
        CampaignConfig(iterations=4, population=11, seed=101, work_dir=work, pre_screen=False),
        evaluator_fn=_surrogate_evaluator,
    )
    entries = [json.loads(ln) for ln in (work / "ledger.jsonl").read_text().splitlines()]
    pareto = json.loads((work / "pareto.json").read_text())["frontier"]
    assert pareto
    anchor = pareto[0]["vector"]
    ref = load_baseline_reference()
    space = DesignSpace.default()

    lp_props = _propose_surrogate_lp_vectors(space, ref, entries, anchor)
    assert lp_props
    assert all(tag == "surrogate_lp" for _, tag in lp_props)
    best_speed_gains = []
    for vec, _ in lp_props:
        hull = vector_to_hull(vec, ref.hull, space, clamp=True)
        m = _surrogate_evaluator(hull, work / "lp_eval", ref)
        rep = evaluate_gates(m, ref)
        assert rep.passed is True, rep.violations
        best_speed_gains.append(rep.objectives["speed_gain_kn"])
    assert max(best_speed_gains) > pareto[0]["gate_report"]["objectives"]["speed_gain_kn"] - 1e-6


def test_surrogate_lp_fires_inside_a_campaign_that_never_reloaded_its_ledger() -> None:
    """The LP step reads entries the running process holds, not only entries read back from disk."""
    work = _clean_dir(TEST_WORK_ROOT / "surrogate_lp_live")
    run_campaign(
        CampaignConfig(iterations=6, population=11, seed=101, work_dir=work, pre_screen=False),
        evaluator_fn=_surrogate_evaluator,
    )
    entries = [json.loads(ln) for ln in (work / "ledger.jsonl").read_text().splitlines()]
    strategies = {(e.get("provenance") or {}).get("strategy") for e in entries}
    assert "surrogate_lp" in strategies, sorted(str(s) for s in strategies)


def test_ledger_entry_has_the_same_shape_in_memory_as_after_a_reload() -> None:
    """A tuple in memory is a list after a resume; code that reads entries must see one shape."""
    ref = load_baseline_reference()
    metrics = _surrogate_evaluator(ref.hull, TEST_WORK_ROOT / "entry_shape", ref)
    assert isinstance(metrics.catch_widths_mm, tuple)
    entry = LedgerEntry(
        candidate_id="shape",
        iteration=0,
        index=0,
        timestamp_utc="2026-01-01T00:00:00Z",
        status="evaluated",
        design_hash=ref.design_hash,
        hull_path=None,
        vector=DesignSpace.default().baseline_vector(),
        metrics=metrics.to_dict(),
        gate_report=None,
        diagnosis={},
        provenance={},
    ).to_dict()
    assert entry == json.loads(json.dumps(entry))
    assert isinstance(entry["metrics"]["catch_widths_mm"], list)


def _beam_proposals(limit_offset_m: float) -> tuple[list[float], float, float]:
    """Propose around one feasible hull while an avoid bound sits limit_offset_m from its beam."""
    space = DesignSpace.default()
    incumbent = space.baseline_vector()
    idx = space.index_by_name()["target_beam_m"]
    limit = incumbent[idx] + limit_offset_m
    hints = AdaptationHints(
        avoid_bounds={"target_beam_m": {"side": "upper", "limit": limit, "reason": "test"}}
    )
    proposals = _propose_candidate_vectors(
        np.random.default_rng(5),
        12,
        space,
        list(incumbent),
        [0.2 * p.scale for p in space.params],
        hints,
        [list(incumbent)],
        None,
    )
    return [vec[idx] for vec, _ in proposals], incumbent[idx], limit


def test_avoid_bound_that_excludes_a_feasible_hull_does_not_move_the_population() -> None:
    """One infeasible hull's beam must not push every proposal below a hull known to be feasible."""
    beams, incumbent_beam, limit = _beam_proposals(-0.0004)
    assert limit < incumbent_beam
    # Proposals may stay where the feasible hull is, and none goes beyond it.
    assert sum(b >= limit for b in beams) >= len(beams) // 2, sorted(beams)
    assert max(beams) <= incumbent_beam + 1e-12
    assert len({round(b, 9) for b in beams}) > 1


def test_avoid_bound_with_no_feasible_hull_beyond_it_still_applies() -> None:
    beams, incumbent_beam, limit = _beam_proposals(+0.0004)
    assert limit > incumbent_beam
    assert max(beams) <= limit


def test_surrogate_lp_also_offers_parts_of_its_first_step() -> None:
    """Gates the linear model misses can fail the full step; parts of it are offered beside it."""
    work = _clean_dir(TEST_WORK_ROOT / "surrogate_lp_fractions")
    run_campaign(
        CampaignConfig(iterations=4, population=11, seed=101, work_dir=work, pre_screen=False),
        evaluator_fn=_surrogate_evaluator,
    )
    entries = [json.loads(ln) for ln in (work / "ledger.jsonl").read_text().splitlines()]
    anchor = np.array(json.loads((work / "pareto.json").read_text())["frontier"][0]["vector"])
    props = [
        np.array(vec)
        for vec, _ in _propose_surrogate_lp_vectors(
            DesignSpace.default(), load_baseline_reference(), entries, anchor.tolist()
        )
    ]
    assert len(props) >= 1 + len(LP_STEP_FRACTIONS)
    full_step = props[0] - anchor
    assert float(np.linalg.norm(full_step)) > 0.0
    for frac in LP_STEP_FRACTIONS:
        assert any(np.allclose(p - anchor, frac * full_step, rtol=0.0, atol=1e-12) for p in props[1:]), frac


def test_surrogate_lp_keeps_zero_sensitivity_topsides_untouched() -> None:
    """Primary LP pass holds all topsides parameters at anchor to preserve bow freeboard and foot room."""
    work = _clean_dir(TEST_WORK_ROOT / "surrogate_lp_l1")
    run_campaign(
        CampaignConfig(iterations=4, population=11, seed=101, work_dir=work, pre_screen=False),
        evaluator_fn=_surrogate_evaluator,
    )
    entries = [json.loads(ln) for ln in (work / "ledger.jsonl").read_text().splitlines()]
    space = DesignSpace.default()
    idx = space.index_by_name()
    # Even if catch_widths_mm artificially decreases with lower sheer_h_fwd_frac, LP must hold topsides.
    for ent in entries:
        m = ent.get("metrics")
        vec = ent.get("vector")
        if isinstance(m, dict) and isinstance(vec, list) and isinstance(m.get("catch_widths_mm"), list):
            delta = (vec[idx["sheer_h_fwd_frac"]] - space.params[idx["sheer_h_fwd_frac"]].baseline) * 100.0
            m["catch_widths_mm"] = [float(cw) + delta for cw in m["catch_widths_mm"]]

    anchor = json.loads((work / "pareto.json").read_text())["frontier"][0]["vector"]
    lp_props = _propose_surrogate_lp_vectors(space, load_baseline_reference(), entries, anchor)
    assert lp_props
    for vec, _ in lp_props:
        for spec in space.params:
            if spec.group == "topsides":
                assert abs(vec[idx[spec.name]] - anchor[idx[spec.name]]) < 1e-12, spec.name


def test_run_campaign_frozen_groups_holds_topsides_exact() -> None:
    """frozen_groups=('topsides',) freezes all topsides parameters at baseline/seed values."""
    work = _clean_dir(TEST_WORK_ROOT / "frozen_topsides")
    res = run_campaign(
        CampaignConfig(
            iterations=4,
            population=8,
            seed=77,
            work_dir=work,
            pre_screen=False,
            frozen_groups=("topsides",),
        ),
        evaluator_fn=_surrogate_evaluator,
    )
    assert res.feasible_count >= 2
    assert res.provenance.get("frozen_groups") == ["topsides"]
    space = DesignSpace.default()
    base_vec = space.baseline_vector()
    top_indices = [i for i, spec in enumerate(space.params) if spec.group == "topsides"]
    entries = [json.loads(ln) for ln in (work / "ledger.jsonl").read_text().splitlines()]
    evals = [e for e in entries if e.get("status") == "evaluated"]
    assert len(evals) > 1
    for ent in evals:
        for i in top_indices:
            assert ent["vector"][i] in (base_vec[i], round(base_vec[i], 10)), space.params[i].name


def test_select_diverse_tier2_candidates_avoids_near_duplicate_clones() -> None:
    """Tier-2 shortlist spreads selections across distinct designs instead of testing clones."""
    from rsi.loop import _select_diverse_tier2_candidates

    space = DesignSpace.default()
    base = space.baseline_vector()
    idx = space.index_by_name()
    tb_scale = next(p.scale for p in space.params if p.name == "target_beam_m")

    def _cand(cid: str, delta_scales: float) -> dict[str, object]:
        v = list(base)
        v[idx["target_beam_m"]] += delta_scales * tb_scale
        return {"candidate_id": cid, "vector": v}

    c_top = _cand("top", 0.0)
    c_clone = _cand("clone", 0.05)
    c_distinct = _cand("distinct", 0.40)
    picked = _select_diverse_tier2_candidates([c_top, c_clone, c_distinct], 2, space, min_norm_dist=0.25)
    assert [c["candidate_id"] for c in picked] == ["top", "distinct"]
    # k=1 still returns only the top utility candidate
    assert [c["candidate_id"] for c in _select_diverse_tier2_candidates([c_top, c_clone, c_distinct], 1, space)] == ["top"]


def test_surrogate_lp_skips_near_duplicate_previously_evaluated_lp_steps() -> None:
    """Near-identical perturbed LP steps already evaluated as surrogate_lp are skipped."""
    work = _clean_dir(TEST_WORK_ROOT / "surrogate_lp_dedup")
    run_campaign(
        CampaignConfig(iterations=4, population=11, seed=101, work_dir=work, pre_screen=False),
        evaluator_fn=_surrogate_evaluator,
    )
    entries = [json.loads(ln) for ln in (work / "ledger.jsonl").read_text().splitlines()]
    anchor = json.loads((work / "pareto.json").read_text())["frontier"][0]["vector"]
    space = DesignSpace.default()
    ref = load_baseline_reference()
    first = _propose_surrogate_lp_vectors(space, ref, entries, anchor)
    assert first

    scales = np.array([p.scale for p in space.params], dtype=float)
    rng = np.random.default_rng(9)
    for k, (vec, _) in enumerate(first):
        perturbed = space.clamp((np.array(vec, dtype=float) + rng.normal(0.0, 1e-4, len(scales)) * scales).tolist())
        entries.append(
            {
                "candidate_id": f"prev_lp_{k}",
                "status": "evaluated",
                "vector": perturbed,
                "metrics": entries[-1]["metrics"],
                "provenance": {"strategy": "surrogate_lp"},
            }
        )

    second = _propose_surrogate_lp_vectors(space, ref, entries, anchor)
    assert second == []


def _lp_case_with_fixed_l4(tag: str, l4_m: float):
    """Ledger, anchor and evaluator of a campaign whose 4 in length no parameter can move."""

    def evaluator(hull: Hull, cand_dir: Path, baseline) -> CandidateMetrics:
        return replace(_surrogate_evaluator(hull, cand_dir, baseline), l4_m=l4_m)

    work = _clean_dir(TEST_WORK_ROOT / tag)
    run_campaign(
        CampaignConfig(iterations=4, population=11, seed=101, work_dir=work, pre_screen=False),
        evaluator_fn=evaluator,
    )
    entries = [json.loads(ln) for ln in (work / "ledger.jsonl").read_text().splitlines()]
    pareto = json.loads((work / "pareto.json").read_text())["frontier"]
    assert pareto
    return work, entries, pareto[0], evaluator


def test_surrogate_lp_still_steps_from_an_anchor_inside_its_own_margin() -> None:
    """A hull that passes a gate with less spare than the LP asks for must still get an LP step.

    The LP asks for 0.5 mm of spare 4 in length. An anchor 0.2 mm above the gate, on a quantity
    that no parameter moves, made the LP infeasible, so it proposed nothing at all.
    """
    from rsi.gates import L4_MIN_M, evaluate_gates
    from rsi.loop import LP_GATE_MARGINS

    l4_m = L4_MIN_M + 0.0002
    assert 0.0 < l4_m - L4_MIN_M < LP_GATE_MARGINS["l4_m"]
    work, entries, top, evaluator = _lp_case_with_fixed_l4("surrogate_lp_inside_margin", l4_m)
    ref = load_baseline_reference()
    space = DesignSpace.default()

    lp_props = _propose_surrogate_lp_vectors(space, ref, entries, top["vector"])
    assert lp_props
    gains = []
    for vec, tag in lp_props:
        assert tag == "surrogate_lp"
        m = evaluator(vector_to_hull(vec, ref.hull, space, clamp=True), work / "lp_eval", ref)
        rep = evaluate_gates(m, ref)
        assert rep.passed is True, rep.violations
        gains.append(rep.objectives["speed_gain_kn"])
    assert max(gains) > top["gate_report"]["objectives"]["speed_gain_kn"] - 1e-6


def test_surrogate_lp_gives_up_its_margin_but_never_the_gate() -> None:
    """Below the gate itself, on a quantity no parameter moves, the LP still proposes nothing."""
    from rsi.gates import L4_MIN_M

    _, entries, top, _ = _lp_case_with_fixed_l4("surrogate_lp_below_gate", L4_MIN_M + 0.0002)
    for ent in entries:
        if isinstance(ent.get("metrics"), dict) and ent["metrics"].get("l4_m") is not None:
            ent["metrics"]["l4_m"] = L4_MIN_M - 0.0002
    props = _propose_surrogate_lp_vectors(
        DesignSpace.default(), load_baseline_reference(), entries, top["vector"]
    )
    assert props == []


def test_surrogate_lp_offers_only_vectors_the_hull_model_accepts(monkeypatch) -> None:
    """A step the hull model refuses is not offered; a shorter part of the second step is."""
    import rsi.loop as loop_mod

    work = _clean_dir(TEST_WORK_ROOT / "surrogate_lp_buildable")
    run_campaign(
        CampaignConfig(iterations=4, population=11, seed=101, work_dir=work, pre_screen=False),
        evaluator_fn=_surrogate_evaluator,
    )
    entries = [json.loads(ln) for ln in (work / "ledger.jsonl").read_text().splitlines()]
    anchor = np.array(json.loads((work / "pareto.json").read_text())["frontier"][0]["vector"])
    space = DesignSpace.default()
    ref = load_baseline_reference()
    free = _propose_surrogate_lp_vectors(space, ref, entries, anchor.tolist())
    # The full first step, its parts, and the second step with the wider radius.
    assert len(free) == 2 + len(LP_STEP_FRACTIONS)
    second = np.array(free[-1][0])

    def refusing(vec, base_hull, sp=None, *, clamp=False):
        """A hull model with one more rule, which refuses exactly the second step."""
        if np.allclose(np.array(vec, dtype=float), second, rtol=0.0, atol=1e-12):
            raise ValueError("sheer_plan must stay within [0.6, 1.5] times the waterline half-breadth")
        return vector_to_hull(vec, base_hull, sp, clamp=clamp)

    monkeypatch.setattr(loop_mod, "vector_to_hull", refusing)
    props = [np.array(v) for v, _ in _propose_surrogate_lp_vectors(space, ref, entries, anchor.tolist())]
    assert len(props) == len(free)
    for got, was in zip(props[:-1], free[:-1]):
        assert np.array_equal(got, np.array(was[0]))
    for vec in props:
        refusing(vec.tolist(), ref.hull, space, clamp=True)
    # What replaces the refused vector is a shorter part of the same step. How much shorter depends
    # on the baseline: the real hull model may already have shortened the second step once.
    was_step = second - anchor
    got_step = props[-1] - anchor
    part = float(got_step @ was_step) / float(was_step @ was_step)
    assert 0.2 < part < 1.0, part
    assert np.allclose(got_step, part * was_step, rtol=0.0, atol=1e-12)
