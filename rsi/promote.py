"""Candidate comparison vs v0.2.3 baseline and strictly gated promotion."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

from kayakgen.model.hull import Hull

from rsi.baseline import (
    DEFAULT_REPO_ROOT,
    FRICTION_REFERENCE_FILE,
    PANEL_WAVE_REFERENCE_FILE,
    BaselineReference,
    load_baseline_reference,
)
from rsi.diagnose import DiagnosticReport, diagnose_candidate
from rsi.evaluator import CandidateMetrics, evaluate_tier0_tier1, wave_term_not_full
from rsi.fidelity import (
    CfdMetrics,
    SeakeepingMetrics,
    evaluate_tier2_seakeeping,
    openfoam_bashrc_present,
    resolve_openfoam_bashrc,
)
from rsi.gates import RACE_PACE_POWERS_W, GateReport, evaluate_gates
from rsi.genome import DesignSpace, hull_to_vector
from rsi.paired_cfd import (
    ALLOW_FOREIGN_FLAG,
    DEFAULT_RERUN_FLAGGED,
    IDENTITY_MATCH,
    PAIRED_MODE,
    allow_foreign_reference,
    clear_foreign_allowance,
    current_reference_key,
    evaluate_tier2_cfd_mode,
    expected_result_mode,
    paired_result_is_assessed,
    result_identity_status,
)


def _finite_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _delta(cand: Any, base: Any, ndigits: int = 6) -> float | None:
    c = _finite_or_none(cand)
    b = _finite_or_none(base)
    if c is None or b is None:
        return None
    return round(c - b, ndigits)


def build_hydro_3load_payload(metrics: CandidateMetrics) -> dict[str, Any]:
    """Build normalized hydro_3load structure matching data/kayak-10-9-specs.json."""
    out: dict[str, Any] = {}
    loads = metrics.loads or {}
    for lb in (225, 265, 300):
        ld = loads.get(lb)
        if ld is None:
            out[f"load_{lb}"] = None
            continue
        gz_vals = [
            _finite_or_none(x) for x in (ld.gz_mm or ())
        ]
        out[f"load_{lb}"] = {
            "load_lb": lb,
            "T_cm": _finite_or_none(ld.t_cm),
            "draft_mm": _finite_or_none(ld.draft_mm),
            "Bwl_cm": _finite_or_none(ld.bwl_cm),
            "wet_m2": _finite_or_none(ld.wet_m2),
            "GM_cm": _finite_or_none(ld.gm_cm),
            "gm_cm": _finite_or_none(ld.gm_cm),
            "gz_mm": gz_vals,
            "gz_10_20_30_mm": [round(x, 1) if x is not None else None for x in gz_vals],
            "lcg_m": _finite_or_none(ld.lcg_m),
        }
    out["kn_225"] = (
        {str(k): _finite_or_none(v) for k, v in metrics.kn_225.items()}
        if metrics.kn_225 is not None
        else None
    )
    out["kn_265"] = (
        {str(k): _finite_or_none(v) for k, v in metrics.kn_265.items()}
        if metrics.kn_265 is not None
        else None
    )
    out["shell_area_m2"] = _finite_or_none(metrics.shell_area_m2)
    return out


def augment_metrics_dict(metrics: CandidateMetrics) -> dict[str, Any]:
    """Serialize CandidateMetrics with convenience and TEST_INFRA contract aliases."""
    d = metrics.to_dict()
    b4_val = _finite_or_none(metrics.b4_m)
    d["b_4in_cm"] = round(b4_val * 100.0, 2) if b4_val is not None else None
    d["watertight"] = bool(metrics.is_watertight and metrics.is_volume)
    d["max_signed_turn_forward_deg"] = _finite_or_none(metrics.fwd_wl_max_turn_deg)
    d["buttock_075_max_turn_change_deg"] = _finite_or_none(metrics.buttock_0075_peak_deg)
    d["keel_groove_mm"] = _finite_or_none(metrics.forebody_max_keel_groove_mm)
    d["bilge_k_min"] = _finite_or_none(metrics.forebody_min_k)
    d["bilge_dk_ds_max"] = _finite_or_none(metrics.forebody_max_abs_dk_ds)
    fch = _finite_or_none(metrics.foot_clear_height_m)
    fcw = _finite_or_none(metrics.foot_clear_width_m)
    d["foot_clear_height_cm"] = round(fch * 100.0, 2) if fch is not None else None
    d["foot_clear_width_at_25cm"] = round(fcw * 100.0, 2) if fcw is not None else None
    return d


def _compute_deltas(
    metrics: CandidateMetrics,
    baseline: BaselineReference,
    seakeeping: SeakeepingMetrics | None,
    cfd: CfdMetrics | None,
) -> dict[str, Any]:
    b4_cm_cand = (
        round(metrics.b4_m * 100.0, 4) if _finite_or_none(metrics.b4_m) is not None else None
    )
    b4_cm_base = round(baseline.b4_m * 100.0, 4)
    class_form = {
        "sr_4in": _delta(metrics.sr_4in, baseline.sr_4in, 4),
        "sr_4in_exact": _delta(metrics.sr_4in_exact, baseline.sr_4in_exact, 6),
        "usca_4in_pct": _delta(metrics.usca_4in_pct, baseline.usca_4in_pct, 4),
        "usca_4in_pct_exact": _delta(metrics.usca_4in_pct_exact, baseline.usca_4in_pct_exact, 6),
        "l4_m": _delta(metrics.l4_m, baseline.l4_m, 6),
        "b4_m": _delta(metrics.b4_m, baseline.b4_m, 6),
        "b_4in_cm": _delta(b4_cm_cand, b4_cm_base, 4),
        "l_oa_m": _delta(metrics.l_oa_m, baseline.l_oa_m, 6),
        "b_oa_cm": _delta(metrics.b_oa_cm, baseline.b_oa_cm, 4),
    }

    kn_deltas: dict[str, Any] = {}
    gains: list[float] = []
    if metrics.kn_225 is not None:
        base_kn_exact = baseline.kn_225_exact or {}
        for p_w, base_kn in baseline.kn_225.items():
            cand_exact = (
                metrics.kn_225_exact.get(p_w)
                if metrics.kn_225_exact is not None
                else metrics.kn_225.get(p_w)
            )
            # Exact against exact where the spec file carries unrounded speeds (see rsi.gates).
            base_ref = (
                base_kn_exact.get(p_w, base_kn) if metrics.kn_225_exact is not None else base_kn
            )
            d_exact = _delta(cand_exact, base_ref, 6)
            kn_deltas[str(p_w)] = d_exact
            if d_exact is not None:
                gains.append(d_exact)
    kn_deltas["mean_speed_gain_kn"] = round(sum(gains) / len(gains), 6) if gains else None
    # The objective's powers (rsi.gates.RACE_PACE_POWERS_W; 40, 60 and 90 W since gates version 13).
    race_gains = [
        kn_deltas[str(p)] for p in RACE_PACE_POWERS_W if kn_deltas.get(str(p)) is not None
    ]
    kn_deltas["race_pace_powers_w"] = list(RACE_PACE_POWERS_W)
    kn_deltas["race_pace_gain_kn"] = (
        round(sum(race_gains) / len(race_gains), 6) if race_gains else None
    )

    kn_265_deltas: dict[str, Any] | None = None
    if metrics.kn_265 is not None and baseline.kn_265 is not None:
        kn_265_deltas = {}
        gains_265: list[float] = []
        base_265_exact = baseline.kn_265_exact or {}
        for p_w, base_kn in baseline.kn_265.items():
            cand_exact = (
                metrics.kn_265_exact.get(p_w)
                if metrics.kn_265_exact is not None
                else metrics.kn_265.get(p_w)
            )
            base_ref = (
                base_265_exact.get(p_w, base_kn) if metrics.kn_265_exact is not None else base_kn
            )
            d_exact = _delta(cand_exact, base_ref, 6)
            kn_265_deltas[str(p_w)] = d_exact
            if d_exact is not None:
                gains_265.append(d_exact)
        kn_265_deltas["mean_speed_gain_kn"] = (
            round(sum(gains_265) / len(gains_265), 6) if gains_265 else None
        )

    loads_delta: dict[str, Any] = {}
    cand_loads = metrics.loads or {}
    for lb, base_ld in baseline.loads.items():
        c_ld = cand_loads.get(lb)
        if c_ld is None:
            loads_delta[str(lb)] = None
            continue
        loads_delta[str(lb)] = {
            "gm_cm": _delta(c_ld.gm_cm, base_ld.gm_cm, 4),
            "gz_mm": (
                [_delta(c_ld.gz_mm[i], base_ld.gz_mm[i], 4) for i in range(3)]
                if c_ld.gz_mm is not None
                else None
            ),
            "t_cm": _delta(c_ld.t_cm, base_ld.t_cm, 3),
            "draft_mm": _delta(c_ld.draft_mm, base_ld.draft_mm, 3),
            "bwl_cm": _delta(c_ld.bwl_cm, base_ld.bwl_cm, 3),
            "wet_m2": _delta(c_ld.wet_m2, base_ld.wet_m2, 4),
            "lcg_mm": (
                round((c_ld.lcg_m - base_ld.lcg_m) * 1000.0, 3)
                if base_ld.lcg_m is not None and _finite_or_none(c_ld.lcg_m) is not None
                else None
            ),
        }

    wl_cut_keys = (
        "Waterlines 0.05",
        "Waterlines 0.06",
        "Waterlines 0.07",
        "Waterlines 0.08",
        "Waterlines 0.09",
        "Waterlines 0.1016",
    )
    base_wl_vals = [
        cut.max_signed_turn_forward_deg
        for name in wl_cut_keys
        if (cut := baseline.fairness.cuts.get(name)) is not None
        and cut.max_signed_turn_forward_deg is not None
    ]
    if not base_wl_vals:
        base_wl_vals = [
            cut.max_signed_turn_forward_deg
            for name, cut in baseline.fairness.cuts.items()
            if name.startswith("Waterlines ") and cut.max_signed_turn_forward_deg is not None
        ]
    base_fwd_wl_turn = max(base_wl_vals) if base_wl_vals else None
    base_b75 = baseline.fairness.cuts.get("Buttocks 0.075")
    forebody_sections = [s for s in baseline.fairness.sections if 0.11 <= s.fraction <= 0.35]
    if not forebody_sections:
        forebody_sections = [s for s in baseline.fairness.sections if s.fraction <= 0.35]
    base_k_max = max(
        (s.peak_abs_dk_ds_per_m2 for s in forebody_sections if s.peak_abs_dk_ds_per_m2 is not None),
        default=None,
    )
    base_groove = max((s.keel_groove_mm for s in forebody_sections), default=0.0)
    fairness_delta = {
        "waterline_hollow_max_deg": _finite_or_none(metrics.waterline_hollow_max_deg),
        "fwd_wl_max_turn_deg": _delta(
            metrics.fwd_wl_max_turn_deg,
            base_fwd_wl_turn,
            6,
        ),
        "entry_zone_max_turn_deg": _finite_or_none(metrics.entry_zone_max_turn_deg),
        "entry_hollow_depth_mm": _finite_or_none(metrics.entry_hollow_depth_mm),
        "entry_pinch_max_deg": _finite_or_none(metrics.entry_pinch_max_deg),
        "buttock_0075_peak_deg": _delta(
            metrics.buttock_0075_peak_deg,
            base_b75.peak_turn_change_deg if base_b75 else None,
            6,
        ),
        "forebody_max_keel_groove_mm": _delta(metrics.forebody_max_keel_groove_mm, base_groove, 6),
        "forebody_min_k": _finite_or_none(metrics.forebody_min_k),
        "forebody_max_abs_dk_ds": _delta(metrics.forebody_max_abs_dk_ds, base_k_max, 4),
    }

    seak_delta: dict[str, Any] | None = None
    if seakeeping is not None and seakeeping.valid:
        row_map: dict[tuple[float, str, str], dict[str, Any]] = {}
        for r in seakeeping.rows or ():
            if isinstance(r, dict) and "speed_kn" in r and "heading" in r and "sea" in r:
                sp_v = _finite_or_none(r.get("speed_kn"))
                if sp_v is not None:
                    row_map[(sp_v, str(r["heading"]), str(r["sea"]))] = r
        cond_deltas: list[dict[str, Any]] = []
        for base_r in baseline.capytaine.rows_225:
            cand_r = row_map.get((base_r.speed_kn, base_r.heading, base_r.sea))
            if cand_r is None:
                continue
            cond_deltas.append(
                {
                    "speed_kn": base_r.speed_kn,
                    "heading": base_r.heading,
                    "sea": base_r.sea,
                    "bow_dips_per_min_delta": _delta(
                        cand_r.get("bow_dips_per_min"), base_r.bow_dips_per_min, 4
                    ),
                    "seat_acc_rms_ms2_delta": _delta(
                        cand_r.get("seat_acc_rms_ms2"), base_r.seat_acc_rms_ms2, 4
                    ),
                    "heave_sig_cm_delta": _delta(
                        cand_r.get("heave_sig_cm"), base_r.heave_sig_cm, 4
                    ),
                    "pitch_sig_deg_delta": _delta(
                        cand_r.get("pitch_sig_deg"), base_r.pitch_sig_deg, 4
                    ),
                    # Not gated. Reported because added form stability shows up here first.
                    "roll_sig_deg_delta": _delta(
                        cand_r.get("roll_sig_deg"), base_r.roll_sig_deg, 4
                    ),
                    "yaw_mom_rms_Nm_delta": _delta(
                        cand_r.get("yaw_mom_rms_Nm"), base_r.yaw_mom_rms_Nm, 4
                    ),
                }
            )
        seak_delta = {
            "gm_t_cm": _delta(seakeeping.gm_t_cm, baseline.capytaine.gm_t_cm, 4),
            "roll_period_s": _delta(seakeeping.roll_period_s, baseline.capytaine.roll_period_s, 4),
            "conditions": cond_deltas,
        }

    cfd_delta: dict[str, Any] | None = None
    if cfd is not None and cfd.valid and not cfd.dry_run and isinstance(cfd.speeds, dict):
        cfd_delta = {}
        base_map = {
            "5.5kn": baseline.openfoam.speed_5_5kn,
            "6.2kn": baseline.openfoam.speed_6_2kn,
        }
        for sp_key, base_sp in base_map.items():
            cand_sp = cfd.speeds.get(sp_key)
            if isinstance(cand_sp, dict) and cfd.mode == PAIRED_MODE:
                # A paired result carries its own differences, taken against the baseline on the
                # same mesh from the same state. Its absolute drag is at another step count than
                # the published 500-step baseline and must not be subtracted from it.
                d_total = cand_sp.get("drag_delta_N")
                u_mps = float(cand_sp.get("speed_kn", 0.0)) * 0.514444
                cfd_delta[sp_key] = {
                    "drag_total_N": _delta(d_total, 0.0, 4),
                    "effective_power_W": _delta(d_total * u_mps, 0.0, 3)
                    if isinstance(d_total, (int, float))
                    else None,
                    "drag_pressure_N": _delta(cand_sp.get("drag_delta_pressure_N"), 0.0, 4),
                    "drag_viscous_N": _delta(cand_sp.get("drag_delta_viscous_N"), 0.0, 4),
                }
            elif isinstance(cand_sp, dict):
                cfd_delta[sp_key] = {
                    "drag_total_N": _delta(cand_sp.get("drag_total_N"), base_sp.drag_total_N, 4),
                    "effective_power_W": _delta(
                        cand_sp.get("effective_power_W"), base_sp.effective_power_W, 3
                    ),
                    "drag_pressure_N": _delta(
                        cand_sp.get("drag_pressure_N"), base_sp.drag_pressure_N, 4
                    ),
                    "drag_viscous_N": _delta(
                        cand_sp.get("drag_viscous_N"), base_sp.drag_viscous_N, 4
                    ),
                }

    catch_delta: list[float | None] | None = None
    base_floors = getattr(baseline, "floors", None)
    base_catch = base_floors.catch_widths_mm if base_floors is not None else baseline.catch_widths_mm
    if metrics.catch_widths_mm is not None and len(metrics.catch_widths_mm) == len(base_catch):
        catch_delta = [
            _delta(c, b, 3) for c, b in zip(metrics.catch_widths_mm, base_catch)
        ]

    ld_225_c = cand_loads.get(225)
    ld_225_b = baseline.loads.get(225)
    ld_230_c = cand_loads.get(230)
    report_only = {
        # 100-mile race load (230 lb total): this hull's own values. data/kayak-10-9-specs.json
        # has no 230 lb case, so there is no stored baseline to difference against.
        "kn_230_exact": (
            {str(k): _finite_or_none(v) for k, v in metrics.kn_230_exact.items()}
            if metrics.kn_230_exact is not None
            else None
        ),
        "load_230": (
            {
                "draft_mm": _finite_or_none(ld_230_c.draft_mm),
                "gm_cm": _finite_or_none(ld_230_c.gm_cm),
                "gz_mm": [_finite_or_none(x) for x in (ld_230_c.gz_mm or ())],
            }
            if ld_230_c is not None
            else None
        ),
        "draft_225_mm": _finite_or_none(ld_225_c.draft_mm) if ld_225_c is not None else None,
        "draft_225_mm_delta": (
            _delta(ld_225_c.draft_mm, ld_225_b.draft_mm, 3)
            if ld_225_c is not None and ld_225_b is not None
            else None
        ),
        "b_oa_cm": _finite_or_none(metrics.b_oa_cm),
        "b_oa_cm_delta": _delta(metrics.b_oa_cm, baseline.b_oa_cm, 4),
        "shell_area_m2": _finite_or_none(metrics.shell_area_m2),
        "shell_area_m2_delta": _delta(metrics.shell_area_m2, baseline.shell_area_m2, 6),
        "aft_coaming_above_225wl_cm": _finite_or_none(metrics.aft_coaming_above_225wl_cm),
        "aft_coaming_above_225wl_cm_delta": _delta(
            metrics.aft_coaming_above_225wl_cm, baseline.aft_coaming_above_225wl_cm, 3
        ),
        "rear_deck_above_225wl_cm": _finite_or_none(metrics.rear_deck_above_225wl_cm),
        "rear_deck_above_225wl_cm_delta": _delta(
            metrics.rear_deck_above_225wl_cm, baseline.rear_deck_above_225wl_cm, 3
        ),
        "upper_hollow_max_deg": _finite_or_none(metrics.upper_hollow_max_deg),
    }

    return {
        "class_form": class_form,
        "catch_widths_mm": catch_delta,
        "kn_225": kn_deltas,
        "kn_265": kn_265_deltas,
        "loads": loads_delta,
        "fairness": fairness_delta,
        "seakeeping": seak_delta,
        "cfd": cfd_delta,
        "report_only": report_only,
    }


def _seakeeping_from_dict(raw: dict[str, Any]) -> SeakeepingMetrics:
    baja_raw = raw.get("baja_265")
    return SeakeepingMetrics(
        valid=bool(raw.get("valid", False)),
        error=raw.get("error"),
        quick=bool(raw.get("quick", False)),
        elapsed_s=float(raw.get("elapsed_s", 0.0)),
        gm_t_cm=_finite_or_none(raw.get("gm_t_cm")),
        roll_period_s=_finite_or_none(raw.get("roll_period_s")),
        added_mass_surge_kg=_finite_or_none(raw.get("added_mass_surge_kg")),
        added_mass_sway_kg=_finite_or_none(raw.get("added_mass_sway_kg")),
        info=raw.get("info"),
        rows=tuple(raw.get("rows") or ()),
        output_json_path=str(raw.get("output_json_path", "")),
        baja_265=dict(baja_raw) if isinstance(baja_raw, dict) else None,
    )


def _cfd_from_dict(raw: dict[str, Any]) -> CfdMetrics:
    return CfdMetrics(
        valid=bool(raw.get("valid", False)),
        error=raw.get("error"),
        dry_run=bool(raw.get("dry_run", True)),
        elapsed_s=float(raw.get("elapsed_s", 0.0)),
        bashrc=str(raw.get("bashrc", resolve_openfoam_bashrc())),
        bashrc_exists=bool(raw.get("bashrc_exists", False)),
        staging_dir=str(raw.get("staging_dir", "")),
        posed=raw.get("posed"),
        mesh_info=raw.get("mesh_info"),
        speeds=raw.get("speeds"),
        output_json_path=str(raw.get("output_json_path", "")),
        mode=str(raw.get("mode") or "cold_start"),
    )


def _lookup_verified_tier2_cache(
    work_dir: Path,
    design_hash: str,
    *,
    require_full_seakeeping: bool,
    require_executed_cfd: bool,
    cfd_result_mode: str | None = None,
    paired_reference: str | None = None,
    paired_branch_check: str | None = None,
    paired_solver_check: bool = False,
) -> tuple[SeakeepingMetrics | None, CfdMetrics | None]:
    """Safely look up cached Tier 2 artifacts matching exact design_hash.

    ``paired_solver_check`` refuses a paired result that does not record the same solver binary
    for the reference and for the candidate's run (``rsi.paired_cfd.result_identity_status``), so
    that the evaluation decides again with the reference as it is now. Without it such a result
    comes back and the gates name it (cfd_reference_solver). A stored result never brings an
    earlier invocation's --allow-foreign-cfd-reference with it.

    ``paired_branch_check`` restricts a paired result by its branch-change verdict
    (``rsi.paired_cfd.paired_result_is_assessed``): "checked" refuses a result stored before the
    check existed, whose speeds carry no verdict; "stayed" also refuses one with a flagged speed.

    ``cfd_result_mode`` restricts the CFD result to one kind (cold start or paired): the two are
    judged by different gates, so one must never stand in for the other. A paired result is a
    difference against one reference; with ``paired_reference`` given, a result taken against any
    other reference is not accepted.
    """

    def _usable(c: CfdMetrics) -> bool:
        if cfd_result_mode is not None and c.mode != cfd_result_mode:
            return False
        if c.mode == PAIRED_MODE and paired_reference is not None:
            if (c.mesh_info or {}).get("reference") != paired_reference:
                return False
        if c.mode == PAIRED_MODE and paired_solver_check and result_identity_status(c)["status"] != IDENTITY_MATCH:
            return False
        if c.mode == PAIRED_MODE and paired_branch_check is not None:
            return paired_result_is_assessed(c, stayed=paired_branch_check == "stayed")
        return True

    seak_found: SeakeepingMetrics | None = None
    cfd_found: CfdMetrics | None = None

    pareto_path = work_dir / "pareto.json"
    if pareto_path.is_file():
        try:
            pareto_data = json.loads(pareto_path.read_text())
            entry = (pareto_data.get("tier2_verified") or {}).get(design_hash)
            if isinstance(entry, dict):
                if isinstance(entry.get("seakeeping"), dict):
                    s = _seakeeping_from_dict(entry["seakeeping"])
                    if s.valid and (not require_full_seakeeping or not s.quick):
                        seak_found = s
                if isinstance(entry.get("cfd"), dict):
                    c = _cfd_from_dict(entry["cfd"])
                    if (
                        c.valid
                        and (not require_executed_cfd or not c.dry_run)
                        and _usable(c)
                        and isinstance(c.speeds, dict)
                        and "5.5kn" in c.speeds
                        and "6.2kn" in c.speeds
                    ):
                        cfd_found = c
        except Exception:  # noqa: BLE001
            pass

    if seak_found is not None and cfd_found is not None:
        return seak_found, clear_foreign_allowance(cfd_found)

    # Check direct work_dir, evaluate/<hash16>/, and compare/<hash16>/ when candidate.hull.json matches design_hash
    hash16 = design_hash.split(":")[-1][:16]
    candidate_locations = (
        (
            work_dir,
            work_dir / "capytaine_seakeeping.json",
            work_dir / "openfoam_cfd_metrics.json",
        ),
        (
            work_dir / "evaluate" / hash16,
            work_dir / "evaluate" / hash16 / "seakeeping" / "capytaine_seakeeping.json",
            work_dir / "evaluate" / hash16 / "cfd" / "openfoam_cfd_metrics.json",
        ),
        (
            work_dir / "compare" / hash16,
            work_dir / "compare" / hash16 / "seakeeping" / "capytaine_seakeeping.json",
            work_dir / "compare" / hash16 / "cfd" / "openfoam_cfd_metrics.json",
        ),
    )
    for base_dir, cap_path, of_path in candidate_locations:
        if seak_found is not None and cfd_found is not None:
            break
        cand_file = base_dir / "candidate.hull.json"
        if not cand_file.is_file():
            continue
        try:
            cached_hull = Hull.model_validate_json(cand_file.read_text())
            if cached_hull.design_hash() != design_hash:
                continue
            if seak_found is None and cap_path.is_file():
                cap_raw = json.loads(cap_path.read_text())
                baja_raw = cap_raw.get("baja_265")
                s = SeakeepingMetrics(
                    valid=True,
                    error=None,
                    quick=bool(cap_raw.get("quick", False)),
                    elapsed_s=0.0,
                    gm_t_cm=_finite_or_none(cap_raw.get("gm_t_cm")),
                    roll_period_s=_finite_or_none(cap_raw.get("roll_period_s")),
                    added_mass_surge_kg=_finite_or_none(cap_raw.get("added_mass_surge_kg")),
                    added_mass_sway_kg=_finite_or_none(cap_raw.get("added_mass_sway_kg")),
                    info=cap_raw.get("info"),
                    rows=tuple(cap_raw.get("rows") or ()),
                    output_json_path=str(cap_path),
                    baja_265=dict(baja_raw) if isinstance(baja_raw, dict) else None,
                )
                if not require_full_seakeeping or not s.quick:
                    seak_found = s

            if cfd_found is None and of_path.is_file():
                of_raw = json.loads(of_path.read_text())
                speeds = of_raw.get("speeds")
                of_mode = str(of_raw.get("mode") or "cold_start")
                if isinstance(speeds, dict) and "5.5kn" in speeds and "6.2kn" in speeds:
                    found = CfdMetrics(
                        valid=True,
                        error=None,
                        dry_run=False,
                        elapsed_s=0.0,
                        bashrc=str(resolve_openfoam_bashrc()),
                        bashrc_exists=openfoam_bashrc_present(resolve_openfoam_bashrc()),
                        staging_dir=str(of_path.parent),
                        posed=of_raw.get("posed"),
                        mesh_info=of_raw.get("mesh_info"),
                        speeds=speeds,
                        output_json_path=str(of_path),
                        mode=of_mode,
                    )
                    if _usable(found):
                        cfd_found = found
        except Exception:  # noqa: BLE001
            continue

    return seak_found, clear_foreign_allowance(cfd_found) if cfd_found is not None else None


def cfd_reference_solver_report(cfd: CfdMetrics | None, override_requested: bool) -> dict[str, Any] | None:
    """For the summary JSON: whether a paired CFD result's reference and candidate run share one
    solver binary, both digests, and whether --allow-foreign-cfd-reference was asked for and used.
    None when there is no paired result."""
    if cfd is None or cfd.mode != PAIRED_MODE or cfd.dry_run:
        return None
    verdict = result_identity_status(cfd)
    return {
        "status": verdict["status"],
        "reference_key": verdict["reference_key"],
        "reference_interfoam_sha256": verdict["reference_interfoam_sha256"],
        "candidate_interfoam_sha256": verdict["candidate_interfoam_sha256"],
        "detail": verdict["detail"],
        "override_requested": bool(override_requested),
        # The override decided something only where the identities do not match.
        "override_used": bool(verdict["allowed"]),
    }


@dataclass(frozen=True)
class ComparisonReport:
    """Comparison of a candidate Hull against v0.2.3 baseline."""

    candidate_path: str
    design_hash: str
    baseline_design_hash: str
    passed: bool
    tier01_passed: bool
    tier2_complete: bool
    tier2_passed: bool
    promotion_eligible: bool
    metrics: CandidateMetrics
    seakeeping: SeakeepingMetrics | None
    cfd: CfdMetrics | None
    gate_report: GateReport
    diagnostic: DiagnosticReport
    deltas: dict[str, Any]
    baseline_ref: BaselineReference | None = None
    # Paired CFD only: did one solver binary build the reference and run the candidate
    # (cfd_reference_solver_report). "override_used" records --allow-foreign-cfd-reference.
    cfd_reference_solver: dict[str, Any] | None = None

    def cfd_reference_solver_line(self) -> str | None:
        chk = self.cfd_reference_solver
        if chk is None:
            return None
        line = f"paired-CFD reference solver: {str(chk['status']).upper()}"
        if chk["override_used"]:
            line += f" (ACCEPTED with {ALLOW_FOREIGN_FLAG})"
        return (
            f"{line}: reference interFoam sha256 {chk['reference_interfoam_sha256'] or 'not recorded'}, "
            f"candidate run {chk['candidate_interfoam_sha256'] or 'not recorded'}"
        )

    def to_dict(self) -> dict[str, Any]:
        base_section: dict[str, Any] = {"design_hash": self.baseline_design_hash}
        if self.baseline_ref is not None:
            b = self.baseline_ref
            base_section.update(
                {
                    "sr_4in": b.sr_4in,
                    "sr_4in_exact": b.sr_4in_exact,
                    "usca_4in_pct": b.usca_4in_pct,
                    "usca_4in_pct_exact": b.usca_4in_pct_exact,
                    "l4_m": b.l4_m,
                    "b4_m": b.b4_m,
                    "b_4in_cm": round(b.b4_m * 100.0, 2),
                    "kn_225": {str(k): v for k, v in b.kn_225.items()},
                    "loads": {str(k): v.to_dict() for k, v in b.loads.items()},
                    "capytaine": {
                        "gm_t_cm": b.capytaine.gm_t_cm,
                        "roll_period_s": b.capytaine.roll_period_s,
                    },
                    "openfoam": {
                        "5.5kn": b.openfoam.speed_5_5kn.to_dict(),
                        "6.2kn": b.openfoam.speed_6_2kn.to_dict(),
                    },
                }
            )

        gates_dict = self.gate_report.to_dict()
        return {
            "candidate_path": self.candidate_path,
            "design_hash": self.design_hash,
            "baseline_design_hash": self.baseline_design_hash,
            "passed": self.passed,
            "tier01_passed": self.tier01_passed,
            "tier2_complete": self.tier2_complete,
            "tier2_passed": self.tier2_passed,
            "promotion_eligible": self.promotion_eligible,
            "cfd_reference_solver": self.cfd_reference_solver,
            "foreign_cfd_reference_allowed": bool((self.cfd_reference_solver or {}).get("override_used")),
            "candidate": {
                "design_hash": self.design_hash,
                "path": self.candidate_path,
                "metrics": augment_metrics_dict(self.metrics),
                "seakeeping": self.seakeeping.to_dict() if self.seakeeping is not None else None,
                "cfd": self.cfd.to_dict() if self.cfd is not None else None,
            },
            "baseline": base_section,
            "hydro_3load": build_hydro_3load_payload(self.metrics),
            "deltas": self.deltas,
            "gates": gates_dict,
            "gate_report": gates_dict,
            "diagnostic": self.diagnostic.to_dict(),
        }


@dataclass(frozen=True)
class PromotionReport:
    """Result of promote --dry-run or --apply check."""

    candidate_path: str
    target_hull_path: str
    dry_run: bool
    applied: bool
    passed: bool
    promotion_eligible: bool
    reason: str
    comparison: ComparisonReport
    backup_path: str | None = None
    verified_design_hash: str | None = None
    preview_diff: dict[str, Any] = field(default_factory=dict)
    # After --apply: what else in the repository is derived from the baseline hull, whether it
    # still matches, and the command that regenerates it (post_promotion_follow_up).
    follow_up: list[dict[str, Any]] = field(default_factory=list)
    # After --apply --refresh-references: one entry per reference builder that was run.
    reference_refresh: list[dict[str, Any]] = field(default_factory=list)
    # Whether verify-finalists showed this hull faster than the current baseline on panel grids
    # the search never used (unseen_grid_check). --apply needs it, or an explicit, recorded skip.
    unseen_grid_check: dict[str, Any] = field(default_factory=dict)

    def follow_up_lines(self) -> list[str]:
        return follow_up_lines(self.follow_up, self.reference_refresh)

    def unseen_grid_line(self) -> str:
        # The name is kept from gates versions up to 16, when the check averaged the hull pressure
        # over grids the search had not used. It is the finalist drag check of rsi.finalists.
        chk = self.unseen_grid_check
        return f"unseen-grid drag check: {str(chk.get('status', 'unknown')).upper()}: {chk.get('detail', '')}"

    def to_dict(self) -> dict[str, Any]:
        comp_dict = self.comparison.to_dict()
        return {
            "candidate_path": self.candidate_path,
            "target_hull_path": self.target_hull_path,
            "dry_run": self.dry_run,
            "applied": self.applied,
            "passed": self.passed,
            "promotion_eligible": self.promotion_eligible,
            "reason": self.reason,
            "backup_path": self.backup_path,
            "verified_design_hash": self.verified_design_hash,
            "preview_diff": self.preview_diff,
            "follow_up": self.follow_up,
            "reference_refresh": self.reference_refresh,
            "unseen_grid_check": self.unseen_grid_check,
            "unseen_grid_check_skipped": bool(self.unseen_grid_check.get("skipped")),
            "cfd_reference_solver": comp_dict["cfd_reference_solver"],
            "foreign_cfd_reference_allowed": comp_dict["foreign_cfd_reference_allowed"],
            "comparison": comp_dict,
            "gates": comp_dict["gates"],
            "deltas": comp_dict["deltas"],
            "diagnostic": comp_dict["diagnostic"],
        }


# --------------------------------------------------------------------------------------------
# What a promotion leaves behind
# --------------------------------------------------------------------------------------------

# The search's starting point (rsi.genome._DEFAULT_PARAMS) must equal the baseline hull to this.
GENOME_BASELINE_TOL = 1e-9

# Run in this order: the panel-wave builder loads the friction reference.
REFERENCE_BUILDERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("friction_reference", ("scripts/build_rsi_friction_reference.py",)),
    ("panel_wave_reference", ("scripts/build_rsi_panel_wave_reference.py", "--backend", "auto")),
)

_PAIRED_CFD_REFERENCE_COMMAND = (
    'python -c "from rsi.baseline import load_baseline_reference; '
    "from rsi.fidelity import resolve_openfoam_bashrc; "
    "from rsi.paired_cfd import PairedCfdSettings, ensure_cfd_reference, resolve_cfd_reference_root; "
    "ensure_cfd_reference(load_baseline_reference().hull, PairedCfdSettings(), "
    'resolve_openfoam_bashrc(), resolve_cfd_reference_root())"'
)

ReferenceRunner = Callable[[list[str], Path], tuple[int, str]]


def _reference_hash(path: Path) -> str | None:
    try:
        return json.loads(path.read_text()).get("design_hash")
    except (OSError, ValueError, AttributeError):
        return None


def genome_default_mismatches(hull: Hull) -> dict[str, dict[str, float]]:
    """Parameters whose default in rsi.genome differs from ``hull``: ``{name: {genome_default, hull}}``."""
    space = DesignSpace.default()
    vec = hull_to_vector(hull, space)
    return {
        spec.name: {"genome_default": float(spec.baseline), "hull": float(val)}
        for spec, val in zip(space.params, vec)
        if abs(float(spec.baseline) - float(val)) > GENOME_BASELINE_TOL
    }


def post_promotion_follow_up(repo_root: Path, hull: Hull) -> list[dict[str, Any]]:
    """Everything derived from the baseline hull, checked against ``hull``, with its rebuild command.

    ``status`` is "current" where a check shows the item matches ``hull``, "stale" where a check
    shows it does not, and "regenerate" where nothing in the file ties it to a hull, so it has to
    be assumed stale after a hull change. Entries are in the order to run them.
    """
    root = Path(repo_root)
    d_hash = hull.design_hash()
    items: list[dict[str, Any]] = []

    items.append(
        {
            "item": "published data",
            "paths": [
                "data/kayak-10-9-specs.json",
                "docs/surface-fairing/controls.json",
                "docs/surface-fairing/fairness.json",
                "data/openfoam-cfd-metrics.json",
                "data/capytaine-seakeeping.json",
                "data/rsi-seakeeping-reference.json",
                "data/offsets.csv",
                "site/",
            ],
            "status": "regenerate",
            "why": (
                "promote does not regenerate published data. load_baseline_reference reads the "
                "baseline's class ratio, stability, fairness, CFD drag and seakeeping from these "
                "files, so until they are rebuilt the gates compare with the previous hull's numbers"
            ),
            "commands": [
                "python3 cad/build_finished.py",
                "python3 cad/build_specs_and_ga.py",
                "python3 cad/inspect_fairness.py  # and cad/check_fairing_controls.py; arguments in docs/surface-fairing/README.md",
                "python3 cad/run_openfoam_cfd.py",
                "python3 cad/run_capytaine_seakeeping.py",
                "cp data/capytaine-seakeeping.json data/rsi-seakeeping-reference.json",
                "python3 cad/build_plates.py",
                "python3 site/build_site.py --dist _site",
            ],
        }
    )

    for name, rel, label in (
        ("friction_reference", f"data/{FRICTION_REFERENCE_FILE}", "friction reference"),
        ("panel_wave_reference", f"rsi/{PANEL_WAVE_REFERENCE_FILE}", "panel-wave reference"),
    ):
        cmd = next(" ".join(("python", *args)) for key, args in REFERENCE_BUILDERS if key == name)
        current = _reference_hash(root / rel) == d_hash
        why = (
            "carries the baseline hull's design hash"
            if current
            else "bound to another hull's design hash; load_baseline_reference raises until it is rebuilt"
        )
        if name == "panel_wave_reference":
            why += (
                ". Its Michell speed table is copied from data/kayak-10-9-specs.json: run the builder "
                "again after the published data is regenerated"
            )
        items.append(
            {
                "item": label,
                "paths": [rel],
                "status": "current" if current else "stale",
                "why": why,
                "commands": [cmd],
            }
        )

    try:
        mismatches = genome_default_mismatches(hull)
        genome_status = "stale" if mismatches else "current"
    except Exception as exc:  # noqa: BLE001 - a hull outside the design space still gets a report
        mismatches = {}
        genome_status = "stale"
        genome_error: str | None = str(exc)
    else:
        genome_error = None
    genome_item: dict[str, Any] = {
        "item": "genome defaults",
        "paths": ["rsi/genome.py"],
        "status": genome_status,
        "why": (
            "DesignSpace.default().baseline_vector() equals the baseline hull"
            if genome_status == "current"
            else "rsi.genome._DEFAULT_PARAMS still holds another hull's values, so vectors built from "
            "DesignSpace.default().baseline_vector() start from that hull, not from the baseline. In "
            "rsi/genome.py set the baseline (fourth) value of each ParameterSpec listed here to the "
            "value shown, then run the test"
        ),
        "commands": ["python -m pytest tests/test_rsi_baseline_consistency.py"],
        "set_to": {name: vals["hull"] for name, vals in mismatches.items()},
    }
    if genome_error is not None:
        genome_item["error"] = genome_error
    items.append(genome_item)

    items.append(
        {
            "item": "paired-CFD reference",
            "paths": ["$XDG_CACHE_HOME/kayak-10-9/cfd-reference/"],
            "status": "regenerate",
            "why": (
                "the reference flow state is keyed by the baseline's design hash; earlier paired "
                "results no longer count. It is built (hours) by the first paired CFD run against "
                "the new baseline, or directly with the command"
            ),
            "commands": [_PAIRED_CFD_REFERENCE_COMMAND],
        }
    )
    return items


def follow_up_lines(
    follow_up: list[dict[str, Any]], reference_refresh: list[dict[str, Any]] | None = None
) -> list[str]:
    """The follow-up list as text for the promote summary."""
    if not follow_up:
        return []
    lines: list[str] = []
    for run in reference_refresh or []:
        state = "ok" if run["ok"] else f"FAILED ({run['detail']})"
        lines.append(f"reference refresh: {run['command']}: {state}")
    lines.append("Derived from the baseline hull, to regenerate in this order (promote did not do it):")
    for it in follow_up:
        lines.append(f"  [{it['status'].upper()}] {it['item']} ({', '.join(it['paths'])}): {it['why']}")
        for name, val in it.get("set_to", {}).items():
            lines.append(f"      {name} = {val!r}")
        for cmd in it["commands"]:
            lines.append(f"      $ {cmd}")
    return lines


def _run_reference_builder(argv: list[str], cwd: Path) -> tuple[int, str]:
    proc = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, check=False)
    return proc.returncode, (proc.stdout + proc.stderr)[-2000:]


def refresh_references(repo_root: Path, runner: ReferenceRunner | None = None) -> list[dict[str, Any]]:
    """Run the friction and panel-wave reference builders in ``repo_root``, in that order.

    A builder is not run after an earlier one failed: the panel-wave builder loads the friction
    reference.
    """
    root = Path(repo_root)
    run = _run_reference_builder if runner is None else runner
    out: list[dict[str, Any]] = []
    failed = False
    for name, args in REFERENCE_BUILDERS:
        command = " ".join(("python", *args))
        if failed:
            out.append({"name": name, "command": command, "ok": False, "returncode": None, "detail": "not run: an earlier builder failed", "output_tail": ""})
            continue
        if not (root / args[0]).is_file():
            code, tail = 127, f"{args[0]} not found under {root}"
        else:
            code, tail = run([sys.executable, str(root / args[0]), *args[1:]], root)
        failed = code != 0
        out.append({"name": name, "command": command, "ok": code == 0, "returncode": code, "detail": f"exit {code}", "output_tail": tail})
    return out



def load_candidate_hull(candidate_path: Path) -> Hull:
    """Load and validate a candidate Hull JSON file."""
    path = Path(candidate_path)
    if not path.is_file():
        raise FileNotFoundError(f"Candidate hull file not found: {path}")
    return Hull.model_validate_json(path.read_text())


def compare_candidate(
    candidate_hull: Hull,
    baseline: BaselineReference,
    work_dir: Path,
    *,
    candidate_path: Path | None = None,
    tier2: bool = False,
    quick_seakeeping: bool = False,
    cfd_dry_run: bool = False,
    cfd_mode: str | None = None,
    cfd_rerun_flagged: int = DEFAULT_RERUN_FLAGGED,
    skip_resistance: bool = False,
    mesh_resolution: tuple[int, int] = (441, 129),
    tier2_n_jobs: int = 6,
    metrics: CandidateMetrics | None = None,
    seakeeping: SeakeepingMetrics | None = None,
    cfd: CfdMetrics | None = None,
    allow_foreign_cfd_reference: bool = False,
) -> ComparisonReport:
    """Evaluate (or accept precomputed) Tier 0/1 & optional Tier 2 metrics and compute deltas.

    Tier 2 is the seakeeping gates. Free-surface CFD is not a gate (rsi.gates, version 17) and
    is not run unless ``cfd_mode`` asks for it ("paired" or "cold"; None, the default, runs
    none). A CFD result, computed here or given as ``cfd``, is reported: its drag difference, its
    findings (``gate_report.cfd_findings``) and, for a paired result, whether one solver binary
    built the reference and ran the candidate (``cfd_reference_solver``;
    ``allow_foreign_cfd_reference`` is recorded there). None of it changes ``passed``,
    ``tier2_passed`` or ``promotion_eligible``.
    """
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    d_hash = candidate_hull.design_hash()
    cand_work = work / "compare" / d_hash.split(":")[-1][:16]
    cand_work.mkdir(parents=True, exist_ok=True)

    # Metrics from a campaign that solved only the gated load (panel_loads_skipped) have no 230
    # and 265 lb speeds: a comparison is made on the full evaluation, so they are not reused. Nor
    # are metrics whose wave term is the search's (gates version 18: SEARCH_WAVE_SPEEDS_KN, poses
    # started from the baseline's guide; rsi.evaluator.wave_term_not_full): promotion is judged on
    # the full, unguided wave term, which is what evaluate_tier0_tier1 computes by default.
    eval_metrics = (
        metrics
        if metrics is not None and not metrics.panel_loads_skipped and wave_term_not_full(metrics) is None
        else evaluate_tier0_tier1(
            candidate_hull,
            cand_work,
            baseline,
            skip_resistance=skip_resistance,
            mesh_resolution=mesh_resolution,
        )
    )

    tier01_report = evaluate_gates(eval_metrics, baseline)
    tier01_passed = tier01_report.passed

    eff_seak = seakeeping
    eff_cfd = cfd
    if tier2:
        cached_seak, cached_cfd = _lookup_verified_tier2_cache(
            work,
            d_hash,
            require_full_seakeeping=not quick_seakeeping,
            require_executed_cfd=not cfd_dry_run,
            cfd_result_mode=None if cfd_mode is None else expected_result_mode(cfd_mode, cfd_dry_run),
            paired_reference=current_reference_key(baseline),
            # Tier 2 is being run here, so a paired result that is flagged or unassessed goes back
            # to the evaluation, which repeats flagged speeds up to cfd_rerun_flagged times.
            paired_branch_check="stayed",
            # With the override a stored result is taken as it is; without it, one that does not
            # show a single solver binary goes back to the evaluation.
            paired_solver_check=not allow_foreign_cfd_reference,
        )
        if eff_seak is None:
            eff_seak = (
                cached_seak
                if cached_seak is not None
                else evaluate_tier2_seakeeping(
                    candidate_hull,
                    cand_work / "seakeeping",
                    baseline,
                    quick=quick_seakeeping,
                    n_jobs=tier2_n_jobs,
                )
            )
        if eff_cfd is None and cfd_mode is not None:
            eff_cfd = (
                cached_cfd
                if cached_cfd is not None
                else evaluate_tier2_cfd_mode(
                    candidate_hull,
                    cand_work / "cfd",
                    baseline,
                    mode=cfd_mode,
                    dry_run=cfd_dry_run,
                    rerun_flagged=cfd_rerun_flagged,
                    allow_foreign_reference=allow_foreign_cfd_reference,
                )
            )

    if eff_cfd is not None:
        # The override is this invocation's: applied here, and never inherited from a stored result.
        eff_cfd = allow_foreign_reference(eff_cfd) if allow_foreign_cfd_reference else clear_foreign_allowance(eff_cfd)
    gate_report = evaluate_gates(eval_metrics, baseline, seakeeping=eff_seak, cfd=eff_cfd)
    space = DesignSpace.default()
    vec: list[float] | None = None
    try:
        vec = hull_to_vector(candidate_hull, space)
    except Exception:  # noqa: BLE001
        vec = None

    diagnostic = diagnose_candidate(
        eval_metrics,
        gate_report,
        seakeeping=eff_seak,
        cfd=eff_cfd,
        vector=vec,
        space=space,
    )

    # Tier 2 is complete with full seakeeping. CFD is reported when present and required never
    # (gates version 17): whether it ran, failed or was a dry run changes nothing here.
    tier2_complete = bool(eff_seak is not None and eff_seak.valid and not eff_seak.quick)
    tier2_passed = bool(tier2_complete and gate_report.passed)
    promotion_eligible = tier2_passed
    deltas = _compute_deltas(eval_metrics, baseline, eff_seak, eff_cfd)

    return ComparisonReport(
        candidate_path=str(candidate_path) if candidate_path is not None else eval_metrics.hull_json_path,
        design_hash=d_hash,
        baseline_design_hash=baseline.design_hash,
        passed=gate_report.passed,
        tier01_passed=tier01_passed,
        tier2_complete=tier2_complete,
        tier2_passed=tier2_passed,
        promotion_eligible=promotion_eligible,
        metrics=eval_metrics,
        seakeeping=eff_seak,
        cfd=eff_cfd,
        gate_report=gate_report,
        diagnostic=diagnostic,
        deltas=deltas,
        baseline_ref=baseline,
        cfd_reference_solver=cfd_reference_solver_report(eff_cfd, allow_foreign_cfd_reference),
    )


def _build_preview_diff(candidate_hull: Hull, baseline: BaselineReference) -> dict[str, Any]:
    space = DesignSpace.default()
    base_vec = hull_to_vector(baseline.hull, space)
    try:
        cand_vec = hull_to_vector(candidate_hull, space)
    except Exception:  # noqa: BLE001
        return {
            "baseline_design_hash": baseline.design_hash,
            "candidate_design_hash": candidate_hull.design_hash(),
            "parameter_deltas": {},
        }

    param_deltas: dict[str, dict[str, float]] = {}
    for spec, bv, cv in zip(space.params, base_vec, cand_vec):
        if abs(cv - bv) > 1e-12:
            param_deltas[spec.name] = {
                "baseline": round(bv, 8),
                "candidate": round(cv, 8),
                "delta": round(cv - bv, 8),
            }
    return {
        "baseline_design_hash": baseline.design_hash,
        "candidate_design_hash": candidate_hull.design_hash(),
        "parameter_deltas": param_deltas,
    }


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _extract_probe_info(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    prov = raw.get("provenance") if isinstance(raw.get("provenance"), dict) else raw
    if not isinstance(prov, dict):
        return None
    relax = prov.get("gate_relaxation")
    if isinstance(relax, dict) and (relax.get("gate") or relax.get("gates")):
        return dict(relax)
    if prov.get("analysis_mode") == "gate_probe" or prov.get("promotion_ineligible"):
        return {"gate": str(prov.get("gate", "unknown")), "delta": prov.get("delta", "unknown")}
    if isinstance(raw.get("gate"), str) and "delta" in raw:
        return dict(raw)
    return None


def _detect_probe_provenance(candidate_path: Path, work_dir: Path, design_hash: str) -> dict[str, Any] | None:
    """Detect if candidate or its campaign directory originated from a gate-cost probe run."""
    dirs_to_check: list[Path] = []
    seen_dirs: set[Path] = set()
    for start_path, depth in ((candidate_path.resolve().parent, 4), (work_dir.resolve(), 3)):
        cur = start_path
        for _ in range(depth):
            if cur not in seen_dirs:
                seen_dirs.add(cur)
                dirs_to_check.append(cur)
            if cur.parent == cur:
                break
            cur = cur.parent

    for d in dirs_to_check:
        for fname in ("probe_provenance.json", "state.json", "pareto.json"):
            fpath = d / fname
            if fpath.is_file():
                try:
                    info = _extract_probe_info(json.loads(fpath.read_text(encoding="utf-8")))
                    if info is not None:
                        return info
                except Exception:  # noqa: BLE001
                    pass
        ledger_p = d / "ledger.jsonl"
        if ledger_p.is_file():
            try:
                for ln in ledger_p.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    if (
                        row.get("design_hash") == design_hash
                        or (row.get("hull_path") and Path(str(row["hull_path"])).resolve() == candidate_path.resolve())
                    ):
                        info = _extract_probe_info(row)
                        if info is not None:
                            return info
            except Exception:  # noqa: BLE001
                pass
    return None


UNSEEN_GRID_HOW = (
    "run `kayak109-rsi verify-finalists` for this hull against the current repository baseline and "
    "pass its finalist_verification.json with --finalist-verification, or pass "
    "--skip-unseen-grid-check to apply without the check (recorded in the summary)"
)


def unseen_grid_check(
    verification_path: Path | None,
    candidate_design_hash: str,
    baseline_design_hash: str,
    *,
    skip: bool = False,
) -> dict[str, Any]:
    """Whether a verify-finalists result shows this hull cleared the unseen-grid drag bar.

    ``verification_path`` is a ``finalist_verification.json`` or ``panel_finalist_ranking.json``
    written by ``kayak109-rsi verify-finalists``. ``ok`` is True only when that file was made
    against ``baseline_design_hash`` (the hull now in the repository), under the bar this code
    defines, and lists ``candidate_design_hash`` as clearing it in the level and the running pose
    on every bar family. ``skip`` never turns ``ok`` True: it is recorded as ``skipped`` and
    ``may_apply`` says whether --apply may go ahead.
    """
    from rsi import finalists as fin

    out: dict[str, Any] = {
        "required_for_apply": True,
        "verification_path": str(verification_path) if verification_path is not None else None,
        "candidate_design_hash": candidate_design_hash,
        "repository_baseline_design_hash": baseline_design_hash,
        "verification_baseline_design_hash": None,
        "candidate_id": None,
        "worst_dnet_at_gain_speed_N": None,
        "drag_bar_N": fin.DRAG_BAR_N,
        "ok": False,
        "skipped": bool(skip),
        "status": "missing",
        "detail": "",
    }

    def done(status: str, detail: str, ok: bool = False) -> dict[str, Any]:
        out["ok"] = ok
        out["may_apply"] = bool(ok or skip)
        if skip and not ok:
            out["status"] = "skipped"
            out["detail"] = (
                "--skip-unseen-grid-check: the hull is not shown to be faster on panel grids the search "
                f"never used. State without the skip: {status}: {detail}"
            )
            out["status_without_skip"] = status
        else:
            out["status"] = status
            out["detail"] = detail
        return out

    if verification_path is None:
        return done("missing", f"no verify-finalists result was given; --apply refuses. To proceed: {UNSEEN_GRID_HOW}")
    path = Path(verification_path)
    try:
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
        entries = data.get("finalists") if isinstance(data.get("finalists"), list) else data.get("hulls")
        if not isinstance(entries, list):
            raise ValueError("neither a 'finalists' nor a 'hulls' list")
        base = data.get("baseline") or {}
        bar = data.get("bar") or {}
    except (OSError, ValueError, AttributeError) as exc:
        return done("unreadable", f"{path} is not a verify-finalists result: {exc}")

    out["verification_baseline_design_hash"] = base.get("design_hash")
    if base.get("design_hash") != baseline_design_hash:
        return done(
            "baseline_mismatch",
            f"{path} was measured against baseline {base.get('design_hash')}, but the repository "
            f"baseline is {baseline_design_hash}; run verify-finalists against the current baseline",
        )
    if bar != fin.bar_definition():
        return done(
            "bar_mismatch", f"{path} was judged against another bar ({bar}); the bar is {fin.bar_definition()}"
        )
    hits = [e for e in entries if isinstance(e, dict) and e.get("design_hash") == candidate_design_hash]
    if not hits:
        if not any(isinstance(e, dict) and e.get("design_hash") for e in entries):
            return done(
                "candidate_not_found",
                f"{path} lists no design hashes (written by an earlier version); pass the "
                "panel_finalist_ranking.json beside it or run verify-finalists again",
            )
        return done("candidate_not_found", f"{path} does not list design hash {candidate_design_hash}")
    entry = hits[0]
    out["candidate_id"] = entry.get("candidate_id")
    out["worst_dnet_at_gain_speed_N"] = entry.get("worst_dnet_at_gain_speed_N")
    checks = entry.get("bar_checks")
    if not isinstance(checks, dict):
        return done("incomplete", f"{path} does not show the bar checks for {entry.get('candidate_id')}")
    out["bar_checks"] = dict(checks)
    out["level_pose_flags"] = list(entry.get("level_pose_flags") or [])
    failed = [key for key in BAR_CHECK_KEYS if checks.get(key) is not True]
    if entry.get("clears_bar") is not True or failed:
        why = "; ".join(entry.get("bar_failures") or failed) or "clears_bar is not true"
        return done("not_cleared", f"{entry.get('candidate_id')} did not clear the drag bar in {path}: {why}")
    flags = "; ".join(out["level_pose_flags"])
    return done(
        "cleared",
        f"{entry.get('candidate_id')} cleared the {fin.DRAG_BAR_N} N drag bar in the running pose, at the "
        f"unfavourable end of its error, against the current baseline in {path}"
        + (f" (level pose, reported: {flags})" if flags else ""),
        ok=True,
    )


# The checks of rsi.finalists.judge_hull that must all be true in a verify-finalists result.
BAR_CHECK_KEYS = ("gain_running", "no_loss_at_5kn_running", "clears")


def promote_candidate(
    candidate_path: Path,
    work_dir: Path,
    *,
    repo_root: Path | None = None,
    dry_run: bool = True,
    apply: bool = False,
    tier2: bool = False,
    quick_seakeeping: bool = False,
    cfd_dry_run: bool = False,
    cfd_mode: str | None = None,
    cfd_rerun_flagged: int = DEFAULT_RERUN_FLAGGED,
    tier2_n_jobs: int = 6,
    metrics: CandidateMetrics | None = None,
    seakeeping: SeakeepingMetrics | None = None,
    cfd: CfdMetrics | None = None,
    refresh_reference_files: bool = False,
    reference_runner: ReferenceRunner | None = None,
    finalist_verification: Path | None = None,
    skip_unseen_grid_check: bool = False,
    allow_foreign_cfd_reference: bool = False,
) -> PromotionReport:
    """Safely check and optionally apply a verified candidate hull to hull/kayak-10-9.hull.json.

    Applying replaces the hull file only. The report's ``follow_up`` lists what else is derived
    from the baseline hull and how to regenerate it; ``refresh_reference_files`` also runs the
    friction and panel-wave reference builders after the hull is in place.

    The Tier 0/1/2 gates do not include the finalist drag check (wave-field net drag at 60 and
    80 stations with its error), so applying also needs ``finalist_verification``: a
    verify-finalists result that shows this design hash cleared the drag bar in the running pose
    against the hull now in the repository (see ``unseen_grid_check``, named after the check it
    replaced). ``skip_unseen_grid_check`` applies without it and is recorded in the report. A dry
    run reports the state of the check and refuses nothing.

    Free-surface CFD is not part of promotion (rsi.gates, version 17). No CFD is run unless
    ``cfd_mode`` is "paired" or "cold", and a CFD result, run here, given as ``cfd`` or found
    beside a stored Tier 2 result when a mode is named, is reported and decides nothing: a
    paired result that the gates of versions up to 16 would have failed (drag difference,
    settling, branch change, solver identity) does not stop the hull from being applied. For a
    paired result the report still carries the solver identity (``cfd_reference_solver``,
    ``foreign_cfd_reference_allowed``) and the follow-up list names an accepted foreign reference.
    """
    if apply and dry_run:
        raise ValueError("Cannot pass both dry_run=True and apply=True")
    if refresh_reference_files and not apply:
        raise ValueError("refresh_reference_files requires apply=True")

    root = DEFAULT_REPO_ROOT if repo_root is None else Path(repo_root).resolve()
    target_hull_path = root / "hull" / "kayak-10-9.hull.json"
    baseline = load_baseline_reference(root)
    cand_hull = load_candidate_hull(candidate_path)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    probe_info = _detect_probe_provenance(Path(candidate_path), work, cand_hull.design_hash())
    preview = _build_preview_diff(cand_hull, baseline)
    grid_check = unseen_grid_check(
        finalist_verification, cand_hull.design_hash(), baseline.design_hash, skip=skip_unseen_grid_check
    )

    eff_seak = seakeeping
    eff_cfd = cfd
    if not tier2 and (eff_seak is None or eff_cfd is None):
        cached_seak, cached_cfd = _lookup_verified_tier2_cache(
            work,
            cand_hull.design_hash(),
            require_full_seakeeping=True,
            require_executed_cfd=True,
            cfd_result_mode=None if cfd_mode is None else expected_result_mode(cfd_mode, False),
            paired_reference=current_reference_key(baseline),
            # No Tier 2 is run here. A paired result without a branch-change verdict is not
            # reported as one that has it; a flagged result is kept so that the report names it
            # (cfd_no_measurement_<speed> in gate_report.cfd_findings).
            paired_branch_check="checked",
        )
        if eff_seak is None:
            eff_seak = cached_seak
        # A stored CFD result is reported only when this invocation names a CFD mode.
        if eff_cfd is None and cfd_mode is not None:
            eff_cfd = cached_cfd

    comp = compare_candidate(
        cand_hull,
        baseline,
        work,
        candidate_path=candidate_path,
        tier2=tier2,
        quick_seakeeping=quick_seakeeping,
        cfd_dry_run=cfd_dry_run,
        cfd_mode=cfd_mode,
        cfd_rerun_flagged=cfd_rerun_flagged,
        tier2_n_jobs=tier2_n_jobs,
        metrics=metrics,
        seakeeping=eff_seak,
        cfd=eff_cfd,
        allow_foreign_cfd_reference=allow_foreign_cfd_reference,
    )

    if probe_info is not None:
        relaxed_items = probe_info.get("gates")
        if isinstance(relaxed_items, list) and relaxed_items:
            # One or several relaxed gates (rsi.gates.GateRelaxation.to_dict).
            relax_lbl = "; ".join(
                f"gate={item.get('gate', 'unknown')}, delta={item.get('delta', 'unknown')}"
                if isinstance(item, dict)
                else f"gate={item!r}"
                for item in relaxed_items
            )
        else:
            # The single-gate form written before multi-gate relaxation existed.
            relax_lbl = (
                f"gate={probe_info.get('gate', 'unknown')}, delta={probe_info.get('delta', 'unknown')}"
            )
        reason = (
            f"Candidate originated from analysis-only gate-cost probe campaign "
            f"({relax_lbl}) and is ineligible for promotion."
        )
        return PromotionReport(
            candidate_path=str(candidate_path),
            target_hull_path=str(target_hull_path),
            dry_run=not apply,
            applied=False,
            passed=False if apply else comp.passed,
            promotion_eligible=False,
            reason=reason,
            comparison=comp,
            preview_diff=preview,
            unseen_grid_check=grid_check,
        )

    if not comp.passed:
        reason = f"Candidate failed {len(comp.gate_report.violations)} gate(s)."
    elif not comp.tier2_complete:
        reason = "Promotion requires the full seakeeping gates (Tier 2)."
    else:
        reason = "All promotion gates passed."
    n_cfd = len(comp.gate_report.cfd_findings)
    # Free-surface CFD findings are named in every reason, applied or not; they decide nothing.
    cfd_note = (
        f" The CFD result has {n_cfd} finding(s) ({', '.join(v.gate for v in comp.gate_report.cfd_findings)}): "
        "reported, not a gate."
        if n_cfd
        else ""
    )
    reason += cfd_note

    if not apply or not comp.promotion_eligible:
        return PromotionReport(
            candidate_path=str(candidate_path),
            target_hull_path=str(target_hull_path),
            dry_run=not apply,
            applied=False,
            passed=comp.passed if not apply else False,
            promotion_eligible=comp.promotion_eligible,
            reason=reason,
            comparison=comp,
            preview_diff=preview,
            unseen_grid_check=grid_check,
        )

    if not grid_check["may_apply"]:
        return PromotionReport(
            candidate_path=str(candidate_path),
            target_hull_path=str(target_hull_path),
            dry_run=False,
            applied=False,
            passed=False,
            promotion_eligible=comp.promotion_eligible,
            reason=(
                "All promotion gates passed, but the unseen-grid drag check is not satisfied "
                f"({grid_check['status']}): {grid_check['detail']}"
            ),
            comparison=comp,
            preview_diff=preview,
            unseen_grid_check=grid_check,
        )

    backup_path = work / "backup.kayak-10-9.hull.json"
    original_text = target_hull_path.read_text(encoding="utf-8")
    _atomic_write_text(backup_path, original_text)

    new_text = cand_hull.model_dump_json(indent=2) + "\n"
    try:
        _atomic_write_text(target_hull_path, new_text)
        reloaded = Hull.model_validate_json(target_hull_path.read_text(encoding="utf-8"))
        if reloaded.design_hash() != cand_hull.design_hash():
            raise RuntimeError(
                f"Hash mismatch after write: {reloaded.design_hash()} != {cand_hull.design_hash()}"
            )
    except Exception:
        _atomic_write_text(target_hull_path, original_text)
        raise

    refreshed = refresh_references(root, reference_runner) if refresh_reference_files else []
    follow_up = post_promotion_follow_up(root, reloaded)
    if grid_check["skipped"]:
        follow_up.insert(
            0,
            {
                "item": "unseen-grid drag check",
                "paths": [str(target_hull_path)],
                "status": "skipped",
                "why": (
                    "the hull was applied with --skip-unseen-grid-check: nothing shows it is faster than "
                    "the previous baseline on panel grids the search never used. The previous baseline "
                    "is the backup file; check the new hull against it"
                ),
                "commands": [
                    f"python -m rsi verify-finalists --baseline-hull {backup_path} "
                    f"--candidate {target_hull_path} --out-dir {work / 'unseen_grid_check'}"
                ],
            },
        )

    applied_reason = "Candidate verified across Tier 0/1 + full Tier 2 and promoted atomically."
    applied_reason += (
        " The unseen-grid drag check was SKIPPED (--skip-unseen-grid-check)."
        if grid_check["skipped"]
        else " It cleared the unseen-grid drag bar (wave field, running pose) against the previous baseline."
    )
    solver_chk = comp.cfd_reference_solver or {}
    if solver_chk.get("override_used"):
        follow_up.insert(
            0,
            {
                "item": "paired-CFD reference solver",
                "paths": [str(target_hull_path)],
                "status": "accepted",
                "why": (
                    f"the hull was applied with {ALLOW_FOREIGN_FLAG}: the paired-CFD reference's solver "
                    f"identity is {solver_chk.get('status')} (reference interFoam sha256 "
                    f"{solver_chk.get('reference_interfoam_sha256') or 'not recorded'}, candidate run "
                    f"{solver_chk.get('candidate_interfoam_sha256') or 'not recorded'}), so the reported CFD "
                    "drag difference may be between two solver binaries. It decided nothing; to report a "
                    "like-for-like difference, repeat the paired CFD on one host"
                ),
                "commands": [
                    f"python -m rsi compare --candidate {target_hull_path} --tier2 "
                    f"(with the previous baseline, {backup_path}, in place)"
                ],
            },
        )
        applied_reason += (
            f" The paired-CFD reference's solver identity is {str(solver_chk.get('status')).upper()} and was "
            f"ACCEPTED ({ALLOW_FOREIGN_FLAG})."
        )
    applied_reason += cfd_note

    return PromotionReport(
        candidate_path=str(candidate_path),
        target_hull_path=str(target_hull_path),
        dry_run=False,
        applied=True,
        passed=True,
        promotion_eligible=True,
        reason=applied_reason,
        comparison=comp,
        backup_path=str(backup_path),
        verified_design_hash=reloaded.design_hash(),
        preview_diff=preview,
        follow_up=follow_up,
        reference_refresh=refreshed,
        unseen_grid_check=grid_check,
    )


__all__ = [
    "ComparisonReport",
    "PromotionReport",
    "augment_metrics_dict",
    "build_hydro_3load_payload",
    "cfd_reference_solver_report",
    "compare_candidate",
    "follow_up_lines",
    "genome_default_mismatches",
    "load_candidate_hull",
    "post_promotion_follow_up",
    "promote_candidate",
    "refresh_references",
    "unseen_grid_check",
]
