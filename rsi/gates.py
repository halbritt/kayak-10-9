"""Hard non-regression gates and multi-objective scoring for Kayak 10.9 RSI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import math
from typing import Any

import numpy as np

from rsi.baseline import BaselineReference
from rsi.evaluator import CATCH_OFFSETS_M, CandidateMetrics
from rsi.fidelity import CfdMetrics, SeakeepingMetrics

# Bump whenever a gate is added or removed, or a tolerance or comparison baseline changes. A campaign
# checkpoint stores pass/fail verdicts next to the measurements; verdicts from another version are
# stale, so a resumed search would breed from hulls the current gates reject.
#   1: original Tier 0/1/2 gates
#   2: catch-width gate; speed and GM compared against the unrounded baseline
#   3: CFD_DRAG_TOL_N = 0.25 N matching 500-step interFoam/snappyHexMesh noise floor
#   4: race-pace 90/120W objective, SR [10.875, 10.99] band, 265 lb speed gate,
#      28x25 cm foot box, +-10 mm 225 lb LCB cap, fixed-frame catch
#   5: seakeeping floor is the Epic 18X (owner, 2026-11-26), not v0.2.3 + 1.5 %; seakeeping rows
#      come from a body with irregular-frequency removal
#   6: Buttocks 0.075 turn change read over v0.2.3's stretch of hull, not from each hull's own cut
#      ends (the reading jumped 0.06 deg when the cut grew one 2 mm sample; the margin is 0.04 deg)
#   7: friction is charged by where the wetted area is (rsi.evaluator.local_friction_ratio), which
#      moves every speed objective and speed gate; a paired warm-start CFD result
#      (rsi.paired_cfd) is judged on its drag difference against the baseline on the same mesh,
#      and must have settled; cold-start results keep the absolute 0.25 N screen
#   8: the baseline continuation must also have settled for a paired CFD result to pass
#   9: owner rulings of 2026-11-27. Class limits are an 18 ft overall length (new gate
#      l_oa_m_max) and USCA's 8.5 % beam at the 4 in waterline; the Sound Rowers band (sr_4in_min
#      10.875, sr_4in_max 10.99) is no longer gated and the ratio is a reported metric. Stability
#      and speed are gated at the 225 lb race load only: the 265 and 300 lb GM and GZ gates and the
#      265 lb speed gates are dropped, and those loads, with a new 230 lb case, are reported.
#      Tier 2 seakeeping also gates following and stern-quarter seas at 225 lb against the Epic 18X
#      row: pitch, bow dips and seat acceleration no worse, roll at most 20 % worse. The speed
#      objective is the mean gain at 60 and 90 W (it was 90 and 120 W); 120 W stays a no-loss gate.
#  10: Tier-1 wave resistance computed directly from the fixed level-pose 3-grid Dawson Rankine
#      panel solver (rsi/panel_wave_reference.json; nx = 45, 50, 55, float32) instead of Michell,
#      preserving all v9 gates and objectives and refusing Michell-era checkpoints. Michell is
#      still computed and reported beside it for comparison.
#  11: owner ruling of 2026-11-28. The baseline continuation's settling in a paired CFD result is
#      reported (GateReport.reported, cfd_baseline_drift_<speed>_N) and no longer gated; this
#      reverses version 8. CFD is a gross-penalty screen (owner, 2026-11-27), and the v0.2.3
#      baseline at 6.2 kn does not settle to 0.15 N (it moved 0.87 N between windows), which
#      blocked promotion of any hull. The candidate's own drag-difference and settling gates stay.
#  12: hull iter063_cand002 promoted to v0.2.4 baseline. Speed no-loss gates (kn_225_*w) and 225 lb
#      LCB window compare against v0.2.4, while the 225 lb stability floor (GM, GZ at 10/20/30 deg)
#      and catch-width cap (v0.2.3 + 2 mm at v0.2.3's catch frame) remain frozen at v0.2.3 via
#      data/rsi-v023-floors.json.
#  13: owner ruling of 2026-11-28 ("40, 60 and 90 W equally"). The speed objective is the mean gain
#      at 40, 60 and 90 W at 225 lb; it was the mean at 60 and 90 W since version 9. The promoted
#      v0.2.4 hull gained most at 40 W (+0.022 kn against +0.012 at 60 W and +0.006 at 90 W) and
#      the owner counts easier cruising as a benefit. 120 W stays a no-loss gate.
#  14: a paired CFD speed whose run left the baseline's flow state (branch_change in the result,
#      set by rsi.paired_cfd.branch_change_indicators) fails as cfd_no_measurement_<speed>: the
#      reading is not a measurement of the hull and the run has to be repeated. Before, such a
#      run was reported as "still moving" (cfd_settled_<speed>) or could pass with a drag
#      difference that was not the hull's (-0.59 N at 5.5 kn in k109_rsi_v13_cloud
#      promote_stage06). The indicators are reported (cfd_vertical_delta_drift_<speed>_N,
#      cfd_pitch_delta_drift_<speed>_Nm, cfd_drag_delta_block_jump_<speed>_N,
#      cfd_branch_change_<speed>, cfd_attempts_<speed>). The 0.25 N and 0.15 N limits and the
#      judgement of an unflagged speed are unchanged.
#  15: a paired CFD result passes only if the solver binary that built the reference is the one
#      that ran the candidate: both interFoam sha256 digests recorded in the result
#      (mesh_info["solver_identity"], written by rsi.paired_cfd) and equal. Otherwise it fails as
#      cfd_reference_solver, unless the result carries the recorded override
#      (--allow-foreign-cfd-reference). A result stored before the digests were recorded has an
#      unknown identity and fails the same way. Before, the reference was identified by its
#      OpenFOAM install path only: on 2026-11-29 a reference built on a rented node (interFoam
#      sha256 b1c3459610eab2ff) was accepted on proximal (9be7b1cf5d0da58a), same path, package
#      version and "Build:" string, and a candidate was paired with a baseline continuation
#      computed by the other binary. The digests are reported (cfd_reference_interfoam_sha256,
#      cfd_candidate_interfoam_sha256, cfd_foreign_reference_allowed). No limit changes.
#  16: the two forward-waterline turn gates are replaced by a hollow-depth gate and a pinch gate
#      (owner, 2026-11-30: "I'll give up the entry. I'm wondering if the gate shouldn't be
#      reframed some other way and whether more speed can be found. The issue wasn't so much
#      fairness as there was a weird pinch in the boat. My solution was, 'make it fair'.").
#      Removed as gates: entry_zone_turn_deg (waterlines 60 to 101.6 mm, 0.40 to 0.70 m aft of
#      the bow, outward turn below 0.03 deg) and fwd_wl_turn_deg (50 to 101.6 mm, 0.645 to
#      1.075 m, no outward turn). They held the entry convex to stop a knuckle like v0.2.1's
#      (0.506 deg at 70 mm, 0.867 m aft of the bow), and entry_zone_turn_deg was the sole reason
#      for 1,560 of 4,800 rejections in stages 7 to 11 of the campaign before k109_rsi_v14_cloud.
#      Their readings stay in the metrics and are reported (entry_zone_turn_deg, fwd_wl_turn_deg
#      in GateReport.reported).
#      New gates, on waterlines 50 to 101.6 mm from the bow to mid-length less the stem:
#      entry_pinch_deg (change of waterline turn within 50 mm, below 0.35 deg) and
#      entry_hollow_depth_mm (gap under a taut string, below 0.75 mm). Measurements and margins:
#      rsi.baseline FAIRNESS_ENTRY_*.
#      kayakgen_waterline_hollow is unchanged: it still forbids an outward turn of 0.02 deg
#      across 50 mm spans from 0.49 m aft of the bow to 0.49 m before the stern. Freeing it was
#      measured and dropped (campaign k109_rsi_v14_cloud, 2026-11-30): the best hulls of the arms
#      with that rule freed do not use it (they read 0.000 to 0.006 deg under it; entry_x4_wl
#      reaches +0.0095 kn against +0.0096 kn for entry_x4 without it), and freeing it would also
#      allow hollows 1 to 2.7 m aft of the bow, which the owner did not ask for.
#      No other limit changes.
#  17: owner, 2026-11-30: "fix the objective. I'd like to do a deep search on wave drag." Four
#      changes, each after a measurement of that day. No Tier 0/1 limit and no seakeeping gate
#      changes; the speed objective, its powers and the no-loss speed gates keep their form and
#      are computed from a different drag.
#      (a) Wave term (rsi.baseline PANEL_WAVE_*, rsi.evaluator.solve_panel_wave_curve). It was the
#      hull pressure integral of a level-pose Dawson solve, averaged over three grids (45, 50, 55
#      stations). It is now read from the wave field of one solve on the 60-station grid "wf60"
#      with the lateral low-pass term on (mean of the wide momentum box, the close momentum box
#      and the wave cuts), with each hull at its own free sinkage and trim at each speed. Why: the
#      hull pressure integral is not grid-converged on this beamy hull and reads 0.05 to 0.16 N
#      low on the differences the searches produced, in the direction they moved; the same
#      solution read from its wave field is converged, and with the low-pass term one grid
#      scatters under 1 mN. Why the running pose: the sign of a difference can depend on the pose.
#      v0.2.5 against v0.2.3 gains 0.16 to 0.19 N at 5.5 kn in the running pose and loses 0.05 to
#      0.08 N at level pose. The level-pose value and the hull-pressure value are recorded for
#      every hull (CandidateMetrics.panel_wave_readings) and reported here
#      (wave_level_delta_<speed>_N, wave_pressure_delta_<speed>_N); neither is judged.
#      (b) Friction: no credit, full debit (rsi.evaluator.charged_friction). The drag of the
#      speed tables is the baseline's friction, plus the candidate's wave drag, plus the
#      candidate's friction-formula increase over the baseline where the formula says friction
#      rose. A decrease earns nothing. Why: converged double-body RANS (report
#      ~/.cache/kayak-10-9/reports/double-body-rans-friction-2026-11-30.md, three meshes, two
#      turbulence models) confirms the formula for shape changes spread along the body (v0.2.4 to
#      v0.2.5: 94 to 117 % of the formula's -0.071 N at 5.5 kn) but not for area removed at the
#      forward waterline, where the searches removed it (winner of k109_rsi_v16_deep: +0.011 to
#      -0.102 N against the formula's -0.172 N at 5.5 kn). There the method's uncertainty, about
#      0.05 N, is the size of the answer. An increase is charged in full so that a search cannot
#      add skin for free. The formula's change and the debit applied are reported
#      (friction_change_<speed>_N, friction_debit_<speed>_N).
#      (c) Entry hollow depth is read where it is deepest (waterlines every 2 mm from 50 to
#      101.6 mm, and 1 mm either side of the deepest), not on six waterlines 10 mm apart, which
#      missed the hollow at 54 to 56 mm (v0.2.5: 0.13 mm on the six, 0.35 mm at its deepest; the
#      winner of k109_rsi_v16_deep: 0.74 and 1.11 mm). The limit stays 0.75 mm, now a fairness
#      bound on the corrected reading (rsi.baseline FAIRNESS_ENTRY_*). The pinch gate is unchanged.
#      (d) Free-surface CFD is no longer a gate. A CFD result given to evaluate_gates is reported
#      (GateReport.cfd_findings and cfd_margins, and the cfd_* entries of GateReport.reported
#      with the solver identity of a paired result) and never fails a hull; promotion no longer
#      requires it
#      (rsi.promote). Why: the paired screen cannot measure differences of the size the search
#      works with (final report ~/.cache/kayak-10-9/reports/paired-cfd-ensemble-2026-11-30.md).
#      A pair with zero difference (the baseline run as its own candidate) trips its checks in
#      4 of 8 later 600-step windows at 5.5 kn and 7 of 15 at 6.2 kn, and its reading is one draw
#      of a flow that never becomes steady (the baseline's own drag at 6.2 kn wanders between
#      20.4 and 26.3 N when continued), on a mesh with 3 to 4 cells per bow-wave height. The
#      cold-start screen compares two such runs made apart and is weaker still. The limits below (CFD_*) now only say when a finding is written.
#      Finalist verification (rsi.finalists) changes with (a) and (b): wave-field net drag at 60
#      and 80 stations, bar applied in the running pose to the value plus its error.
#  18: the search's Tier 1 wave term is computed faster (owner, 2026-11-30: "prepare for the next
#      deep search with as much gpu acceleration as possible"). No gate, limit or tolerance
#      changes, and the wave term of gates version 17 (grid wf60, wave-field reading, running pose,
#      pose iteration limit 30) is unchanged; verification and promotion compute it as before.
#      (a) rsi.evaluator.running_wave_drag calls rsi.panel_batch.running_wave_drag: all speeds of a
#      load iterate together, the static pose is found once and the wave field is read from the
#      last pose's solution. Without options it gives the bits of the per-speed calls of version
#      17 (32 of 32 searched hulls on the RTX 3090 Ti, tests/test_panel_batch*.py), so the
#      references were rebuilt with the same values; the solver file changed (fused GPU kernels,
#      a faster host balance, all bit-identical).
#      (b) The search solves the wave curve at 4.25 to 6.5 kn in steps of 0.25 kn
#      (rsi.evaluator.SEARCH_WAVE_SPEEDS_KN, ten speeds instead of eighteen from 3.5 to 7.75 kn)
#      at every load it solves. The interpolation of the speed at a power reads only the two
#      speeds that bracket that power, so on 57 searched hulls the speed tables and the objective
#      were the same to the last bit (570 of 570 rows). A hull whose speed at 40, 60, 90 or 120 W
#      at a solved load lies outside the curve is not measured (rsi.evaluator
#      _speed_tables_from_waves: error naming load, power and the end speed), and nothing is
#      extrapolated; this now also holds for the eighteen-speed curve, where np.interp used to
#      return the end speed. The baseline's speeds at those powers lie between 4.40 and 6.18 kn.
#      (c) In the search each speed's pose iteration starts at the baseline's running pose and
#      takes Newton steps with the baseline's derivative of the re-balanced pose (pose guides,
#      rsi.evaluator.build_pose_guides, made once per campaign and kept in
#      <work_dir>/pose_guides.json under a key of solver files, grid and settings, loads, speeds
#      and baseline hull; rebuilt when the key differs). The convergence test is unchanged (pose
#      within 1e-6 m), so a guided result is not the unguided one to the bit: on 57 searched hulls
#      (scripts/bench_wave_objective.py) the wave drag moved by at most 1.3e-3 N and the objective
#      by at most 4.5e-6 kn; through the evaluator on 32 searched hulls on the RTX 3090 the
#      objective moved by at most 5.7e-6 kn and a speed at power by at most 1.5e-5 kn (90 W).
#      That is about a thousandth of KN_TOL_KN (0.005 kn) and under a tenth of the 0.0002 kn stop
#      rule of a deep search; every speed converged; flow solves per hull fell from 64 (ten
#      speeds unguided) to 26. A guided speed that reaches a pose the solver refuses starts again
#      unguided. A load the guides do not hold is solved unguided. The baseline itself is
#      evaluated unguided, so it still scores zero against its own reference.
#      (d) The search reuses LU factors across the poses of one speed (CampaignConfig.reuse_lu, on
#      by default; --no-reuse-lu): with guides, 32 hulls, the RTX 3090, three paired runs at four
#      solver processes gave 1,747 hulls/h without and 1,872 with it (+7 %, pairs +2 to +14 %),
#      and 1,665 against 1,929 at three processes (+16 %). Its solutions are those of each pose's
#      matrix to single-precision rounding, not the bits of a fresh factorisation: with the guide
#      the objective stayed within 4.9e-6 kn and each speed at power within 1.4e-5 kn of the
#      unguided, fresh result on those 32 hulls.
#      (e) cad/hydro.float_at reads the immersed volume alone in its sinkage search by default
#      (KAYAK109_HYDRO_FAST_VOLUME=0 turns it off); the same bits.
#      (f) Verification (rsi.finalists) and promotion (rsi.promote) use only the full, unguided
#      wave term: evaluate_tier0_tier1 and complete_deferred_panel_wave default to every speed of
#      RESISTANCE_SPEEDS_KN without a guide, and a hull's record says how its curve was made
#      (panel_wave_readings: guided, reuse_lu, speeds_kn). Metrics from the search
#      (rsi.evaluator.wave_term_not_full) are computed again, unguided, before they are judged.
#      Finalist stage 1 solves its own poses (ps.solve_free) and never had a guide.
GATES_VERSION = "18"

# Class limits (owner, 2026-11-27): "it's just an 18ft cap. USCA is 18ft and 8.5% beam at 4 in.
# I can't think of any reason to go stricter". USCA 2026 Sea Kayak: "Maximum overall length of 18'
# and a 4" waterline beam of at least 8.5% of length."
#
# Overall length is the length of the closed hull-and-deck shell (CandidateMetrics.l_oa_m). The
# rudder assembly is not part of that shell and is not counted, following USCA: "Over-stern
# mounted flip-up rudders that do not contribute to the waterline length of the boat shall not
# count in the boat's overall length." That assembly includes its stern gudgeon bracket
# (cad/outfitting_geometry.py::build_overstern_rudder), which is why the project quotes 5.470 m
# for the hull and 5.480 m with the gudgeon. The same shell length is the divisor of the USCA
# beam percentage.
L_OA_MAX_M = 18.0 * 0.3048  # 5.4864 m
USCA_4IN_MIN_PCT = 8.50
# The Sound Rowers 4 in ratio (waterline length over beam) is reported, not gated. Up to gates
# version 8 it was held to [10.875, 10.99]. The target below only feeds the reported
# "sr_closeness_to_10_9" objective, which the owner has not ruled on.
SR_4IN_TARGET = 10.90
# Loads (lb, total displacement) whose stability and speed are gated. The owner's stability floor
# is "no regression from v0.2.3" at the race load. The other loads of rsi.evaluator.LOADS_LB are
# computed and reported only.
GATED_LOADS_LB = (225,)
L4_MIN_M = 5.442
FOOT_BOX_MIN_WIDTH_M = 0.28
FOOT_BOX_MIN_HEIGHT_M = 0.25
LCB_225_TOL_MM = 10.0
# Powers whose mean speed gain at 225 lb is the objective, equally weighted (owner, 2026-11-28):
# 40 W for easy cruising, 60 W for the sustained power of a 100-mile river race for this paddler,
# 90 W above it. It was (60, 90) in gates versions 9 to 12 and (90, 120) up to version 8. Every
# power of rsi.evaluator.POWER_LEVELS_W (40, 60, 90, 120 W) keeps its no-loss gate kn_225_<p>w
# with tolerance KN_TOL_KN, so 120 W, outside the objective, cannot be traded away.
RACE_PACE_POWERS_W = (40, 60, 90)
Z_MIN_ABS_TOL_M = 1e-5
WATERLINE_HOLLOW_MAX_DEG = 0.02
# Upper-hull width over the paddle stroke (at the LCG and 0.8-1.2 m forward, from 100 mm above the
# 225 lb waterline) may not grow by more than the project's catch-width comparison limit
# (docs/surface-fairing/README.md, cad/check_fairing_controls.py). One-sided: narrower is allowed.
# v0.2.3 + 2 mm is the owner's rule as of 2026-11-27 ("keep v0.2.3 + 2 mm"); before that the number
# was an agent's placeholder.
CATCH_WIDTH_TOL_MM = 2.0
GM_TOL_CM = 0.01
GZ_TOL_MM = 1e-3
KN_TOL_KN = 0.005
# Seakeeping floor (owner, 2026-11-26): "I don't want it to regress to be worse than the Epic 18x".
# In each gated condition seat acceleration and bow dips may not exceed the Epic 18X's value from
# the same model. Where v0.2.3 is itself worse than the 18X the limit is v0.2.3's value, so the
# baseline always passes and nothing may fall below both boats. Quick mode solves every second
# period, so it gets an allowance against rows computed on the full grid.
#
# Following and stern-quarter seas (owner, 2026-11-27), same speeds, seas and 225 lb load: pitch,
# bow dips (bow burying) and seat acceleration may not exceed the Epic 18X row, and roll may be at
# most 20 % above it. These limits are the Epic 18X row alone; v0.2.3's own value does not raise
# them. Forefoot emergence is reported in the rows and is not gated: v0.2.3 exceeds the Epic 18X
# in every one of these rows (4.12 against 2.30 per minute at 4.5 kn following in bay chop), so
# gating it is an owner decision that has not been made.
SEAKEEPING_ASTERN_HEADINGS = ("following", "stern_quarter")
SEAKEEPING_ASTERN_ROLL_REL_ALLOWANCE = 0.20
CAPYTAINE_QUICK_REL_TOL = 0.05
CAPYTAINE_GM_T_TOL_CM = 0.05
CFD_DRAG_TOL_N = 0.25
# Paired warm-start CFD: candidate minus baseline at matching steps, same mesh, same flow state.
# The drag may not exceed the baseline's by more than the tolerance, and the difference must have
# stopped moving (second half of the averaging window against the first half). The baseline
# continuation must meet the same drift tolerance between its last two reference windows.
# The tolerance stays the owner's coarse-screen value. Measured on 2026-11-26 at 5.5 kn: 100-step
# means of the difference scattered between +0.04 and +0.33 N around +0.14 N (standard error of a
# 600-step mean 0.04 N), on a baseline that itself swings 0.3 N every 300 steps. The mesh has four
# cells per wave height, so this is a screen for gross regressions, not a measurement of 0.1 N.
CFD_PAIRED_MODE = "paired_warm_start"
CFD_PAIRED_DRAG_TOL_N = CFD_DRAG_TOL_N
CFD_PAIRED_DRIFT_TOL_N = 0.15


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _json_safe_scalar(val: float | str | None) -> float | str | None:
    if isinstance(val, float) and not math.isfinite(val):
        return str(val)
    return val


@dataclass(frozen=True)
class GateViolation:
    gate: str
    message: str
    actual: float | str | None = None
    limit: float | str | None = None
    margin: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["actual"] = _json_safe_scalar(d["actual"])
        d["limit"] = _json_safe_scalar(d["limit"])
        if isinstance(d["margin"], float) and not math.isfinite(d["margin"]):
            d["margin"] = -1.0
        return d


# Analysis-only gate-cost probes (owner ruling, 2026-11-28): relax one or more gates by stated
# deltas for a diagnostic run without changing GATES_VERSION or any real gate limit. Each delta is
# absolute, in the gate's own unit, and moves the limit in the permissive direction. Only the gates
# listed here can be relaxed; every other gate, and every gate not named in a run, stays strict.
PROBEABLE_GATES: dict[str, tuple[str, str]] = {
    "z_min_m": ("upper", "m"),
    "l_oa_m_max": ("upper", "m"),
    "usca_4in_pct_min": ("lower", "pct"),
    "l4_m_min": ("lower", "m"),
    "catch_width_mm": ("upper", "mm"),
    "kayakgen_waterline_hollow": ("upper", "deg"),
    "entry_hollow_depth_mm": ("upper", "mm"),
    "entry_pinch_deg": ("upper", "deg"),
    "buttock_0075_peak_deg": ("upper", "deg"),
    "forebody_keel_groove_mm": ("upper", "mm"),
    "forebody_k_min": ("lower", "1/m"),
    "forebody_dk_ds_max": ("upper", "1/m2"),
    "gm_225_cm": ("lower", "cm"),
    "gz_225_10_mm": ("lower", "mm"),
    "gz_225_20_mm": ("lower", "mm"),
    "gz_225_30_mm": ("lower", "mm"),
    "lcb_225_mm": ("upper", "mm"),
    # Tier 2 BEM transverse GM at 225 lb. It measures the same stability as gm_225_cm with another
    # model and is not relaxed with it: a run that should carry a GM relaxation through Tier 2
    # seakeeping names both.
    "seakeeping_gm_t_cm": ("lower", "cm"),
}
# Prefix of the GateReport.reported entries that say how much of each relaxation a hull used.
PROBE_USED_PREFIX = "probe_used_"


@dataclass(frozen=True, init=False)
class GateRelaxation:
    """Relaxation of one or more gates for analysis-only gate-cost probes (promotion-ineligible).

    ``GateRelaxation("gm_225_cm", 0.12)`` relaxes one gate. Several gates are given as two
    sequences of equal length, ``GateRelaxation(["gm_225_cm", "gz_225_10_mm"], [0.12, 0.3])``, or
    as a mapping of gate name to delta. The gates are stored in the order of PROBEABLE_GATES, so
    two specs with the same gates and deltas are equal whatever order they were written in.
    """

    deltas: tuple[tuple[str, float], ...]

    def __init__(
        self,
        gate: str | Sequence[str] | Mapping[str, float],
        delta: float | Sequence[float] | None = None,
    ) -> None:
        if isinstance(gate, Mapping):
            if delta is not None:
                raise ValueError("Give deltas inside the mapping, not as a second argument")
            names = [str(k) for k in gate]
            raw_deltas: list[Any] = list(gate.values())
        elif isinstance(gate, str):
            if delta is None or isinstance(delta, Sequence):
                raise ValueError(f"Gate {gate!r} needs exactly one relaxation delta, got {delta!r}")
            names = [gate]
            raw_deltas = [delta]
        else:
            names = [str(g) for g in gate]
            if delta is None or isinstance(delta, (str, bytes)) or not isinstance(delta, Sequence):
                raise ValueError("A list of gates needs a list of relaxation deltas")
            raw_deltas = list(delta)
        if not names:
            raise ValueError("No gate named for relaxation")
        if len(names) != len(raw_deltas):
            raise ValueError(
                f"{len(names)} gates named for relaxation but {len(raw_deltas)} deltas given"
            )
        supported = ", ".join(PROBEABLE_GATES)
        seen: dict[str, float] = {}
        for name, raw in zip(names, raw_deltas):
            if name not in PROBEABLE_GATES:
                raise ValueError(f"Unsupported probe gate {name!r}; expected one of: {supported}")
            if name in seen:
                raise ValueError(f"Gate {name!r} named more than once for relaxation")
            try:
                val = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Relaxation delta for {name} is not a number: {raw!r}") from exc
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(
                    f"Relaxation delta for {name} must be positive and finite, got {raw!r}"
                )
            seen[name] = val
        object.__setattr__(
            self, "deltas", tuple((g, seen[g]) for g in PROBEABLE_GATES if g in seen)
        )

    @property
    def gates(self) -> tuple[str, ...]:
        return tuple(g for g, _ in self.deltas)

    def delta_for(self, gate_name: str) -> float:
        """Relaxation of ``gate_name`` in its own unit; 0.0 when that gate is not relaxed."""
        for g, d in self.deltas:
            if g == gate_name:
                return d
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "gates": [
                {
                    "gate": g,
                    "delta": d,
                    "direction": PROBEABLE_GATES[g][0],
                    "unit": PROBEABLE_GATES[g][1],
                }
                for g, d in self.deltas
            ]
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> GateRelaxation:
        """Read the serialised form, including the single-gate form written before multi-gate
        relaxation existed (``{"gate": ..., "delta": ...}``)."""
        if "gates" in raw:
            items = raw["gates"]
            if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
                raise ValueError(f"gate_relaxation 'gates' must be a list, got {items!r}")
            for item in items:
                if not isinstance(item, Mapping) or "gate" not in item or "delta" not in item:
                    raise ValueError(f"Malformed gate_relaxation entry: {item!r}")
            return cls([str(i["gate"]) for i in items], [float(i["delta"]) for i in items])
        if "gate" not in raw or "delta" not in raw:
            raise ValueError(f"Malformed gate_relaxation: {dict(raw)!r}")
        return cls(str(raw["gate"]), float(raw["delta"]))


@dataclass(frozen=True)
class GateReport:
    passed: bool
    violations: tuple[GateViolation, ...]
    margins: dict[str, float]
    objectives: dict[str, float]
    # Values shown beside the gates that do not decide pass or fail. None means not measured.
    # Numbers, except the solver digests of a paired CFD result, which are text.
    reported: dict[str, float | str | None] = field(default_factory=dict)
    # What a free-surface CFD result would have failed while CFD was a gate (versions up to 16),
    # in the form of a violation, and the margin of every CFD check that was made. Reported;
    # ``passed``, ``violations`` and ``margins`` do not depend on them.
    cfd_findings: tuple[GateViolation, ...] = ()
    cfd_margins: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "cfd_findings": [v.to_dict() for v in self.cfd_findings],
            "cfd_margins": {k: float(v) for k, v in self.cfd_margins.items()},
            "reported": {
                k: (v if isinstance(v, str) else float(v) if v is not None and math.isfinite(float(v)) else None)
                for k, v in self.reported.items()
            },
            "violations": [v.to_dict() for v in self.violations],
            "margins": {
                k: (float(v) if math.isfinite(float(v)) else -1.0)
                for k, v in self.margins.items()
            },
            "objectives": {
                k: (float(v) if math.isfinite(float(v)) else -1.0)
                for k, v in self.objectives.items()
            },
        }


def _cfd_solver_digests(cfd: CfdMetrics) -> tuple[str | None, str | None, bool]:
    """(reference interFoam sha256, candidate-run interFoam sha256, override recorded) of a paired
    CFD result, from ``mesh_info["solver_identity"]`` (rsi.paired_cfd). None: not recorded."""
    info = cfd.mesh_info if isinstance(cfd.mesh_info, Mapping) else {}
    block = info.get("solver_identity")
    block = block if isinstance(block, Mapping) else {}

    def _digest(name: str) -> str | None:
        val = block.get(name)
        return val if isinstance(val, str) and val else None

    return (
        _digest("reference_interfoam_sha256"),
        _digest("candidate_interfoam_sha256"),
        block.get("foreign_reference_allowed") is True,
    )


def evaluate_gates(
    metrics: CandidateMetrics,
    baseline: BaselineReference,
    *,
    seakeeping: SeakeepingMetrics | None = None,
    cfd: CfdMetrics | None = None,
    gate_relaxation: GateRelaxation | None = None,
    stage_scope: str | None = None,
) -> GateReport:
    """Evaluate hard non-regression constraints and compute multi-objective scores."""
    violations: list[GateViolation] = []
    margins: dict[str, float] = {}
    reported: dict[str, float | str | None] = {}

    def _relax_delta(gate_name: str) -> float:
        return gate_relaxation.delta_for(gate_name) if gate_relaxation is not None else 0.0

    stage = stage_scope if stage_scope is not None else getattr(metrics, "rejected_stage", None)
    check_form_geom = stage is None or stage != "geometric_gates" or metrics.waterline_hollow_max_deg is not None
    check_hydro = stage is None or stage in ("hydrostatics", "gz")
    check_gz = stage is None or stage == "gz"
    check_speed = stage is None

    z_min_lim = Z_MIN_ABS_TOL_M + _relax_delta("z_min_m")
    l_oa_lim = L_OA_MAX_M + _relax_delta("l_oa_m_max")
    usca_lim = USCA_4IN_MIN_PCT - _relax_delta("usca_4in_pct_min")
    l4_lim = L4_MIN_M - _relax_delta("l4_m_min")
    catch_tol_lim = CATCH_WIDTH_TOL_MM + _relax_delta("catch_width_mm")
    wl_hollow_lim = WATERLINE_HOLLOW_MAX_DEG + _relax_delta("kayakgen_waterline_hollow")
    lcb_tol_lim = LCB_225_TOL_MM + _relax_delta("lcb_225_mm")

    if not metrics.valid:
        violations.append(
            GateViolation(
                gate="valid",
                message=metrics.error or "Candidate evaluation failed",
                actual="invalid",
                limit="valid",
            )
        )
        return GateReport(
            passed=False,
            violations=tuple(violations),
            margins=margins,
            objectives={
                "sr_closeness_to_10_9": -10.0,
                "speed_gain_kn": -10.0,
                "stability_min_margin": -10.0,
                "seakeeping_gain": 0.0,
                "fairness_margin": -10.0,
            },
        )

    def _require(
        gate: str,
        cond: bool,
        margin: float,
        msg: str,
        actual: float | str | None,
        limit: float | str | None,
    ) -> None:
        safe_margin = float(margin)
        if not math.isfinite(safe_margin):
            safe_margin = -1.0
            cond = False
        safe_actual = _json_safe_scalar(actual)
        safe_limit = _json_safe_scalar(limit)
        margins[gate] = safe_margin
        if not cond:
            violations.append(
                GateViolation(
                    gate=gate,
                    message=msg,
                    actual=safe_actual,
                    limit=safe_limit,
                    margin=safe_margin,
                )
            )

    # 1. Shell integrity & keel datum
    shell_ok = bool(metrics.is_watertight and metrics.is_volume)
    _require(
        "watertight_and_volume",
        shell_ok,
        1.0 if shell_ok else -1.0,
        "Outer shell must be watertight and a valid volume",
        f"watertight={metrics.is_watertight},volume={metrics.is_volume}",
        "True,True",
    )

    z_min = _finite_float(metrics.z_min_m)
    if z_min is None:
        _require(
            "z_min_m",
            False,
            -1.0,
            f"Missing or non-finite z_min_m: {metrics.z_min_m}",
            "missing" if metrics.z_min_m is None else str(metrics.z_min_m),
            z_min_lim,
        )
    else:
        _require(
            "z_min_m",
            abs(z_min) <= z_min_lim,
            z_min_lim - abs(z_min),
            f"|z_min_m|={abs(z_min):.6g} exceeds {z_min_lim}",
            z_min,
            z_min_lim,
        )

    # 2. Class dimensions: overall length, USCA_4in_pct, l4_m. SR_4in is reported, not gated.
    sr_exact_obj = _finite_float(metrics.sr_4in_exact)
    if sr_exact_obj is None:
        sr_exact_obj = _finite_float(metrics.sr_4in)

    l_oa_val = _finite_float(metrics.l_oa_m)
    if l_oa_val is None:
        _require(
            "l_oa_m_max",
            False,
            -1.0,
            f"Missing or non-finite overall length: {metrics.l_oa_m}",
            "missing" if metrics.l_oa_m is None else str(metrics.l_oa_m),
            l_oa_lim,
        )
    else:
        _require(
            "l_oa_m_max",
            l_oa_val <= l_oa_lim,
            l_oa_lim - l_oa_val,
            f"Overall hull length {l_oa_val:.4f} m exceeds limit ({l_oa_lim:.4f} m)",
            l_oa_val,
            l_oa_lim,
        )

    raw_usca_pairs = (
        ("usca_4in_pct_exact", metrics.usca_4in_pct_exact),
        ("usca_4in_pct", metrics.usca_4in_pct),
    )
    usca_nonfinite = [
        (name, val) for name, val in raw_usca_pairs if val is not None and _finite_float(val) is None
    ]
    usca_candidates = [
        f for _, val in raw_usca_pairs if (f := _finite_float(val)) is not None
    ]
    if usca_nonfinite or not usca_candidates:
        bad_desc = (
            ", ".join(f"{name}={val}" for name, val in usca_nonfinite)
            if usca_nonfinite
            else "missing"
        )
        _require(
            "usca_4in_pct_min",
            False,
            -1.0,
            f"Missing or non-finite USCA_4in_pct: {bad_desc}",
            bad_desc,
            usca_lim,
        )
    else:
        usca_check = min(usca_candidates)
        _require(
            "usca_4in_pct_min",
            usca_check >= usca_lim,
            usca_check - usca_lim,
            f"USCA_4in_pct {usca_check:.4f}% below minimum {usca_lim:.2f}%",
            usca_check,
            usca_lim,
        )

    l4_val = _finite_float(metrics.l4_m)
    if l4_val is None:
        _require(
            "l4_m_min",
            False,
            -1.0,
            f"Missing or non-finite 4-inch waterline length: {metrics.l4_m}",
            "missing" if metrics.l4_m is None else str(metrics.l4_m),
            l4_lim,
        )
    else:
        _require(
            "l4_m_min",
            l4_val >= l4_lim,
            l4_val - l4_lim,
            f"4-inch waterline length {l4_val:.4f} m below {l4_lim} m",
            l4_val,
            l4_lim,
        )

    # 2b. Cockpit foot-box clearance (28 cm wide x 25 cm high)
    if check_form_geom:
        for gate_name, raw_val, min_lim, desc in (
            ("foot_clear_height_m", metrics.foot_clear_height_m, FOOT_BOX_MIN_HEIGHT_M, "Foot box clear height"),
            ("foot_clear_width_m", metrics.foot_clear_width_m, FOOT_BOX_MIN_WIDTH_M, "Foot box clear width"),
        ):
            fv = _finite_float(raw_val)
            if fv is None:
                _require(
                    gate_name,
                    False,
                    -1.0,
                    f"Missing or non-finite {desc}: {raw_val}",
                    "missing" if raw_val is None else str(raw_val),
                    min_lim,
                )
            else:
                _require(
                    gate_name,
                    fv >= min_lim,
                    fv - min_lim,
                    f"{desc} {fv:.4f} m below minimum {min_lim:.2f} m",
                    fv,
                    min_lim,
                )

    # 3. Monotonic catch-to-cockpit flare transition
    if check_hydro:
        trans_raw = metrics.transition_dB_per_20cm
        if not trans_raw:
            _require(
                "transition_monotonic",
                False,
                -1.0,
                "Missing catch-to-cockpit beam transition values",
                "missing",
                0.0,
            )
        else:
            trans_vals = [_finite_float(v) for v in trans_raw]
            if any(v is None for v in trans_vals):
                _require(
                    "transition_monotonic",
                    False,
                    -1.0,
                    f"Non-finite catch-to-cockpit beam transition values: {trans_raw}",
                    str(trans_raw),
                    0.0,
                )
            else:
                finite_trans = [v for v in trans_vals if v is not None]
                min_trans = min(finite_trans)
                _require(
                    "transition_monotonic",
                    min_trans > 0.0,
                    min_trans,
                    f"Non-monotonic catch-to-cockpit beam transition (min dB/20cm={min_trans})",
                    min_trans,
                    0.0,
                )

    # 3b. Wing-paddle catch width non-regression against frozen v0.2.3 cap (+ 2 mm)
    floors = getattr(baseline, "floors", None)
    if check_hydro:
        base_catch = tuple((floors.catch_widths_mm if floors is not None else baseline.catch_widths_mm) or ())
        catch_ref_label = floors.release if floors is not None else "baseline"
        raw_catch = metrics.catch_widths_mm
        catch_limit_desc = f"{catch_ref_label} + {catch_tol_lim} mm"
        if not base_catch:
            _require(
                "catch_width_mm",
                False,
                -1.0,
                "Baseline catch widths missing; cannot check catch-width non-regression",
                "missing",
                catch_limit_desc,
            )
        elif raw_catch is None or len(raw_catch) != len(base_catch):
            _require(
                "catch_width_mm",
                False,
                -1.0,
                f"Missing or incomplete catch widths: {raw_catch}",
                "missing" if raw_catch is None else str(tuple(raw_catch)),
                catch_limit_desc,
            )
        else:
            cand_catch = [_finite_float(v) for v in raw_catch]
            if any(v is None for v in cand_catch):
                _require(
                    "catch_width_mm",
                    False,
                    -1.0,
                    f"Non-finite catch widths: {tuple(raw_catch)}",
                    str(tuple(raw_catch)),
                    catch_limit_desc,
                )
            else:
                widening = [c - float(b) for c, b in zip(cand_catch, base_catch) if c is not None]
                worst = max(range(len(widening)), key=widening.__getitem__)
                station = (
                    f"+{CATCH_OFFSETS_M[worst]:.1f} m"
                    if len(base_catch) == len(CATCH_OFFSETS_M)
                    else f"station {worst}"
                )
                _require(
                    "catch_width_mm",
                    widening[worst] <= catch_tol_lim,
                    catch_tol_lim - widening[worst],
                    (
                        f"Catch width at {station} widened by {widening[worst]:.2f} mm "
                        f"(limit {catch_tol_lim} mm over baseline {float(base_catch[worst]):.1f} mm)"
                    ),
                    cand_catch[worst],
                    float(base_catch[worst]) + catch_tol_lim,
                )

    # 4. Kayakgen waterline hollow & surface fairing invariants
    def _check_finite_lt(
        gate: str,
        raw_val: Any,
        limit: float,
        msg_prefix: str,
        fmt: str,
    ) -> None:
        val = _finite_float(raw_val)
        if val is None:
            _require(
                gate,
                False,
                -1.0,
                f"Missing or non-finite {msg_prefix}: {raw_val}",
                "missing" if raw_val is None else str(raw_val),
                limit,
            )
        else:
            _require(
                gate,
                val < limit,
                limit - val,
                f"{msg_prefix} {val:{fmt}} >= {limit}",
                val,
                limit,
            )

    if check_form_geom:
        _check_finite_lt(
            "kayakgen_waterline_hollow",
            metrics.waterline_hollow_max_deg,
            wl_hollow_lim,
            "waterline_hollow_max_deg",
            ".4f",
        )

    _require(
        "has_surface_fairing",
        bool(metrics.has_surface_fairing),
        1.0 if metrics.has_surface_fairing else -1.0,
        "surface_fairing must be enabled",
        str(metrics.has_surface_fairing),
        "True",
    )

    fair = baseline.fairness
    hollow_depth_lim = fair.entry_hollow_depth_max_mm + _relax_delta("entry_hollow_depth_mm")
    pinch_lim = fair.entry_pinch_max_deg + _relax_delta("entry_pinch_deg")
    b75_lim = fair.buttock_0075_peak_max_deg + _relax_delta("buttock_0075_peak_deg")
    groove_lim = fair.forebody_keel_groove_max_mm + _relax_delta("forebody_keel_groove_mm")
    k_min_lim = fair.forebody_k_min_per_m - _relax_delta("forebody_k_min")
    dk_ds_lim = fair.forebody_dk_ds_max_per_m2 + _relax_delta("forebody_dk_ds_max")

    _check_finite_lt(
        "entry_hollow_depth_mm",
        metrics.entry_hollow_depth_mm,
        hollow_depth_lim,
        "Entry hollow depth under a taut string (mm)",
        ".3f",
    )
    _check_finite_lt(
        "entry_pinch_deg",
        metrics.entry_pinch_max_deg,
        pinch_lim,
        "Entry pinch, waterline turn change within 50 mm (deg)",
        ".3f",
    )
    # Gates up to version 15, now reported so that hulls stay comparable with stored campaigns.
    for old_gate, old_val in (
        ("fwd_wl_turn_deg", metrics.fwd_wl_max_turn_deg),
        ("entry_zone_turn_deg", metrics.entry_zone_max_turn_deg),
    ):
        old_num = _finite_float(old_val)
        if old_num is not None:
            reported[old_gate] = old_num
    _check_finite_lt(
        "buttock_0075_peak_deg",
        metrics.buttock_0075_peak_deg,
        b75_lim,
        "Buttocks 0.075 peak turn change",
        ".4f",
    )
    _check_finite_lt(
        "forebody_keel_groove_mm",
        metrics.forebody_max_keel_groove_mm,
        groove_lim,
        "Forebody keel groove",
        ".6f",
    )

    k_min = _finite_float(metrics.forebody_min_k)
    if k_min is None:
        _require(
            "forebody_k_min",
            False,
            -1.0,
            f"Missing or non-finite Forebody min curvature: {metrics.forebody_min_k}",
            "missing" if metrics.forebody_min_k is None else str(metrics.forebody_min_k),
            k_min_lim,
        )
    else:
        _require(
            "forebody_k_min",
            k_min > k_min_lim,
            k_min - k_min_lim,
            f"Forebody min curvature {k_min:.4f} <= {k_min_lim}",
            k_min,
            k_min_lim,
        )

    _check_finite_lt(
        "forebody_dk_ds_max",
        metrics.forebody_max_abs_dk_ds,
        dk_ds_lim,
        "Forebody |dk/ds|",
        ".2f",
    )

    fairness_pairs = (
        ("kayakgen_waterline_hollow", max(wl_hollow_lim, 1e-4)),
        ("entry_hollow_depth_mm", max(hollow_depth_lim, 1e-4)),
        ("entry_pinch_deg", max(pinch_lim, 1e-4)),
        ("buttock_0075_peak_deg", max(b75_lim, 1e-4)),
        ("forebody_keel_groove_mm", max(groove_lim, 1e-4)),
        ("forebody_k_min", 1.0),
        ("forebody_dk_ds_max", max(dk_ds_lim, 1.0)),
    )
    fairness_norm_margins = [
        margins[g_name] / g_scale for g_name, g_scale in fairness_pairs if g_name in margins
    ]
    fairness_margin_raw = float(min(fairness_norm_margins))
    fairness_margin = fairness_margin_raw if math.isfinite(fairness_margin_raw) else -1.0

    # 5. Stability non-regression at the gated load (225 lb). Other loads are reported only.
    stability_margins_raw: list[float] = []
    loads = metrics.loads or {}
    if check_hydro:
        for lb, base_load in baseline.loads.items():
            if lb not in GATED_LOADS_LB:
                continue
            cand_load = loads.get(lb)
            if cand_load is None:
                _require(
                    f"load_{lb}_present",
                    False,
                    -1.0,
                    f"Missing load case {lb} lb",
                    "missing",
                    str(lb),
                )
                stability_margins_raw.append(-1.0)
                continue

            gm_val = _finite_float(cand_load.gm_cm)
            if lb == 225 and floors is not None:
                base_gm = float(floors.gm_225_cm_exact)
                base_gz_tuple = floors.gz_225_mm
            else:
                base_gm_exact = _finite_float(base_load.gm_cm_exact)
                base_gm = base_gm_exact if base_gm_exact is not None else float(base_load.gm_cm)
                base_gz_tuple = base_load.gz_mm
            if gm_val is None:
                _require(
                    f"gm_{lb}_cm",
                    False,
                    -1.0,
                    f"Missing or non-finite GM at {lb} lb: {cand_load.gm_cm}",
                    "missing" if cand_load.gm_cm is None else str(cand_load.gm_cm),
                    base_gm,
                )
                stability_margins_raw.append(-1.0)
            else:
                gm_tol = GM_TOL_CM + (_relax_delta("gm_225_cm") if lb == 225 else 0.0)
                gm_diff = gm_val - base_gm
                _require(
                    f"gm_{lb}_cm",
                    gm_diff >= -gm_tol,
                    gm_diff + gm_tol,
                    f"GM at {lb} lb regressed: {gm_val:.3f} cm < {base_gm:.3f} - {gm_tol}",
                    gm_val,
                    base_gm - (_relax_delta("gm_225_cm") if lb == 225 else 0.0),
                )
                stability_margins_raw.append(gm_diff + (_relax_delta("gm_225_cm") if lb == 225 else 0.0))

            if not check_gz:
                continue
            gz_seq = cand_load.gz_mm
            for idx, deg in enumerate((10, 20, 30)):
                raw_gz = gz_seq[idx] if gz_seq is not None and idx < len(gz_seq) else None
                gz_val = _finite_float(raw_gz)
                gz_relax = _relax_delta(f"gz_{lb}_{deg}_mm") if lb == 225 else 0.0
                gz_tol = GZ_TOL_MM + gz_relax
                if gz_val is None:
                    _require(
                        f"gz_{lb}_{deg}_mm",
                        False,
                        -1.0,
                        f"Missing or non-finite GZ({deg} deg) at {lb} lb: {raw_gz}",
                        "missing" if raw_gz is None else str(raw_gz),
                        base_gz_tuple[idx],
                    )
                    stability_margins_raw.append(-1.0)
                else:
                    gz_diff = gz_val - float(base_gz_tuple[idx])
                    _require(
                        f"gz_{lb}_{deg}_mm",
                        gz_diff >= -gz_tol,
                        gz_diff + gz_tol,
                        (
                            f"GZ({deg} deg) at {lb} lb regressed: "
                            f"{gz_val:.4f} mm < {base_gz_tuple[idx]:.4f} - {gz_tol}"
                        ),
                        gz_val,
                        float(base_gz_tuple[idx]) - gz_relax,
                    )
                    stability_margins_raw.append(gz_diff + gz_relax)

    stability_min_raw = float(min(stability_margins_raw)) if stability_margins_raw else -1.0
    stability_min_margin = stability_min_raw if math.isfinite(stability_min_raw) else -1.0

    # 5b. 225 lb LCB shift cap (+-10 mm from baseline 225 lb LCG so trim/seat stays fixed)
    if check_hydro and 225 in baseline.loads and baseline.loads[225].lcg_m is not None and 225 in loads:
        base_lcg = float(baseline.loads[225].lcg_m)
        cand_lcg = _finite_float(loads[225].lcg_m)
        if cand_lcg is None:
            _require(
                "lcb_225_mm",
                False,
                -1.0,
                f"Missing or non-finite 225 lb LCB: {loads[225].lcg_m}",
                "missing" if loads[225].lcg_m is None else str(loads[225].lcg_m),
                lcb_tol_lim,
            )
        else:
            shift_mm = abs(cand_lcg - base_lcg) * 1000.0
            _require(
                "lcb_225_mm",
                shift_mm <= lcb_tol_lim,
                lcb_tol_lim - shift_mm,
                f"225 lb LCB shifted {shift_mm:.2f} mm (limit +-{lcb_tol_lim:.1f} mm)",
                shift_mm,
                lcb_tol_lim,
            )

    # 6. Speed non-regression at 225 lb; race-pace objective = mean gain over RACE_PACE_POWERS_W.
    #    Speeds at the other loads are reported only.
    def _check_speed_load(
        prefix: str,
        cand_kn: dict[int, float] | None,
        cand_kn_exact: dict[int, float] | None,
        base_kn_tbl: dict[int, float],
        base_kn_exact_tbl: dict[int, float] | None,
        *,
        record_powers: tuple[int, ...] = (),
    ) -> list[float]:
        gains: list[float] = []
        if cand_kn is None:
            _require(
                f"{prefix}_missing",
                False,
                -1.0,
                f"Speed metrics {prefix} missing while skip_resistance=False",
                "missing",
                str(sorted(base_kn_tbl.keys())),
            )
            return gains
        for p_w, base_kn in base_kn_tbl.items():
            raw_kn = cand_kn.get(p_w)
            kn_val = _finite_float(raw_kn)
            if kn_val is None:
                _require(
                    f"{prefix}_{p_w}w_missing",
                    False,
                    -1.0,
                    f"Missing or non-finite {prefix} speed at {p_w} W",
                    "missing" if raw_kn is None else str(raw_kn),
                    base_kn,
                )
                continue
            vals = [kn_val]
            exact_val: float | None = None
            if cand_kn_exact is not None and p_w in cand_kn_exact:
                raw_exact = cand_kn_exact[p_w]
                exact_val = _finite_float(raw_exact)
                if exact_val is None:
                    _require(
                        f"{prefix}_{p_w}w_missing",
                        False,
                        -1.0,
                        f"Missing or non-finite exact {prefix} speed at {p_w} W",
                        "missing" if raw_exact is None else str(raw_exact),
                        base_kn,
                    )
                    continue
                vals.append(exact_val)
            base_exact = _finite_float((base_kn_exact_tbl or {}).get(p_w))
            if exact_val is not None and base_exact is not None:
                cand_kn_min = exact_val
                base_ref = base_exact
                cand_kn_gain = exact_val - base_exact
            else:
                cand_kn_min = min(vals)
                base_ref = float(base_kn)
                cand_kn_gain = (exact_val if exact_val is not None else kn_val) - base_kn
            if int(p_w) in record_powers:
                gains.append(float(cand_kn_gain))
            diff = cand_kn_min - base_ref
            _require(
                f"{prefix}_{p_w}w",
                diff >= -KN_TOL_KN,
                diff + KN_TOL_KN,
                f"{prefix} speed at {p_w} W regressed: {cand_kn_min:.4f} kn < {base_ref:.4f} - {KN_TOL_KN}",
                cand_kn_min,
                base_ref,
            )
        return gains

    speed_gains: list[float] = []
    if check_speed and not metrics.skip_resistance:
        speed_gains = _check_speed_load(
            "kn_225",
            metrics.kn_225,
            metrics.kn_225_exact,
            baseline.kn_225,
            baseline.kn_225_exact,
            record_powers=RACE_PACE_POWERS_W,
        )
    if check_speed:
        speed_gain_kn = float(sum(speed_gains) / len(speed_gains)) if speed_gains else 0.0
    else:
        speed_gain_kn = -10.0
    if check_speed and not metrics.skip_resistance:
        reported.update(drag_parts_report(metrics, baseline))

    # 7. Optional Tier 2 Capytaine seakeeping non-regression
    seakeeping_gains: list[float] = []
    if seakeeping is not None:
        if not seakeeping.valid:
            _require(
                "seakeeping_valid",
                False,
                -1.0,
                seakeeping.error or "Tier 2 Capytaine seakeeping failed",
                "invalid",
                "valid",
            )
        else:
            gm_t_val = _finite_float(seakeeping.gm_t_cm)
            if gm_t_val is None:
                _require(
                    "seakeeping_gm_t_cm",
                    False,
                    -1.0,
                    f"Missing or non-finite BEM GM_t: {seakeeping.gm_t_cm}",
                    "missing" if seakeeping.gm_t_cm is None else str(seakeeping.gm_t_cm),
                    baseline.capytaine.gm_t_cm,
                )
            else:
                gm_t_relax = _relax_delta("seakeeping_gm_t_cm")
                gm_t_tol = CAPYTAINE_GM_T_TOL_CM + gm_t_relax
                gm_t_diff = gm_t_val - baseline.capytaine.gm_t_cm
                _require(
                    "seakeeping_gm_t_cm",
                    gm_t_diff >= -gm_t_tol,
                    gm_t_diff + gm_t_tol,
                    f"BEM GM_t regressed: {gm_t_val:.2f} cm < {baseline.capytaine.gm_t_cm - gm_t_relax:.2f}",
                    gm_t_val,
                    baseline.capytaine.gm_t_cm - gm_t_relax,
                )

            rel_tol = CAPYTAINE_QUICK_REL_TOL if seakeeping.quick else 0.0
            floor_map = {
                (r.speed_kn, r.heading, r.sea): r for r in baseline.capytaine.epic18x_conditions_225
            }
            row_map: dict[tuple[float, str, str], Mapping[str, Any]] = {}
            for idx, r in enumerate(seakeeping.rows or ()):
                if not isinstance(r, Mapping):
                    _require(
                        "seak_malformed_row",
                        False,
                        -1.0,
                        f"Malformed Capytaine seakeeping row at index {idx}: expected mapping, got {type(r).__name__}",
                        str(r),
                        "mapping with speed_kn, heading, sea",
                    )
                    continue
                speed_val = _finite_float(r.get("speed_kn"))
                heading_val = r.get("heading")
                sea_val = r.get("sea")
                if (
                    speed_val is None
                    or not isinstance(heading_val, str)
                    or not heading_val
                    or not isinstance(sea_val, str)
                    or not sea_val
                ):
                    _require(
                        "seak_malformed_row",
                        False,
                        -1.0,
                        f"Malformed Capytaine seakeeping row at index {idx}: {r}",
                        str(r),
                        "finite speed_kn and non-empty heading, sea",
                    )
                    continue
                row_map[(speed_val, heading_val, sea_val)] = r
            if seakeeping.quick:
                required_conditions = tuple(
                    r
                    for r in baseline.capytaine.target_conditions_225
                    if r.speed_kn == 4.5 and r.heading == "head"
                )
            else:
                required_conditions = baseline.capytaine.target_conditions_225

            for base_row in required_conditions:
                key = (base_row.speed_kn, base_row.heading, base_row.sea)
                tag = f"{base_row.speed_kn:.1f}kn_{base_row.heading}_{base_row.sea.split()[0].lower()}"
                cand_row = row_map.get(key)
                if cand_row is None:
                    _require(
                        f"seak_missing_{tag}",
                        False,
                        -1.0,
                        f"Missing required Capytaine condition {key}",
                        "missing",
                        str(key),
                    )
                    continue
                floor_row = floor_map.get(key)
                if floor_row is None:
                    _require(
                        f"seak_floor_missing_{tag}",
                        False,
                        -1.0,
                        f"No Epic 18X reference row for condition {key}",
                        "missing",
                        str(key),
                    )
                    continue
                astern = base_row.heading in SEAKEEPING_ASTERN_HEADINGS

                def _seak_limit(
                    gate: str,
                    field: str,
                    limit: float,
                    label: str,
                    fmt: str,
                    *,
                    cand_row: Mapping[str, Any] = cand_row,
                    key: tuple[float, str, str] = key,
                ) -> float | None:
                    raw = cand_row.get(field)
                    val = _finite_float(raw)
                    _require(
                        gate,
                        val is not None and val <= limit,
                        (limit - val) if val is not None else -1.0,
                        (
                            f"{label} at {key} worse than the Epic 18X floor: {val:{fmt}} > {limit:{fmt}}"
                            if val is not None
                            else f"Missing or non-finite {label.lower()} at {key}: {raw}"
                        ),
                        val if val is not None else ("missing" if raw is None else str(raw)),
                        limit,
                    )
                    return val

                if astern:
                    # The Epic 18X row alone sets these limits (see SEAKEEPING_ASTERN_HEADINGS).
                    scale = 1.0 + rel_tol
                    _seak_limit(
                        f"seak_pitch_{tag}", "pitch_sig_deg", floor_row.pitch_sig_deg * scale, "Pitch", ".2f"
                    )
                    _seak_limit(
                        f"seak_bow_dips_{tag}",
                        "bow_dips_per_min",
                        floor_row.bow_dips_per_min * scale,
                        "Bow dips",
                        ".2f",
                    )
                    _seak_limit(
                        f"seak_seat_acc_{tag}",
                        "seat_acc_rms_ms2",
                        floor_row.seat_acc_rms_ms2 * scale,
                        "Seat accel",
                        ".3f",
                    )
                    _seak_limit(
                        f"seak_roll_{tag}",
                        "roll_sig_deg",
                        floor_row.roll_sig_deg * (1.0 + SEAKEEPING_ASTERN_ROLL_REL_ALLOWANCE) * scale,
                        "Roll",
                        ".2f",
                    )
                    continue
                dips_val = _seak_limit(
                    f"seak_bow_dips_{tag}",
                    "bow_dips_per_min",
                    max(floor_row.bow_dips_per_min, base_row.bow_dips_per_min) * (1.0 + rel_tol),
                    "Bow dips",
                    ".2f",
                )
                acc_val = _seak_limit(
                    f"seak_seat_acc_{tag}",
                    "seat_acc_rms_ms2",
                    max(floor_row.seat_acc_rms_ms2, base_row.seat_acc_rms_ms2) * (1.0 + rel_tol),
                    "Seat accel",
                    ".3f",
                )
                if dips_val is not None and base_row.bow_dips_per_min > 0:
                    seakeeping_gains.append(
                        (base_row.bow_dips_per_min - dips_val) / base_row.bow_dips_per_min
                    )
                if acc_val is not None and base_row.seat_acc_rms_ms2 > 0:
                    seakeeping_gains.append(
                        (base_row.seat_acc_rms_ms2 - acc_val) / base_row.seat_acc_rms_ms2
                    )
    seakeeping_gain = (
        float(sum(seakeeping_gains) / len(seakeeping_gains)) if seakeeping_gains else 0.0
    )

    # 8. Optional Tier 2 OpenFOAM CFD: reported, not gated (gates version 17). Each check that a
    #    result does not meet is written to cfd_findings; none of them is a violation.
    cfd_findings: list[GateViolation] = []
    cfd_margins: dict[str, float] = {}

    def _cfd_finding(
        gate: str,
        cond: bool,
        margin: float,
        msg: str,
        actual: float | str | None,
        limit: float | str | None,
    ) -> None:
        safe_margin = float(margin)
        if not math.isfinite(safe_margin):
            safe_margin = -1.0
            cond = False
        cfd_margins[gate] = safe_margin
        if not cond:
            cfd_findings.append(
                GateViolation(
                    gate=gate,
                    message=msg,
                    actual=_json_safe_scalar(actual),
                    limit=_json_safe_scalar(limit),
                    margin=safe_margin,
                )
            )

    if cfd is not None:
        if not cfd.valid:
            if cfd.mode == CFD_PAIRED_MODE and isinstance(cfd.mesh_info, Mapping) and "solver_identity" in cfd.mesh_info:
                # A pair refused for its reference's solver binary: the digests are shown.
                ref_sha, cand_sha, _ = _cfd_solver_digests(cfd)
                reported["cfd_reference_interfoam_sha256"] = ref_sha
                reported["cfd_candidate_interfoam_sha256"] = cand_sha
            _cfd_finding(
                "cfd_valid",
                False,
                -1.0,
                cfd.error or "Tier 2 OpenFOAM CFD failed",
                "invalid",
                "valid",
            )
        if cfd.dry_run:
            _cfd_finding(
                "cfd_dry_run",
                False,
                -1.0,
                "Tier 2 OpenFOAM CFD dry_run=True: staged, not solved",
                "dry_run",
                "executed",
            )
        elif cfd.valid:
            if cfd.speeds is not None and not isinstance(cfd.speeds, Mapping):
                _cfd_finding(
                    "cfd_speeds_malformed",
                    False,
                    -1.0,
                    f"Malformed OpenFOAM CFD speeds container: expected mapping, got {type(cfd.speeds).__name__}",
                    str(cfd.speeds),
                    "mapping",
                )
            speeds_map = cfd.speeds if isinstance(cfd.speeds, Mapping) else {}
            base_cfd_by_key = {
                "5.5kn": baseline.openfoam.speed_5_5kn,
                "6.2kn": baseline.openfoam.speed_6_2kn,
            }
            paired = cfd.mode == CFD_PAIRED_MODE
            if paired:
                # The reference and the candidate's continuation should come from one solver
                # binary (a gate in versions 15 and 16). A result without the record is "unknown".
                ref_sha, cand_sha, allowed = _cfd_solver_digests(cfd)
                reported["cfd_reference_interfoam_sha256"] = ref_sha
                reported["cfd_candidate_interfoam_sha256"] = cand_sha
                same_binary = ref_sha is not None and ref_sha == cand_sha
                reported["cfd_foreign_reference_allowed"] = 1.0 if allowed and not same_binary else 0.0
                if not same_binary and not allowed:
                    unknown = ref_sha is None or cand_sha is None
                    _cfd_finding(
                        "cfd_reference_solver",
                        False,
                        -1.0,
                        (
                            "The paired OpenFOAM reference's solver identity is unknown"
                            if unknown
                            else "The paired OpenFOAM reference was built by a different solver binary"
                        )
                        + f": reference interFoam sha256 {ref_sha or 'not recorded'}, candidate run "
                        f"{cand_sha or 'not recorded'}. The drag difference is between two binaries' "
                        "continuations unless shown otherwise: run the pair on the host that built the "
                        "reference (python -m rsi stamp-cfd-reference records its binary there), or "
                        "accept it with --allow-foreign-cfd-reference (recorded)",
                        "unknown" if unknown else "mismatch",
                        "same solver binary",
                    )
            baseline_drifts = (
                cfd.mesh_info.get("baseline_drift_N") if isinstance(cfd.mesh_info, Mapping) else None
            )
            for sp_key, base_sp in base_cfd_by_key.items():
                sp_data = speeds_map.get(sp_key)
                if paired:
                    baseline_drift = (
                        _finite_float(baseline_drifts.get(sp_key))
                        if isinstance(baseline_drifts, Mapping)
                        else None
                    )
                    # Reported, not gated (gates version 11). See CFD_PAIRED_DRIFT_TOL_N for the
                    # size the candidate's own difference must settle to.
                    reported[f"cfd_baseline_drift_{sp_key}_N"] = baseline_drift
                    delta = drift = None
                    if isinstance(sp_data, Mapping):
                        delta = _finite_float(sp_data.get("drag_delta_N"))
                        drift = _finite_float(sp_data.get("drag_delta_drift_N"))
                    if delta is None or drift is None:
                        _cfd_finding(
                            f"cfd_missing_{sp_key}",
                            False,
                            -1.0,
                            f"Missing paired OpenFOAM drag difference for {sp_key}",
                            "missing" if sp_data is None else str(sp_data),
                            sp_key,
                        )
                        continue
                    # Branch change (a gate in versions 14 to 16). A result stored before the
                    # indicators existed has no "branch_change"; anything but an explicit false
                    # in a result that has the key is a finding.
                    if "branch_change" in sp_data:
                        flagged = sp_data.get("branch_change") is not False
                        attempts = sp_data.get("attempts")
                        n_attempts = len(attempts) if isinstance(attempts, (list, tuple)) and attempts else 1
                        vertical = _finite_float(sp_data.get("vertical_delta_drift_N"))
                        pitch = _finite_float(sp_data.get("pitch_delta_drift_Nm"))
                        jump = _finite_float(sp_data.get("drag_delta_block_jump_N"))
                        reported[f"cfd_vertical_delta_drift_{sp_key}_N"] = vertical
                        reported[f"cfd_pitch_delta_drift_{sp_key}_Nm"] = pitch
                        reported[f"cfd_drag_delta_block_jump_{sp_key}_N"] = jump
                        reported[f"cfd_branch_change_{sp_key}"] = 1.0 if flagged else 0.0
                        reported[f"cfd_attempts_{sp_key}"] = float(n_attempts)
                        if flagged:
                            # The drag difference and its drift are reported, not judged: they
                            # describe a change of flow state, not this hull.
                            reported[f"cfd_drag_delta_{sp_key}_N"] = delta
                            reported[f"cfd_drag_delta_drift_{sp_key}_N"] = drift

                            def _shown(val: float | None, unit: str) -> str:
                                return "not recorded" if val is None else f"{val:+.2f} {unit}"

                            _cfd_finding(
                                f"cfd_no_measurement_{sp_key}",
                                False,
                                -1.0,
                                f"The paired OpenFOAM run at {sp_key} left the baseline's flow state "
                                f"({n_attempts} run{'s' if n_attempts != 1 else ''}; first run: "
                                f"vertical-force difference moved {_shown(vertical, 'N')}, pitch-moment "
                                f"difference {_shown(pitch, 'N.m')}, drag difference "
                                f"{_shown(jump, 'N')} between 100-step means). Its drag difference "
                                f"({delta:+.3f} N) is not a measurement of this hull: repeat the "
                                "paired CFD for this speed (kayak109-rsi promote --cfd-rerun-flagged)",
                                "branch_change",
                                "same flow state as the baseline",
                            )
                            continue
                    _cfd_finding(
                        f"cfd_drag_delta_{sp_key}",
                        delta <= CFD_PAIRED_DRAG_TOL_N,
                        CFD_PAIRED_DRAG_TOL_N - delta,
                        f"OpenFOAM drag at {sp_key} is {delta:+.3f} N against the baseline on the "
                        f"same mesh; limit {CFD_PAIRED_DRAG_TOL_N:+.3f} N",
                        delta,
                        CFD_PAIRED_DRAG_TOL_N,
                    )
                    _cfd_finding(
                        f"cfd_settled_{sp_key}",
                        abs(drift) <= CFD_PAIRED_DRIFT_TOL_N,
                        CFD_PAIRED_DRIFT_TOL_N - abs(drift),
                        f"OpenFOAM drag difference at {sp_key} was still moving ({drift:+.3f} N "
                        f"between the halves of the averaging window); limit "
                        f"{CFD_PAIRED_DRIFT_TOL_N:.3f} N",
                        drift,
                        CFD_PAIRED_DRIFT_TOL_N,
                    )
                    continue
                if not isinstance(sp_data, Mapping) or "drag_total_N" not in sp_data:
                    _cfd_finding(
                        f"cfd_missing_{sp_key}",
                        False,
                        -1.0,
                        f"Missing OpenFOAM CFD metrics for {sp_key}",
                        "missing" if sp_data is None else str(sp_data),
                        sp_key,
                    )
                    continue
                raw_drag = sp_data["drag_total_N"]
                drag = _finite_float(raw_drag)
                lim = base_sp.drag_total_N + CFD_DRAG_TOL_N
                _cfd_finding(
                    f"cfd_drag_{sp_key}",
                    drag is not None and drag <= lim,
                    (lim - drag) if drag is not None else -1.0,
                    (
                        f"OpenFOAM drag at {sp_key} regressed: {drag:.3f} N > {lim:.3f} N"
                        if drag is not None
                        else f"Missing or non-finite OpenFOAM drag at {sp_key}: {raw_drag}"
                    ),
                    drag if drag is not None else ("missing" if raw_drag is None else str(raw_drag)),
                    lim,
                )

    if gate_relaxation is not None:
        unrelaxed = evaluate_gates(
            metrics,
            baseline,
            seakeeping=seakeeping,
            cfd=cfd,
            gate_relaxation=None,
            stage_scope=stage_scope,
        )
        reported["probe_unrelaxed_passed"] = 1.0 if unrelaxed.passed else 0.0
        for used_gate, used in relaxation_usage(unrelaxed, gate_relaxation).items():
            reported[f"{PROBE_USED_PREFIX}{used_gate}"] = used

    if stage_scope is None and stage is not None and not violations:
        _require(
            "early_rejected",
            False,
            -1.0,
            f"Candidate marked rejected_stage={stage}",
            stage,
            "none",
        )

    sr_closeness = (
        float(-abs(sr_exact_obj - SR_4IN_TARGET))
        if sr_exact_obj is not None and math.isfinite(sr_exact_obj)
        else -10.0
    )
    objectives = {
        "sr_closeness_to_10_9": sr_closeness,
        "speed_gain_kn": speed_gain_kn if math.isfinite(speed_gain_kn) else -10.0,
        "stability_min_margin": stability_min_margin if math.isfinite(stability_min_margin) else -1.0,
        "seakeeping_gain": seakeeping_gain if math.isfinite(seakeeping_gain) else 0.0,
        "fairness_margin": fairness_margin if math.isfinite(fairness_margin) else -1.0,
    }
    return GateReport(
        passed=(len(violations) == 0),
        violations=tuple(violations),
        margins=margins,
        objectives=objectives,
        reported=reported,
        cfd_findings=tuple(cfd_findings),
        cfd_margins=cfd_margins,
    )


# Speeds at which the parts of the objective's drag are shown beside the gates, in knots: the two
# speeds of the finalist bar (rsi.finalists) and the nearest computed speed to its third.
DRAG_REPORT_SPEEDS_KN = (5.0, 5.5, 6.25)


def drag_parts_report(metrics: CandidateMetrics, baseline: BaselineReference) -> dict[str, float | None]:
    """The parts of the objective's drag at 225 lb, candidate minus baseline, in newtons.

    For each speed of DRAG_REPORT_SPEEDS_KN (name ``<speed>kn``):

    - ``wave_running_delta``: wave drag from the wave field in the running pose. It is the wave
      part of the objective.
    - ``wave_level_delta`` and ``wave_pressure_delta``: the same reading at level pose, and the
      hull-pressure value in the running pose. Reported only.
    - ``wave_running_spread``: half the range of the candidate's three wave-field readings.
    - ``friction_change``: what the friction formula says changed (negative: less friction).
    - ``friction_debit``: what the speed tables charge of it, never negative.
    - ``net_drag_delta``: ``wave_running_delta`` plus ``friction_debit``, which is the change of
      the drag the speed tables are made from.

    A value is None where the hull or the baseline reference does not carry it.
    """
    out: dict[str, float | None] = {}
    pw = baseline.panel_wave
    speeds = list(pw.speeds_kn) if pw is not None else []
    cand = (metrics.panel_wave_readings or {}).get(225) or {}
    base = (pw.baseline_readings or {}).get(225) if pw is not None and pw.baseline_readings else None
    base = base or {}

    def _at(block: Any, pose: str, key: str, idx: int) -> float | None:
        try:
            return _finite_float(block[pose][key][idx])
        except (KeyError, IndexError, TypeError):
            return None

    def _seq(by_load: Any, idx: int) -> float | None:
        try:
            return _finite_float(by_load[225][idx])
        except (KeyError, IndexError, TypeError):
            return None

    # The candidate's curve may hold fewer speeds than the reference: the search solves
    # rsi.evaluator.SEARCH_WAVE_SPEEDS_KN (gates version 18). Its own record says which.
    cand_speeds = [float(v) for v in cand.get("speeds_kn") or speeds]

    for kn in DRAG_REPORT_SPEEDS_KN:
        tag = f"{kn:g}kn"
        idx = next((i for i, v in enumerate(speeds) if abs(v - kn) < 1e-9), None)
        c_idx = next((i for i, v in enumerate(cand_speeds) if abs(v - kn) < 1e-9), None)
        vals: dict[str, float | None] = dict.fromkeys(
            (
                "wave_running_delta",
                "wave_level_delta",
                "wave_pressure_delta",
                "wave_running_spread",
                "friction_change",
                "friction_debit",
                "net_drag_delta",
            )
        )
        if idx is not None:
            for name, pose, key in (
                ("wave_running_delta", "running", "value_N"),
                ("wave_level_delta", "level", "value_N"),
                ("wave_pressure_delta", "running", "pressure_N"),
            ):
                a = None if c_idx is None else _at(cand, pose, key, c_idx)
                b = _at(base, pose, key, idx)
                vals[name] = a - b if a is not None and b is not None else None
            vals["wave_running_spread"] = None if c_idx is None else _at(cand, "running", "spread_N", c_idx)
            vals["friction_change"] = _seq(metrics.friction_change_N, idx)
            vals["friction_debit"] = _seq(metrics.friction_debit_N, idx)
            if vals["wave_running_delta"] is not None and vals["friction_debit"] is not None:
                vals["net_drag_delta"] = vals["wave_running_delta"] + vals["friction_debit"]
        for name, val in vals.items():
            out[f"{name}_{tag}_N"] = val
    return out


def relaxation_usage(
    strict_report: GateReport, relaxation: GateRelaxation
) -> dict[str, float | None]:
    """How much of each relaxation a hull used, from its report under the unrelaxed gates.

    The figure is the amount by which the hull is beyond the unrelaxed limit, in the gate's own
    unit: 0.0 when it is within that limit, at most the delta when it passes the relaxed gate, and
    more than the delta when it fails that too. None means the gate was not measured for this hull
    (rejected at an earlier stage, Tier 2 not run, or the value is missing).

    evaluate_gates stores these figures in ``GateReport.reported`` under
    ``probe_used_<gate>`` for every relaxed run.
    """
    unmeasured = {
        v.gate
        for v in strict_report.violations
        if isinstance(v.actual, bool) or not isinstance(v.actual, (int, float))
    }
    usage: dict[str, float | None] = {}
    for gate_name in relaxation.gates:
        margin = strict_report.margins.get(gate_name)
        if margin is None or gate_name in unmeasured:
            usage[gate_name] = None
        else:
            usage[gate_name] = max(0.0, -float(margin))
    return usage
