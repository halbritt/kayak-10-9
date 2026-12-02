"""Tier 0 / Tier 1 hull evaluation bridging kayakgen and SculptedKayakSurface."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import contextlib
import gc
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np
from scipy.optimize import root
from scipy.spatial.transform import Rotation
import trimesh

from kayakgen.eval.contract import LoadCase
from kayakgen.eval.form_metrics import evaluate_form_metrics
from kayakgen.eval.high_angle_gz import build_high_angle_gz_block
from kayakgen.eval.hydrostatics import OperatingPose, evaluate as evaluate_hydrostatics
from kayakgen.eval.resistance import resistance_curve
from kayakgen.model.hull import Hull
from kayakgen.services.evaluation import solve_target_draft

from rsi import panel_batch as pb
from rsi import panel_solver as ps
from rsi.banded_solve import install_kayakgen_band_solve
from rsi.baseline import (
    PANEL_WAVE_EXPECTED_GRID_FAMILY,
    PANEL_WAVE_EXPECTED_LINEARISATION,
    PANEL_WAVE_EXPECTED_LOWPASS,
    PANEL_WAVE_EXPECTED_POSE,
    PANEL_WAVE_EXPECTED_POSE_MAX_ITERATIONS,
    PANEL_WAVE_EXPECTED_PRECISION,
    PANEL_WAVE_EXPECTED_READING,
    BaselineReference,
    PanelWaveReference,
)
from rsi.blas_threads import host_solve_threads

# Every faired section kayakgen builds solves one banded system; see rsi.banded_solve.
install_kayakgen_band_solve()

# Height of the combined centre of gravity (hull, paddler and kit) above the keel, held the same
# at every load. It is an input, not derived from the hull mass below.
KG_M = 0.25
# Bare hull mass (owner target, 2026-11-27: "13.6kg or less"; 18.0 kg before). Every load in
# LOADS_LB is total displacement, so this only sets how the kayakgen Tier 0 load case splits that
# total between hull and paddler. Both parts sit at KG_M and at the same station, so no Tier 0,
# Tier 1 or Tier 2 result depends on it: the v0.2.3 metrics are identical at 18.0 and 13.6 kg, and
# no reference data had to be rebuilt for the change. A lighter hull under the same total does
# raise the real combined centre of gravity (the paddler sits higher than the shell's own centre),
# but the model does not carry separate heights, and KG_M is unchanged.
HULL_MASS_KG = 13.6
LB_TO_KG = 0.45359237
RHO_SEAWATER = 1025.0
# Total displacement cases, lb. 225 is the race load and the only gated one (rsi.gates
# GATED_LOADS_LB). 230 is the 100-mile race load (owner, 2026-11-27), 265 and 300 the former
# expedition loads; those three are computed and reported, not gated.
LOADS_LB = (225, 230, 265, 300)
# Loads with a speed table (CandidateMetrics.kn_<lb>).
SPEED_LOADS_LB = (225, 230, 265)
# What complete_deferred_panel_wave does with the loads of SPEED_LOADS_LB that no gate reads.
OTHER_LOADS_MODES = ("solve", "if_gates_pass", "skip")
HEEL_DEGS = (10, 20, 30)
RESISTANCE_SPEEDS_KN = np.arange(3.5, 7.76, 0.25)
# Speeds of the wave curve in the search's Tier 1 (gates version 18): 4.25 to 6.5 kn in steps of
# 0.25 kn, the same numbers as those entries of RESISTANCE_SPEEDS_KN. The speeds at 40, 60, 90 and
# 120 W of the baseline lie between 4.40 and 6.18 kn at every load. On 57 searched hulls the speed
# tables and the objective from these ten speeds were the same to the last bit as from all
# eighteen (2026-12-01, scripts/bench_wave_objective.py studies): the interpolation reads only the
# two speeds that bracket each power. A hull whose speed at one of those powers lies outside them
# is not measured (_speed_tables_from_waves); nothing is extrapolated. Verification and promotion
# solve every speed of RESISTANCE_SPEEDS_KN (complete_deferred_panel_wave without wave_speeds_kn).
SEARCH_WAVE_SPEEDS_KN = RESISTANCE_SPEEDS_KN[
    (RESISTANCE_SPEEDS_KN > 4.25 - 1e-9) & (RESISTANCE_SPEEDS_KN < 6.5 + 1e-9)
]
POWER_LEVELS_W = (40.0, 60.0, 90.0, 120.0)
KAYAKGEN_RES_SPEEDS_KN = np.array([4.5, 5.0, 5.5, 6.0, 6.2], dtype=float)
TRANSITION_OFFSETS_M = [1.2, 1.0, 0.8, 0.6, 0.4, 0.2, 0.0, -0.2, -0.4]
CATCH_OFFSETS_M = [0.0, 0.8, 0.9, 1.0, 1.1, 1.2]
FOREBODY_STATIONS_M = (-2.10, -1.65, -1.35, -0.95)
# Stretch of the 0.075 m buttock over which its turn change is judged, in metres aft of the bow. It is
# v0.2.4's own interior (finite cut 0.501 to 5.225 m; cad/inspect_fairness.py allows 100 mm inside
# finite 50 mm turns: 0.651 to 5.075 m; previously v0.2.3's 0.639 to 5.069 m). Every candidate is read
# over this same stretch. It was not moved when v0.2.5 was promoted: that hull's cut is one 2 mm
# sample longer at the stern (0.501 to 5.227 m), it reads 3.1575 deg over this stretch and 3.2759 deg
# from its own ends (docs/surface-fairing/fairness.json), and moving the stretch would raise every
# candidate's reading by about that 0.118 deg, which is a change of the gate. Nor when v0.2.6 was: its
# cut ends at the stern where v0.2.5's does (0.493 to 5.227 m), and it reads 3.0900 deg over this
# stretch and 3.2147 deg from its own ends.
BUTTOCK_0075_WINDOW_AFT_M = (0.651, 5.075)
BUTTOCK_0075_STEP_M = 0.002
BUTTOCK_0075_SPAN_SAMPLES = 25  # turn change over 50 mm
# Waterlines, in metres above the keel, on which the entry pinch is judged (rsi.gates
# entry_pinch_deg), each from the bow to mid-length less the stem (cad/inspect_fairness.py
# entry_readings). They are the six waterlines of the forward-waterline gate of gates versions up
# to 15, and gates version 16 read the hollow depth on them too.
ENTRY_HEIGHTS_M = (0.050, 0.060, 0.070, 0.080, 0.090, 0.1016)
# Since gates version 17 the hollow depth (rsi.gates entry_hollow_depth_mm) is read where it is
# deepest between the lowest and the highest of those waterlines: every 2 mm, and 1 mm either
# side of the deepest (cad/inspect_fairness.py deepest_entry_hollow). The six waterlines missed
# the deepest hollow, which lies 54 to 56 mm above the keel (rsi.baseline FAIRNESS_ENTRY_*).
ENTRY_HOLLOW_BAND_M = (ENTRY_HEIGHTS_M[0], ENTRY_HEIGHTS_M[-1])
# The Tier 1 wave term when panel_wave is active: the settings of rsi.baseline PANEL_WAVE_*, which
# says what each is and why. One grid (60 stations), Dawson, single precision, lateral low-pass
# term on, wave resistance read from the wave field, hull at its own running pose at each speed.
PANEL_WAVE_GRID_FAMILY: tuple[tuple[int, int, int], ...] = PANEL_WAVE_EXPECTED_GRID_FAMILY
PANEL_WAVE_PRECISION = PANEL_WAVE_EXPECTED_PRECISION
PANEL_WAVE_LINEARISATION = PANEL_WAVE_EXPECTED_LINEARISATION
PANEL_WAVE_LOWPASS = PANEL_WAVE_EXPECTED_LOWPASS
PANEL_WAVE_READING = PANEL_WAVE_EXPECTED_READING
PANEL_WAVE_POSE = PANEL_WAVE_EXPECTED_POSE
PANEL_WAVE_POSE_MAX_ITERATIONS = PANEL_WAVE_EXPECTED_POSE_MAX_ITERATIONS
# The three wave-field readings of one solution may not differ by more than this (range of the
# three against their mean, with a floor in newtons). They differ by about 3 % on the baseline; a
# solution on which they differ by half is not a measurement. The same bound applied to the
# spread of the three grids of gates versions 10 to 16.
PANEL_WAVE_MAX_READING_REL_SPREAD = 0.50
PANEL_WAVE_MAX_READING_ABS_FLOOR_N = 0.25
# Seven station counts of the pressure-route grid studies (docs/panel-solver/README.md). Nothing
# in the evaluator, the gates or the verification reads this family.
PANEL_WAVE_7GRID_FAMILY: tuple[tuple[int, int, int], ...] = (
    (40, 24, 8),
    (45, 27, 8),
    (50, 30, 8),
    (55, 33, 8),
    (60, 36, 8),
    (65, 39, 8),
    (70, 42, 8),
)
# Names of the per-speed lists of one pose in a wave-term record (solve_panel_wave_curve).
WAVE_READING_KEYS = ("value_N", "wide_box_N", "close_box_N", "wave_cut_N", "spread_N", "pressure_N")


def _ensure_cad_on_path() -> None:
    cad_dir = str((Path(__file__).resolve().parents[1] / "cad").resolve())
    if cad_dir not in sys.path:
        sys.path.insert(0, cad_dir)


@dataclass(frozen=True)
class LoadEvalMetrics:
    load_lb: int
    t_cm: float
    draft_mm: float
    bwl_cm: float
    wet_m2: float
    gm_cm: float
    gz_mm: tuple[float, float, float] | None
    lcg_m: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


STAGE_KEYS: tuple[str, ...] = (
    "mesh",
    "geometric_gates",
    "hydrostatics",
    "gz",
    "friction",
    "panel_solve",
    "total",
)


def _make_stage_seconds(**vals: float) -> dict[str, float]:
    out = {k: round(float(vals.get(k, 0.0)), 4) for k in STAGE_KEYS}
    return out


def _extract_tier0_form_fields(fm: Any) -> dict[str, Any]:
    return {
        "waterline_hollow_max_deg": float(fm.waterline_hollow_max_deg),
        "plan_hollow_max_deg": (
            None if fm.plan_hollow_max_deg is None else float(fm.plan_hollow_max_deg)
        ),
        "upper_hollow_max_deg": float(fm.upper_hollow_max_deg),
        "upper_knuckle_max_deg": float(fm.upper_knuckle_max_deg),
        "waterline_knuckle_max_deg": float(fm.waterline_knuckle_max_deg),
        "foot_clear_height_m": float(fm.foot_clear_height_m),
        "foot_clear_width_m": float(fm.foot_clear_width_m),
        "catch_zone_max_beam_m": float(fm.catch_zone_max_beam_m),
        "catch_zone_max_upper_beam_m": float(fm.catch_zone_max_upper_beam_m),
    }


@dataclass(frozen=True)
class CandidateMetrics:
    valid: bool
    error: str | None
    design_hash: str
    hull_json_path: str
    mesh_resolution: tuple[int, int]
    elapsed_s: float
    skip_resistance: bool
    # Tier 0 (kayakgen)
    kg_equilibrium_draft_m: float | None = None
    kg_sinkage_m: float | None = None
    kg_wetted_surface_m2: float | None = None
    kg_gm0_m: float | None = None
    kg_lcb_frac: float | None = None
    kg_rt_N: dict[str, float] | None = None
    waterline_hollow_max_deg: float | None = None
    plan_hollow_max_deg: float | None = None
    upper_hollow_max_deg: float | None = None
    upper_knuckle_max_deg: float | None = None
    waterline_knuckle_max_deg: float | None = None
    foot_clear_height_m: float | None = None
    foot_clear_width_m: float | None = None
    catch_zone_max_beam_m: float | None = None
    catch_zone_max_upper_beam_m: float | None = None
    kg_high_angle_gz_mm: dict[str, float] | None = None
    # Tier 1 (SculptedKayakSurface closed outer shell)
    is_watertight: bool = False
    is_volume: bool = False
    n_faces: int = 0
    outer_stl_sha256: str | None = None
    z_min_m: float | None = None
    l_oa_m: float | None = None
    b_oa_cm: float | None = None
    l4_m: float | None = None
    b4_m: float | None = None
    sr_4in_exact: float | None = None
    sr_4in: float | None = None
    usca_4in_pct_exact: float | None = None
    usca_4in_pct: float | None = None
    catch_widths_mm: tuple[float, ...] | None = None
    catch_widths_own_lcg_mm: tuple[float, ...] | None = None
    catch_beams_225_cm: dict[str, float] | None = None
    transition_dB_per_20cm: tuple[float, ...] | None = None
    has_surface_fairing: bool = False
    # Reported since gates version 16; they were gated up to version 15.
    fwd_wl_max_turn_deg: float | None = None
    entry_zone_max_turn_deg: float | None = None
    # Gated since version 16: the deepest hollow under a string pulled taut along a forward
    # waterline, and the largest change of waterline turn within 50 mm (rsi.baseline
    # FAIRNESS_ENTRY_*). Since version 17 the hollow is read on waterlines 2 mm apart and 1 mm
    # either side of the deepest (ENTRY_HOLLOW_BAND_M); its height above the keel and its distance
    # aft of the bow are reported beside it.
    entry_hollow_depth_mm: float | None = None
    entry_pinch_max_deg: float | None = None
    entry_hollow_height_m: float | None = None
    entry_hollow_aft_m: float | None = None
    buttock_0075_peak_deg: float | None = None
    forebody_max_keel_groove_mm: float | None = None
    forebody_min_k: float | None = None
    forebody_max_abs_dk_ds: float | None = None
    loads: dict[int, LoadEvalMetrics] | None = None
    kn_225: dict[int, float] | None = None
    kn_225_exact: dict[int, float] | None = None
    kn_265: dict[int, float] | None = None
    kn_265_exact: dict[int, float] | None = None
    # 100-mile race load, reported only.
    kn_230: dict[int, float] | None = None
    kn_230_exact: dict[int, float] | None = None
    # Per load: this hull's local-friction ratio at each speed of RESISTANCE_SPEEDS_KN (see
    # local_friction_ratio). Diagnostic.
    friction_ratio: dict[int, tuple[float, ...]] | None = None
    # Per load, at each speed of RESISTANCE_SPEEDS_KN, in newtons (gates version 17):
    # friction_formula_N is this hull's friction by the formula, friction_change_N the formula's
    # change against the baseline (negative: the formula says less friction) and friction_debit_N
    # what the speed tables charge on top of the baseline's friction: the change where it is an
    # increase, zero where it is a decrease (charged_friction). The last two are None when the
    # baseline carries no friction reference.
    friction_formula_N: dict[int, tuple[float, ...]] | None = None
    friction_change_N: dict[int, tuple[float, ...]] | None = None
    friction_debit_N: dict[int, tuple[float, ...]] | None = None
    wave_model: str | None = None
    wave_backend: str | None = None
    # The wave resistance the 225 lb speed table uses, at each speed of RESISTANCE_SPEEDS_KN:
    # read from the wave field, hull in its running pose (solve_panel_wave_curve). None at a
    # speed that was not measured because its running pose did not settle.
    panel_rw_225_N: tuple[float | None, ...] | None = None
    # Per solved load: everything solve_panel_wave_curve read (its ``detail``): the three
    # wave-field readings, their mean and spread and the hull-pressure value, in the running pose
    # (with, per speed, whether the pose settled, the count of pose iterations, sinkage and trim)
    # and at level pose. Only the running ``value_N`` enters the speed tables; the level-pose and
    # hull-pressure values are reported.
    panel_wave_readings: dict[int, dict[str, Any]] | None = None
    michell_rw_225_N: tuple[float, ...] | None = None
    michell_kn_225: dict[int, float] | None = None
    michell_kn_225_exact: dict[int, float] | None = None
    shell_area_m2: float | None = None
    aft_coaming_above_225wl_cm: float | None = None
    rear_deck_above_225wl_cm: float | None = None
    rejected_stage: str | None = None
    stage_seconds: dict[str, float] | None = None
    # Loads of SPEED_LOADS_LB whose panel-wave curve was not computed (complete_deferred_panel_wave,
    # other_loads): the campaign solves only the gated load, or the hull failed a gate on the gated
    # load's result first. The kn_<load> tables of these loads are None: not computed, which is
    # different from a failed solve (that makes the hull invalid). None, and absent from to_dict,
    # when every load was solved.
    panel_loads_skipped: tuple[int, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.panel_loads_skipped is None:
            del d["panel_loads_skipped"]
        else:
            d["panel_loads_skipped"] = [int(lb) for lb in self.panel_loads_skipped]
        if self.loads is not None:
            d["loads"] = {str(k): v.to_dict() for k, v in self.loads.items()}
        for by_load in ("friction_formula_N", "friction_change_N", "friction_debit_N", "panel_wave_readings"):
            val = getattr(self, by_load)
            if val is not None:
                d[by_load] = {str(k): (list(v) if isinstance(v, tuple) else v) for k, v in val.items()}
        for kfield in ("kn_225", "kn_225_exact", "kn_265", "kn_265_exact", "kn_230", "kn_230_exact", "michell_kn_225", "michell_kn_225_exact"):
            val = getattr(self, kfield)
            if val is not None:
                d[kfield] = {str(k): v for k, v in val.items()}
        return d


# Skin closer to the bow than this local Reynolds number (about 4 cm at 5.5 kn) is charged the
# line's own mean value there, which is what that first strip carries in total. The line has no
# meaning at a leading edge, and its local form turns negative under Re = 740.
FRICTION_RE_MIN = 1.0e5


def local_friction_ratio(
    tris: np.ndarray, u_mps: float, nu: float, x_fwd: float, length_m: float
) -> float:
    """Friction with the ITTC-57 line applied along the hull, over the line applied all at once.

    ``hydro.ittc57`` multiplies one coefficient, taken at the Reynolds number of the whole
    waterline, by the whole wetted area. That charges a patch of skin the same wherever it is. A
    turbulent boundary layer is thin at the bow and thick aft, so skin near the bow carries about
    1.4 times the mean friction and skin near the stern about 0.83 times. Here every immersed
    triangle is charged the local coefficient of the same line at its distance from the forward
    end of the waterline, ``d(x Cf(Re_x))/dx``. For a plate of constant width the result is the
    plain ITTC-57 value, so the ratio is 1; a hull with more of its area forward is above 1.

    The speed model normalizes this ratio to the baseline at the same load and speed. Moving
    wetted area forward can therefore increase a candidate's friction even at fixed total area.
    The mesh-v1 paired runs gave different signs for the viscous drag change of the same hull
    under different settling treatments. The magnitude of the correction remains unvalidated.

    The bow is at -x in the SculptedKayakSurface frame, so distance runs from ``x_fwd`` to +x.
    """
    area = 0.5 * np.linalg.norm(
        np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1
    )
    dist = tris[:, :, 0].mean(axis=1) - x_fwd
    re_x = u_mps * dist / nu
    lg = np.log10(np.maximum(re_x, FRICTION_RE_MIN)) - 2.0
    cf_line = 0.075 / lg**2
    cf_local = np.where(re_x < FRICTION_RE_MIN, cf_line, cf_line * (1.0 - (2.0 / math.log(10.0)) / lg))
    cf_mean = 0.075 / (math.log10(u_mps * length_m / nu) - 2.0) ** 2
    return float((area * cf_local).sum() / (area.sum() * cf_mean))


def charged_friction(formula_N: np.ndarray, baseline_N: np.ndarray) -> np.ndarray:
    """Friction a hull is charged in the speed tables: no credit, full debit (gates version 17).

    ``formula_N`` is the hull's friction by the formula (ITTC-57 on its wetted area, weighted by
    where the area is: ``local_friction_ratio``), ``baseline_N`` the baseline's by the same
    formula, both at the same load and speeds. The charge is the baseline's friction, plus the
    hull's increase over it where the formula says friction rose. Where the formula says friction
    fell the hull is charged the baseline's friction: a decrease earns nothing.

    Why. Converged double-body RANS (2026-11-30, report
    ~/.cache/kayak-10-9/reports/double-body-rans-friction-2026-11-30.md; three meshes, two
    turbulence models) confirms the formula for shape changes spread along the body: v0.2.4 to
    v0.2.5 gains -0.067 to -0.083 N at 5.5 kn against the formula's -0.071 N (94 to 117 %). It
    does not confirm it for area removed at the forward waterline, which is where the searches
    removed it: for the winner of campaign k109_rsi_v16_deep RANS gives +0.011 to -0.102 N at
    5.5 kn, depending on mesh and model, against the formula's -0.172 N. There the method's
    uncertainty (about 0.05 N) is the size of the answer, so the gain cannot be credited. It
    had been paying for wave penalties: that winner was scored faster for 115 cm2 less wetted
    surface while its wave drag rose. An increase is still charged in full, so that a search
    cannot add skin for free; that side errs against the candidate.
    """
    formula = np.asarray(formula_N, dtype=float)
    base = np.asarray(baseline_N, dtype=float)
    return base + np.maximum(formula - base, 0.0)


def _michell_fast_curve(
    xs: np.ndarray,
    zs: np.ndarray,
    Y: np.ndarray,
    u_arr: np.ndarray,
    rho: float,
    *,
    g: float = 9.80665,
    ntheta: int = 4000,
) -> np.ndarray:
    """Vectorized real-GEMM Michell thin-ship wave resistance across speeds u_arr (m/s)."""
    th = (np.arange(ntheta) + 0.5) * (np.pi / 2.0) / ntheta
    sec = 1.0 / np.cos(th)
    sec2 = sec * sec
    sec3 = sec2 * sec
    dx = np.diff(xs)
    xm = 0.5 * (xs[:-1] + xs[1:])
    S = np.ascontiguousarray(np.diff(Y, axis=0) / dx[:, None])
    hz = np.diff(zs)
    out = np.empty(len(u_arr), dtype=float)
    for idx, u_val in enumerate(u_arr):
        u = float(u_val)
        k0 = g / (u * u)
        kap = k0 * sec
        a = k0 * sec2
        half_kd = 0.5 * kap[:, None] * dx[None, :]
        fac = dx[None, :] * np.sinc(half_kd / np.pi)
        ph = kap[:, None] * xm[None, :]
        Qr = (np.cos(ph) * fac) @ S
        Qi = (np.sin(ph) * fac) @ S
        t = a[:, None] * hz[None, :]
        em = np.exp(-t)
        e1 = np.exp(a[:, None] * zs[None, 1:])
        inv_t2 = hz[None, :] / (t * t)
        w_hi = e1 * (t - 1.0 + em) * inv_t2
        w_lo = e1 * (1.0 - em * (1.0 + t)) * inv_t2
        Ar = (Qr[:, 1:] * w_hi + Qr[:, :-1] * w_lo).sum(axis=1)
        Ai = (Qi[:, 1:] * w_hi + Qi[:, :-1] * w_lo).sum(axis=1)
        integrand = (Ar * Ar + Ai * Ai) * sec3
        out[idx] = 4.0 * rho * g * g / (np.pi * u * u) * integrand.sum() * (np.pi / 2.0) / ntheta
    return out


def _make_load_case_225() -> LoadCase:
    total_mass = 225.0 * LB_TO_KG
    return LoadCase(
        name="225lb",
        paddler_mass_kg=total_mass - HULL_MASS_KG,
        hull_mass_kg=HULL_MASS_KG,
        cargo_mass_kg=0.0,
        kg_above_keel_m=KG_M,
    )


def _solve_free_trim_gz_mm(
    closed: trimesh.Trimesh,
    immersed_fn: Any,
    volume: float,
    upright_height: float,
    lcg: float,
    z0: float,
) -> tuple[float, float, float]:
    cg = np.array([lcg, 0.0, z0 + KG_M], dtype=float)
    gz_list: list[float] = []
    for deg in HEEL_DEGS:
        heel = Rotation.from_euler("x", deg, degrees=True)
        # Each immersed volume cuts the whole mesh, and two poses of every heel angle are asked
        # for three times: scipy's root evaluates the start pose three times, and the pose it
        # returns is the last one it evaluated, which is asked for again for the residual and
        # for the lever. Keep the answers of this heel angle, keyed on the exact bits of the pose
        # (0.0 and -0.0 are different rotations).
        poses: dict[tuple[str, str], tuple[Rotation, Any, Any]] = {}

        def immersed_at(h: float, trim: float) -> tuple[Rotation, Any, Any]:
            key = (h.hex(), trim.hex())
            hit = poses.get(key)
            if hit is None:
                rot = heel * Rotation.from_euler("y", trim)
                vol, buoyancy = immersed_fn(closed, rot, h)
                hit = poses[key] = (rot, vol, buoyancy)
            return hit

        def balance(pose: np.ndarray) -> list[float]:
            rot, vol, buoyancy = immersed_at(float(pose[0]), float(pose[1]))
            if not np.isfinite(vol) or vol <= 0.0 or not np.all(np.isfinite(buoyancy)):
                raise ValueError(f"Degenerate immersed volume at heel={deg} deg")
            lever = rot.apply(cg) - buoyancy
            return [vol / volume - 1.0, float(lever[0])]

        sol = root(balance, [upright_height, 0.0])
        resid = balance(sol.x)
        if not sol.success or float(np.max(np.abs(resid))) > 1e-6:
            raise ValueError(f"Free-trim balance failed at {deg} deg: {sol.message}")
        rot, _, buoyancy = immersed_at(float(sol.x[0]), float(sol.x[1]))
        lever = rot.apply(cg) - buoyancy
        gz_list.append(float(1000.0 * lever[1]))
    return (gz_list[0], gz_list[1], gz_list[2])


def _buttock_peak_turn_change(ang: np.ndarray, aft_of_bow_m: np.ndarray) -> float:
    """Largest change of turning angle over 50 mm on the 0.075 m buttock, within a fixed stretch of hull.

    The reading used to run over each hull's own cut less 100 mm at either end. Its peak is at the
    aft edge of that allowance, where the buttock climbs to the stern and the turn change rises
    0.03 to 0.07 deg per 2 mm sample. A stern 2 mm longer at this buttock therefore added one sample
    and about 0.06 deg, against a margin of 0.04 deg to the limit, at any size of design step. Over
    a fixed stretch the reading follows the hull shape continuously, and v0.2.3 reads as before.
    """
    lo, hi = BUTTOCK_0075_WINDOW_AFT_M
    tol = 1e-9
    ins = np.flatnonzero((aft_of_bow_m >= lo - tol) & (aft_of_bow_m <= hi + tol))
    if len(ins) == 0 or ins[-1] + BUTTOCK_0075_SPAN_SAMPLES >= len(ang):
        raise ValueError("Buttocks 0.075 cut does not reach the stretch it is judged on")
    change = np.abs(ang[ins + BUTTOCK_0075_SPAN_SAMPLES] - ang[ins])
    if not np.isfinite(change).all():
        # The hull is narrower than 75 mm somewhere v0.2.3 is not. Treat it as unmeasurable rather
        # than judge it on a shorter stretch.
        raise ValueError("Buttocks 0.075 cut does not cover the stretch it is judged on")
    return float(change.max())


def _evaluate_mesh_fairness(
    closed: trimesh.Trimesh,
    hull_length_m: float,
    z_min_m: float,
    cut_line_fn: Any,
    turns_fn: Any,
    section_curve_fn: Any,
    entry_readings_fn: Any,
) -> tuple[float, float, float, float, float, float, float, float, float, float]:
    """Fairness readings of the closed shell.

    The last four values are the entry hollow depth in mm where it is deepest, the entry pinch in
    degrees, and the height above the keel and distance aft of the bow of that hollow, in metres.
    """
    _ensure_cad_on_path()
    from inspect_fairness import deepest_entry_hollow, entry_band_mesh, entry_hollow_heights

    x_span = np.arange(0.645, 1.075, 0.002) - hull_length_m / 2.0
    fwd_wl_turns: list[float] = []
    for z in (0.050, 0.060, 0.070, 0.080, 0.090, 0.1016):
        y = cut_line_fn(closed, x_span, [0, 1], z + z_min_m)
        if not np.isfinite(y).all():
            raise ValueError(f"Non-finite forward waterline cut at z={z}")
        t_vals = turns_fn(y, 0.002)[25:-25]
        if not np.isfinite(t_vals).any():
            raise ValueError(f"Empty forward waterline turn slice at z={z}")
        fwd_wl_turns.append(float(np.nanmax(t_vals)))
    fwd_wl_max_turn_deg = max(fwd_wl_turns)

    bow_x = float(closed.bounds[0, 0])
    stern_x = float(closed.bounds[1, 0])
    x_full = np.arange(bow_x + 0.001, stern_x, 0.002)
    aft_full = x_full - bow_x
    entry_zone = (aft_full >= 0.40) & (aft_full <= 0.70)
    forebody = aft_full <= 0.5 * (stern_x - bow_x)
    entry_turns: list[float] = []
    hollow_at: dict[float, tuple[float, float]] = {}
    pinches: list[float] = []
    for z in ENTRY_HEIGHTS_M:
        y = cut_line_fn(closed, x_full, [0, 1], z + z_min_m)
        try:
            depth_mm, depth_aft, pinch_deg, _ = entry_readings_fn(aft_full[forebody], y[forebody], 0.002)
        except ValueError as exc:
            raise ValueError(f"Forward waterline at z={z}: {exc}") from exc
        hollow_at[round(z, 9)] = (depth_mm, depth_aft)
        pinches.append(pinch_deg)
        if z == ENTRY_HEIGHTS_M[0]:
            # The entry-zone turn of gates versions up to 15 did not read the 50 mm waterline.
            continue
        ang = turns_fn(y, 0.002)
        if not np.isfinite(ang[entry_zone]).any():
            raise ValueError(f"Empty entry zone waterline cut at z={z}")
        entry_turns.append(float(np.nanmax(ang[entry_zone])))
    entry_zone_max_turn_deg = max(entry_turns)
    entry_pinch_max_deg = max(pinches)

    # Hollow depth where it is deepest. The waterlines between the six above are cut from the
    # band of the forebody they can reach, which gives the same line as the whole shell.
    x_fwd = x_full[forebody]
    aft_fwd = aft_full[forebody]
    z_lo, z_hi = ENTRY_HOLLOW_BAND_M
    band = entry_band_mesh(closed, float(x_fwd[-1]) + 0.002, z_lo + z_min_m - 1e-6, z_hi + z_min_m + 1e-6)

    def _hollow_at(z: float) -> tuple[float, float]:
        key = round(float(z), 9)
        hit = hollow_at.get(key)
        if hit is None:
            try:
                depth_mm, depth_aft, _, _ = entry_readings_fn(
                    aft_fwd, cut_line_fn(band, x_fwd, [0, 1], key + z_min_m), 0.002
                )
            except ValueError as exc:
                raise ValueError(f"Forward waterline at z={key}: {exc}") from exc
            hit = hollow_at[key] = (depth_mm, depth_aft)
        return hit

    entry_hollow_depth_mm, entry_hollow_height_m, entry_hollow_aft_m = deepest_entry_hollow(
        _hollow_at, entry_hollow_heights(z_lo, z_hi)
    )

    ang_b75 = turns_fn(cut_line_fn(closed, x_full, [1, 0], 0.075), BUTTOCK_0075_STEP_M)
    buttock_0075_peak_deg = _buttock_peak_turn_change(ang_b75, x_full - bow_x)

    grooves: list[float] = []
    k_mins: list[float] = []
    dk_maxes: list[float] = []
    for x_sec in FOREBODY_STATIONS_M:
        arc, q, k = section_curve_fn(closed, x_sec)
        lower = (arc < arc[-1] / 2.0) & (q[:, 1] < 0.12)
        if not np.any(lower):
            raise ValueError(f"Empty lower forebody section at x={x_sec}")
        change = (np.roll(k, -2) - np.roll(k, 2)) / (4.0 * arc[1])
        grooves.append(float((q[0, 1] - q[:, 1].min()) * 1000.0))
        k_mins.append(float(k[lower].min()))
        dk_maxes.append(float(np.abs(change[lower]).max()))

    return (
        fwd_wl_max_turn_deg,
        entry_zone_max_turn_deg,
        buttock_0075_peak_deg,
        max(grooves),
        min(k_mins),
        max(dk_maxes),
        entry_hollow_depth_mm,
        entry_pinch_max_deg,
        entry_hollow_height_m,
        entry_hollow_aft_m,
    )


_CUPY_USABLE_BY_DEVICE: dict[int, bool] = {}


def _cupy_usable(gpu_device: int = 0) -> bool:
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return False
    dev = int(gpu_device)
    cached = _CUPY_USABLE_BY_DEVICE.get(dev)
    if cached is not None:
        return cached
    try:
        import cupy as cp

        with cp.cuda.Device(dev):
            _ = cp.cuda.Device(dev).compute_capability
        _CUPY_USABLE_BY_DEVICE[dev] = True
    except Exception:  # noqa: BLE001
        _CUPY_USABLE_BY_DEVICE[dev] = False
    return _CUPY_USABLE_BY_DEVICE[dev]


@contextlib.contextmanager
def _cupy_device_scope(gpu_device: int | None) -> Iterator[None]:
    if gpu_device is None:
        yield
        return
    import cupy as cp

    with cp.cuda.Device(int(gpu_device)):
        yield


def _free_cupy_pool(gpu_device: int | None = None) -> None:
    """Give the GPU memory this process no longer uses back to the card's pool limit.

    Garbage is collected first: arrays of a finished or failed solve that sit in reference cycles
    (futures, closures, the frames of a caught exception) are still allocated until the collector
    runs, and CuPy's pool cannot give them back. On 2026-12-01 a run's own process held 5.5 GiB of
    such arrays through a whole host solve, under a 5 GiB pool limit, and the solve it had just
    failed needs 2.8 GiB in a fresh process.
    """
    gc.collect()
    try:
        import cupy as cp

        if gpu_device is None:
            cp.get_default_memory_pool().free_all_blocks()
        else:
            with cp.cuda.Device(int(gpu_device)):
                cp.get_default_memory_pool().free_all_blocks()
    except Exception:  # noqa: BLE001
        pass


def wave_term_config(
    grid: tuple[int, int, int],
    *,
    precision: str = PANEL_WAVE_PRECISION,
    linearisation: str = PANEL_WAVE_LINEARISATION,
    lowpass: float = PANEL_WAVE_LOWPASS,
    quadrature: dict[str, int] | None = None,
) -> ps.PanelConfig:
    """Solver configuration of the wave term on one grid (stations, free-surface rows, girth panels).

    The lateral low-pass term is on and the free surface reaches far enough behind the stern for
    the wave-field readings. ``quadrature`` may set ``ff_ny``, ``ff_nz`` and ``pair_budget`` (the
    close box's ``close_ny`` and ``close_nz`` go to ``wave_drag``); None leaves the solver's own.
    """
    nx, ny, nz = (int(v) for v in grid)
    extra = {k: int(v) for k, v in (quadrature or {}).items() if k in ("ff_ny", "ff_nz", "pair_budget")}
    return ps.PanelConfig(
        nx_hull=nx,
        ny_fs=ny,
        nz_hull=nz,
        precision=precision,
        linearisation=linearisation,
        lowpass=float(lowpass),
        wave_field=True,
        **extra,
    )


@dataclass(frozen=True)
class RunningWave:
    """One speed of ``running_wave_drag``: the hull's free pose and its wave drag there.

    ``drag`` is None when the pose did not settle (``pose_converged`` False): that speed is not
    measured, and nothing stands in for it.
    """

    speed_mps: float
    pose_converged: bool
    pose_iterations: int
    h_m: float
    trim_rad: float
    sinkage_m: float
    drag: ps.WaveDrag | None


def running_wave_drag(
    vertices: np.ndarray,
    faces: np.ndarray,
    speeds_mps: Sequence[float],
    cfg: ps.PanelConfig,
    *,
    volume_m3: float,
    vcg_m: float,
    rho: float = RHO_SEAWATER,
    backend: str = "numpy",
    max_iterations: int = PANEL_WAVE_POSE_MAX_ITERATIONS,
    close_ny: int = ps.CLOSE_BOX_NY,
    close_nz: int = ps.CLOSE_BOX_NZ,
    guide: Sequence[pb.PoseGuide] | None = None,
    reuse_lu: bool = False,
    stats: dict[str, Any] | None = None,
) -> list[RunningWave]:
    """Wave drag of a hull at its own running pose at each speed, read from the wave field.

    This is the whole running-pose wave term of one hull at one load: speeds in, per speed the
    pose (converged or not, iteration count, waterplane height, trim, sinkage) and the wave-field
    reading out. Everything the evaluator needs of the solver for the running pose goes through
    this one function.

    Since gates version 18 it calls ``rsi.panel_batch.running_wave_drag``, which iterates all
    speeds at once (flow solves on CUDA streams, re-balance on host threads), finds the static pose
    once and reads the wave field from the last pose's solution instead of solving that pose a
    second time. Without ``guide`` and ``reuse_lu`` it gives, at every speed, the bits of the
    per-speed calls of gates version 17 (``ps.solve_free``, then ``ps.solve_wave_field`` at the
    settled pose and ``ps.wave_drag``; tests/test_panel_batch.py, tests/test_panel_batch_gpu.py).

    ``guide``: one ``rsi.panel_batch.PoseGuide`` per speed (``build_pose_guides``). Each speed's
    pose iteration then starts at the guide hull's pose and steps by Newton's method with its
    derivative; the test for convergence is unchanged, so the result agrees with the unguided
    one within the pose tolerance, not to the bit. Only the search passes it (gates version 18).
    ``reuse_lu``: see ``rsi.panel_batch.running_wave_drag``; off by default.
    ``stats``, when given, gets ``flow_solves`` and, when guided, ``guide_restarts``.
    """
    curve = pb.running_wave_drag(
        vertices,
        faces,
        [float(v) for v in speeds_mps],
        cfg,
        volume_m3=volume_m3,
        vcg_m=vcg_m,
        rho=rho,
        backend=backend,
        max_iterations=max_iterations,
        close_ny=close_ny,
        close_nz=close_nz,
        guide=None if guide is None else list(guide),
        reuse_lu=reuse_lu,
    )
    if stats is not None:
        stats["flow_solves"] = int(curve.flow_solves)
        if guide is not None:
            stats["guide_restarts"] = int(curve.seconds.get("guide_restarts", 0))
    out: list[RunningWave] = []
    for row in curve.rows:
        res = row.result
        converged = bool(res.pose_converged)
        out.append(
            RunningWave(
                speed_mps=float(row.speed_mps),
                pose_converged=converged,
                pose_iterations=int(res.pose_iterations or 0),
                h_m=float(res.h_m),
                trim_rad=float(res.trim_rad),
                sinkage_m=float(res.sinkage_m if res.sinkage_m is not None else math.nan),
                # a speed whose pose did not settle is not measured: its last pose's reading is dropped
                drag=row.drag if converged else None,
            )
        )
    return out


def _wave_term_on_backend(
    V: np.ndarray,
    F: np.ndarray,
    volume: float,
    u_arr: np.ndarray,
    cfg: ps.PanelConfig,
    backend: str,
    *,
    pose_max_iterations: int,
    close: dict[str, int],
    guide: Sequence[pb.PoseGuide] | None = None,
    reuse_lu: bool = False,
) -> dict[str, Any]:
    """Wave-field readings of one hull at one load on one backend: level pose and running pose.

    Level pose: the hull at its static waterplane, every speed from one assembly. Running pose:
    ``running_wave_drag`` (with ``guide`` and ``reuse_lu``). A speed whose running pose did not
    settle is not measured: its readings are None, ``pose_converged`` says so, and no other value
    is put in its place. The record says how the running pose was found: ``guided``,
    ``reuse_lu``, ``flow_solves`` (and ``guide_restarts`` when guided).
    """
    speeds = [float(u) for u in u_arr]
    h0 = ps.static_pose(V, F, volume, 0.0)
    level_case = ps.solve_wave_field(
        ps.pose_triangles(V, F, h0, 0.0), speeds, cfg, rho=RHO_SEAWATER, backend=backend, h=h0, trim=0.0
    )
    level = ps.wave_drag(level_case, **close)
    del level_case
    stats: dict[str, Any] = {}
    running = running_wave_drag(
        V,
        F,
        speeds,
        cfg,
        volume_m3=volume,
        vcg_m=float(np.asarray(V)[:, 2].min()) + KG_M,
        rho=RHO_SEAWATER,
        backend=backend,
        max_iterations=pose_max_iterations,
        guide=guide,
        reuse_lu=reuse_lu,
        stats=stats,
        **close,
    )

    def lists(readings: Sequence[ps.WaveDrag | None]) -> dict[str, list[float | None]]:
        return {
            key: [None if d is None else float(getattr(d, key)) for d in readings] for key in WAVE_READING_KEYS
        }

    return {
        "speeds_kn": [u / ps.KN for u in speeds],
        "backend": backend,
        "guided": guide is not None,
        "reuse_lu": bool(reuse_lu) and backend != "numpy",  # the option acts on CuPy only
        **stats,
        "running": {
            **lists([r.drag for r in running]),
            "pose_converged": [bool(r.pose_converged) for r in running],
            "pose_iterations": [int(r.pose_iterations) for r in running],
            "sinkage_mm": [1000.0 * r.sinkage_m for r in running],
            "trim_deg": [math.degrees(r.trim_rad) for r in running],
        },
        "level": lists(level),
    }


def solve_panel_wave_curve(
    V: np.ndarray,
    F: np.ndarray,
    load_lb: float,
    u_arr: np.ndarray,
    *,
    grid_family: tuple[tuple[int, int, int], ...] = PANEL_WAVE_GRID_FAMILY,
    precision: str = PANEL_WAVE_PRECISION,
    linearisation: str = PANEL_WAVE_LINEARISATION,
    lowpass: float = PANEL_WAVE_LOWPASS,
    pose_max_iterations: int = PANEL_WAVE_POSE_MAX_ITERATIONS,
    quadrature: dict[str, int] | None = None,
    backend: str = "auto",
    gpu_device: int | None = None,
    detail: dict[str, Any] | None = None,
    guide: Sequence[pb.PoseGuide] | None = None,
    reuse_lu: bool = False,
) -> tuple[np.ndarray, set[str]]:
    """Wave resistance of the Tier 1 wave term at each speed, and the backends that solved it.

    The value is read from the wave field (mean of the wide momentum box, the close momentum box
    and the wave cuts, ``ps.wave_drag``) of one Dawson solve with the lateral low-pass term on,
    on the single grid of ``grid_family``, with the hull at its own free sinkage and trim at each
    speed (running pose, ``running_wave_drag``). ``detail``, when given, is filled with
    everything that was read: ``speeds_kn``, ``backend``, and for the poses ``running`` and
    ``level`` the lists ``WAVE_READING_KEYS`` (the three readings, their mean ``value_N``, half
    their range ``spread_N``, and the hull-pressure value ``pressure_N`` of the same solution),
    with ``pose_converged``, ``pose_iterations``, ``sinkage_mm`` and ``trim_deg`` for the running
    pose. Only the running ``value_N`` is returned and used; the rest is for the record.

    A speed whose running pose did not settle in ``pose_max_iterations`` flow solves is not
    measured: its value is NaN in the returned array (None in ``detail``), and no level-pose or
    unsettled value stands in for it. Whether the hull can still be scored is decided where the
    values are read (``_speed_tables_from_waves``).

    A hull the solver refuses, a measured reading that is not finite and positive and measured
    readings that disagree (PANEL_WAVE_MAX_READING_*) raise ValueError ``panel_wave_refused``.
    ``guide`` and ``reuse_lu`` go to ``running_wave_drag`` (the search passes the guide; gates
    version 18). With ``backend="auto"`` a GPU failure that is not a refusal (no room on the card, a CUDA
    error) is tried once more on the GPU, with the memory of the failed attempt given back; only a
    second failure sends the whole load to the host, where it takes about fifty times as long.
    Each failed GPU attempt is printed and recorded in ``detail`` as ``gpu_failures`` (absent when
    there was none). In a search of 2026-12-01 one such failure in about 8,100 solves, never printed
    and not repeated when the same hull was solved again, held a seed chain for 50 minutes on the host.
    """
    if len(grid_family) != 1:
        raise ValueError(
            f"the wave term is read on one grid; got {len(grid_family)} ({grid_family!r}). "
            "Gates versions 10 to 16 averaged three."
        )
    volume = load_lb * LB_TO_KG / RHO_SEAWATER
    if backend not in ("auto", "cupy", "numpy"):
        raise ValueError(f"Unknown panel wave backend: {backend!r}")
    dev_idx = 0 if gpu_device is None else int(gpu_device)
    if backend == "auto":
        order = ("cupy", "cupy", "numpy") if _cupy_usable(dev_idx) else ("numpy",)
    else:
        order = (backend,)

    nx = int(grid_family[0][0])
    cfg = wave_term_config(
        grid_family[0], precision=precision, linearisation=linearisation, lowpass=lowpass, quadrature=quadrature
    )
    close = {k: int(v) for k, v in (quadrature or {}).items() if k in ("close_ny", "close_nz")}
    used_backends: set[str] = set()
    record: dict[str, Any] | None = None
    # The failure is kept as text. The exception itself holds the frames of the failed solve, and
    # with them every array it had allocated: kept, the second attempt starts with the card as
    # full as the first one left it.
    last_gpu_exc: str | None = None
    gpu_failures: list[str] = []
    for attempt, bk in enumerate(order):
        if bk == "cupy":
            _free_cupy_pool(gpu_device)
        try:
            if bk == "cupy":
                with _cupy_device_scope(gpu_device):
                    record = _wave_term_on_backend(
                        V, F, volume, u_arr, cfg, bk, pose_max_iterations=pose_max_iterations, close=close,
                        guide=guide, reuse_lu=reuse_lu,
                    )
            else:
                with host_solve_threads(bk):
                    record = _wave_term_on_backend(
                        V, F, volume, u_arr, cfg, bk, pose_max_iterations=pose_max_iterations, close=close,
                        guide=guide, reuse_lu=reuse_lu,
                    )
            used_backends.add(bk)
            break
        except ValueError as exc:
            raise ValueError(f"panel_wave_refused (lb={int(load_lb)}, nx={nx}): {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - OOM/CUDA runtime falls back to numpy in auto mode
            if bk == "cupy":
                last_gpu_exc = f"{type(exc).__name__}: {exc}"
                gpu_failures.append(last_gpu_exc[:300])
                if attempt + 1 < len(order):
                    then = "trying the GPU again" if order[attempt + 1] == "cupy" else "solving on the host, which takes much longer"
                    print(
                        f"[rsi] wave term (lb={int(load_lb)}, nx={nx}): GPU attempt {len(gpu_failures)} failed "
                        f"({gpu_failures[-1]}); {then}",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue
            raise ValueError(f"panel_wave_refused (lb={int(load_lb)}, nx={nx}): {exc}") from exc
        finally:
            if bk == "cupy":
                _free_cupy_pool(gpu_device)
    if record is None:
        raise ValueError(f"panel_wave_failed (lb={int(load_lb)}, nx={nx}): {last_gpu_exc}")
    if gpu_failures:
        record["gpu_failures"] = gpu_failures

    run = record["running"]
    measured = np.asarray(run["pose_converged"], dtype=bool)

    def _arr(key: str) -> np.ndarray:
        return np.asarray([math.nan if v is None else float(v) for v in run[key]], dtype=float)

    vals = _arr("value_N")
    if not np.all(np.isfinite(vals[measured])) or np.any(vals[measured] <= 0.0):
        raise ValueError(f"panel_wave_refused (lb={int(load_lb)}, nx={nx}): non-finite or non-positive rw_N")
    vals[~measured] = math.nan
    three = np.asarray([_arr("wide_box_N"), _arr("close_box_N"), _arr("wave_cut_N")], dtype=float)
    spread = np.ptp(three, axis=0)
    bound = np.maximum(PANEL_WAVE_MAX_READING_ABS_FLOOR_N, PANEL_WAVE_MAX_READING_REL_SPREAD * vals)
    bad_idx = np.where(measured & ~(spread <= bound))[0]
    if len(bad_idx):
        idx = int(bad_idx[0])
        raise ValueError(
            f"panel_wave_refused (lb={int(load_lb)}): wave-field readings disagree "
            f"{spread[idx]:.4f} N > {bound[idx]:.4f} N at {u_arr[idx] / ps.KN:.2f} kn"
        )
    if detail is not None:
        detail.update(record)
    return vals, used_backends


def _speed_indices(speeds_kn: Sequence[float]) -> np.ndarray:
    """Indices in RESISTANCE_SPEEDS_KN of ``speeds_kn``, which must be some of its entries, rising."""
    want = np.asarray(speeds_kn, dtype=float)
    idx = []
    for kn in want:
        hit = np.flatnonzero(np.abs(RESISTANCE_SPEEDS_KN - kn) < 1e-9)
        if len(hit) != 1:
            raise ValueError(f"wave curve speed {kn!r} kn is not one of RESISTANCE_SPEEDS_KN")
        idx.append(int(hit[0]))
    if len(idx) < 2 or any(b <= a for a, b in zip(idx, idx[1:])):
        raise ValueError(f"wave curve speeds must be at least two rising entries of RESISTANCE_SPEEDS_KN, got {list(want)}")
    return np.asarray(idx, dtype=int)


def wave_term_not_full(metrics: CandidateMetrics) -> str | None:
    """Why a hull's wave term is not the full, unguided one; None when it is.

    The full wave term solves every speed of RESISTANCE_SPEEDS_KN with each speed's pose iteration
    started at the static pose and fresh factorisations. Verification and promotion use only that
    (gates version 18): metrics from the search (``SEARCH_WAVE_SPEEDS_KN``, pose guides) are
    computed again there. Metrics without a panel-wave record (rejected before the wave solve, or
    another wave model) have nothing to say here and give None.
    """
    for lb, rec in sorted((metrics.panel_wave_readings or {}).items()):
        if not isinstance(rec, dict):
            continue
        if rec.get("guided"):
            return f"the {lb} lb wave curve was found with the search's pose guide"
        if rec.get("reuse_lu"):
            return f"the {lb} lb wave curve was solved with reused LU factors"
        sp = rec.get("speeds_kn")
        if sp is not None and (
            len(sp) != len(RESISTANCE_SPEEDS_KN) or not np.allclose(np.asarray(sp, dtype=float), RESISTANCE_SPEEDS_KN, rtol=0.0, atol=1e-9)
        ):
            return f"the {lb} lb wave curve has the search's speeds ({float(sp[0]):.2f} to {float(sp[-1]):.2f} kn, {len(sp)} speeds)"
    return None


POSE_GUIDES_VERSION = 1


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pose_guide_key(baseline: BaselineReference, loads: Sequence[int], speeds_kn: Sequence[float]) -> dict[str, Any]:
    """Everything that decides the pose guides of a campaign (``build_pose_guides``).

    The solver files (rsi/panel_solver.py and rsi/panel_batch.py), the wave term's grid and
    settings in the baseline reference, the loads and speeds, and the baseline hull. Guides kept
    with a campaign whose key differs from this are built again (``load_or_build_pose_guides``).
    """
    pw = baseline.panel_wave
    if pw is None:
        raise ValueError("the baseline reference has no panel wave term: there is nothing to guide")
    here = Path(__file__).resolve().parent
    return {
        "version": POSE_GUIDES_VERSION,
        "panel_solver_sha256": _file_sha256(here / "panel_solver.py"),
        "panel_batch_sha256": _file_sha256(here / "panel_batch.py"),
        "grid_family": [list(g) for g in pw.grid_family],
        "precision": pw.precision,
        "linearisation": pw.linearisation,
        "lowpass": float(pw.lowpass),
        "quadrature": None if pw.quadrature is None else dict(pw.quadrature),
        "pose_max_iterations": int(pw.pose_max_iterations),
        "mesh_resolution": list(pw.mesh_resolution),
        "loads": sorted(int(lb) for lb in loads),
        "speeds_kn": [float(v) for v in speeds_kn],
        "baseline_design_hash": baseline.design_hash,
        "baseline_hull_sha256": hashlib.sha256(baseline.hull.model_dump_json().encode()).hexdigest(),
    }


@dataclass(frozen=True)
class PoseGuides:
    """The pose guides of a campaign (gates version 18): per load, one ``rsi.panel_batch.PoseGuide``
    per speed, made from the baseline hull by ``build_pose_guides``.

    ``key`` is ``pose_guide_key`` of what they were made from; ``backend`` and ``seconds`` are for
    the record.
    """

    key: dict[str, Any]
    by_load: dict[int, tuple[pb.PoseGuide, ...]]
    backend: str = ""
    seconds: float = 0.0

    def for_load(self, lb: int, speeds_kn: Sequence[float]) -> list[pb.PoseGuide]:
        """The guides of load ``lb`` at ``speeds_kn``, in that order. ValueError when one is missing."""
        guides = self.by_load.get(int(lb))
        if guides is None:
            raise ValueError(f"no pose guide for {int(lb)} lb (the guides hold {sorted(self.by_load)} lb)")
        out = []
        for kn in speeds_kn:
            u = float(kn) * ps.KN
            hit = [g for g in guides if abs(g.speed_mps - u) <= 1e-9 * max(abs(u), 1.0)]
            if len(hit) != 1:
                raise ValueError(f"no pose guide for {float(kn):.2f} kn at {int(lb)} lb")
            out.append(hit[0])
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "backend": self.backend,
            "seconds": self.seconds,
            "by_load": {str(lb): [g.to_dict() for g in gs] for lb, gs in sorted(self.by_load.items())},
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PoseGuides":
        return cls(
            key=dict(raw["key"]),
            by_load={int(lb): tuple(pb.PoseGuide.from_dict(g) for g in gs) for lb, gs in raw["by_load"].items()},
            backend=str(raw.get("backend", "")),
            seconds=float(raw.get("seconds", 0.0)),
        )


def build_pose_guides(
    baseline: BaselineReference,
    work_dir: Path,
    loads: Sequence[int],
    speeds_kn: Sequence[float],
    *,
    backend: str = "auto",
    gpu_device: int | None = None,
) -> PoseGuides:
    """Pose guides of the baseline hull at ``loads`` and ``speeds_kn`` (``rsi.panel_batch.pose_guide``).

    The baseline is meshed as every hull is (``prepare_tier0_tier1_cpu``) and solved on the wave
    term's grid and settings of the reference. For each load and speed: its converged running
    pose (unguided), and the derivative of the re-balanced pose with respect to the pose solved,
    by central differences (four more flow solves a speed), with which a like hull's iteration
    takes Newton steps. A baseline speed whose pose does not converge is an error.
    """
    pw = baseline.panel_wave
    if pw is None:
        raise ValueError("the baseline reference has no panel wave term: there is nothing to guide")
    t0 = time.monotonic()
    _, state = prepare_tier0_tier1_cpu(
        baseline.hull, Path(work_dir), baseline, defer_panel_wave=True, include_michell=False, mesh_resolution=tuple(pw.mesh_resolution)
    )
    if state is None:
        raise RuntimeError("the baseline hull did not reach the wave solve; no pose guide can be made")
    V, F, _ = state
    cfg = wave_term_config(
        pw.grid_family[0], precision=pw.precision, linearisation=pw.linearisation, lowpass=pw.lowpass, quadrature=pw.quadrature
    )
    dev_idx = 0 if gpu_device is None else int(gpu_device)
    bk = ("cupy" if _cupy_usable(dev_idx) else "numpy") if backend == "auto" else backend
    u = [float(kn) * ps.KN for kn in speeds_kn]
    by_load: dict[int, tuple[pb.PoseGuide, ...]] = {}
    scope = _cupy_device_scope(gpu_device) if bk == "cupy" else host_solve_threads(bk)
    with scope:
        for lb in sorted(int(x) for x in loads):
            by_load[lb] = tuple(
                pb.pose_guide(
                    V,
                    F,
                    u,
                    cfg,
                    volume_m3=lb * LB_TO_KG / RHO_SEAWATER,
                    vcg_m=float(np.asarray(V)[:, 2].min()) + KG_M,
                    rho=RHO_SEAWATER,
                    backend=bk,
                    max_iterations=int(pw.pose_max_iterations),
                )
            )
    if bk == "cupy":
        _free_cupy_pool(gpu_device)
    return PoseGuides(
        key=pose_guide_key(baseline, loads, speeds_kn), by_load=by_load, backend=bk, seconds=round(time.monotonic() - t0, 1)
    )


def load_or_build_pose_guides(
    path: Path,
    baseline: BaselineReference,
    work_dir: Path,
    loads: Sequence[int],
    speeds_kn: Sequence[float],
    *,
    backend: str = "auto",
    gpu_device: int | None = None,
) -> tuple[PoseGuides, str]:
    """The campaign's pose guides from ``path``, built afresh when the file is missing or its key differs.

    Returns the guides and what happened: ``"loaded"``, ``"built: no guide file"``, or
    ``"rebuilt: <keys> changed"`` (the stored guides were made from another solver, grid,
    load set, speed set or baseline hull). A file that cannot be read is rebuilt too. The file is
    written whole (temporary file and rename), so campaigns that share it read either the old
    guides or the new ones.
    """
    path = Path(path)
    want = pose_guide_key(baseline, loads, speeds_kn)
    status = "built: no guide file"
    if path.is_file():
        try:
            stored = PoseGuides.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except Exception as exc:  # noqa: BLE001 - an unreadable file is replaced
            status = f"rebuilt: the guide file could not be read ({type(exc).__name__}: {exc})"
        else:
            changed = sorted(k for k in set(want) | set(stored.key) if want.get(k) != stored.key.get(k))
            if not changed:
                return stored, "loaded"
            status = f"rebuilt: {', '.join(changed)} changed"
    guides = build_pose_guides(baseline, work_dir, loads, speeds_kn, backend=backend, gpu_device=gpu_device)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")  # several campaigns may share one file
    tmp.write_text(json.dumps(guides.to_dict(), indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return guides, status


def wave_model_name(pw: PanelWaveReference) -> str:
    """Name of the wave term in a hull's metrics, for example ``panel_dawson_wave_field_running_wf60``."""
    return f"panel_{pw.linearisation}_{pw.reading}_{pw.pose}_{pw.grid_name}"


def _speed_tables_from_waves(
    rf_arr: np.ndarray,
    rw_arr: np.ndarray,
    u_arr: np.ndarray,
    lb: int,
    speeds_kn: np.ndarray = RESISTANCE_SPEEDS_KN,
) -> tuple[dict[int, float], dict[int, float]]:
    """Speed at each power of POWER_LEVELS_W from friction and wave drag at ``speeds_kn``.

    ``rf_arr``, ``rw_arr`` and ``u_arr`` (the same speeds in m/s) are given at each of
    ``speeds_kn``: RESISTANCE_SPEEDS_KN, or the search's SEARCH_WAVE_SPEEDS_KN.

    A NaN in ``rw_arr`` is a speed that was not measured (its running pose did not settle). The
    speed at a power is interpolated between the two speeds whose power brackets it. If a speed
    that this interpolation reads is not measured, the hull cannot be scored: ValueError naming
    the speed and the power. A speed that no power level reads may be missing; the curve must
    still rise through every measured speed.

    A power outside the curve, below the power of its slowest measured speed or above that of its
    fastest, is not measured either (gates version 18): ValueError naming the load, the power and
    the speed it lies beyond. Nothing is extrapolated. (Up to gates version 17 ``np.interp`` would
    have returned the end speed of the curve there, silently; on the 3.5 to 7.75 kn curve of those
    versions no hull came near either end.)
    """
    speeds_kn = np.asarray(speeds_kn, dtype=float)
    rw = np.asarray(rw_arr, dtype=float)
    if not (len(speeds_kn) == len(rw) == len(rf_arr) == len(u_arr)):
        raise ValueError(
            f"speed tables at {lb} lb: {len(speeds_kn)} speeds but {len(rf_arr)} friction, {len(rw)} wave "
            f"and {len(u_arr)} speed values"
        )
    ok = np.isfinite(rw)
    idx = np.flatnonzero(ok)
    if len(idx) < 2:
        raise ValueError(f"wave drag was measured at fewer than two speeds at {lb} lb")
    pwr_w = (np.asarray(rf_arr, dtype=float) + rw) * u_arr
    if not np.all(np.diff(pwr_w[idx]) > 0.0):
        raise ValueError(f"Total resistance power curve is not strictly increasing at {lb} lb")
    for p in POWER_LEVELS_W:
        j = int(np.searchsorted(pwr_w[idx], p))
        # Every speed between the measured speed below this power and the one above it would
        # be read first if it had been measured.
        lo = int(idx[j - 1]) + 1 if j > 0 else 0
        hi = int(idx[j]) if j < len(idx) else len(rw)
        missing = [k for k in range(lo, hi) if not ok[k]]
        if missing:
            raise ValueError(
                f"wave drag not measured at {speeds_kn[missing[0]]:.2f} kn at {lb} lb (the running "
                f"pose did not settle), and the speed at {int(p)} W is read from it"
            )
        if p < pwr_w[idx[0]] or p > pwr_w[idx[-1]]:
            side, end = ("below", idx[0]) if p < pwr_w[idx[0]] else ("above", idx[-1])
            raise ValueError(
                f"speed not measured at {lb} lb: the speed at {int(p)} W lies {side} {speeds_kn[end]:.2f} kn, "
                f"the {'slowest' if side == 'below' else 'fastest'} speed of the wave curve "
                f"({speeds_kn[idx[0]]:.2f} to {speeds_kn[idx[-1]]:.2f} kn, {pwr_w[idx[0]]:.1f} to "
                f"{pwr_w[idx[-1]]:.1f} W); it is not extrapolated"
            )
    exact_tbl = {
        int(p): float(np.interp(p, pwr_w[idx], speeds_kn[idx]))
        for p in POWER_LEVELS_W
    }
    return {int(p): round(val, 2) for p, val in exact_tbl.items()}, exact_tbl


def prepare_tier0_tier1_cpu(
    hull: Hull,
    work_dir: Path,
    baseline: BaselineReference,
    *,
    skip_resistance: bool = False,
    mesh_resolution: tuple[int, int] = (441, 129),
    fast_tier0: bool = False,
    defer_panel_wave: bool = False,
    panel_backend: str = "auto",
    gpu_device: int | None = None,
    gate_relaxation: Any | None = None,
    stop_early: bool = False,
    include_michell: bool = True,
    skip_tier0_hydro_gz: bool = False,
    panel_other_loads: str = "solve",
    wave_speeds_kn: Sequence[float] | None = None,
    pose_guides: "PoseGuides | None" = None,
    reuse_lu: bool = False,
) -> tuple[CandidateMetrics, tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]] | None]:
    """Run CPU Tier 0/1 geometry, hydrostatics, stability, friction, and Michell evaluation.

    When ``defer_panel_wave=True`` and ``baseline.panel_wave`` is active, returns
    ``(partial_metrics, (V, F, rf_by_load))`` so a single parent process can finish the
    panel-solver solves on GPU without creating multiple CUDA contexts.

    ``panel_other_loads``, ``wave_speeds_kn``, ``pose_guides`` and ``reuse_lu`` are passed to
    complete_deferred_panel_wave when the panel solve runs here (``defer_panel_wave=False``);
    see there.
    """
    base_floors = getattr(baseline, "floors", None) if baseline is not None else None
    base_225 = baseline.loads.get(225) if baseline is not None else None
    active_seat_lcg_m = (
        float(base_225.lcg_m)
        if base_225 is not None and base_225.lcg_m is not None
        else None
    )
    fixed_catch_lcg_m = (
        float(base_floors.lcg_225_m)
        if base_floors is not None
        else active_seat_lcg_m
    )
    t0 = time.monotonic()
    t_mesh = 0.0
    t_geom = 0.0
    t_hydro = 0.0
    t_gz = 0.0
    t_fric = 0.0
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    hull_path = work / "candidate.hull.json"
    hull_path.write_text(hull.model_dump_json(indent=2) + "\n")
    d_hash = hull.design_hash()

    def _fail(msg: str, *, rejected_stage: str | None = None, **partial: Any) -> tuple[CandidateMetrics, None]:
        tot = time.monotonic() - t0
        return (
            CandidateMetrics(
                valid=False,
                error=msg,
                design_hash=d_hash,
                hull_json_path=str(hull_path),
                mesh_resolution=mesh_resolution,
                elapsed_s=round(tot, 3),
                skip_resistance=skip_resistance,
                rejected_stage=rejected_stage,
                stage_seconds=_make_stage_seconds(
                    mesh=t_mesh,
                    geometric_gates=t_geom,
                    hydrostatics=t_hydro,
                    gz=t_gz,
                    friction=t_fric,
                    panel_solve=0.0,
                    total=tot,
                ),
                **partial,
            ),
            None,
        )

    def _eval_tier0_fields() -> tuple[dict[str, Any] | None, CandidateMetrics | None]:
        nonlocal t_geom
        t_f0 = time.monotonic()
        try:
            fm = evaluate_form_metrics(
                hull,
                catch_zone_forward_m=(0.8, 1.2),
                foot_box_width_m=0.28,
                foot_box_height_m=0.25,
            )
        except Exception as exc:  # noqa: BLE001
            t_geom += time.monotonic() - t_f0
            return None, _fail(f"evaluate_form_metrics exception: {exc}", rejected_stage="geometric_gates")[0]
        if fm.class_length_beam_ratio is None or fm.waterline_hollow_max_deg is None:
            t_geom += time.monotonic() - t_f0
            return None, _fail("evaluate_form_metrics returned incomplete waterline metrics", rejected_stage="geometric_gates")[0]
        fields = _extract_tier0_form_fields(fm)
        if fast_tier0:
            wl_fast_lim = 0.025 + _gate_relax_delta(gate_relaxation, "kayakgen_waterline_hollow")
            if not stop_early and float(fm.waterline_hollow_max_deg) >= wl_fast_lim:
                t_geom += time.monotonic() - t_f0
                return None, _fail(
                    f"fast_tier0 waterline_hollow_max_deg={float(fm.waterline_hollow_max_deg):.4f} >= {wl_fast_lim:.4f}",
                    rejected_stage="geometric_gates",
                    waterline_hollow_max_deg=float(fm.waterline_hollow_max_deg),
                )[0]
            t_geom += time.monotonic() - t_f0
            return fields, None
        if skip_tier0_hydro_gz:
            t_geom += time.monotonic() - t_f0
            return fields, None

        lc_225 = _make_load_case_225()
        try:
            st = solve_target_draft(hull, lc_225)
        except Exception as exc:  # noqa: BLE001
            t_geom += time.monotonic() - t_f0
            return None, _fail(f"solve_target_draft exception: {exc}")[0]
        if st.status != "converged" or st.sinkage_m is None:
            t_geom += time.monotonic() - t_f0
            return None, _fail(f"solve_target_draft not converged: status={st.status}, warnings={st.warnings}")[0]
        pose = OperatingPose(sinkage_m=float(st.sinkage_m), trim_angle_deg=float(st.trim_angle_deg or 0.0))
        try:
            kg_hydro = evaluate_hydrostatics(hull, pose=pose, density_kg_m3=lc_225.seawater_density_kg_m3)
        except Exception as exc:  # noqa: BLE001
            t_geom += time.monotonic() - t_f0
            return None, _fail(f"evaluate_hydrostatics exception: {exc}")[0]
        if kg_hydro.GM0_m is None or "operating_pose_dry" in kg_hydro.notes or "operating_pose_fully_submerged" in kg_hydro.notes:
            t_geom += time.monotonic() - t_f0
            return None, _fail(f"invalid kayakgen hydrostatics at pose: GM0={kg_hydro.GM0_m}, notes={kg_hydro.notes}")[0]
        kg_rt: dict[str, float] | None = None
        if not skip_resistance:
            try:
                curve = resistance_curve(hull, V_knots=KAYAKGEN_RES_SPEEDS_KN, n_stations=400, n_depths=20, n_theta=30, pose=pose)
                rt_arr = np.asarray(curve.Rt_N, dtype=float)
                if not np.all(np.isfinite(rt_arr)):
                    t_geom += time.monotonic() - t_f0
                    return None, _fail("non-finite kayakgen resistance_curve output")[0]
                kg_rt = {f"{float(v):.1f}": float(r) for v, r in zip(curve.V_knots, rt_arr)}
            except Exception as exc:  # noqa: BLE001
                t_geom += time.monotonic() - t_f0
                return None, _fail(f"resistance_curve exception: {exc}")[0]
        try:
            gz_block = build_high_angle_gz_block(hull, lc_225, heel_grid_deg=(10.0, 20.0, 30.0))
        except Exception as exc:  # noqa: BLE001
            t_geom += time.monotonic() - t_f0
            return None, _fail(f"build_high_angle_gz_block exception: {exc}")[0]
        if gz_block.get("available") is not True or gz_block.get("summary") is None:
            t_geom += time.monotonic() - t_f0
            return None, _fail(f"high_angle_gz unavailable: {gz_block.get('unavailable_reason')}")[0]
        kg_gz_mm = {str(int(round(float(pt["heel_deg"])))): float(pt["gz_m"]) * 1000.0 for pt in gz_block["heel_points"]}
        t_geom += time.monotonic() - t_f0
        fields.update({
            "kg_equilibrium_draft_m": (None if st.equilibrium_draft_m is None else float(st.equilibrium_draft_m)),
            "kg_sinkage_m": float(st.sinkage_m),
            "kg_wetted_surface_m2": float(kg_hydro.wetted_surface_m2),
            "kg_gm0_m": float(kg_hydro.GM0_m),
            "kg_lcb_frac": float(kg_hydro.LCB_frac),
            "kg_rt_N": kg_rt,
            "kg_high_angle_gz_mm": kg_gz_mm,
        })
        return fields, None

    tier0_fields: dict[str, Any] = {}
    if not stop_early:
        res_t0, fail_m = _eval_tier0_fields()
        if fail_m is not None:
            return fail_m, None
        assert res_t0 is not None
        tier0_fields = res_t0

    # Tier 1: SculptedKayakSurface finished closed outer shell
    _ensure_cad_on_path()
    from build_specs_and_ga import _station_beams_ge_10cm
    from check_fairing_controls import catch_widths as controls_catch_widths
    from check_fairing_controls import immersed as controls_immersed
    from deck_geometry import SculptedKayakSurface
    from hydro import G, KN, NU_SEAWATER, float_at, half_breadth_grid, ittc57
    from inspect_fairness import cut_line, entry_readings, section_curve, turns

    t_m0 = time.monotonic()
    try:
        surf = SculptedKayakSurface(
            hull_path, n_stations=mesh_resolution[0], n_hull_half=mesh_resolution[1]
        )
        hull_shell = surf.build_hull_shell()
        deck_shell = surf.build_deck_shell(cut_openings=False)
        closed = trimesh.util.concatenate((hull_shell, deck_shell))
        closed.merge_vertices(merge_tex=True, merge_norm=True)
    except Exception as exc:  # noqa: BLE001
        t_mesh += time.monotonic() - t_m0
        return _fail(f"SculptedKayakSurface build exception: {exc}", rejected_stage="mesh", **tier0_fields)

    is_wt = bool(closed.is_watertight)
    is_vol = bool(closed.is_volume)
    n_faces = int(len(closed.faces))
    if not is_wt or not is_vol or n_faces == 0:
        t_mesh += time.monotonic() - t_m0
        return _fail(
            f"Closed shell invalid: is_watertight={is_wt}, is_volume={is_vol}, faces={n_faces}",
            rejected_stage="mesh",
            is_watertight=is_wt,
            is_volume=is_vol,
            n_faces=n_faces,
            **tier0_fields,
        )

    outer_sha = hashlib.sha256(closed.export(file_type="stl")).hexdigest()
    V = np.asarray(closed.vertices, dtype=float)
    F = np.asarray(closed.faces, dtype=int)
    z_min_m = float(closed.bounds[0, 2])
    l_oa_m = float(np.ptp(V[:, 0]))
    b_oa_cm = float(np.ptp(V[:, 1]) * 100.0)
    shell_area_m2 = round(float(closed.area), 6)
    t_mesh += time.monotonic() - t_m0

    t_g0 = time.monotonic()
    r4 = trimesh.intersections.mesh_plane(
        closed, [0.0, 0.0, 1.0], [0.0, 0.0, z_min_m + 0.1016]
    ).reshape(-1, 3)
    if len(r4) < 4:
        t_geom += time.monotonic() - t_g0
        return _fail(
            "4-inch waterline slice returned insufficient points",
            rejected_stage="geometric_gates",
            is_watertight=is_wt,
            is_volume=is_vol,
            n_faces=n_faces,
            outer_stl_sha256=outer_sha,
            z_min_m=z_min_m,
            **tier0_fields,
        )
    l4_m = float(np.ptp(r4[:, 0]))
    b4_m = float(np.ptp(r4[:, 1]))
    if b4_m <= 1e-6 or not (math.isfinite(l4_m) and math.isfinite(b4_m)):
        t_geom += time.monotonic() - t_g0
        return _fail("Degenerate 4-inch waterline dimensions", rejected_stage="geometric_gates", **tier0_fields)

    sr_4in_exact = l4_m / b4_m
    sr_4in = round(sr_4in_exact, 2)
    usca_4in_pct_exact = 100.0 * b4_m / l_oa_m
    usca_4in_pct = round(usca_4in_pct_exact, 2)

    has_sf = hull.distribution_v2 is not None and hull.distribution_v2.surface_fairing is not None
    try:
        (
            fwd_wl_max_turn_deg,
            entry_zone_max_turn_deg,
            buttock_0075_peak_deg,
            forebody_max_keel_groove_mm,
            forebody_min_k,
            forebody_max_abs_dk_ds,
            entry_hollow_depth_mm,
            entry_pinch_max_deg,
            entry_hollow_height_m,
            entry_hollow_aft_m,
        ) = _evaluate_mesh_fairness(
            closed, surf.L, z_min_m, cut_line, turns, section_curve, entry_readings
        )
    except Exception as exc:  # noqa: BLE001
        t_geom += time.monotonic() - t_g0
        return _fail(f"Mesh fairness evaluation failed: {exc}", rejected_stage="geometric_gates", **tier0_fields)
    t_geom += time.monotonic() - t_g0

    loads_eval: dict[int, LoadEvalMetrics] = {}
    catch_widths_mm: tuple[float, ...] | None = None
    catch_widths_own_lcg_mm: tuple[float, ...] | None = None
    catch_beams_225_cm: dict[str, float] | None = None
    transition_dB: tuple[float, ...] | None = None
    kn_225: dict[int, float] | None = None
    kn_225_exact: dict[int, float] | None = None
    kn_265: dict[int, float] | None = None
    kn_265_exact: dict[int, float] | None = None
    kn_230: dict[int, float] | None = None
    kn_230_exact: dict[int, float] | None = None
    friction_ratio: dict[int, tuple[float, ...]] = {}
    friction_formula: dict[int, tuple[float, ...]] = {}
    friction_change: dict[int, tuple[float, ...]] = {}
    friction_debit: dict[int, tuple[float, ...]] = {}
    rf_by_load: dict[int, np.ndarray] = {}
    michell_rw_225_N: tuple[float, ...] | None = None
    michell_kn_225: dict[int, float] | None = None
    michell_kn_225_exact: dict[int, float] | None = None
    wave_model: str | None = None
    wave_backend: str | None = None
    panel_rw_225_N: tuple[float, ...] | None = None
    aft_coaming_above_225wl_cm: float | None = None
    rear_deck_above_225wl_cm: float | None = None

    def _build_metrics(*, rejected_stage: str | None = None) -> CandidateMetrics:
        tot = time.monotonic() - t0
        return CandidateMetrics(
            valid=True,
            error=None,
            design_hash=d_hash,
            hull_json_path=str(hull_path),
            mesh_resolution=mesh_resolution,
            elapsed_s=round(tot, 3),
            skip_resistance=skip_resistance,
            is_watertight=is_wt,
            is_volume=is_vol,
            n_faces=n_faces,
            outer_stl_sha256=outer_sha,
            z_min_m=z_min_m,
            l_oa_m=l_oa_m,
            b_oa_cm=b_oa_cm,
            l4_m=l4_m,
            b4_m=b4_m,
            sr_4in_exact=sr_4in_exact,
            sr_4in=sr_4in,
            usca_4in_pct_exact=usca_4in_pct_exact,
            usca_4in_pct=usca_4in_pct,
            catch_widths_mm=catch_widths_mm,
            catch_widths_own_lcg_mm=catch_widths_own_lcg_mm,
            catch_beams_225_cm=catch_beams_225_cm,
            transition_dB_per_20cm=transition_dB,
            has_surface_fairing=has_sf,
            fwd_wl_max_turn_deg=fwd_wl_max_turn_deg,
            entry_zone_max_turn_deg=entry_zone_max_turn_deg,
            entry_hollow_depth_mm=entry_hollow_depth_mm,
            entry_pinch_max_deg=entry_pinch_max_deg,
            entry_hollow_height_m=entry_hollow_height_m,
            entry_hollow_aft_m=entry_hollow_aft_m,
            buttock_0075_peak_deg=buttock_0075_peak_deg,
            forebody_max_keel_groove_mm=forebody_max_keel_groove_mm,
            forebody_min_k=forebody_min_k,
            forebody_max_abs_dk_ds=forebody_max_abs_dk_ds,
            loads=dict(loads_eval) if loads_eval else None,
            kn_225=kn_225,
            kn_225_exact=kn_225_exact,
            kn_265=kn_265,
            kn_265_exact=kn_265_exact,
            kn_230=kn_230,
            kn_230_exact=kn_230_exact,
            friction_ratio=dict(friction_ratio) or None,
            friction_formula_N=dict(friction_formula) or None,
            friction_change_N=dict(friction_change) or None,
            friction_debit_N=dict(friction_debit) or None,
            wave_model=wave_model,
            wave_backend=wave_backend,
            panel_rw_225_N=panel_rw_225_N,
            michell_rw_225_N=michell_rw_225_N,
            michell_kn_225=michell_kn_225,
            michell_kn_225_exact=michell_kn_225_exact,
            shell_area_m2=shell_area_m2,
            aft_coaming_above_225wl_cm=aft_coaming_above_225wl_cm,
            rear_deck_above_225wl_cm=rear_deck_above_225wl_cm,
            rejected_stage=rejected_stage,
            stage_seconds=_make_stage_seconds(
                mesh=t_mesh,
                geometric_gates=t_geom,
                hydrostatics=t_hydro,
                gz=t_gz,
                friction=t_fric,
                panel_solve=0.0,
                total=tot,
            ),
            **tier0_fields,
        )

    def _stage_failed(stage_name: str) -> CandidateMetrics | None:
        from rsi.gates import evaluate_gates

        cand_part = _build_metrics(rejected_stage=None)
        rep = evaluate_gates(
            cand_part,
            baseline,
            gate_relaxation=gate_relaxation,
            stage_scope=stage_name,
        )
        if not rep.passed:
            return _build_metrics(rejected_stage=stage_name)
        return None

    if stop_early:
        if (early_m := _stage_failed("geometric_gates")) is not None:
            return early_m, None
        res_t0, fail_m = _eval_tier0_fields()
        if fail_m is not None:
            return fail_m, None
        assert res_t0 is not None
        tier0_fields = res_t0
        if (early_m := _stage_failed("geometric_gates")) is not None:
            return early_m, None

    def _michell_and_rf(
        r_up: dict[str, Any], lb: int, *, compute_michell: bool
    ) -> tuple[np.ndarray, np.ndarray | None]:
        lwl_m = float(np.ptp(r_up["wl_x"]))
        u_arr = RESISTANCE_SPEEDS_KN * KN
        rf_arr = np.array(
            [ittc57(float(u), lwl_m, r_up["wet"], RHO_SEAWATER, NU_SEAWATER)[0] for u in u_arr],
            dtype=float,
        )
        x_fwd = float(min(r_up["wl_x"]))
        ratio = np.array(
            [local_friction_ratio(r_up["tris"], float(u), NU_SEAWATER, x_fwd, lwl_m) for u in u_arr]
        )
        friction_ratio[lb] = tuple(float(x) for x in ratio)
        if baseline.friction_ratio is not None:
            base_ratio = baseline.friction_ratio.get(lb)
            if base_ratio is None:
                raise ValueError(f"baseline friction reference has no {lb} lb load")
            speeds = baseline.friction_speeds_kn
            if speeds is None or not np.array_equal(np.asarray(speeds), RESISTANCE_SPEEDS_KN):
                raise ValueError("baseline friction reference is not on RESISTANCE_SPEEDS_KN")
            rf_arr = rf_arr * ratio / np.asarray(base_ratio, dtype=float)
            friction_formula[lb] = tuple(float(x) for x in rf_arr)
            # No credit, full debit: see charged_friction for the rule and its reason. From here
            # on rf_arr is what every speed table of this hull is charged.
            base_friction = (baseline.friction_N or {}).get(lb)
            if base_friction is None:
                raise ValueError(f"baseline friction reference has no friction in newtons at {lb} lb")
            base_n = np.asarray(base_friction, dtype=float)
            charged = charged_friction(rf_arr, base_n)
            friction_change[lb] = tuple(float(x) for x in rf_arr - base_n)
            friction_debit[lb] = tuple(float(x) for x in charged - base_n)
            rf_arr = charged
        else:
            friction_formula[lb] = tuple(float(x) for x in rf_arr)
        if not compute_michell:
            return rf_arr, None
        xs, zs, Y = half_breadth_grid(r_up["tris"], 401, 81)
        rw_mic = _michell_fast_curve(xs, zs, Y, u_arr, RHO_SEAWATER, g=G, ntheta=4000)
        return rf_arr, rw_mic

    def _eval_upright_load(lb: int) -> tuple[dict[str, Any], float, float, LoadEvalMetrics]:
        mass_kg = lb * LB_TO_KG
        volume = mass_kg / RHO_SEAWATER
        r_up = float_at(
            V, F, mass_kg, RHO_SEAWATER, np.array([0.0, 0.0, z_min_m + KG_M]), free_trim=False
        )
        lcg = float(r_up["B"][0])
        t_m = float(-r_up["zmin"])
        upright_height = float(r_up["h"])
        bwl_m = float(np.ptp(r_up["wl_y"]))
        gm_m = float(r_up["B"][2] - r_up["zmin"] + r_up["IT"] / r_up["vol"] - KG_M)
        ld_m = LoadEvalMetrics(
            load_lb=lb,
            t_cm=round(t_m * 100.0, 2),
            draft_mm=t_m * 1000.0,
            bwl_cm=round(bwl_m * 100.0, 2),
            wet_m2=round(float(r_up["wet"]), 3),
            gm_cm=gm_m * 100.0,
            gz_mm=None,
            lcg_m=lcg,
        )
        return r_up, volume, upright_height, ld_m

    def _record_225_catch_transition(upright_height: float, lcg: float) -> None:
        nonlocal catch_widths_mm, catch_widths_own_lcg_mm, catch_beams_225_cm, transition_dB
        nonlocal aft_coaming_above_225wl_cm, rear_deck_above_225wl_cm
        catch_ref_x = fixed_catch_lcg_m if fixed_catch_lcg_m is not None else lcg
        seat_ref_x = active_seat_lcg_m if active_seat_lcg_m is not None else catch_ref_x
        catch_widths_mm = tuple(
            float(x) for x in controls_catch_widths(closed, catch_ref_x, upright_height)
        )
        catch_widths_own_lcg_mm = tuple(
            float(x) for x in controls_catch_widths(closed, seat_ref_x, upright_height)
        )
        catch_beams_225_cm = _station_beams_ge_10cm(
            V, F, seat_ref_x, upright_height, -1, CATCH_OFFSETS_M
        )
        grid_b = _station_beams_ge_10cm(
            V, F, seat_ref_x, upright_height, -1, TRANSITION_OFFSETS_M
        )
        vals = [grid_b[f"{o:+.1f}"] for o in TRANSITION_OFFSETS_M]
        transition_dB = tuple(round(vals[i + 1] - vals[i], 1) for i in range(len(vals) - 1))
        aft_coaming_above_225wl_cm = round(
            (float(surf.sculpted_deck_z(np.array([0.38]), np.array([0.0]))[0]) + 0.0185 - upright_height) * 100.0,
            3,
        )
        rear_deck_above_225wl_cm = round(
            (float(surf.base_deck_z(np.array([0.68]), np.array([0.0]))[0]) - upright_height) * 100.0,
            3,
        )

    try:
        r_up_by_load: dict[int, dict[str, Any]] = {}
        vol_by_load: dict[int, float] = {}
        height_by_load: dict[int, float] = {}

        def _eval_one_hydro(lb: int) -> None:
            nonlocal t_hydro
            t_h0 = time.monotonic()
            r_up, volume, upright_height, ld_m = _eval_upright_load(lb)
            loads_eval[lb] = ld_m
            r_up_by_load[lb] = r_up
            vol_by_load[lb] = volume
            height_by_load[lb] = upright_height
            if lb == 225:
                _record_225_catch_transition(upright_height, ld_m.lcg_m)
            t_hydro += time.monotonic() - t_h0

        def _eval_one_gz(lb: int) -> None:
            nonlocal t_gz
            t_z0 = time.monotonic()
            ld_prev = loads_eval[lb]
            gz_mm = _solve_free_trim_gz_mm(
                closed, controls_immersed, vol_by_load[lb], height_by_load[lb], ld_prev.lcg_m, z_min_m
            )
            loads_eval[lb] = replace(ld_prev, gz_mm=gz_mm)
            t_gz += time.monotonic() - t_z0

        _eval_one_hydro(225)
        if stop_early and (early_m := _stage_failed("hydrostatics")) is not None:
            return early_m, None

        _eval_one_gz(225)
        if stop_early and (early_m := _stage_failed("gz")) is not None:
            return early_m, None

        for lb in LOADS_LB:
            if lb == 225:
                continue
            _eval_one_hydro(lb)
            _eval_one_gz(lb)

        if not skip_resistance:
            t_fr0 = time.monotonic()
            u_arr = RESISTANCE_SPEEDS_KN * KN
            for lb in SPEED_LOADS_LB:
                need_mic = (baseline.panel_wave is None) or (include_michell and lb == 225)
                rf_arr, rw_mic = _michell_and_rf(r_up_by_load[lb], lb, compute_michell=need_mic)
                rf_by_load[lb] = rf_arr
                if lb == 225 and rw_mic is not None:
                    michell_rw_225_N = tuple(float(x) for x in rw_mic)
                    michell_kn_225, michell_kn_225_exact = _speed_tables_from_waves(rf_arr, rw_mic, u_arr, lb)
                if baseline.panel_wave is None and rw_mic is not None:
                    kn_tbl, kn_ex = _speed_tables_from_waves(rf_arr, rw_mic, u_arr, lb)
                    if lb == 225:
                        kn_225, kn_225_exact = kn_tbl, kn_ex
                    elif lb == 265:
                        kn_265, kn_265_exact = kn_tbl, kn_ex
                    elif lb == 230:
                        kn_230, kn_230_exact = kn_tbl, kn_ex
            t_fric += time.monotonic() - t_fr0
    except Exception as exc:  # noqa: BLE001
        return _fail(f"Hydrostatics / stability / resistance failed: {exc}", **tier0_fields)

    if not skip_resistance and baseline.panel_wave is None:
        wave_model = "michell"
        wave_backend = "michell_analytical"
    elif not skip_resistance:
        wave_model = wave_model_name(baseline.panel_wave)

    partial = _build_metrics(rejected_stage=None)
    if skip_resistance or baseline.panel_wave is None:
        return partial, None
    state = (V, F, rf_by_load)
    if defer_panel_wave:
        return partial, state
    return complete_deferred_panel_wave(
        partial,
        V,
        F,
        rf_by_load,
        baseline,
        panel_backend=panel_backend,
        gpu_device=gpu_device,
        other_loads=panel_other_loads,
        gate_relaxation=gate_relaxation,
        wave_speeds_kn=wave_speeds_kn,
        pose_guides=pose_guides,
        reuse_lu=reuse_lu,
    ), None


def complete_deferred_panel_wave(
    metrics: CandidateMetrics,
    V: np.ndarray,
    F: np.ndarray,
    rf_by_load: dict[int, np.ndarray],
    baseline: BaselineReference,
    *,
    panel_backend: str = "auto",
    gpu_device: int | None = None,
    other_loads: str = "solve",
    gate_relaxation: Any | None = None,
    wave_speeds_kn: Sequence[float] | None = None,
    pose_guides: "PoseGuides | None" = None,
    reuse_lu: bool = False,
) -> CandidateMetrics:
    """Finish panel-solver wave drag and speed tables on a CPU-prepared candidate.

    Wave curve (gates version 18). By default every speed of the reference
    (RESISTANCE_SPEEDS_KN) is solved and each speed's pose iteration starts at the static pose:
    the full, unguided wave term, which the baseline reference, verification and promotion use.
    The search passes ``wave_speeds_kn=SEARCH_WAVE_SPEEDS_KN`` (a subset of RESISTANCE_SPEEDS_KN;
    the friction curve is read at the same speeds) and ``pose_guides`` (``build_pose_guides``),
    which start and step each speed's pose iteration from the baseline's (a load they do not hold
    is solved unguided); ``reuse_lu`` is the
    solver's option of that name. The record of each load (``panel_wave_readings``) says which
    was used (``speeds_kn``, ``guided``, ``reuse_lu``), and ``wave_term_not_full`` reads it.

    ``other_loads`` says what happens to the loads of SPEED_LOADS_LB that no gate reads (those
    not in rsi.gates.GATED_LOADS_LB: 230 and 265 lb). Only candidate evaluation in
    rsi.loop.run_campaign passes anything but the default.

    "solve" (default): every load is solved.

    "if_gates_pass": the gated loads are solved first and the Tier 0/1 gates are evaluated on
    that result, under ``gate_relaxation``. Only a hull that passes them has its other loads
    solved, in the same order as by default, so a hull that passes the gates gets the result
    "solve" gives it, including the invalid result when the solver refuses one of the other loads.

    "skip": only the gated loads are solved, for every hull. A hull that the solver would refuse
    at another load is not found here.

    A hull whose other loads were not solved is returned valid, with those loads' tables left
    None and the loads named in ``panel_loads_skipped``.
    """
    if other_loads not in OTHER_LOADS_MODES:
        raise ValueError(f"other_loads must be one of {', '.join(OTHER_LOADS_MODES)}, got {other_loads!r}")
    if not metrics.valid or metrics.skip_resistance or baseline.panel_wave is None:
        return metrics
    pw_ref = baseline.panel_wave
    if wave_speeds_kn is None:
        sel = np.arange(len(RESISTANCE_SPEEDS_KN))
    else:
        sel = _speed_indices(wave_speeds_kn)
    curve_kn = RESISTANCE_SPEEDS_KN[sel]
    t0 = time.monotonic()
    solve_s = 0.0

    def _updated_stages(new_total: float) -> dict[str, float]:
        base_stages = dict(metrics.stage_seconds or _make_stage_seconds())
        base_stages["panel_solve"] = round(float(solve_s), 4)
        base_stages["total"] = round(float(new_total), 4)
        return _make_stage_seconds(**base_stages)

    used_backends: set[str] = set()
    tables: dict[int, tuple[dict[int, float], dict[int, float]]] = {}
    panel_rw_225: tuple[float, ...] | None = None
    readings: dict[int, dict[str, Any]] = {}

    def _solve_loads(loads: Sequence[int]) -> CandidateMetrics | None:
        """Solve ``loads`` in order. Returns the invalid metrics when one of them fails."""
        nonlocal panel_rw_225, solve_s
        t_s0 = time.monotonic()
        try:
            if not np.array_equal(np.asarray(pw_ref.speeds_kn, dtype=float), RESISTANCE_SPEEDS_KN):
                raise ValueError("baseline panel wave reference is not on RESISTANCE_SPEEDS_KN")
            u_arr = curve_kn * ps.KN
            for lb in loads:
                rf_full = rf_by_load.get(lb)
                if rf_full is None:
                    raise ValueError(f"missing local-friction curve for {lb} lb")
                rf_arr = np.asarray(rf_full, dtype=float)[sel]
                # A load the guides do not hold is solved unguided: a campaign that searches the
                # gated load alone has guides for it alone, and still solves every load of the seed.
                guide = (
                    pose_guides.for_load(lb, curve_kn) if pose_guides is not None and lb in pose_guides.by_load else None
                )
                if (pw_ref.reading, pw_ref.pose) != (PANEL_WAVE_READING, PANEL_WAVE_POSE):
                    raise ValueError(
                        f"baseline panel wave reference asks for reading {pw_ref.reading!r} in pose "
                        f"{pw_ref.pose!r}; this evaluator reads {PANEL_WAVE_READING!r} in pose {PANEL_WAVE_POSE!r}"
                    )
                detail: dict[str, Any] = {}
                rw_panel, bk = solve_panel_wave_curve(
                    V,
                    F,
                    float(lb),
                    u_arr,
                    grid_family=pw_ref.grid_family,
                    precision=pw_ref.precision,
                    linearisation=pw_ref.linearisation,
                    lowpass=pw_ref.lowpass,
                    pose_max_iterations=pw_ref.pose_max_iterations,
                    quadrature=pw_ref.quadrature,
                    backend=panel_backend,
                    gpu_device=gpu_device,
                    detail=detail,
                    guide=guide,
                    reuse_lu=reuse_lu,
                )
                used_backends.update(bk)
                if detail:
                    readings[lb] = detail
                tables[lb] = _speed_tables_from_waves(rf_arr, rw_panel, u_arr, lb, curve_kn)
                if lb == 225:
                    panel_rw_225 = tuple(float(x) if math.isfinite(x) else None for x in rw_panel)
        except Exception as exc:  # noqa: BLE001
            solve_s += time.monotonic() - t_s0
            new_total = metrics.elapsed_s + (time.monotonic() - t0)
            return replace(
                metrics,
                valid=False,
                error=f"Hydrostatics / stability / resistance failed: {exc}",
                kn_225=None,
                kn_225_exact=None,
                kn_265=None,
                kn_265_exact=None,
                kn_230=None,
                kn_230_exact=None,
                panel_rw_225_N=None,
                panel_wave_readings=None,
                elapsed_s=round(new_total, 3),
                rejected_stage="panel_solve",
                stage_seconds=_updated_stages(new_total),
            )
        solve_s += time.monotonic() - t_s0
        return None

    def _solved(skipped: tuple[int, ...] | None) -> CandidateMetrics:
        new_total = metrics.elapsed_s + (time.monotonic() - t0)
        kn_fields: dict[str, Any] = {}
        for lb, (tbl, exact) in tables.items():
            kn_fields[f"kn_{lb}"] = tbl
            kn_fields[f"kn_{lb}_exact"] = exact
        return replace(
            metrics,
            **kn_fields,
            panel_rw_225_N=panel_rw_225,
            panel_wave_readings=dict(readings) or None,
            wave_model=wave_model_name(pw_ref),
            wave_backend="+".join(sorted(used_backends)) if used_backends else None,
            elapsed_s=round(new_total, 3),
            stage_seconds=_updated_stages(new_total),
            panel_loads_skipped=skipped,
        )

    first_loads: tuple[int, ...] = tuple(SPEED_LOADS_LB)
    later_loads: tuple[int, ...] = ()
    if other_loads != "solve":
        from rsi.gates import GATED_LOADS_LB, evaluate_gates

        gated = tuple(lb for lb in SPEED_LOADS_LB if lb in GATED_LOADS_LB)
        if gated:
            first_loads = gated
            later_loads = tuple(lb for lb in SPEED_LOADS_LB if lb not in GATED_LOADS_LB)

    if (failed := _solve_loads(first_loads)) is not None:
        return failed
    if not later_loads:
        return _solved(None)
    gated_metrics = _solved(later_loads)
    if other_loads == "skip":
        return gated_metrics
    if not evaluate_gates(gated_metrics, baseline, gate_relaxation=gate_relaxation).passed:
        return gated_metrics
    if (failed := _solve_loads(later_loads)) is not None:
        return failed
    return _solved(None)


def evaluate_tier0_tier1(
    hull: Hull,
    work_dir: Path,
    baseline: BaselineReference,
    *,
    skip_resistance: bool = False,
    mesh_resolution: tuple[int, int] = (441, 129),
    fast_tier0: bool = False,
    panel_backend: str = "auto",
    gpu_device: int | None = None,
    gate_relaxation: Any | None = None,
    stop_early: bool = False,
    include_michell: bool = True,
    skip_tier0_hydro_gz: bool = False,
    panel_other_loads: str = "solve",
    wave_speeds_kn: Sequence[float] | None = None,
    pose_guides: "PoseGuides | None" = None,
    reuse_lu: bool = False,
) -> CandidateMetrics:
    """Evaluate a candidate Hull using kayakgen (Tier 0) and SculptedKayakSurface (Tier 1).

    Every load is solved unless ``panel_other_loads`` says otherwise (see
    complete_deferred_panel_wave); only the campaign's candidate evaluation sets it. The same
    holds for ``wave_speeds_kn``, ``pose_guides`` and ``reuse_lu``: by default the wave term is the
    full, unguided one (every speed of RESISTANCE_SPEEDS_KN), which verification and promotion use.
    """
    metrics, state = prepare_tier0_tier1_cpu(
        hull,
        work_dir,
        baseline,
        skip_resistance=skip_resistance,
        mesh_resolution=mesh_resolution,
        fast_tier0=fast_tier0,
        defer_panel_wave=True,
        panel_backend=panel_backend,
        gpu_device=gpu_device,
        gate_relaxation=gate_relaxation,
        stop_early=stop_early,
        include_michell=include_michell,
        skip_tier0_hydro_gz=skip_tier0_hydro_gz,
    )
    if state is None:
        return metrics
    V, F, rf_by_load = state
    return complete_deferred_panel_wave(
        metrics,
        V,
        F,
        rf_by_load,
        baseline,
        panel_backend=panel_backend,
        gpu_device=gpu_device,
        other_loads=panel_other_loads,
        gate_relaxation=gate_relaxation,
        wave_speeds_kn=wave_speeds_kn,
        pose_guides=pose_guides,
        reuse_lu=reuse_lu,
    )


def _gate_relax_delta(gate_relaxation: Any | None, gate_name: str) -> float:
    """Relaxation of one gate under an rsi.gates.GateRelaxation (0.0 when not relaxed).

    The spec may name several gates. rsi.gates imports this module, so the type is not imported
    here.
    """
    if gate_relaxation is None:
        return 0.0
    return float(gate_relaxation.delta_for(gate_name))


def check_fast_waterline_hollow(
    hull: Hull,
    *,
    gate_relaxation: Any | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Check ``waterline_hollow_max_deg`` as ``evaluate_form_metrics`` reads it, without a mesh.

    It is not the 1 ms check this text used to call it: it builds 401 station rings (1.1 s of CPU
    time, 2026-11-30) and, for a hull this process has not seen, the fairing net (about 2 s more).
    """
    from kayakgen.eval.form_metrics import (
        DEFAULT_CLASS_RATIO_DRAFT_M,
        DEFAULT_KNUCKLE_SPAN_XI,
        _STATIONS,
        _waterline_hollow,
    )
    from rsi.gates import WATERLINE_HOLLOW_MAX_DEG

    wl_lim = WATERLINE_HOLLOW_MAX_DEG + _gate_relax_delta(gate_relaxation, "kayakgen_waterline_hollow")

    geom = hull.to_geometry()
    half_length = float(hull.length_m) / 2.0
    xs = np.linspace(-half_length, half_length, _STATIONS)
    fine_outline = getattr(geom, "half_section_outline", None)
    hull_rings = [np.asarray(geom.section(float(x), "hull"), dtype=float) for x in xs]
    keel_min_z = float(min(ring[:, 1].min() if ring.shape[0] else 0.0 for ring in hull_rings))
    wl_rings: list[list[np.ndarray]] = []
    span_lim = float(DEFAULT_KNUCKLE_SPAN_XI) * half_length
    for x, h in zip(xs, hull_rings):
        if abs(float(x)) > span_lim:
            d = np.asarray(geom.section(float(x), "deck"), dtype=float)
            wl_rings.append([h, d])
        elif callable(fine_outline):
            lower, above_joint = fine_outline(float(x))
            wl_rings.append([np.asarray(lower, dtype=float), np.asarray(above_joint, dtype=float)])
        else:
            d = np.asarray(geom.section(float(x), "deck"), dtype=float)
            if h.shape[0] >= 3 and d.shape[0] >= 3:
                wl_rings.append([h[h.shape[0] // 2 :], d[d.shape[0] // 2 :][::-1]])
            else:
                wl_rings.append([h, d])
    wl_deg, wl_x = _waterline_hollow(
        xs,
        wl_rings,
        keel_min_z,
        float(DEFAULT_CLASS_RATIO_DRAFT_M),
        float(DEFAULT_KNUCKLE_SPAN_XI),
    )
    ok = bool(math.isfinite(wl_deg) and wl_deg < wl_lim)
    return ok, {"waterline_hollow_max_deg": float(wl_deg), "waterline_hollow_x_m": float(wl_x)}


def check_geometric_proposal_gates(
    hull: Hull,
    baseline: BaselineReference,
    *,
    mesh_resolution: tuple[int, int] = (441, 129),
    gate_relaxation: Any | None = None,
) -> tuple[bool, tuple[str, ...], dict[str, Any]]:
    """Pre-evaluation geometric & upright-225 lb gate screen (no GZ heel or panel wave solves)."""
    from rsi.gates import (
        CATCH_WIDTH_TOL_MM,
        L4_MIN_M,
        L_OA_MAX_M,
        LCB_225_TOL_MM,
        USCA_4IN_MIN_PCT,
        Z_MIN_ABS_TOL_M,
    )

    def _rdelta(name: str) -> float:
        return _gate_relax_delta(gate_relaxation, name)

    wl_ok, wl_info = check_fast_waterline_hollow(hull, gate_relaxation=gate_relaxation)
    if not wl_ok:
        return False, ("kayakgen_waterline_hollow",), wl_info

    failures: list[str] = []
    if hull.distribution_v2 is None or hull.distribution_v2.surface_fairing is None:
        failures.append("has_surface_fairing")

    _ensure_cad_on_path()
    from build_specs_and_ga import _station_beams_ge_10cm
    from check_fairing_controls import catch_widths as controls_catch_widths
    from deck_geometry import SculptedKayakSurface
    from hydro import float_at
    from inspect_fairness import cut_line, entry_readings, section_curve, turns

    with tempfile.TemporaryDirectory(prefix="k109_prop_") as tmp_str:
        h_path = Path(tmp_str) / "candidate.hull.json"
        h_path.write_text(hull.model_dump_json(), encoding="utf-8")
        try:
            surf = SculptedKayakSurface(
                h_path, n_stations=mesh_resolution[0], n_hull_half=mesh_resolution[1]
            )
            hull_shell = surf.build_hull_shell()
            deck_shell = surf.build_deck_shell(cut_openings=False)
            closed = trimesh.util.concatenate((hull_shell, deck_shell))
            closed.merge_vertices(merge_tex=True, merge_norm=True)
        except Exception as exc:  # noqa: BLE001
            return False, ("shell_build_failed",), {"error": str(exc), **wl_info}

    if not (bool(closed.is_watertight) and bool(closed.is_volume) and len(closed.faces) > 0):
        return False, ("shell_valid",), {**wl_info}

    V = np.asarray(closed.vertices, dtype=float)
    F = np.asarray(closed.faces, dtype=int)
    z_min_m = float(closed.bounds[0, 2])
    l_oa_m = float(np.ptp(V[:, 0]))
    if abs(z_min_m) > Z_MIN_ABS_TOL_M + _rdelta("z_min_m"):
        failures.append("z_min_m")
    if l_oa_m > L_OA_MAX_M + _rdelta("l_oa_m_max"):
        failures.append("l_oa_m_max")

    r4 = trimesh.intersections.mesh_plane(
        closed, [0.0, 0.0, 1.0], [0.0, 0.0, z_min_m + 0.1016]
    ).reshape(-1, 3)
    if len(r4) < 4:
        failures.append("waterline_4in_valid")
    else:
        l4_m = float(np.ptp(r4[:, 0]))
        b4_m = float(np.ptp(r4[:, 1]))
        if not (math.isfinite(l4_m) and math.isfinite(b4_m) and b4_m > 1e-6):
            failures.append("waterline_4in_valid")
        else:
            if l4_m < L4_MIN_M - _rdelta("l4_m_min"):
                failures.append("l4_m")
            if round(100.0 * b4_m / l_oa_m, 2) < USCA_4IN_MIN_PCT - _rdelta("usca_4in_pct_min"):
                failures.append("usca_4in_pct")

    try:
        _, _, b75_peak, groove_mm, k_min, dk_max, hollow_mm, pinch_deg, _, _ = _evaluate_mesh_fairness(
            closed, surf.L, z_min_m, cut_line, turns, section_curve, entry_readings
        )
        fair = baseline.fairness
        if not (math.isfinite(hollow_mm) and hollow_mm < fair.entry_hollow_depth_max_mm + _rdelta("entry_hollow_depth_mm")):
            failures.append("entry_hollow_depth_mm")
        if not (math.isfinite(pinch_deg) and pinch_deg < fair.entry_pinch_max_deg + _rdelta("entry_pinch_deg")):
            failures.append("entry_pinch_deg")
        if not (math.isfinite(b75_peak) and b75_peak < fair.buttock_0075_peak_max_deg + _rdelta("buttock_0075_peak_deg")):
            failures.append("buttock_0075_peak_deg")
        if not (math.isfinite(groove_mm) and groove_mm < fair.forebody_keel_groove_max_mm + _rdelta("forebody_keel_groove_mm")):
            failures.append("forebody_keel_groove_mm")
        if not (math.isfinite(k_min) and k_min > fair.forebody_k_min_per_m - _rdelta("forebody_k_min")):
            failures.append("forebody_k_min")
        if not (math.isfinite(dk_max) and dk_max < fair.forebody_dk_ds_max_per_m2 + _rdelta("forebody_dk_ds_max")):
            failures.append("forebody_dk_ds_max")
    except Exception:  # noqa: BLE001
        failures.append("mesh_fairness_failed")

    try:
        mass_225_kg = 225.0 * LB_TO_KG
        r_up = float_at(
            V, F, mass_225_kg, RHO_SEAWATER, np.array([0.0, 0.0, z_min_m + KG_M]), free_trim=False
        )
        lcg = float(r_up["B"][0])
        upright_height = float(r_up["h"])
        base_225 = baseline.loads.get(225)
        if base_225 is not None and abs(lcg - base_225.lcg_m) * 1000.0 > LCB_225_TOL_MM + _rdelta("lcb_225_mm"):
            failures.append("lcb_225_mm")
        floors = getattr(baseline, "floors", None)
        fixed_lcg = (
            float(floors.lcg_225_m)
            if floors is not None
            else (float(base_225.lcg_m) if base_225 is not None else lcg)
        )
        seat_lcg = float(base_225.lcg_m) if base_225 is not None else fixed_lcg
        grid_b = _station_beams_ge_10cm(
            V, F, seat_lcg, upright_height, -1, TRANSITION_OFFSETS_M
        )
        vals = [grid_b[f"{o:+.1f}"] for o in TRANSITION_OFFSETS_M]
        t_db = [round(vals[i + 1] - vals[i], 1) for i in range(len(vals) - 1)]
        if min(t_db) <= 0.0:
            failures.append("transition_monotonic")
        base_catch = tuple((floors.catch_widths_mm if floors is not None else baseline.catch_widths_mm) or ())
        if base_catch:
            cand_catch = [float(x) for x in controls_catch_widths(closed, fixed_lcg, upright_height)]
            if max(c - float(b) for c, b in zip(cand_catch, base_catch)) > CATCH_WIDTH_TOL_MM + _rdelta("catch_width_mm"):
                failures.append("catch_width_mm")
    except Exception:  # noqa: BLE001
        failures.append("float_225_failed")

    unique_failures = tuple(dict.fromkeys(failures))
    return len(unique_failures) == 0, unique_failures, {**wl_info, "z_min_m": z_min_m, "l_oa_m": l_oa_m}
