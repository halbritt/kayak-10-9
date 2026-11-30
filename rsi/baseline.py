"""Baseline v0.2.3 hull and reference metric loader for Kayak 10.9 RSI."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from kayakgen.model.hull import Hull
from rsi.panel_solver import PanelConfig

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]

# Limits of the two forward-waterline gates of gates versions up to 15. Their readings are still
# reported (CandidateMetrics.fwd_wl_max_turn_deg, entry_zone_max_turn_deg); nothing is judged
# against these two numbers since version 16.
FAIRNESS_FWD_WL_TURN_MAX_DEG = 0.0
FAIRNESS_ENTRY_ZONE_TURN_MAX_DEG = 0.03
# Entry gates since gates version 16 (owner, 2026-11-30: "The issue wasn't so much fairness as
# there was a weird pinch in the boat"). A smooth, gently hollow entry is allowed; a pinch is not.
# Both are read on the waterlines 50 to 101.6 mm above the keel, from the bow to mid-length less
# the stem (cad/inspect_fairness.py entry_readings):
#   * pinch: the largest change, either way, of the waterline's turn between places 50 mm apart
#     (the turn is the change of tangent angle across adjoining 50 mm spans). A knuckle of a given
#     angle changes the turn by about that angle within one span; a smooth hollow changes it slowly;
#   * hollow depth: the largest gap under a string pulled taut along the outside of the waterline,
#     which is what shows under a batten laid along the hull.
# Measured with cad/inspect_entry.py on the release outer shells (sha256 in
# docs/surface-fairing/fairness.json; v0.2.0 9b534e7f...) and on hulls of campaign
# k109_rsi_v14_cloud, 2026-11-30. Its arms relaxed the version-15 turn limits (arms.json), the
# arms entry_x2, entry_x4 and entry_x8 to 0.12, 0.24 and 0.48 deg of outward entry turn:
#
#                                                   pinch            hollow depth
#   v0.2.1 (knuckle 0.87 m aft of the bow, 70 mm)   0.88 deg         0.26 mm
#   v0.2.0 (knuckle 2.4 m aft, 101.6 mm)            0.70 deg         0.20 mm
#   v0.2.3, v0.2.4, v0.2.5                          0.15 to 0.18     0.13 to 0.16
#   best hull of each of 11 search arms             0.14 to 0.18     0.19 to 0.66
#   1,120 searched hulls of 6 arms, passed or not   at most 0.21     at most 1.08
#     of them the 529 that passed their arm's gates at most 0.21     at most 0.76
#
# The pinch limit sits near the geometric middle of the gap, above the largest value of a hull
# without a knuckle and at half the smaller of the two knuckles:
#   0.35 deg = 1.6 x 0.21 deg = 0.70 deg / 2.0 = 0.88 deg / 2.5
# A knuckle reads as its own angle, so one below 0.35 deg is not rejected. The readings of the
# faired hulls are mostly the mesh: 0.11 to 0.14 deg on the nearly straight waterlines from 1.2 m
# aft of the bow to mid-length, where the facets (about 12 mm long) beat against the 50 mm
# spans. The fitted surface has 12 longitudinal spline spans over 5.47 m and none of the searched
# hulls shows a knuckle, so this gate is a guard on the surface fit: it has not rejected a
# searched hull.
# Hollow depth does not tell a knuckle from a smooth hollow (v0.2.1 is shallower than the hulls of
# the relaxed arms), so its limit only bounds how hollow the entry may become, and it is the
# limit the search presses on. The deepest hollow is on the 50 and 60 mm waterlines 0.30 to
# 0.40 m aft of the bow, behind the forefoot, 0.2 to 0.6 m long. Computed mean speed gain rises
# with it (correlation 0.84 to 0.97 among the passing hulls of each entry_x arm): best passing
# hull +0.0032 kn at 0.20 mm (strict arm), +0.0050 kn at 0.32 mm (entry), +0.0069 kn at 0.53 mm
# (entry_x4), +0.0087 kn at 0.67 mm (entry_x2), the last two after one stage.
# The limit is 0.75 mm (agent-3454, 2026-11-30, under the owner's instruction to set it "where
# you find the best value for entry"). It is where more hollow stops buying speed. Best passing
# hull by depth over all entry arms of k109_rsi_v14_cloud after two to three stages (about 9,000
# hulls searched with relaxed entry turn; mean gain at 40/60/90 W over v0.2.5, search model):
#
#   hollow depth   0.20   0.26   0.31   0.37   0.64   0.67   0.71   0.83   0.87   1.01   1.05 mm
#   gain          +3.2   +4.3   +5.0   +5.6   +8.8   +9.0   +9.2   +9.5   +9.3   +9.5   +9.6 x 0.001 kn
#   pinch          0.14   0.14   0.14   0.13   0.14   0.14   0.13   0.17   0.17   0.19   0.19 deg
#
# From 0.20 to 0.71 mm the gain rises by 0.0060 kn; from 0.71 to 1.05 mm by 0.0004 kn, while the
# pinch reading leaves the 0.13 to 0.14 deg of the faired hulls. What the hollow costs was
# measured on two hulls on the rented verification node (verify_c4d/first_entry_x2 and
# first_entry_x8, 0.70 and 0.76 mm): both clear the unseen-grid drag bar in both poses, by 0.004 N
# (worst pose and grid family -0.054 N at 5.5 kn against the 0.05 N bar; the 0.32 mm hull of
# arm entry reached -0.037 N and did not clear it); bow dips rise 13 to 14 % against v0.2.5
# (6 % at 0.32 mm) and the seakeeping gates against the Epic 18X still pass with no margin left
# on one of 49; the paired CFD screen of the 0.76 mm hull reads +0.21 N at 5.5 kn against its
# +0.25 N limit (+0.00 to +0.10 N on seven hulls of 0.19 to 0.33 mm). A deeper hollow would
# therefore add almost no computed speed and move against three independent checks.
# Arms that also freed kayak-gen's waterline-hollow rule (entry_x4_wl, entry_x8_wl) reached the
# same gain without using that freedom.
FAIRNESS_ENTRY_PINCH_MAX_DEG = 0.35
FAIRNESS_ENTRY_HOLLOW_DEPTH_MAX_MM = 0.75
FAIRNESS_BUTTOCK_0075_PEAK_MAX_DEG = 3.50
FAIRNESS_FOREBODY_KEEL_GROOVE_MAX_MM = 1e-4  # 1e-7 m
FAIRNESS_FOREBODY_K_MIN_PER_M = 0.0
FAIRNESS_FOREBODY_DK_DS_MAX_PER_M2 = 210.0

# Frozen v0.2.3 225 lb stability and wing-paddle catch-width floors (kept constant when the
# active baseline hull advances; speed no-loss gates compare against the active baseline).
V023_FLOORS_FILE = "rsi-v023-floors.json"
# Seakeeping rows the Tier 2 gates compare against, for the active hull and for the Epic 18X: the
# output of cad/run_capytaine_seakeeping.py with irregular-frequency removal.
SEAKEEPING_REFERENCE_FILE = "rsi-seakeeping-reference.json"
# The baseline's own local-friction ratios (rsi.evaluator.local_friction_ratio) per load and speed.
# Candidates are charged friction relative to these, so the baseline keeps its published speeds.
FRICTION_REFERENCE_FILE = "rsi-friction-reference.json"
# Baseline v0.2.3 panel-solver and Michell wave reference (versioned under rsi/, leaving data/ untouched).
PANEL_WAVE_REFERENCE_FILE = "panel_wave_reference.json"
PANEL_WAVE_EXPECTED_GRID_FAMILY: tuple[tuple[int, int, int], ...] = (
    (45, 27, 8),
    (50, 30, 8),
    (55, 33, 8),
)
PANEL_WAVE_EXPECTED_PRECISION = "single"
PANEL_WAVE_EXPECTED_LINEARISATION = "dawson"
PANEL_WAVE_EXPECTED_MESH_RESOLUTION = (441, 129)
_PANEL_CONFIG_VARIED_KEYS = ("nx_hull", "ny_fs", "nz_hull", "precision", "linearisation")


def panel_solver_sha256() -> str:
    """SHA-256 of the active rsi/panel_solver.py implementation."""
    return hashlib.sha256((Path(__file__).resolve().parent / "panel_solver.py").read_bytes()).hexdigest()


def panel_config_defaults() -> dict[str, Any]:
    """Non-grid/solver default fields of PanelConfig stored to detect drift."""
    cfg = asdict(PanelConfig())
    for key in _PANEL_CONFIG_VARIED_KEYS:
        cfg.pop(key, None)
    return cfg

# Conditions the Tier 2 seakeeping gates read, all at the 225 lb race load. Head and bow-quarter
# seas have been gated since gates version 5; following and stern-quarter seas were added by the
# owner on 2026-11-27 (rsi.gates SEAKEEPING_ASTERN_HEADINGS, gates version 9).
TARGET_CAPYTAINE_SPEEDS_KN = (4.5, 5.7)
TARGET_CAPYTAINE_HEADINGS = ("head", "bow_quarter", "following", "stern_quarter")
TARGET_CAPYTAINE_SEAS = (
    "Bay chop (Hs 0.35m, Tp 2.5s)",
    "Steep whitecaps (Hs 0.65m, Tp 3.8s)",
)


@dataclass(frozen=True)
class LoadBaseline:
    load_lb: int
    draft_mm: float
    t_cm: float
    bwl_cm: float
    wet_m2: float
    gm_cm: float
    gz_mm: tuple[float, float, float]
    gz_rounded_10_20_30_40_mm: tuple[float, float, float, float]
    # Unrounded GM from the same mesh hydrostatics the evaluator uses (None for older spec files).
    gm_cm_exact: float | None = None
    lcg_m: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FairnessCutBaseline:
    peak_turn_change_deg: float
    distance_aft_m: float
    rms_turn_change_deg: float
    max_signed_turn_forward_deg: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FairnessSectionBaseline:
    fraction: float
    keel_groove_mm: float
    peak_abs_dk_ds_per_m2: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FairnessBaseline:
    sha256: str
    cuts: dict[str, FairnessCutBaseline]
    sections: tuple[FairnessSectionBaseline, ...]
    fwd_wl_turn_max_deg: float = FAIRNESS_FWD_WL_TURN_MAX_DEG
    entry_zone_turn_max_deg: float = FAIRNESS_ENTRY_ZONE_TURN_MAX_DEG
    entry_hollow_depth_max_mm: float = FAIRNESS_ENTRY_HOLLOW_DEPTH_MAX_MM
    entry_pinch_max_deg: float = FAIRNESS_ENTRY_PINCH_MAX_DEG
    buttock_0075_peak_max_deg: float = FAIRNESS_BUTTOCK_0075_PEAK_MAX_DEG
    forebody_keel_groove_max_mm: float = FAIRNESS_FOREBODY_KEEL_GROOVE_MAX_MM
    forebody_k_min_per_m: float = FAIRNESS_FOREBODY_K_MIN_PER_M
    forebody_dk_ds_max_per_m2: float = FAIRNESS_FOREBODY_DK_DS_MAX_PER_M2

    def to_dict(self) -> dict[str, Any]:
        return {
            "sha256": self.sha256,
            "cuts": {k: v.to_dict() for k, v in self.cuts.items()},
            "sections": [s.to_dict() for s in self.sections],
            "thresholds": {
                "fwd_wl_turn_max_deg": self.fwd_wl_turn_max_deg,
                "entry_zone_turn_max_deg": self.entry_zone_turn_max_deg,
                "entry_hollow_depth_max_mm": self.entry_hollow_depth_max_mm,
                "entry_pinch_max_deg": self.entry_pinch_max_deg,
                "buttock_0075_peak_max_deg": self.buttock_0075_peak_max_deg,
                "forebody_keel_groove_max_mm": self.forebody_keel_groove_max_mm,
                "forebody_k_min_per_m": self.forebody_k_min_per_m,
                "forebody_dk_ds_max_per_m2": self.forebody_dk_ds_max_per_m2,
            },
        }


@dataclass(frozen=True)
class SeakeepingConditionBaseline:
    speed_kn: float
    heading: str
    sea: str
    cov: float
    heave_sig_cm: float
    pitch_sig_deg: float
    roll_sig_deg: float
    bow_rel_sig_cm: float
    bow_dips_per_min: float
    aft_dips_per_min: float
    forefoot_out_per_min: float
    seat_acc_rms_ms2: float
    yaw_mom_rms_Nm: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CapytaineBaseline:
    outer_stl_sha256: str
    capytaine_version: str
    gm_t_cm: float
    roll_period_s: float
    added_mass_surge_kg: float
    added_mass_sway_kg: float
    draft_cm: float
    info_225: dict[str, Any]
    target_conditions_225: tuple[SeakeepingConditionBaseline, ...]
    rows_225: tuple[SeakeepingConditionBaseline, ...]
    gm_t_cm_265_baja: float
    roll_period_s_265_baja: float
    rows_265_baja: tuple[SeakeepingConditionBaseline, ...]
    # The Epic 18X in the same model, load and conditions. It is the seakeeping floor (owner,
    # 2026-11-26): a candidate may not be worse than it.
    epic18x_conditions_225: tuple[SeakeepingConditionBaseline, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "outer_stl_sha256": self.outer_stl_sha256,
            "capytaine_version": self.capytaine_version,
            "gm_t_cm": self.gm_t_cm,
            "roll_period_s": self.roll_period_s,
            "added_mass_surge_kg": self.added_mass_surge_kg,
            "added_mass_sway_kg": self.added_mass_sway_kg,
            "draft_cm": self.draft_cm,
            "info_225": dict(self.info_225),
            "target_conditions_225": [r.to_dict() for r in self.target_conditions_225],
            "rows_225": [r.to_dict() for r in self.rows_225],
            "gm_t_cm_265_baja": self.gm_t_cm_265_baja,
            "roll_period_s_265_baja": self.roll_period_s_265_baja,
            "rows_265_baja": [r.to_dict() for r in self.rows_265_baja],
            "epic18x_conditions_225": [r.to_dict() for r in self.epic18x_conditions_225],
        }


@dataclass(frozen=True)
class OpenFoamSpeedBaseline:
    speed_kn: float
    u_mps: float
    drag_total_N: float
    drag_std_N: float
    drag_pressure_N: float
    drag_viscous_N: float
    effective_power_W: float
    vertical_force_N: float
    pitch_moment_My_Nm: float
    bow_up_running_trim_deg: float
    bow_wave_crest_mm: float
    mid_wave_trough_mm: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OpenFoamBaseline:
    outer_stl_sha256: str
    openfoam_version: str
    pose_kayak_10_9: dict[str, Any]
    speed_5_5kn: OpenFoamSpeedBaseline
    speed_6_2kn: OpenFoamSpeedBaseline

    def to_dict(self) -> dict[str, Any]:
        return {
            "outer_stl_sha256": self.outer_stl_sha256,
            "openfoam_version": self.openfoam_version,
            "pose_kayak_10_9": dict(self.pose_kayak_10_9),
            "speed_5_5kn": self.speed_5_5kn.to_dict(),
            "speed_6_2kn": self.speed_6_2kn.to_dict(),
        }


@dataclass(frozen=True)
class PanelWaveReference:
    """Versioned fixed level-pose panel-solver reference for Tier-1 wave resistance."""

    version: int
    grid_family: tuple[tuple[int, int, int], ...]
    precision: str
    linearisation: str
    speeds_kn: tuple[float, ...]
    baseline_panel_rw_N: dict[int, tuple[float, ...]]
    baseline_michell_rw_N: dict[int, tuple[float, ...]]
    michell_kn_225: dict[int, float]
    michell_kn_225_exact: dict[int, float]
    panel_solver_sha256: str = ""
    panel_config_defaults: dict[str, Any] | None = None
    mesh_resolution: tuple[int, int] = PANEL_WAVE_EXPECTED_MESH_RESOLUTION

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "panel_solver_sha256": self.panel_solver_sha256,
            "panel_config_defaults": None if self.panel_config_defaults is None else dict(self.panel_config_defaults),
            "mesh_resolution": list(self.mesh_resolution),
            "grid_family": [list(g) for g in self.grid_family],
            "precision": self.precision,
            "linearisation": self.linearisation,
            "speeds_kn": list(self.speeds_kn),
            "baseline_panel_rw_N": {str(k): list(v) for k, v in self.baseline_panel_rw_N.items()},
            "baseline_michell_rw_N": {str(k): list(v) for k, v in self.baseline_michell_rw_N.items()},
            "michell_kn_225": {str(k): v for k, v in self.michell_kn_225.items()},
            "michell_kn_225_exact": {str(k): v for k, v in self.michell_kn_225_exact.items()},
        }


@dataclass(frozen=True)
class V023Floors:
    """Frozen v0.2.3 race-load stability floor and fixed-frame catch-width cap."""

    release: str
    source_commit: str
    hull_commit: str
    design_hash: str
    record_hash: str
    outer_stl_sha256: str
    lcg_225_m: float
    gm_225_cm: float
    gm_225_cm_exact: float
    gz_225_mm: tuple[float, float, float]
    catch_widths_mm: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BaselineReference:
    hull: Hull
    design_hash: str
    record_hash: str
    outer_stl_sha256: str
    l_oa_m: float
    b_oa_cm: float
    l4_m: float
    b4_m: float
    sr_4in_exact: float
    sr_4in: float
    usca_4in_pct_exact: float
    usca_4in_pct: float
    mass_at_4in_kg: float
    kn_225: dict[int, float]
    loads: dict[int, LoadBaseline]
    catch_widths_mm: tuple[float, ...]
    catch_beams_225_cm: dict[str, float]
    transition_beams_cm: dict[str, float]
    transition_dB_per_20cm: tuple[float, ...]
    fairness: FairnessBaseline
    capytaine: CapytaineBaseline
    openfoam: OpenFoamBaseline
    # Unrounded speeds at each power level (None for older spec files). `kn_225` is the published
    # two-decimal table; comparing an exact candidate against it biases every gate and objective
    # by up to 0.005 kn, which is the whole speed tolerance.
    kn_225_exact: dict[int, float] | None = None
    kn_265: dict[int, float] | None = None
    kn_265_exact: dict[int, float] | None = None
    # Per load (lb): local-friction ratio of the baseline at each resistance speed. None switches
    # the local-friction charge off, which is how the reference file itself is produced.
    friction_ratio: dict[int, tuple[float, ...]] | None = None
    friction_speeds_kn: tuple[float, ...] | None = None
    panel_wave: PanelWaveReference | None = None
    floors: V023Floors | None = None
    shell_area_m2: float = 5.791515
    aft_coaming_above_225wl_cm: float = 15.541
    rear_deck_above_225wl_cm: float = 14.783

    def to_dict(self) -> dict[str, Any]:
        return {
            "hull": self.hull.model_dump(mode="json"),
            "design_hash": self.design_hash,
            "record_hash": self.record_hash,
            "outer_stl_sha256": self.outer_stl_sha256,
            "l_oa_m": self.l_oa_m,
            "b_oa_cm": self.b_oa_cm,
            "l4_m": self.l4_m,
            "b4_m": self.b4_m,
            "sr_4in_exact": self.sr_4in_exact,
            "sr_4in": self.sr_4in,
            "usca_4in_pct_exact": self.usca_4in_pct_exact,
            "usca_4in_pct": self.usca_4in_pct,
            "mass_at_4in_kg": self.mass_at_4in_kg,
            "kn_225": {int(k): v for k, v in self.kn_225.items()},
            "kn_225_exact": (
                None
                if self.kn_225_exact is None
                else {int(k): v for k, v in self.kn_225_exact.items()}
            ),
            "kn_265": (
                None
                if self.kn_265 is None
                else {int(k): v for k, v in self.kn_265.items()}
            ),
            "kn_265_exact": (
                None
                if self.kn_265_exact is None
                else {int(k): v for k, v in self.kn_265_exact.items()}
            ),
            "shell_area_m2": self.shell_area_m2,
            "aft_coaming_above_225wl_cm": self.aft_coaming_above_225wl_cm,
            "rear_deck_above_225wl_cm": self.rear_deck_above_225wl_cm,
            "loads": {str(k): v.to_dict() for k, v in self.loads.items()},
            "catch_widths_mm": list(self.catch_widths_mm),
            "catch_beams_225_cm": dict(self.catch_beams_225_cm),
            "transition_beams_cm": dict(self.transition_beams_cm),
            "transition_dB_per_20cm": list(self.transition_dB_per_20cm),
            "fairness": self.fairness.to_dict(),
            "capytaine": self.capytaine.to_dict(),
            "openfoam": self.openfoam.to_dict(),
            "panel_wave": None if self.panel_wave is None else self.panel_wave.to_dict(),
            "floors": None if self.floors is None else self.floors.to_dict(),
        }


def _parse_seakeeping_rows(raw_rows: list[dict[str, Any]]) -> tuple[SeakeepingConditionBaseline, ...]:
    return tuple(
        SeakeepingConditionBaseline(
            speed_kn=float(r["speed_kn"]),
            heading=str(r["heading"]),
            sea=str(r["sea"]),
            cov=float(r["cov"]),
            heave_sig_cm=float(r["heave_sig_cm"]),
            pitch_sig_deg=float(r["pitch_sig_deg"]),
            roll_sig_deg=float(r["roll_sig_deg"]),
            bow_rel_sig_cm=float(r["bow_rel_sig_cm"]),
            bow_dips_per_min=float(r["bow_dips_per_min"]),
            aft_dips_per_min=float(r["aft_dips_per_min"]),
            forefoot_out_per_min=float(r["forefoot_out_per_min"]),
            seat_acc_rms_ms2=float(r["seat_acc_rms_ms2"]),
            yaw_mom_rms_Nm=float(r["yaw_mom_rms_Nm"]),
        )
        for r in raw_rows
    )


def _parse_openfoam_speed(raw: dict[str, Any]) -> OpenFoamSpeedBaseline:
    return OpenFoamSpeedBaseline(
        speed_kn=float(raw["speed_kn"]),
        u_mps=float(raw["u_mps"]),
        drag_total_N=float(raw["drag_total_N"]),
        drag_std_N=float(raw["drag_std_N"]),
        drag_pressure_N=float(raw["drag_pressure_N"]),
        drag_viscous_N=float(raw["drag_viscous_N"]),
        effective_power_W=float(raw["effective_power_W"]),
        vertical_force_N=float(raw["vertical_force_N"]),
        pitch_moment_My_Nm=float(raw["pitch_moment_My_Nm"]),
        bow_up_running_trim_deg=float(raw["bow_up_running_trim_deg"]),
        bow_wave_crest_mm=float(raw["bow_wave_crest_mm"]),
        mid_wave_trough_mm=float(raw["mid_wave_trough_mm"]),
    )


def _parse_v023_floors(raw: dict[str, Any]) -> V023Floors:
    gz_raw = tuple(float(x) for x in raw["gz_225_mm"])
    if len(gz_raw) != 3:
        raise ValueError(f"data/{V023_FLOORS_FILE} expected 3 GZ values, got {len(gz_raw)}")
    catch_raw = tuple(float(x) for x in raw["catch_widths_mm"])
    if len(catch_raw) != 6:
        raise ValueError(f"data/{V023_FLOORS_FILE} expected 6 catch widths, got {len(catch_raw)}")
    return V023Floors(
        release=str(raw["release"]),
        source_commit=str(raw["source_commit"]),
        hull_commit=str(raw["hull_commit"]),
        design_hash=str(raw["design_hash"]),
        record_hash=str(raw["record_hash"]),
        outer_stl_sha256=str(raw["outer_stl_sha256"]),
        lcg_225_m=float(raw["lcg_225_m"]),
        gm_225_cm=float(raw["gm_225_cm"]),
        gm_225_cm_exact=float(raw["gm_225_cm_exact"]),
        gz_225_mm=(gz_raw[0], gz_raw[1], gz_raw[2]),
        catch_widths_mm=catch_raw,
    )


def load_baseline_reference(
    repo_root: Path | None = None,
    *,
    with_friction_reference: bool = True,
    with_panel_wave_reference: bool = True,
) -> BaselineReference:
    """Load baseline hull, reference metrics, and frozen v0.2.3 floors from repo JSON files.

    ``with_friction_reference=False`` and ``with_panel_wave_reference=False`` omit the
    local-friction and panel-wave references; the builder scripts pass False when generating them.
    """
    root = DEFAULT_REPO_ROOT if repo_root is None else Path(repo_root).resolve()

    hull = Hull.model_validate_json((root / "hull" / "kayak-10-9.hull.json").read_text())
    specs = json.loads((root / "data" / "kayak-10-9-specs.json").read_text())
    controls = json.loads((root / "docs" / "surface-fairing" / "controls.json").read_text())["candidate"]
    fairness_doc = json.loads((root / "docs" / "surface-fairing" / "fairness.json").read_text())
    target_sha = str(controls["sha256"])
    fairness_raw = next(
        (entry for entry in fairness_doc.values() if isinstance(entry, dict) and entry.get("sha256") == target_sha),
        None,
    )
    if fairness_raw is None:
        raise ValueError(
            f"docs/surface-fairing/fairness.json has no entry with sha256={target_sha}; regenerate fairness docs"
        )
    floors_path = root / "data" / V023_FLOORS_FILE
    if not floors_path.is_file():
        raise ValueError(f"data/{V023_FLOORS_FILE} is required for frozen v0.2.3 stability and catch floors")
    floors = _parse_v023_floors(json.loads(floors_path.read_text()))
    capytaine_raw = json.loads((root / "data" / SEAKEEPING_REFERENCE_FILE).read_text())
    friction_ratio: dict[int, tuple[float, ...]] | None = None
    friction_speeds_kn: tuple[float, ...] | None = None
    if with_friction_reference:
        friction_raw = json.loads((root / "data" / FRICTION_REFERENCE_FILE).read_text())
        if friction_raw.get("design_hash") != hull.design_hash():
            raise ValueError(
                f"data/{FRICTION_REFERENCE_FILE} was made for another hull; regenerate it with "
                "scripts/build_rsi_friction_reference.py"
            )
        friction_speeds_kn = tuple(float(v) for v in friction_raw["speeds_kn"])
        friction_ratio = {
            int(lb): tuple(float(x) for x in vals) for lb, vals in friction_raw["ratio"].items()
        }
        if any(len(vals) != len(friction_speeds_kn) for vals in friction_ratio.values()):
            raise ValueError(f"data/{FRICTION_REFERENCE_FILE} has a ratio list that does not match its speeds")
    openfoam_raw = json.loads((root / "data" / "openfoam-cfd-metrics.json").read_text())
    panel_wave: PanelWaveReference | None = None
    panel_raw: dict[str, Any] | None = None
    if with_panel_wave_reference:
        panel_raw = json.loads((root / "rsi" / PANEL_WAVE_REFERENCE_FILE).read_text())
        if panel_raw.get("design_hash") != hull.design_hash():
            raise ValueError(
                f"rsi/{PANEL_WAVE_REFERENCE_FILE} was made for another hull; regenerate it with "
                "scripts/build_rsi_panel_wave_reference.py"
            )
        p_speeds = tuple(float(v) for v in panel_raw["speeds_kn"])
        p_grids = tuple((int(g[0]), int(g[1]), int(g[2])) for g in panel_raw["grid_family"])
        p_prec = str(panel_raw["precision"])
        p_lin = str(panel_raw["linearisation"])
        raw_mesh = panel_raw.get("mesh_resolution")
        p_mesh = (int(raw_mesh[0]), int(raw_mesh[1])) if isinstance(raw_mesh, list) and len(raw_mesh) == 2 else None
        p_sha256 = str(panel_raw.get("panel_solver_sha256") or "")
        p_cfg = panel_raw.get("panel_config_defaults")
        if p_sha256 != panel_solver_sha256():
            raise ValueError(
                f"rsi/{PANEL_WAVE_REFERENCE_FILE} panel_solver_sha256 is stale or missing; "
                "regenerate it with scripts/build_rsi_panel_wave_reference.py"
            )
        if p_cfg != panel_config_defaults():
            raise ValueError(
                f"rsi/{PANEL_WAVE_REFERENCE_FILE} panel_config_defaults do not match PanelConfig(); "
                "regenerate it with scripts/build_rsi_panel_wave_reference.py"
            )
        if p_mesh != PANEL_WAVE_EXPECTED_MESH_RESOLUTION:
            raise ValueError(
                f"rsi/{PANEL_WAVE_REFERENCE_FILE} mesh_resolution={p_mesh!r} != {PANEL_WAVE_EXPECTED_MESH_RESOLUTION}"
            )
        if (
            p_grids != PANEL_WAVE_EXPECTED_GRID_FAMILY
            or p_prec != PANEL_WAVE_EXPECTED_PRECISION
            or p_lin != PANEL_WAVE_EXPECTED_LINEARISATION
        ):
            raise ValueError(
                f"rsi/{PANEL_WAVE_REFERENCE_FILE} solver grid/precision/linearisation mismatch"
            )
        p_rw = {int(lb): tuple(float(x) for x in vals) for lb, vals in panel_raw["baseline_panel_rw_N"].items()}
        m_rw = {int(lb): tuple(float(x) for x in vals) for lb, vals in panel_raw["baseline_michell_rw_N"].items()}
        if any(len(vals) != len(p_speeds) for vals in p_rw.values()) or any(len(vals) != len(p_speeds) for vals in m_rw.values()):
            raise ValueError(f"rsi/{PANEL_WAVE_REFERENCE_FILE} wave lists do not match its speeds")
        panel_wave = PanelWaveReference(
            version=int(panel_raw["version"]),
            grid_family=p_grids,
            precision=p_prec,
            linearisation=p_lin,
            speeds_kn=p_speeds,
            baseline_panel_rw_N=p_rw,
            baseline_michell_rw_N=m_rw,
            michell_kn_225={int(k): float(v) for k, v in panel_raw["michell_kn_225"].items()},
            michell_kn_225_exact={int(k): float(v) for k, v in panel_raw["michell_kn_225_exact"].items()},
            panel_solver_sha256=p_sha256,
            panel_config_defaults=dict(p_cfg),
            mesh_resolution=p_mesh,
        )

    hydro_3 = specs["hydro_3load"]
    l_oa_m = float(specs["L_oa_m"])
    b_oa_cm = float(specs["B_oa_cm"])
    l4_m = float(controls["waterline_mm"][0]) / 1000.0
    b4_m = float(controls["waterline_mm"][1]) / 1000.0
    sr_4in_exact = float(controls["waterline_ratio"])
    sr_4in = float(specs["SR_4in"])
    usca_4in_pct_exact = 100.0 * b4_m / l_oa_m
    usca_4in_pct = float(specs["USCA_4in_pct"])

    if panel_raw is not None:
        kn_225 = {int(k): float(v) for k, v in panel_raw["baseline_kn_225"].items()}
        kn_225_exact = {int(k): float(v) for k, v in panel_raw["baseline_kn_225_exact"].items()}
        kn_265 = {int(k): float(v) for k, v in panel_raw["baseline_kn_265"].items()}
        kn_265_exact = {int(k): float(v) for k, v in panel_raw["baseline_kn_265_exact"].items()}
    else:
        kn_225 = {int(k): float(v) for k, v in hydro_3["kn_225"].items()}
        kn_exact_raw = hydro_3.get("kn_225_exact")
        kn_225_exact = (
            {int(k): float(v) for k, v in kn_exact_raw.items()}
            if isinstance(kn_exact_raw, dict) and set(kn_exact_raw) == set(hydro_3["kn_225"])
            else None
        )
        kn_265_raw = hydro_3.get("kn_265")
        kn_265 = (
            {int(k): float(v) for k, v in kn_265_raw.items()}
            if isinstance(kn_265_raw, dict) and kn_265_raw
            else None
        )
        kn_265_exact_raw = hydro_3.get("kn_265_exact")
        kn_265_exact = (
            {int(k): float(v) for k, v in kn_265_exact_raw.items()}
            if isinstance(kn_265_exact_raw, dict)
            and kn_265_raw is not None
            and set(kn_265_exact_raw) == set(kn_265_raw)
            else None
        )

    loads: dict[int, LoadBaseline] = {}
    for lb in (225, 265, 300):
        ctrl_load = controls["loads"][str(lb)]
        spec_load = hydro_3[f"load_{lb}"]
        gz_raw = tuple(float(x) for x in ctrl_load["gz_mm"])
        gz_rnd = tuple(float(x) for x in spec_load["gz_10_20_30_40_mm"])
        loads[lb] = LoadBaseline(
            load_lb=lb,
            draft_mm=float(ctrl_load["draft_mm"]),
            t_cm=float(spec_load["T_cm"]),
            bwl_cm=float(spec_load["Bwl_cm"]),
            wet_m2=float(spec_load["wet_m2"]),
            gm_cm=float(spec_load["GM_cm"]),
            gz_mm=(gz_raw[0], gz_raw[1], gz_raw[2]),
            gz_rounded_10_20_30_40_mm=(gz_rnd[0], gz_rnd[1], gz_rnd[2], gz_rnd[3]),
            gm_cm_exact=(
                float(spec_load["GM_cm_exact"]) if spec_load.get("GM_cm_exact") is not None else None
            ),
            lcg_m=(
                float(spec_load["lcg_m"]) if spec_load.get("lcg_m") is not None else None
            ),
        )

    cuts = {
        name: FairnessCutBaseline(
            peak_turn_change_deg=float(vals["peak_turn_change_deg"]),
            distance_aft_m=float(vals["distance_aft_m"]),
            rms_turn_change_deg=float(vals["rms_turn_change_deg"]),
            max_signed_turn_forward_deg=(
                None
                if vals.get("max_signed_turn_forward_deg") is None
                else float(vals["max_signed_turn_forward_deg"])
            ),
        )
        for name, vals in fairness_raw["cuts"].items()
    }
    sections = tuple(
        FairnessSectionBaseline(
            fraction=float(s["fraction"]),
            keel_groove_mm=float(s["keel_groove_mm"]),
            peak_abs_dk_ds_per_m2=(
                None
                if s.get("peak_abs_dk_ds_per_m2") is None
                else float(s["peak_abs_dk_ds_per_m2"])
            ),
        )
        for s in fairness_raw["sections"]
    )
    fairness = FairnessBaseline(
        sha256=str(fairness_raw["sha256"]),
        cuts=cuts,
        sections=sections,
    )

    k225 = capytaine_raw["k10_9_225"]
    k265 = capytaine_raw["k10_9_265_baja"]
    rows_225 = _parse_seakeeping_rows(k225["rows"])
    target_225 = tuple(
        r
        for r in rows_225
        if r.speed_kn in TARGET_CAPYTAINE_SPEEDS_KN
        and r.heading in TARGET_CAPYTAINE_HEADINGS
        and r.sea in TARGET_CAPYTAINE_SEAS
    )
    rows_265 = _parse_seakeeping_rows(k265["rows"])
    epic_225 = tuple(
        r
        for r in _parse_seakeeping_rows(capytaine_raw["epic18x_225"]["rows"])
        if r.speed_kn in TARGET_CAPYTAINE_SPEEDS_KN
        and r.heading in TARGET_CAPYTAINE_HEADINGS
        and r.sea in TARGET_CAPYTAINE_SEAS
    )
    expected_conditions = {
        (speed, heading, sea)
        for speed in TARGET_CAPYTAINE_SPEEDS_KN
        for heading in TARGET_CAPYTAINE_HEADINGS
        for sea in TARGET_CAPYTAINE_SEAS
    }
    for boat, boat_rows in (("k10_9_225", target_225), ("epic18x_225", epic_225)):
        missing = expected_conditions - {(r.speed_kn, r.heading, r.sea) for r in boat_rows}
        if missing:
            raise ValueError(
                f"data/{SEAKEEPING_REFERENCE_FILE} has no {boat} row for {sorted(missing)}; "
                "regenerate it with cad/run_capytaine_seakeeping.py"
            )
    capytaine = CapytaineBaseline(
        outer_stl_sha256=str(capytaine_raw["metadata"]["kayak_10_9_outer_stl_sha256"]),
        capytaine_version=str(capytaine_raw["metadata"]["capytaine_version"]),
        gm_t_cm=float(k225["gm_t_cm"]),
        roll_period_s=float(k225["roll_period_s"]),
        added_mass_surge_kg=float(k225["added_mass_surge_kg"]),
        added_mass_sway_kg=float(k225["added_mass_sway_kg"]),
        draft_cm=float(k225["info"]["draft_cm"]),
        info_225=dict(k225["info"]),
        target_conditions_225=target_225,
        rows_225=rows_225,
        gm_t_cm_265_baja=float(k265["gm_t_cm"]),
        roll_period_s_265_baja=float(k265["roll_period_s"]),
        rows_265_baja=rows_265,
        epic18x_conditions_225=epic_225,
    )

    of_meta = openfoam_raw["metadata"]
    openfoam = OpenFoamBaseline(
        outer_stl_sha256=str(of_meta["kayak_10_9_outer_stl_sha256"]),
        openfoam_version=str(of_meta["openfoam_version"]),
        pose_kayak_10_9=dict(of_meta["poses"]["kayak_10_9"]),
        speed_5_5kn=_parse_openfoam_speed(openfoam_raw["kayak_10_9_5.5kn"]),
        speed_6_2kn=_parse_openfoam_speed(openfoam_raw["kayak_10_9_6.2kn"]),
    )

    return BaselineReference(
        hull=hull,
        design_hash=hull.design_hash(),
        record_hash=hull.record_hash(),
        outer_stl_sha256=str(controls["sha256"]),
        l_oa_m=l_oa_m,
        b_oa_cm=b_oa_cm,
        l4_m=l4_m,
        b4_m=b4_m,
        sr_4in_exact=sr_4in_exact,
        sr_4in=sr_4in,
        usca_4in_pct_exact=usca_4in_pct_exact,
        usca_4in_pct=usca_4in_pct,
        mass_at_4in_kg=float(controls["mass_at_4in_kg"]),
        kn_225=kn_225,
        loads=loads,
        catch_widths_mm=tuple(float(x) for x in controls["catch_widths_mm"]),
        catch_beams_225_cm={str(k): float(v) for k, v in hydro_3["catch_beams_225_cm"].items()},
        transition_beams_cm={str(k): float(v) for k, v in hydro_3["transition_beams_cm"].items()},
        transition_dB_per_20cm=tuple(float(x) for x in hydro_3["transition_dB_per_20cm"]),
        fairness=fairness,
        capytaine=capytaine,
        openfoam=openfoam,
        kn_225_exact=kn_225_exact,
        kn_265=kn_265,
        kn_265_exact=kn_265_exact,
        friction_ratio=friction_ratio,
        friction_speeds_kn=friction_speeds_kn,
        panel_wave=panel_wave,
        floors=floors,
        shell_area_m2=float(hydro_3.get("shell_area_m2", 5.791515)),
        aft_coaming_above_225wl_cm=float(specs.get("aft_coaming_lip_above_225wl_cm", 15.5)),
        rear_deck_above_225wl_cm=float(specs.get("rear_deck_at_day_hatch_above_225wl_cm", 14.7)),
    )
