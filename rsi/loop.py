"""Recursive self-improvement optimization loop with SSD3 durability and resume."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
import contextlib
import ctypes
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
from pydantic import ValidationError
from scipy.optimize import linprog

from kayakgen.model.hull import Hull

from rsi.baseline import (
    DEFAULT_REPO_ROOT,
    PANEL_WAVE_GRID_NAME,
    BaselineReference,
    load_baseline_reference,
    panel_solver_sha256,
)
from rsi.diagnose import (
    PARAMETER_GROUPS,
    AdaptationHints,
    DiagnosticReport,
    aggregate_diagnostics,
    diagnose_candidate,
    diagnose_validation_error,
)
from rsi.evaluator import (
    PANEL_WAVE_GRID_FAMILY,
    PANEL_WAVE_LINEARISATION,
    PANEL_WAVE_LOWPASS,
    PANEL_WAVE_POSE,
    PANEL_WAVE_PRECISION,
    PANEL_WAVE_READING,
    SEARCH_WAVE_SPEEDS_KN,
    SPEED_LOADS_LB,
    CandidateMetrics,
    LoadEvalMetrics,
    PoseGuides,
    _speed_indices,
    check_fast_waterline_hollow,
    check_geometric_proposal_gates,
    complete_deferred_panel_wave,
    evaluate_tier0_tier1,
    load_or_build_pose_guides,
    prepare_tier0_tier1_cpu,
)
from rsi.fidelity import (
    CfdMetrics,
    SeakeepingMetrics,
    evaluate_tier2_seakeeping,
)
from rsi.paired_cfd import (
    COLD_MODE,
    PAIRED_MODE,
    current_reference_key,
    evaluate_tier2_cfd_mode,
    expected_result_mode,
)
from rsi.gates import (
    CATCH_WIDTH_TOL_MM,
    FOOT_BOX_MIN_HEIGHT_M,
    FOOT_BOX_MIN_WIDTH_M,
    GATES_VERSION,
    GM_TOL_CM,
    KN_TOL_KN,
    GATED_LOADS_LB,
    L4_MIN_M,
    L_OA_MAX_M,
    LCB_225_TOL_MM,
    RACE_PACE_POWERS_W,
    USCA_4IN_MIN_PCT,
    WATERLINE_HOLLOW_MAX_DEG,
    GateRelaxation,
    GateReport,
    GateViolation,
    evaluate_gates,
)
from rsi.genome import DesignSpace, hull_to_vector, vector_to_hull

SCHEMA_VERSION = "1"
# Parts of the first surrogate-LP step that are proposed next to the full step.
LP_STEP_FRACTIONS: tuple[float, ...] = (0.75, 0.5, 0.25)

# How far inside each gate the surrogate LP aims, in the gate's own unit. A proposal comes from a
# linear model, so it is asked for this much spare. The gate itself stays in rsi.gates.
LP_GATE_MARGINS: dict[str, float] = {
    "l_oa_m": 0.0005,
    "usca_4in": 0.01,
    "l4_m": 0.0005,
    "wl_hollow": 0.0015,
    "entry_hollow": 0.02,
    "entry_pinch": 0.01,
    "b75_peak": 0.01,
    "k_min": 0.02,
    "dk_ds": 2.0,
    "foot_h": 0.0005,
    "foot_w": 0.0005,
    "lcb_225_mm": 0.5,
    "catch": 0.12,
}


def _lp_gate_margin(name: str) -> float:
    """Spare the LP asks for on one constraint; 0.0 where the LP bound is the gate itself."""
    return LP_GATE_MARGINS.get("catch" if name.startswith("catch_") else name, 0.0)
PARETO_OBJECTIVES: tuple[str, ...] = (
    "speed_gain_kn",
    "fairness_margin",
    "seakeeping_gain",
)


class ResumeStateError(ValueError):
    """Raised when campaign checkpoint artifacts are missing, corrupt, or incompatible."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token!r}")


def _load_json_strict(path: Path) -> Any:
    if not path.is_file():
        raise ResumeStateError(f"Required campaign file missing: {path}")
    try:
        raw = path.read_text(encoding="utf-8")
        return json.loads(raw, parse_constant=_reject_nonfinite)
    except Exception as exc:  # noqa: BLE001
        raise ResumeStateError(f"Corrupt JSON in {path}: {exc}") from exc


def write_json_atomic(path: Path, payload: Any) -> None:
    """Atomically write strict finite JSON (allow_nan=False) with fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def append_jsonl_atomic(path: Path, record: dict[str, Any]) -> None:
    """Append a single strict JSON line (allow_nan=False) and fsync."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, allow_nan=False) + "\n"
    with open(target, "a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def _git_head_sha(repo_dir: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    return "unknown"


def _git_is_dirty(repo_dir: Path) -> bool | None:
    """True when tracked files differ from HEAD, so a recorded SHA does not describe the code that ran."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            return bool(proc.stdout.strip())
    except Exception:  # noqa: BLE001
        pass
    return None


def _panel_solver_sha(repo_dir: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "log", "-n", "1", "--format=%H", "--", "rsi/panel_solver.py"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    return _git_head_sha(repo_dir)


def _gpu_versions() -> tuple[str | None, int | None]:
    try:
        import cupy as cp

        return str(cp.__version__), int(cp.cuda.runtime.runtimeGetVersion())
    except Exception:  # noqa: BLE001
        return None, None


def _collect_provenance(repo_root: Path, space: DesignSpace, baseline: BaselineReference, seed: int) -> dict[str, Any]:
    import kayakgen

    kayak_gen_root = Path(kayakgen.__file__).resolve().parents[1]
    space_json = json.dumps(space.to_dict(), sort_keys=True, allow_nan=False)
    space_hash = hashlib.sha256(space_json.encode("utf-8")).hexdigest()[:16]
    pw = baseline.panel_wave
    cupy_ver, cuda_ver = _gpu_versions()
    return {
        "seed": int(seed),
        "kayak_10_9_sha": _git_head_sha(repo_root),
        "kayak_10_9_dirty": _git_is_dirty(repo_root),
        "kayak_gen_sha": _git_head_sha(kayak_gen_root),
        "kayak_gen_dirty": _git_is_dirty(kayak_gen_root),
        "gates_version": GATES_VERSION,
        "design_space_hash": space_hash,
        "baseline_design_hash": baseline.design_hash,
        "panel_solver_sha": _panel_solver_sha(repo_root),
        "panel_solver_sha256": panel_solver_sha256(),
        "panel_grid_family": [list(g) for g in (pw.grid_family if pw else PANEL_WAVE_GRID_FAMILY)],
        "panel_precision": pw.precision if pw else PANEL_WAVE_PRECISION,
        "panel_linearisation": pw.linearisation if pw else PANEL_WAVE_LINEARISATION,
        # Gates version 17: the wave term's grid name, low-pass strength, reading and pose.
        "panel_grid_name": pw.grid_name if pw else PANEL_WAVE_GRID_NAME,
        "panel_lowpass": pw.lowpass if pw else PANEL_WAVE_LOWPASS,
        "panel_wave_reading": pw.reading if pw else PANEL_WAVE_READING,
        "panel_wave_pose": pw.pose if pw else PANEL_WAVE_POSE,
        "cupy_version": cupy_ver,
        "cuda_runtime_version": cuda_ver,
    }


def _composite_utility(objectives: dict[str, float]) -> float:
    # Speed at the race-pace powers (rsi.gates.RACE_PACE_POWERS_W) is primary; fairness & seakeeping
    # break ties. Stability is a floor only.
    spd = float(objectives.get("speed_gain_kn", -10.0))
    fair = float(objectives.get("fairness_margin", -10.0))
    seak = float(objectives.get("seakeeping_gain", 0.0))
    val = 2500.0 * spd + 10.0 * min(fair, 0.10) + 50.0 * seak
    return round(val if math.isfinite(val) else -1e6, 6)


def _violation_deficit(gate_report: GateReport) -> float:
    if gate_report.passed:
        return 0.0
    total = 0.0
    for v in gate_report.violations:
        if v.margin is not None and math.isfinite(float(v.margin)):
            total += max(0.0, -float(v.margin))
        else:
            total += 1.0
        total += 0.25
    return round(total, 6)


def _dominates(obj_a: dict[str, float], obj_b: dict[str, float]) -> bool:
    ge_all = True
    gt_one = False
    for key in PARETO_OBJECTIVES:
        va = float(obj_a.get(key, 0.0))
        vb = float(obj_b.get(key, 0.0))
        if va < vb - 1e-12:
            ge_all = False
            break
        if va > vb + 1e-12:
            gt_one = True
    return ge_all and gt_one


def _update_pareto_frontier(entries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute non-dominated feasible frontier, deduped by design_hash."""
    by_hash: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if entry.get("status") != "evaluated":
            continue
        d_hash = str(entry.get("design_hash", ""))
        if not d_hash:
            continue
        prev = by_hash.get(d_hash)
        has_tier2 = entry.get("tier2_seakeeping") is not None or entry.get("tier2_cfd") is not None
        if prev is None or has_tier2:
            by_hash[d_hash] = entry

    unique = [
        e for e in by_hash.values() if bool((e.get("gate_report") or {}).get("passed"))
    ]
    frontier: list[dict[str, Any]] = []
    for cand in unique:
        c_obj = cand["gate_report"]["objectives"]
        if any(_dominates(other["gate_report"]["objectives"], c_obj) for other in unique if other is not cand):
            continue
        frontier.append(cand)

    frontier.sort(
        key=lambda e: (
            1 if e.get("tier2_passed") else 0,
            _composite_utility(e["gate_report"]["objectives"]),
            str(e.get("candidate_id", "")),
        ),
        reverse=True,
    )
    return frontier


def _metrics_summary_for_ledger(metrics: CandidateMetrics) -> dict[str, Any]:
    return metrics.to_dict()


def _metrics_from_dict(raw: dict[str, Any]) -> CandidateMetrics:
    loads_raw = raw.get("loads")
    loads_obj: dict[int, LoadEvalMetrics] | None = None
    if isinstance(loads_raw, dict):
        loads_obj = {}
        for k, v in loads_raw.items():
            lb = int(k)
            gz_raw = v.get("gz_mm")
            gz = tuple(float(x) for x in gz_raw) if gz_raw is not None else None
            loads_obj[lb] = LoadEvalMetrics(
                load_lb=lb,
                t_cm=float(v["t_cm"]),
                draft_mm=float(v["draft_mm"]),
                bwl_cm=float(v["bwl_cm"]),
                wet_m2=float(v["wet_m2"]),
                gm_cm=float(v["gm_cm"]),
                gz_mm=(gz[0], gz[1], gz[2]) if gz is not None else None,
                lcg_m=float(v["lcg_m"]),
            )
    kn_raw = raw.get("kn_225")
    kn_obj = {int(k): float(v) for k, v in kn_raw.items()} if isinstance(kn_raw, dict) else None
    kn_ex_raw = raw.get("kn_225_exact")
    kn_ex_obj = {int(k): float(v) for k, v in kn_ex_raw.items()} if isinstance(kn_ex_raw, dict) else None
    kn265_raw = raw.get("kn_265")
    kn265_obj = {int(k): float(v) for k, v in kn265_raw.items()} if isinstance(kn265_raw, dict) else None
    kn265_ex_raw = raw.get("kn_265_exact")
    kn265_ex_obj = {int(k): float(v) for k, v in kn265_ex_raw.items()} if isinstance(kn265_ex_raw, dict) else None
    kn230_raw = raw.get("kn_230")
    kn230_obj = {int(k): float(v) for k, v in kn230_raw.items()} if isinstance(kn230_raw, dict) else None
    kn230_ex_raw = raw.get("kn_230_exact")
    kn230_ex_obj = {int(k): float(v) for k, v in kn230_ex_raw.items()} if isinstance(kn230_ex_raw, dict) else None
    mk_raw = raw.get("michell_kn_225")
    mk_obj = {int(k): float(v) for k, v in mk_raw.items()} if isinstance(mk_raw, dict) else None
    mk_ex_raw = raw.get("michell_kn_225_exact")
    mk_ex_obj = {int(k): float(v) for k, v in mk_ex_raw.items()} if isinstance(mk_ex_raw, dict) else None
    fr_raw = raw.get("friction_ratio")
    fr_obj = (
        {int(k): tuple(float(x) for x in v) for k, v in fr_raw.items()}
        if isinstance(fr_raw, dict)
        else None
    )

    def _by_load(name: str) -> dict[int, tuple[float, ...]] | None:
        val = raw.get(name)
        if not isinstance(val, dict):
            return None
        return {int(k): tuple(float(x) for x in v) for k, v in val.items()}

    readings_raw = raw.get("panel_wave_readings")
    readings_obj = (
        {int(k): dict(v) for k, v in readings_raw.items()} if isinstance(readings_raw, dict) else None
    )
    mesh_res = tuple(int(x) for x in raw.get("mesh_resolution", (441, 129)))
    return CandidateMetrics(
        valid=bool(raw.get("valid", False)),
        error=raw.get("error"),
        design_hash=str(raw.get("design_hash", "")),
        hull_json_path=str(raw.get("hull_json_path", "")),
        mesh_resolution=(mesh_res[0], mesh_res[1]),
        elapsed_s=float(raw.get("elapsed_s", 0.0)),
        skip_resistance=bool(raw.get("skip_resistance", False)),
        kg_equilibrium_draft_m=raw.get("kg_equilibrium_draft_m"),
        kg_sinkage_m=raw.get("kg_sinkage_m"),
        kg_wetted_surface_m2=raw.get("kg_wetted_surface_m2"),
        kg_gm0_m=raw.get("kg_gm0_m"),
        kg_lcb_frac=raw.get("kg_lcb_frac"),
        kg_rt_N=raw.get("kg_rt_N"),
        waterline_hollow_max_deg=raw.get("waterline_hollow_max_deg"),
        plan_hollow_max_deg=raw.get("plan_hollow_max_deg"),
        upper_hollow_max_deg=raw.get("upper_hollow_max_deg"),
        upper_knuckle_max_deg=raw.get("upper_knuckle_max_deg"),
        waterline_knuckle_max_deg=raw.get("waterline_knuckle_max_deg"),
        foot_clear_height_m=raw.get("foot_clear_height_m"),
        foot_clear_width_m=raw.get("foot_clear_width_m"),
        catch_zone_max_beam_m=raw.get("catch_zone_max_beam_m"),
        catch_zone_max_upper_beam_m=raw.get("catch_zone_max_upper_beam_m"),
        kg_high_angle_gz_mm=raw.get("kg_high_angle_gz_mm"),
        is_watertight=bool(raw.get("is_watertight", False)),
        is_volume=bool(raw.get("is_volume", False)),
        n_faces=int(raw.get("n_faces", 0)),
        outer_stl_sha256=raw.get("outer_stl_sha256"),
        z_min_m=raw.get("z_min_m"),
        l_oa_m=raw.get("l_oa_m"),
        b_oa_cm=raw.get("b_oa_cm"),
        l4_m=raw.get("l4_m"),
        b4_m=raw.get("b4_m"),
        sr_4in_exact=raw.get("sr_4in_exact"),
        sr_4in=raw.get("sr_4in"),
        usca_4in_pct_exact=raw.get("usca_4in_pct_exact"),
        usca_4in_pct=raw.get("usca_4in_pct"),
        catch_widths_mm=tuple(raw["catch_widths_mm"]) if raw.get("catch_widths_mm") is not None else None,
        catch_widths_own_lcg_mm=(
            tuple(raw["catch_widths_own_lcg_mm"])
            if raw.get("catch_widths_own_lcg_mm") is not None
            else None
        ),
        catch_beams_225_cm=raw.get("catch_beams_225_cm"),
        transition_dB_per_20cm=(
            tuple(raw["transition_dB_per_20cm"]) if raw.get("transition_dB_per_20cm") is not None else None
        ),
        has_surface_fairing=bool(raw.get("has_surface_fairing", False)),
        fwd_wl_max_turn_deg=raw.get("fwd_wl_max_turn_deg"),
        entry_zone_max_turn_deg=raw.get("entry_zone_max_turn_deg"),
        entry_hollow_depth_mm=raw.get("entry_hollow_depth_mm"),
        entry_pinch_max_deg=raw.get("entry_pinch_max_deg"),
        entry_hollow_height_m=raw.get("entry_hollow_height_m"),
        entry_hollow_aft_m=raw.get("entry_hollow_aft_m"),
        buttock_0075_peak_deg=raw.get("buttock_0075_peak_deg"),
        forebody_max_keel_groove_mm=raw.get("forebody_max_keel_groove_mm"),
        forebody_min_k=raw.get("forebody_min_k"),
        forebody_max_abs_dk_ds=raw.get("forebody_max_abs_dk_ds"),
        loads=loads_obj,
        kn_225=kn_obj,
        kn_225_exact=kn_ex_obj,
        kn_265=kn265_obj,
        kn_265_exact=kn265_ex_obj,
        kn_230=kn230_obj,
        kn_230_exact=kn230_ex_obj,
        friction_ratio=fr_obj,
        friction_formula_N=_by_load("friction_formula_N"),
        friction_change_N=_by_load("friction_change_N"),
        friction_debit_N=_by_load("friction_debit_N"),
        panel_wave_readings=readings_obj,
        wave_model=raw.get("wave_model"),
        wave_backend=raw.get("wave_backend"),
        panel_rw_225_N=(
            tuple(None if x is None else float(x) for x in raw["panel_rw_225_N"])
            if raw.get("panel_rw_225_N") is not None
            else None
        ),
        michell_rw_225_N=tuple(float(x) for x in raw["michell_rw_225_N"]) if raw.get("michell_rw_225_N") is not None else None,
        michell_kn_225=mk_obj,
        michell_kn_225_exact=mk_ex_obj,
        shell_area_m2=raw.get("shell_area_m2"),
        aft_coaming_above_225wl_cm=raw.get("aft_coaming_above_225wl_cm"),
        rear_deck_above_225wl_cm=raw.get("rear_deck_above_225wl_cm"),
        rejected_stage=raw.get("rejected_stage"),
        stage_seconds=raw.get("stage_seconds"),
        panel_loads_skipped=(
            tuple(int(lb) for lb in raw["panel_loads_skipped"])
            if raw.get("panel_loads_skipped") is not None
            else None
        ),
    )


def _gate_report_from_dict(raw: dict[str, Any]) -> GateReport:
    violations = tuple(
        GateViolation(
            gate=str(v["gate"]),
            message=str(v["message"]),
            actual=v.get("actual"),
            limit=v.get("limit"),
            margin=v.get("margin"),
        )
        for v in raw.get("violations", ())
    )
    return GateReport(
        passed=bool(raw.get("passed", False)),
        violations=violations,
        margins={str(k): float(v) for k, v in (raw.get("margins") or {}).items()},
        objectives={str(k): float(v) for k, v in (raw.get("objectives") or {}).items()},
        reported={
            str(k): (None if v is None else v if isinstance(v, str) else float(v))
            for k, v in (raw.get("reported") or {}).items()
        },
    )


_WORKER_BASELINES: dict[str, BaselineReference] = {}


def _set_blas_env_single_thread() -> None:
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"


def _init_eval_worker() -> None:
    """Pin BLAS/OpenMP threads to 1 and hide GPUs so worker processes never open CUDA contexts.

    The GPU stays visible only when the workers are asked to solve on it themselves.
    """
    if _panel_in_workers_mode() != "cupy":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _set_blas_env_single_thread()
    with contextlib.suppress(Exception):
        maps_text = Path("/proc/self/maps").read_text(encoding="utf-8")
        libs = sorted({ln.split()[-1] for ln in maps_text.splitlines() if "openblas" in ln.lower()})
        for lib_path in libs:
            lib = ctypes.CDLL(lib_path)
            for sym in (
                "scipy_openblas_set_num_threads64_",
                "scipy_openblas_set_num_threads",
                "openblas_set_num_threads",
            ):
                fn = getattr(lib, sym, None)
                if fn is not None:
                    fn.argtypes = [ctypes.c_int]
                    fn(1)


PANEL_IN_WORKERS_ENV = "KAYAK_RSI_PANEL_IN_WORKERS"


def _panel_in_workers_mode() -> str | None:
    """Backend for a panel solve inside each worker, or None to defer it to the parent (default).

    ``KAYAK_RSI_PANEL_IN_WORKERS=numpy`` (or ``1``): each worker solves on the host, one thread.
    Measured on an 8-core host with no GPU: 44 s a hull in the parent on all cores, 149 s on one
    thread, so sixteen workers carry sixteen hulls at once instead of queueing behind one solve.
    ``KAYAK_RSI_PANEL_IN_WORKERS=cupy``: each worker opens its own CUDA context and solves on the
    GPU. Only for a card that is not shared: a context costs about 300 MiB and a solve over 1 GiB,
    per worker. Measured on a 48 GiB card: 4.1 s a hull when solved one at a time in the parent,
    against 14 s for the CPU stage that 24 workers run in parallel.
    """
    raw = os.environ.get(PANEL_IN_WORKERS_ENV, "").strip().lower()
    if raw in ("", "0", "false", "no"):
        return None
    if raw in ("1", "true", "yes", "numpy"):
        return "numpy"
    if raw == "cupy":
        return "cupy"
    raise ValueError(f"{PANEL_IN_WORKERS_ENV} must be numpy or cupy, got {raw!r}")


GPU_PANEL_PROCS_ENV = "KAYAK_RSI_GPU_PANEL_PROCS"


def _gpu_panel_procs() -> int:
    """Processes that share each GPU for the deferred panel solves (default 1).

    A panel solve spends most of its time on the host side (assembling the influence matrices) and
    only about a second on the GPU, so one solver process leaves both the card and the other cores
    idle: in campaign k109_rsi_v13_cloud the solves for the hulls that passed the cheap gates ran
    one after another in the parent while 24 workers waited. With this set to K >= 2, K processes
    per GPU take those solves in turn. Each process keeps its own GPU memory pool, so K is bounded
    by the card: solving in every evaluation worker (KAYAK_RSI_PANEL_IN_WORKERS=cupy) filled a
    24 GB card with 9 GB free and stalled.
    """
    raw = os.environ.get(GPU_PANEL_PROCS_ENV, "").strip()
    if not raw:
        return 1
    try:
        n = int(raw)
    except ValueError as exc:
        raise ValueError(f"{GPU_PANEL_PROCS_ENV} must be an integer >= 1, got {raw!r}") from exc
    if n < 1:
        raise ValueError(f"{GPU_PANEL_PROCS_ENV} must be an integer >= 1, got {raw!r}")
    return n


def _gpu_executor_devices(gpu_devices: tuple[int, ...] | None, procs_per_device: int) -> tuple[int, ...]:
    """CUDA device id for each solver process: empty when the parent should solve by itself.

    The parent solves on the default device, which is device 0. So it may take the solves only
    when the one device asked for is device 0 (or none was asked for). A run sent to another card
    with one solver process gets one solver process on that card: on a two-card node, 2026-12-01,
    every chain started with ``--gpu-devices 1`` and one process solved on device 0, which was
    full while device 1 stood idle.
    """
    devices = tuple(gpu_devices) if gpu_devices else ((0,) if procs_per_device >= 2 else ())
    if len(devices) * procs_per_device < 2 and devices in ((), (0,)):
        return ()
    return tuple(d for d in devices for _ in range(procs_per_device))


def _wave_kwargs(wave_raw: dict[str, Any] | None) -> dict[str, Any]:
    """Keyword arguments of the search's wave term for rsi.evaluator (gates version 18).

    ``wave_raw`` is what run_campaign hands a worker: ``speeds_kn`` (SEARCH_WAVE_SPEEDS_KN),
    ``guides`` (PoseGuides.to_dict(), or None for an unguided evaluation such as the baseline's)
    and ``reuse_lu``. None gives no arguments: the full, unguided wave term.
    """
    if wave_raw is None:
        return {}
    guides = wave_raw.get("guides")
    return {
        "wave_speeds_kn": tuple(float(v) for v in wave_raw["speeds_kn"]),
        "pose_guides": None if guides is None else PoseGuides.from_dict(guides),
        "reuse_lu": bool(wave_raw.get("reuse_lu", False)),
    }


def _prescreen_and_evaluate_cpu(
    hull_json: str,
    cand_dir_str: str,
    repo_root_str: str,
    skip_resistance: bool,
    pre_screen: bool,
    relax_raw: dict[str, Any] | None = None,
    other_loads: str = "solve",
    wave_raw: dict[str, Any] | None = None,
) -> tuple[CandidateMetrics, tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]] | None]:
    """Worker-safe CPU stage: Tier 0/1 geometry, hydrostatics, GZ, local friction, Michell.

    ``other_loads`` and ``wave_raw`` (_wave_kwargs) matter only when the panel solve runs in this
    worker (_panel_in_workers_mode); see rsi.evaluator.complete_deferred_panel_wave.
    """
    hull = Hull.model_validate_json(hull_json)
    cand_dir = Path(cand_dir_str)
    cand_dir.mkdir(parents=True, exist_ok=True)
    baseline = _WORKER_BASELINES.get(repo_root_str)
    if baseline is None:
        baseline = load_baseline_reference(Path(repo_root_str))
        _WORKER_BASELINES[repo_root_str] = baseline

    # The panel solve is deferred to the parent so that one process owns the GPU: on a shared card
    # there is no room for a CUDA context per worker. Two cases want it in the workers instead
    # (see _panel_in_workers_mode): a host with no GPU, where the parent would solve one hull at a
    # time on numpy, and a host with a whole large card, where one hull at a time in the parent
    # leaves the workers waiting on it.
    mode = _panel_in_workers_mode()
    relax_obj = GateRelaxation.from_dict(relax_raw) if relax_raw is not None else None
    return prepare_tier0_tier1_cpu(
        hull,
        cand_dir,
        baseline,
        skip_resistance=skip_resistance,
        fast_tier0=pre_screen,
        defer_panel_wave=mode is None,
        gate_relaxation=relax_obj,
        stop_early=True,
        include_michell=False,
        skip_tier0_hydro_gz=True,
        **({} if mode is None else {"panel_backend": mode, "panel_other_loads": other_loads, **_wave_kwargs(wave_raw)}),
    )


def parse_gpu_devices(raw: str | None) -> tuple[int, ...] | None:
    """Parse a comma-separated list of CUDA device indices into a deduplicated tuple."""
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    devices: list[int] = []
    for part in text.split(","):
        tok = part.strip()
        if not tok:
            raise ValueError(f"Empty GPU device entry in {raw!r}")
        try:
            dev = int(tok)
        except ValueError as exc:
            raise ValueError(f"Invalid GPU device index {tok!r} in {raw!r}") from exc
        if dev < 0:
            raise ValueError(f"GPU device index must be >= 0, got {dev}")
        if dev in devices:
            raise ValueError(f"Duplicate GPU device index {dev} in {raw!r}")
        devices.append(dev)
    return tuple(devices)


def _init_gpu_worker(cuda_device_id: int) -> None:
    """Pin one worker process to a single physical CUDA device for panel solves."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(int(cuda_device_id))
    _set_blas_env_single_thread()


def _complete_panel_wave_worker(
    metrics: CandidateMetrics,
    V: np.ndarray,
    F: np.ndarray,
    rf_map: dict[int, np.ndarray],
    repo_root_str: str,
    gpu_device: int | None,
    relax_raw: dict[str, Any] | None = None,
    other_loads: str = "solve",
    wave_raw: dict[str, Any] | None = None,
) -> CandidateMetrics:
    baseline = _WORKER_BASELINES.get(repo_root_str)
    if baseline is None:
        baseline = load_baseline_reference(Path(repo_root_str))
        _WORKER_BASELINES[repo_root_str] = baseline
    relax_obj = GateRelaxation.from_dict(relax_raw) if relax_raw is not None else None
    return complete_deferred_panel_wave(
        metrics,
        V,
        F,
        rf_map,
        baseline,
        gpu_device=gpu_device,
        other_loads=other_loads,
        gate_relaxation=relax_obj,
        **_wave_kwargs(wave_raw),
    )


def _check_geometric_worker(
    hull_json: str,
    repo_root_str: str,
    relax_raw: dict[str, Any] | None = None,
) -> tuple[bool, tuple[str, ...], dict[str, Any]]:
    hull = Hull.model_validate_json(hull_json)
    baseline = _WORKER_BASELINES.get(repo_root_str)
    if baseline is None:
        baseline = load_baseline_reference(Path(repo_root_str))
        _WORKER_BASELINES[repo_root_str] = baseline
    relax_obj = GateRelaxation.from_dict(relax_raw) if relax_raw is not None else None
    return check_geometric_proposal_gates(hull, baseline, gate_relaxation=relax_obj)


def _prescreen_and_evaluate(
    hull_json: str,
    cand_dir_str: str,
    repo_root_str: str,
    skip_resistance: bool,
    pre_screen: bool,
    gpu_device: int | None = None,
    relax_raw: dict[str, Any] | None = None,
    other_loads: str = "solve",
    wave_raw: dict[str, Any] | None = None,
) -> CandidateMetrics:
    """Worker-safe evaluation: fast single-pass Tier 0 gate + Tier 1 (``wave_raw``: _wave_kwargs)."""
    hull = Hull.model_validate_json(hull_json)
    cand_dir = Path(cand_dir_str)
    cand_dir.mkdir(parents=True, exist_ok=True)
    baseline = _WORKER_BASELINES.get(repo_root_str)
    if baseline is None:
        baseline = load_baseline_reference(Path(repo_root_str))
        _WORKER_BASELINES[repo_root_str] = baseline

    relax_obj = GateRelaxation.from_dict(relax_raw) if relax_raw is not None else None
    return evaluate_tier0_tier1(
        hull,
        cand_dir,
        baseline,
        skip_resistance=skip_resistance,
        fast_tier0=pre_screen,
        gpu_device=gpu_device,
        gate_relaxation=relax_obj,
        stop_early=True,
        include_michell=False,
        skip_tier0_hydro_gz=True,
        panel_other_loads=other_loads,
        **_wave_kwargs(wave_raw),
    )


# CampaignConfig.search_loads: the loads whose panel-wave curve the search computes for a candidate.
# "all": every load of rsi.evaluator.SPEED_LOADS_LB (the loads no gate reads only once the hull
# has passed the gates). "gated": only rsi.gates.GATED_LOADS_LB (225 lb); the 230 and 265 lb
# tables of every candidate are left None, named in panel_loads_skipped, and computed later for
# the hulls that go to verification (verify-finalists, compare, promote). No gate, objective or
# proposal step reads the 230 and 265 lb values, so the search is the same either way, with one
# difference: a hull that the solver would refuse at 230 or 265 lb is invalid under "all" and is
# found only at verification under "gated". The baseline and the seed hull always get every load.
SEARCH_LOADS = ("all", "gated")
_CANDIDATE_OTHER_LOADS = {"all": "if_gates_pass", "gated": "skip"}


@dataclass(frozen=True)
class CampaignConfig:
    """Configuration for a recursive self-improvement campaign."""

    iterations: int = 5
    population: int = 6
    seed: int = 42
    work_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("KAYAK109_WORK_DIR")
            or (Path.home() / ".cache" / "kayak-10-9" / "work")
        )
    )
    tier2_top: int = 0
    workers: int = 1
    resume: bool = False
    seed_hull_path: Path | None = None
    skip_resistance: bool = False
    quick_tier2: bool = False
    cfd_dry_run: bool = False
    tier2_n_jobs: int = 6
    pre_screen: bool = True
    frozen_groups: tuple[str, ...] = ()
    # "paired": candidate against the baseline on one mesh from one flow state (rsi.paired_cfd).
    # "cold": each hull meshed alone and run from rest (the earlier screen).
    cfd_mode: str = "paired"
    gpu_devices: tuple[int, ...] | None = None
    proposal_gate_repair: bool = False
    stop_patience_iters: int = 0
    stop_min_gain_kn: float = 0.0005
    gate_relaxation: GateRelaxation | None = None
    # Loads whose panel-wave curve the search computes for each candidate (SEARCH_LOADS).
    search_loads: str = "all"
    # Gates version 18: the search's wave curve is SEARCH_WAVE_SPEEDS_KN, and each candidate's
    # pose iteration starts and steps from the baseline's (rsi.evaluator.build_pose_guides, kept in
    # <work_dir>/pose_guides.json). The baseline itself is evaluated unguided. wave_guide=False
    # evaluates every candidate unguided. reuse_lu is rsi.panel_batch's option, on in the search
    # (rsi.gates, version 18 (d)); the baseline is solved with fresh factorisations.
    wave_guide: bool = True
    reuse_lu: bool = True
    # Where the pose guides are kept: None is <work_dir>/pose_guides.json. A deep search of many
    # stages and seed chains names one file for all of them; the key in the file decides whether
    # it is reused (rsi.evaluator.load_or_build_pose_guides).
    pose_guides_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "iterations": self.iterations,
            "population": self.population,
            "seed": self.seed,
            "work_dir": str(self.work_dir),
            "tier2_top": self.tier2_top,
            "workers": self.workers,
            "resume": self.resume,
            "seed_hull_path": str(self.seed_hull_path) if self.seed_hull_path is not None else None,
            "skip_resistance": self.skip_resistance,
            "quick_tier2": self.quick_tier2,
            "cfd_dry_run": self.cfd_dry_run,
            "tier2_n_jobs": self.tier2_n_jobs,
            "pre_screen": self.pre_screen,
            "frozen_groups": list(self.frozen_groups),
            "cfd_mode": self.cfd_mode,
            "gpu_devices": list(self.gpu_devices) if self.gpu_devices is not None else None,
            "proposal_gate_repair": self.proposal_gate_repair,
            "stop_patience_iters": self.stop_patience_iters,
            "stop_min_gain_kn": self.stop_min_gain_kn,
            "search_loads": self.search_loads,
            "wave_guide": self.wave_guide,
            "reuse_lu": self.reuse_lu,
            "pose_guides_path": str(self.pose_guides_path) if self.pose_guides_path is not None else None,
            "gate_relaxation": (
                self.gate_relaxation.to_dict() if self.gate_relaxation is not None else None
            ),
        }


@dataclass(frozen=True)
class LedgerEntry:
    """Single durable entry in ledger.jsonl."""

    candidate_id: str
    iteration: int
    index: int
    timestamp_utc: str
    status: str
    design_hash: str
    hull_path: str | None
    vector: list[float]
    metrics: dict[str, Any] | None
    gate_report: dict[str, Any] | None
    diagnosis: dict[str, Any]
    provenance: dict[str, Any]
    utility_score: float = -1e6
    violation_deficit: float = 0.0
    rejected_stage: str | None = None
    stage_seconds: dict[str, float] | None = None
    tier2_seakeeping: dict[str, Any] | None = None
    tier2_cfd: dict[str, Any] | None = None
    tier2_passed: bool = False
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        # An entry is read back from JSON on resume, where every tuple has become a list. Hold that
        # same shape in the running process, so code that reads entries (the surrogate LP checks
        # for lists) cannot work after a reload and silently do nothing in a live run.
        return json.loads(json.dumps(asdict(self)))


@dataclass(frozen=True)
class CampaignState:
    """Checkpoint state stored in state.json."""

    status: str
    seed: int
    rng_state: dict[str, Any]
    target_iterations: int
    completed_iterations: int
    population: int
    tier2_top: int
    tier2_completed: bool
    baseline_evaluated: bool
    mu: list[float]
    sigma: list[float]
    evaluated_hashes: list[str]
    provenance: dict[str, Any]
    adaptation_hints: dict[str, Any] = field(default_factory=lambda: AdaptationHints().to_dict())
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CampaignResult:
    """Summary returned by run_campaign and run_smoke."""

    work_dir: str
    status: str
    seed: int
    completed_iterations: int
    target_iterations: int
    total_evaluations: int
    feasible_count: int
    pareto_count: int
    best_candidate_id: str | None
    best_design_hash: str | None
    best_hull_path: str | None
    pareto_front: list[dict[str, Any]]
    tier2_verified: dict[str, Any]
    provenance: dict[str, Any]
    artifacts: dict[str, str]
    wave_summary: dict[str, Any] = field(default_factory=dict)
    proposal_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _summarize_wave_runs(eval_entries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_key: dict[str, dict[str, Any]] = {}
    for entry in eval_entries:
        key = str(entry.get("design_hash") or entry.get("candidate_id") or "")
        if key:
            by_key[key] = entry
    backends: dict[str, int] = {}
    fallback_count = 0
    refused_count = 0
    for entry in by_key.values():
        metrics = entry.get("metrics") or {}
        bk = metrics.get("wave_backend")
        bk_key = str(bk) if bk else "none"
        backends[bk_key] = backends.get(bk_key, 0) + 1
        if bk == "cupy+numpy":
            fallback_count += 1
        err = str(metrics.get("error") or "")
        if not metrics.get("valid") and "panel_wave_refused" in err:
            refused_count += 1
    return {
        "wave_backend_counts": dict(sorted(backends.items())),
        "gpu_fallback_count": fallback_count,
        "panel_wave_refused_count": refused_count,
    }


def _propose_candidate_vectors(
    rng: np.random.Generator,
    population: int,
    space: DesignSpace,
    mu: list[float],
    sigma: list[float],
    hints: AdaptationHints,
    pareto_vectors: list[list[float]],
    best_near_vec: list[float] | None,
    *,
    frozen_groups: Sequence[str] = (),
) -> list[tuple[list[float], str]]:
    """Deterministically propose candidate vectors using multi-strategy RSI search."""
    d_dim = len(space.params)
    frozen_set = set(frozen_groups)
    active_groups = [g for g in PARAMETER_GROUPS if g not in frozen_set]
    non_frozen_idx = [i for i, spec in enumerate(space.params) if spec.group not in frozen_set]
    if not non_frozen_idx:
        raise ValueError("Cannot freeze all parameter groups")
    by_group: dict[str, list[int]] = {g: [] for g in PARAMETER_GROUPS}
    for idx, spec in enumerate(space.params):
        by_group.setdefault(spec.group, []).append(idx)

    group_scales = hints.group_scales
    eff_sigma = [
        float(sigma[i]) * float(group_scales.get(spec.group, 1.0))
        for i, spec in enumerate(space.params)
    ]

    proposals: list[tuple[list[float], str]] = []
    max_attempts = max(population * 3, population + 4)

    # An avoid bound is one infeasible hull's value of a single parameter, applied below as a limit
    # on that parameter for every proposal. The gate that hull failed depends on other parameters
    # too, so a feasible hull can lie on the "avoided" side. When one does, the bound is not a real
    # limit, and a proposal is held to the feasible hull's value instead. Without this, a bound
    # that excludes the incumbent moves the whole population off it: in k109_rsi_v3 all 12 hulls
    # of every second iteration got one beam, 0.6 mm under the incumbent's, and failed stability.
    feas_lo = [min(v[i] for v in pareto_vectors) for i in range(d_dim)] if pareto_vectors else None
    feas_hi = [max(v[i] for v in pareto_vectors) for i in range(d_dim)] if pareto_vectors else None
    feas_abs = [max(abs(v[i]) for v in pareto_vectors) for i in range(d_dim)] if pareto_vectors else None

    for attempt in range(max_attempts):
        if len(proposals) >= max_attempts:
            break

        # Choose rank-weighted elite parent vector
        if pareto_vectors:
            if rng.random() < 0.70:
                p_weights = np.array(
                    [1.0 / (k + 2.0) for k in range(len(pareto_vectors))], dtype=float
                )
                p_weights /= p_weights.sum()
                p_idx = int(rng.choice(len(pareto_vectors), p=p_weights))
                parent = list(pareto_vectors[p_idx])
            else:
                parent = list(mu)
        elif best_near_vec is not None and rng.random() < 0.65:
            parent = list(best_near_vec)
        else:
            parent = list(mu)

        u = float(rng.random())
        cand = list(parent)

        if u < 0.42:
            # Sparse group-local / coordinate perturbation (preserves tight coupled margins)
            strategy = "sparse_group"
            if active_groups and rng.random() < 0.60:
                max_g = min(2, len(active_groups))
                n_grp = int(rng.integers(1, max_g + 1))
                chosen_groups = rng.choice(active_groups, size=n_grp, replace=False)
                active_idx = [i for g in chosen_groups for i in by_group.get(str(g), [])]
                if not active_idx:
                    active_idx = list(non_frozen_idx)
                elif len(active_idx) > 5:
                    k_sub = int(rng.integers(2, 6))
                    active_idx = [int(x) for x in rng.choice(active_idx, size=k_sub, replace=False)]
            else:
                k_lo = min(2, len(non_frozen_idx))
                k_hi = min(5, len(non_frozen_idx))
                k_sub = int(rng.integers(k_lo, k_hi + 1))
                active_idx = [int(x) for x in rng.choice(non_frozen_idx, size=k_sub, replace=False)]

            for idx in active_idx:
                cand[idx] += float(rng.normal(0.0, 1.0)) * eff_sigma[idx]

        elif u < 0.78:
            # Diagnostic-guided directional step + small orthogonal jitter
            strategy = "diagnostic_steered"
            dirs = hints.preferred_directions
            for idx, spec in enumerate(space.params):
                if spec.group in frozen_set:
                    continue
                d_val = float(dirs.get(spec.name, 0.0))
                if abs(d_val) > 0.05:
                    step_mag = float(rng.uniform(0.30, 1.15))
                    cand[idx] += d_val * eff_sigma[idx] * step_mag
                elif spec.name == "draft_a1" and "draft_a1" in hints.avoid_bounds:
                    cand[idx] *= 0.25
            k_jit = int(rng.integers(1, min(4, len(non_frozen_idx)) + 1))
            jit_idx = [int(x) for x in rng.choice(non_frozen_idx, size=k_jit, replace=False)]
            for idx in jit_idx:
                cand[idx] += float(rng.normal(0.0, 0.45)) * eff_sigma[idx]

        else:
            # Subspace elite crossover + light local jitter
            strategy = "elite_crossover"
            if len(pareto_vectors) >= 2:
                p2_weights = np.array(
                    [1.0 / (k + 2.0) for k in range(len(pareto_vectors))], dtype=float
                )
                p2_weights /= p2_weights.sum()
                p2_idx = int(rng.choice(len(pareto_vectors), p=p2_weights))
                other = pareto_vectors[p2_idx]
                m_lo = min(4, len(non_frozen_idx))
                m_hi = min(9, len(non_frozen_idx))
                k_mask = int(rng.integers(m_lo, m_hi + 1))
                mask_idx = [int(x) for x in rng.choice(non_frozen_idx, size=k_mask, replace=False)]
                alpha = float(rng.uniform(0.35, 0.85))
                for idx in mask_idx:
                    cand[idx] = parent[idx] + alpha * (other[idx] - parent[idx])
            j_lo = min(2, len(non_frozen_idx))
            j_hi = min(4, len(non_frozen_idx))
            k_jit = int(rng.integers(j_lo, j_hi + 1))
            jit_idx = [int(x) for x in rng.choice(non_frozen_idx, size=k_jit, replace=False)]
            for idx in jit_idx:
                cand[idx] += float(rng.normal(0.0, 0.30)) * eff_sigma[idx]

        # Respect diagnostic avoid_bounds hints softly before clamping
        for idx, spec in enumerate(space.params):
            if spec.group in frozen_set:
                cand[idx] = mu[idx]
                continue
            rule = hints.avoid_bounds.get(spec.name)
            if not rule:
                continue
            side = rule.get("side")
            lim = rule.get("limit")
            if side == "away_from_nonzero" and isinstance(lim, (int, float)):
                if abs(cand[idx]) > float(lim):
                    if feas_abs is not None and feas_abs[idx] >= float(lim):
                        if abs(cand[idx]) > feas_abs[idx]:
                            cand[idx] = math.copysign(feas_abs[idx], cand[idx])
                    else:
                        cand[idx] = math.copysign(float(lim) * 0.25, cand[idx])
            elif side == "lower" and isinstance(lim, (int, float)) and cand[idx] < float(lim):
                if feas_lo is not None and feas_lo[idx] <= float(lim):
                    cand[idx] = max(cand[idx], feas_lo[idx])
                else:
                    cand[idx] = float(lim) + 0.1 * spec.scale
            elif side == "upper" and isinstance(lim, (int, float)) and cand[idx] > float(lim):
                if feas_hi is not None and feas_hi[idx] >= float(lim):
                    cand[idx] = min(cand[idx], feas_hi[idx])
                else:
                    cand[idx] = float(lim) - 0.1 * spec.scale

        clamped = space.clamp(cand)
        # Ensure we didn't produce an exact zero-step copy of parent on attempt
        if attempt < max_attempts - 1 and all(abs(a - b) <= 1e-12 for a, b in zip(clamped, parent)):
            idx = int(rng.choice(non_frozen_idx))
            clamped[idx] = space.clamp(
                [
                    clamped[j] + (eff_sigma[j] * (1.0 if rng.random() >= 0.5 else -1.0) if j == idx else 0.0)
                    for j in range(d_dim)
                ]
            )[idx]

        proposals.append((clamped, strategy))

    return proposals


def _build_surrogate_dataset(
    space: DesignSpace,
    baseline: BaselineReference,
    ledger_entries: Sequence[dict[str, Any]],
    *,
    gate_relaxation: GateRelaxation | None = None,
) -> tuple[np.ndarray, list[tuple[str, float | None, float | None, np.ndarray]]] | None:
    """Extract unique evaluated feature matrix and bounded linear constraint targets."""
    d_dim = len(space.params)
    by_hash: dict[str, dict[str, Any]] = {}
    for entry in ledger_entries:
        if entry.get("status") != "evaluated":
            continue
        d_hash = str(entry.get("design_hash", ""))
        vec = entry.get("vector")
        m = entry.get("metrics")
        if (
            not d_hash
            or not isinstance(vec, list)
            or len(vec) != d_dim
            or not isinstance(m, dict)
            or not m.get("valid")
            or m.get("skip_resistance")
        ):
            continue
        if (
            not isinstance(m.get("kn_225_exact"), dict)
            or not isinstance(m.get("loads"), dict)
            or not isinstance(m.get("catch_widths_mm"), list)
            or m.get("usca_4in_pct_exact") is None
            or m.get("l_oa_m") is None
            or m.get("waterline_hollow_max_deg") is None
            or m.get("foot_clear_height_m") is None
            or m.get("foot_clear_width_m") is None
        ):
            continue
        by_hash[d_hash] = entry

    rows = list(by_hash.values())
    if len(rows) < d_dim + 12:
        return None

    X = np.array([[float(v) for v in r["vector"]] for r in rows], dtype=float)
    base_225 = baseline.kn_225_exact or baseline.kn_225
    base_lcg_225 = baseline.loads[225].lcg_m if 225 in baseline.loads else None

    targets: list[tuple[str, float | None, float | None, list[float]]] = []

    def _add(name: str, lo: float | None, hi: float | None, fn: Callable[[dict[str, Any]], float]) -> None:
        try:
            vals = [float(fn(r["metrics"])) for r in rows]
        except (KeyError, TypeError, ValueError):
            return
        if all(math.isfinite(v) for v in vals):
            targets.append((name, lo, hi, vals))

    def _rdelta(gate_name: str) -> float:
        return gate_relaxation.delta_for(gate_name) if gate_relaxation is not None else 0.0

    for pw in (40, 60, 90, 120):
        _add(f"kn_225_{pw}", float(base_225[pw]) - 0.85 * KN_TOL_KN, None, lambda m, k=str(pw): m["kn_225_exact"][k])
    # Only gated quantities are constrained: speeds and stability at the other loads, and the
    # Sound Rowers ratio, are reported metrics since gates version 9.
    _add("l_oa_m", None, L_OA_MAX_M + _rdelta("l_oa_m_max") - _lp_gate_margin("l_oa_m"), lambda m: m["l_oa_m"])
    _add("usca_4in", USCA_4IN_MIN_PCT - _rdelta("usca_4in_pct_min") + _lp_gate_margin("usca_4in"), None, lambda m: m["usca_4in_pct_exact"])
    _add("l4_m", L4_MIN_M - _rdelta("l4_m_min") + _lp_gate_margin("l4_m"), None, lambda m: m["l4_m"])
    _add("wl_hollow", None, WATERLINE_HOLLOW_MAX_DEG + _rdelta("kayakgen_waterline_hollow") - _lp_gate_margin("wl_hollow"), lambda m: m["waterline_hollow_max_deg"])
    _add("entry_hollow", None, baseline.fairness.entry_hollow_depth_max_mm + _rdelta("entry_hollow_depth_mm") - _lp_gate_margin("entry_hollow"), lambda m: m["entry_hollow_depth_mm"])
    _add("entry_pinch", None, baseline.fairness.entry_pinch_max_deg + _rdelta("entry_pinch_deg") - _lp_gate_margin("entry_pinch"), lambda m: m["entry_pinch_max_deg"])
    _add("b75_peak", None, baseline.fairness.buttock_0075_peak_max_deg + _rdelta("buttock_0075_peak_deg") - _lp_gate_margin("b75_peak"), lambda m: m["buttock_0075_peak_deg"])
    _add("keel_groove", None, baseline.fairness.forebody_keel_groove_max_mm + _rdelta("forebody_keel_groove_mm"), lambda m: m["forebody_max_keel_groove_mm"])
    _add("k_min", baseline.fairness.forebody_k_min_per_m - _rdelta("forebody_k_min") + _lp_gate_margin("k_min"), None, lambda m: m["forebody_min_k"])
    _add("dk_ds", None, baseline.fairness.forebody_dk_ds_max_per_m2 + _rdelta("forebody_dk_ds_max") - _lp_gate_margin("dk_ds"), lambda m: m["forebody_max_abs_dk_ds"])
    _add("foot_h", FOOT_BOX_MIN_HEIGHT_M + _lp_gate_margin("foot_h"), None, lambda m: m["foot_clear_height_m"])
    _add("foot_w", FOOT_BOX_MIN_WIDTH_M + _lp_gate_margin("foot_w"), None, lambda m: m["foot_clear_width_m"])
    if base_lcg_225 is not None:
        lcb_lim = LCB_225_TOL_MM + _rdelta("lcb_225_mm") - _lp_gate_margin("lcb_225_mm")
        _add("lcb_225_mm", -lcb_lim, lcb_lim, lambda m: (m["loads"]["225"]["lcg_m"] - base_lcg_225) * 1000.0)
    base_floors = getattr(baseline, "floors", None)
    base_catch = (
        base_floors.catch_widths_mm if base_floors is not None else baseline.catch_widths_mm
    )
    for k_idx, base_cw in enumerate(base_catch):
        _add(f"catch_{k_idx}", None, float(base_cw) + (CATCH_WIDTH_TOL_MM + _rdelta("catch_width_mm") - _lp_gate_margin("catch")), lambda m, i=k_idx: m["catch_widths_mm"][i])
    for lb, b_ld in baseline.loads.items():
        if lb not in GATED_LOADS_LB:
            continue
        if lb == 225 and base_floors is not None:
            base_gm = float(base_floors.gm_225_cm_exact)
            base_gz = base_floors.gz_225_mm
        else:
            base_gm = float(b_ld.gm_cm_exact if b_ld.gm_cm_exact is not None else b_ld.gm_cm)
            base_gz = b_ld.gz_mm
        _add(f"gm_{lb}", base_gm - 0.5 * GM_TOL_CM - _rdelta("gm_225_cm"), None, lambda m, lb_key=str(lb): m["loads"][lb_key]["gm_cm"])
        for g_idx, g_base in enumerate(base_gz):
            gz_deg = (10, 20, 30)[g_idx]
            _add(
                f"gz_{lb}_{g_idx}",
                float(g_base) - _rdelta(f"gz_{lb}_{gz_deg}_mm"),
                None,
                lambda m, lb_key=str(lb), i=g_idx: m["loads"][lb_key]["gz_mm"][i],
            )

    return X, [(name, lo, hi, np.array(vals, dtype=float)) for name, lo, hi, vals in targets]


def _propose_surrogate_lp_vectors(
    space: DesignSpace,
    baseline: BaselineReference,
    ledger_entries: Sequence[dict[str, Any]],
    anchor_vec: list[float],
    *,
    frozen_groups: Sequence[str] = (),
    gate_relaxation: GateRelaxation | None = None,
) -> list[tuple[list[float], str]]:
    """Propose local LP steps maximizing race-pace speed (RACE_PACE_POWERS_W) along linearized feasible gates."""
    dataset = _build_surrogate_dataset(
        space,
        baseline,
        ledger_entries,
        gate_relaxation=gate_relaxation,
    )
    if dataset is None:
        return []
    X, specs = dataset
    obj_names = [f"kn_225_{pw}" for pw in RACE_PACE_POWERS_W]
    if not all(any(n == obj for n, *_ in specs) for obj in obj_names):
        return []

    x0 = np.array(anchor_vec, dtype=float)
    scales = np.array([p.scale for p in space.params], dtype=float)
    X_norm = (X - x0[None, :]) / scales[None, :]
    d2 = np.sum(X_norm * X_norm, axis=1)
    bw = max(float(np.median(d2)), 0.15)
    w = np.exp(-0.5 * d2 / bw)
    A = np.column_stack([np.ones(len(X)), X_norm])
    AW = A * w[:, None]
    reg = 1e-7 * np.eye(A.shape[1])
    reg[0, 0] = 1e-12
    Y = np.column_stack([arr for _, _, _, arr in specs])
    beta = np.linalg.solve(AW.T @ A + reg, AW.T @ Y)
    anchor_idx = int(np.argmin(d2))
    b0 = Y[anchor_idx] if float(d2[anchor_idx]) < 1e-12 else beta[0]
    grads = beta[1:].T

    names = [n for n, *_ in specs]
    c_obj = -sum(grads[names.index(obj)] for obj in obj_names) / len(obj_names)
    lo_full = np.array([(p.lower - x0[i]) / scales[i] for i, p in enumerate(space.params)], dtype=float)
    hi_full = np.array([(p.upper - x0[i]) / scales[i] for i, p in enumerate(space.params)], dtype=float)
    draft_a1_idx = space.index_by_name().get("draft_a1")
    base_floors = getattr(baseline, "floors", None)
    gm225_base = float(
        base_floors.gm_225_cm_exact
        if base_floors is not None
        else (baseline.loads[225].gm_cm_exact if baseline.loads[225].gm_cm_exact is not None else baseline.loads[225].gm_cm)
    )

    out: list[tuple[list[float], str]] = []
    l1_penalty = 5e-5
    d_dim = len(space.params)
    # Hold topsides parameters (plus any campaign-frozen group) at anchor so the LP cannot
    # trade away bow freeboard or foot-box clearance for catch-width slack.
    lp_frozen = set(frozen_groups) | {"topsides"}
    prev_lp_norms = [
        np.array(e["vector"], dtype=float) / scales
        for e in ledger_entries
        if e.get("status") == "evaluated"
        and (e.get("provenance") or {}).get("strategy") == "surrogate_lp"
        and isinstance(e.get("vector"), list)
        and len(e["vector"]) == d_dim
    ]

    def _builds(cand: list[float]) -> bool:
        """Whether the hull model accepts the vector (its own rules, such as the sheer plan's)."""
        try:
            vector_to_hull(cand, baseline.hull, space, clamp=True)
        except (ValidationError, ValueError):
            return False
        return True

    def _offer(step: np.ndarray, *, shorten: bool = False) -> None:
        # The linear model knows nothing of the hull model's rules. A step the hull model refuses
        # is dropped here; with shorten, the longest listed part of it that builds is offered.
        for frac in (1.0, *LP_STEP_FRACTIONS) if shorten else (1.0,):
            cand = space.clamp((x0 + frac * step * scales).tolist())
            if _builds(cand):
                break
        else:
            return
        if all(abs(a - b) <= 1e-12 for a, b in zip(cand, anchor_vec)):
            return
        if any(all(abs(a - b) <= 1e-9 for a, b in zip(cand, prev)) for prev, _ in out):
            return
        cand_norm = np.array(cand, dtype=float) / scales
        if any(float(np.linalg.norm(cand_norm - p_norm)) < 0.025 for p_norm in prev_lp_norms):
            return
        out.append((cand, "surrogate_lp"))

    d_gm_relax = gate_relaxation.delta_for("gm_225_cm") if gate_relaxation is not None else 0.0
    for lp_index, (radius, gm225_lo) in enumerate(
        ((0.20, gm225_base - d_gm_relax), (0.35, gm225_base - max(0.008, d_gm_relax)))
    ):
        A_ub: list[np.ndarray] = []
        b_ub: list[float] = []
        # The same rows when the anchor is already inside a margin of LP_GATE_MARGINS: the bound is
        # then the anchor's own value, and never beyond the gate.
        b_ub_held: list[float] = []
        for idx, (name, lo_b, hi_b, _) in enumerate(specs):
            eff_lo = gm225_lo if name == "gm_225" else lo_b
            margin = _lp_gate_margin(name)
            if hi_b is not None:
                A_ub.append(grads[idx])
                room = float(hi_b - b0[idx])
                b_ub.append(room)
                b_ub_held.append(min(max(room, 0.0), room + margin))
            if eff_lo is not None:
                A_ub.append(-grads[idx])
                room = float(b0[idx] - eff_lo)
                b_ub.append(room)
                b_ub_held.append(min(max(room, 0.0), room + margin))
        bounds_pos: list[tuple[float, float]] = []
        bounds_neg: list[tuple[float, float]] = []
        for i in range(d_dim):
            if (i == draft_a1_idx and abs(x0[i]) < 1e-6) or space.params[i].group in lp_frozen:
                lo_i, hi_i = 0.0, 0.0
            else:
                lo_i = max(float(lo_full[i]), -radius)
                hi_i = min(float(hi_full[i]), radius)
            bounds_pos.append((0.0, max(0.0, hi_i)))
            bounds_neg.append((0.0, max(0.0, -lo_i)))
        A_mat = np.array(A_ub, dtype=float)
        A_aug = np.hstack([A_mat, -A_mat])
        c_aug = np.concatenate([c_obj + l1_penalty, -c_obj + l1_penalty])
        res = linprog(
            c_aug,
            A_ub=A_aug,
            b_ub=np.array(b_ub, dtype=float),
            bounds=bounds_pos + bounds_neg,
            method="highs",
        )
        if not res.success and b_ub_held != b_ub:
            # An anchor that passes a gate with less spare than the LP asks for gave no step at all
            # when the step could not win that spare back (v0.2.6: 4 in length 0.47 mm above its
            # gate, margin 0.5 mm). Such a quantity is then held at the anchor's value instead.
            res = linprog(
                c_aug,
                A_ub=A_aug,
                b_ub=np.array(b_ub_held, dtype=float),
                bounds=bounds_pos + bounds_neg,
                method="highs",
            )
        if not res.success:
            continue
        dx = res.x[:d_dim] - res.x[d_dim:]
        if float(np.linalg.norm(dx)) < 1e-4:
            continue
        # The first step's parts are offered below in any case; only the second is shortened.
        _offer(dx, shorten=lp_index > 0)
        if lp_index == 0:
            # The model is linear and some gates are not (waterline hollow, entry-zone turn). On the
            # k109_rsi_v3 ledger the full step gained 0.0026 kn over its anchor and failed both;
            # half of it passed every gate with a 0.0013 kn gain. Offering parts of the step lets
            # one iteration's population do the line search.
            for frac in LP_STEP_FRACTIONS:
                _offer(frac * dx)
    return out


def _select_diverse_tier2_candidates(
    candidates: Sequence[dict[str, Any]],
    k: int,
    space: DesignSpace,
    min_norm_dist: float = 0.25,
) -> list[dict[str, Any]]:
    """Select up to k high-utility candidates separated by normalized parameter distance."""
    if k <= 0 or not candidates:
        return []
    scales = np.array([p.scale for p in space.params], dtype=float)
    chosen: list[dict[str, Any]] = []
    chosen_vecs: list[np.ndarray] = []
    remaining: list[tuple[dict[str, Any], np.ndarray | None]] = []

    def _norm_vec(entry: dict[str, Any]) -> np.ndarray | None:
        v = entry.get("vector")
        if isinstance(v, list) and len(v) == len(scales):
            return np.array(v, dtype=float) / scales
        return None

    for cand in candidates:
        nv = _norm_vec(cand)
        if len(chosen) == 0 or nv is None or not chosen_vecs:
            chosen.append(cand)
            if nv is not None:
                chosen_vecs.append(nv)
        elif min(float(np.linalg.norm(nv - prev)) for prev in chosen_vecs) >= min_norm_dist:
            chosen.append(cand)
            chosen_vecs.append(nv)
        else:
            remaining.append((cand, nv))
        if len(chosen) >= k:
            return chosen

    for cand, _ in remaining:
        if len(chosen) >= k:
            break
        chosen.append(cand)
    return chosen


def _validate_and_load_resume_state(
    work_dir: Path,
    space: DesignSpace,
    baseline: BaselineReference,
) -> tuple[CampaignState, list[dict[str, Any]], dict[str, Any]]:
    state_path = work_dir / "state.json"
    pareto_path = work_dir / "pareto.json"
    ledger_path = work_dir / "ledger.jsonl"

    state_raw = _load_json_strict(state_path)
    pareto_raw = _load_json_strict(pareto_path)
    if not ledger_path.is_file():
        raise ResumeStateError(f"Required campaign file missing: {ledger_path}")

    if not isinstance(state_raw, dict) or state_raw.get("schema_version") != SCHEMA_VERSION:
        raise ResumeStateError("Invalid or unsupported state.json schema_version")
    if not isinstance(pareto_raw, dict) or pareto_raw.get("schema_version") != SCHEMA_VERSION:
        raise ResumeStateError("Invalid or unsupported pareto.json schema_version")

    required_state = (
        "seed",
        "rng_state",
        "completed_iterations",
        "mu",
        "sigma",
        "evaluated_hashes",
        "provenance",
    )
    for k in required_state:
        if k not in state_raw:
            raise ResumeStateError(f"Missing required key {k!r} in state.json")

    prov = state_raw["provenance"]
    if not isinstance(prov, dict) or prov.get("baseline_design_hash") != baseline.design_hash:
        raise ResumeStateError(
            "Checkpoint baseline_design_hash mismatch or missing provenance in state.json"
        )

    mu = state_raw["mu"]
    sigma = state_raw["sigma"]
    if (
        not isinstance(mu, list)
        or not isinstance(sigma, list)
        or len(mu) != len(space.params)
        or len(sigma) != len(space.params)
    ):
        raise ResumeStateError("Checkpoint mu/sigma vector length mismatch in state.json")

    try:
        mu_f = [float(x) for x in mu]
        sigma_f = [float(x) for x in sigma]
    except (TypeError, ValueError) as exc:
        raise ResumeStateError(f"Non-numeric mu/sigma in state.json: {exc}") from exc
    if not all(math.isfinite(x) for x in mu_f + sigma_f):
        raise ResumeStateError("Non-finite mu/sigma in state.json")

    # Validate PCG64 RNG state
    try:
        bit_gen = np.random.PCG64()
        bit_gen.state = state_raw["rng_state"]
    except Exception as exc:  # noqa: BLE001
        raise ResumeStateError(f"Corrupt rng_state in state.json: {exc}") from exc

    ledger_entries: list[dict[str, Any]] = []
    try:
        for line_no, line in enumerate(ledger_path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped, parse_constant=_reject_nonfinite)
            if not isinstance(rec, dict) or "candidate_id" not in rec:
                raise ValueError(f"Malformed ledger record at line {line_no}")
            ledger_entries.append(rec)
    except Exception as exc:  # noqa: BLE001
        raise ResumeStateError(f"Corrupt ledger.jsonl: {exc}") from exc

    state = CampaignState(
        status=str(state_raw.get("status", "running")),
        seed=int(state_raw["seed"]),
        rng_state=dict(state_raw["rng_state"]),
        target_iterations=int(state_raw.get("target_iterations", 0)),
        completed_iterations=int(state_raw["completed_iterations"]),
        population=int(state_raw.get("population", 1)),
        tier2_top=int(state_raw.get("tier2_top", 0)),
        tier2_completed=bool(state_raw.get("tier2_completed", False)),
        baseline_evaluated=bool(state_raw.get("baseline_evaluated", False)),
        mu=mu_f,
        sigma=sigma_f,
        evaluated_hashes=[str(h) for h in state_raw["evaluated_hashes"]],
        provenance=dict(prov),
        adaptation_hints=dict(state_raw.get("adaptation_hints") or AdaptationHints().to_dict()),
    )
    return state, ledger_entries, pareto_raw


def _write_pareto_and_best(
    work_dir: Path,
    ledger_entries: Sequence[dict[str, Any]],
    tier2_verified: dict[str, Any],
    provenance: dict[str, Any],
    baseline: BaselineReference,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    frontier = _update_pareto_frontier(ledger_entries)
    best_entry: dict[str, Any] | None = None
    non_base = [e for e in frontier if e.get("design_hash") != baseline.design_hash]
    if non_base:
        best_entry = non_base[0]
    elif frontier:
        best_entry = frontier[0]
    else:
        # Fallback to baseline evaluated entry if present
        for e in ledger_entries:
            if e.get("status") == "evaluated" and e.get("design_hash") == baseline.design_hash:
                best_entry = e
                break

    best_hull = baseline.hull
    if best_entry is not None and best_entry.get("hull_path"):
        hp = Path(str(best_entry["hull_path"]))
        if hp.is_file():
            best_hull = Hull.model_validate_json(hp.read_text(encoding="utf-8"))

    best_hull_path = work_dir / "best_candidate.hull.json"
    tmp_hull = best_hull_path.with_name(f".best_candidate.hull.json.{os.getpid()}.tmp")
    with open(tmp_hull, "w", encoding="utf-8") as fh:
        fh.write(best_hull.model_dump_json(indent=2) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_hull, best_hull_path)

    pareto_payload = {
        "schema_version": SCHEMA_VERSION,
        "updated_utc": _utc_now(),
        "provenance": provenance,
        "objectives": list(PARETO_OBJECTIVES),
        "frontier": frontier,
        "best_candidate_id": best_entry.get("candidate_id") if best_entry else None,
        "best_design_hash": best_entry.get("design_hash") if best_entry else baseline.design_hash,
        "tier2_verified": tier2_verified,
    }
    write_json_atomic(work_dir / "pareto.json", pareto_payload)
    return frontier, best_entry


def _record_proposal_rejection(
    it: int,
    err_counter: int,
    vec: list[float],
    d_hash: str,
    strategy: str,
    reason: str,
    ledger_path: Path,
    ledger_entries: list[dict[str, Any]],
    provenance: dict[str, Any],
) -> None:
    rep_entry = LedgerEntry(
        candidate_id=f"iter{it:03d}_rej{err_counter:03d}",
        iteration=it,
        index=-err_counter,
        timestamp_utc=_utc_now(),
        status="proposal_rejected",
        design_hash=d_hash,
        hull_path=None,
        vector=[round(float(x), 10) for x in vec],
        metrics=None,
        gate_report=None,
        diagnosis=DiagnosticReport(
            feasible=False,
            failure_modes=tuple(reason.split(",")),
            primary_groups=(),
            items=(),
            hints=AdaptationHints(),
            summary=f"Proposal pre-check rejected before panel solve: {reason}",
        ).to_dict(),
        provenance={**provenance, "strategy": strategy},
        utility_score=-1e6,
        violation_deficit=5.0,
    ).to_dict()
    append_jsonl_atomic(ledger_path, rep_entry)
    ledger_entries.append(rep_entry)


def _contract_vector(
    vec: Sequence[float],
    anchor_vec: Sequence[float],
    alpha: float,
    space: DesignSpace,
    frozen_anchor: dict[int, float],
) -> list[float]:
    raw = [(1.0 - alpha) * float(a) + alpha * float(v) for a, v in zip(anchor_vec, vec)]
    clamped = space.clamp(raw)
    for idx_f, val_f in frozen_anchor.items():
        clamped[idx_f] = val_f
    return clamped


def _prepare_repaired_valid_batch(
    *,
    it: int,
    rng: np.random.Generator,
    population: int,
    space: DesignSpace,
    mu: list[float],
    sigma: list[float],
    current_hints: AdaptationHints,
    pareto_vecs: list[list[float]],
    best_near_vec: list[float] | None,
    frozen_groups: tuple[str, ...],
    frozen_anchor: dict[int, float],
    baseline: BaselineReference,
    evaluated_hashes: set[str],
    eval_pool: ProcessPoolExecutor | None,
    root: Path,
    ledger_path: Path,
    ledger_entries: list[dict[str, Any]],
    provenance: dict[str, Any],
    iter_diag_reports: list[DiagnosticReport],
    proposal_stats: dict[str, int],
    initial_proposals: list[tuple[list[float], str]],
    gate_relaxation: GateRelaxation | None = None,
) -> list[tuple[int, str, list[float], Hull, str]]:
    """Stage-1 waterline-hollow + Stage-2 geometric pre-check & contraction repair.

    Stage 1 runs in this process, one hull after another, and costs seconds a hull, not 1 ms (see
    check_fast_waterline_hollow).
    """
    relax_raw = gate_relaxation.to_dict() if gate_relaxation is not None else None
    anchor_raw = list(pareto_vecs[0]) if pareto_vecs else hull_to_vector(baseline.hull, space)
    anchor_vec = _contract_vector(anchor_raw, anchor_raw, 1.0, space, frozen_anchor)
    extra_draws = _propose_candidate_vectors(
        rng,
        max(population * 2, 16),
        space,
        mu,
        sigma,
        current_hints,
        pareto_vecs,
        best_near_vec,
        frozen_groups=frozen_groups,
    )
    stream = list(initial_proposals) + extra_draws
    max_attempts = max(population * 3, population + 12) + len(initial_proposals)

    valid_batch: list[tuple[int, str, list[float], Hull, str]] = []
    err_counter = 0
    seen_hashes: set[str] = set()

    def _stage1_pass_or_repair(vec: list[float], strategy: str) -> tuple[list[float], Hull, str] | None:
        nonlocal err_counter
        try:
            cand_hull = vector_to_hull(vec, baseline.hull, space, clamp=True)
        except (ValidationError, ValueError) as exc:
            err_counter += 1
            diag_rep = diagnose_validation_error(exc, vector=vec, space=space)
            iter_diag_reports.append(diag_rep)
            _record_proposal_rejection(
                it, err_counter, vec, "", strategy, "validation_error", ledger_path, ledger_entries, provenance
            )
            return None
        d_hash = cand_hull.design_hash()
        if d_hash in evaluated_hashes or d_hash in seen_hashes:
            return None
        seen_hashes.add(d_hash)
        proposal_stats["stage1_checked"] += 1
        wl_kwargs = {"gate_relaxation": gate_relaxation} if gate_relaxation is not None else {}
        wl_ok, _ = check_fast_waterline_hollow(cand_hull, **wl_kwargs)
        if wl_ok:
            return vec, cand_hull, strategy
        for alpha in (0.75, 0.5, 0.25, 0.125):
            rep_vec = _contract_vector(vec, anchor_vec, alpha, space, frozen_anchor)
            try:
                rep_hull = vector_to_hull(rep_vec, baseline.hull, space, clamp=True)
            except (ValidationError, ValueError):
                continue
            r_hash = rep_hull.design_hash()
            if r_hash in evaluated_hashes or r_hash in seen_hashes:
                continue
            seen_hashes.add(r_hash)
            rep_ok, _ = check_fast_waterline_hollow(rep_hull, **wl_kwargs)
            if rep_ok:
                proposal_stats["stage1_repaired"] += 1
                return rep_vec, rep_hull, f"{strategy}+wl_repair"
        proposal_stats["stage1_rejected"] += 1
        err_counter += 1
        _record_proposal_rejection(
            it, err_counter, vec, d_hash, strategy, "kayakgen_waterline_hollow", ledger_path, ledger_entries, provenance
        )
        return None

    stage1_clean: list[tuple[list[float], Hull, str]] = []
    for vec, strategy in stream[:max_attempts]:
        res = _stage1_pass_or_repair(vec, strategy)
        if res is not None:
            stage1_clean.append(res)
        if len(stage1_clean) >= max(population * 2, population + 6):
            break

    def _run_stage2_batch(items: list[tuple[list[float], Hull, str]]) -> list[tuple[bool, tuple[str, ...], dict[str, Any]]]:
        if not items:
            return []
        proposal_stats["stage2_checked"] += len(items)
        if eval_pool is not None:
            futs = [
                eval_pool.submit(_check_geometric_worker, h.model_dump_json(), str(root), relax_raw)
                for _, h, _ in items
            ]
            return [f.result() for f in futs]
        geom_kwargs = {"gate_relaxation": gate_relaxation} if gate_relaxation is not None else {}
        return [
            check_geometric_proposal_gates(h, baseline, **geom_kwargs)
            for _, h, _ in items
        ]

    cursor = 0
    while len(valid_batch) < population and cursor < len(stage1_clean):
        needed = population - len(valid_batch)
        chunk = stage1_clean[cursor : cursor + max(needed * 2, 4)]
        cursor += len(chunk)
        verdicts = _run_stage2_batch(chunk)
        failed_for_repair: list[tuple[list[float], str, str]] = []
        for (c_vec, c_hull, c_strat), (ok, reasons, _) in zip(chunk, verdicts):
            d_hash = c_hull.design_hash()
            if ok and d_hash not in evaluated_hashes:
                evaluated_hashes.add(d_hash)
                idx_in_pop = len(valid_batch)
                valid_batch.append((idx_in_pop, f"iter{it:03d}_cand{idx_in_pop:03d}", c_vec, c_hull, c_strat))
                if len(valid_batch) >= population:
                    break
            elif not ok:
                failed_for_repair.append((c_vec, c_strat, ",".join(reasons)))

        if len(valid_batch) < population and failed_for_repair:
            repair_candidates: list[tuple[list[float], Hull, str, str]] = []
            for f_vec, f_strat, orig_reason in failed_for_repair:
                for alpha in (0.5, 0.25):
                    r_vec = _contract_vector(f_vec, anchor_vec, alpha, space, frozen_anchor)
                    try:
                        r_hull = vector_to_hull(r_vec, baseline.hull, space, clamp=True)
                    except (ValidationError, ValueError):
                        continue
                    r_hash = r_hull.design_hash()
                    if r_hash in evaluated_hashes or r_hash in seen_hashes:
                        continue
                    seen_hashes.add(r_hash)
                    repair_candidates.append((r_vec, r_hull, f"{f_strat}+geom_repair", orig_reason))
                    break
            rep_verdicts = _run_stage2_batch([(rv, rh, rs) for rv, rh, rs, _ in repair_candidates])
            for (r_vec, r_hull, r_strat, orig_reason), (ok, reasons, _) in zip(repair_candidates, rep_verdicts):
                r_hash = r_hull.design_hash()
                if ok and r_hash not in evaluated_hashes and len(valid_batch) < population:
                    proposal_stats["stage2_repaired"] += 1
                    evaluated_hashes.add(r_hash)
                    idx_in_pop = len(valid_batch)
                    valid_batch.append((idx_in_pop, f"iter{it:03d}_cand{idx_in_pop:03d}", r_vec, r_hull, r_strat))
                elif not ok:
                    proposal_stats["stage2_rejected"] += 1
                    err_counter += 1
                    _record_proposal_rejection(
                        it,
                        err_counter,
                        r_vec,
                        r_hash,
                        r_strat,
                        ",".join(reasons) or orig_reason,
                        ledger_path,
                        ledger_entries,
                        provenance,
                    )

    proposal_stats["passed_to_full_eval"] += len(valid_batch)
    return valid_batch


def run_campaign(
    config: CampaignConfig,
    *,
    repo_root: Path | None = None,
    evaluator_fn: Callable[[Hull, Path, BaselineReference], CandidateMetrics] | None = None,
    seakeeping_fn: Callable[[Hull, Path, BaselineReference], SeakeepingMetrics] | None = None,
    cfd_fn: Callable[[Hull, Path, BaselineReference], CfdMetrics] | None = None,
) -> CampaignResult:
    """Execute or resume a deterministic multi-iteration RSI campaign on SSD3."""
    if config.iterations < 1:
        raise ValueError(f"iterations must be >= 1, got {config.iterations}")
    if config.population < 1:
        raise ValueError(f"population must be >= 1, got {config.population}")
    if config.tier2_top < 0:
        raise ValueError(f"tier2_top must be >= 0, got {config.tier2_top}")
    cfd_result_mode = expected_result_mode(config.cfd_mode, config.cfd_dry_run)
    if config.workers < 1:
        raise ValueError(f"workers must be >= 1, got {config.workers}")
    if config.stop_patience_iters < 0:
        raise ValueError(f"stop_patience_iters must be >= 0, got {config.stop_patience_iters}")
    if config.search_loads not in SEARCH_LOADS:
        raise ValueError(f"search_loads must be one of {', '.join(SEARCH_LOADS)}, got {config.search_loads!r}")
    cand_other_loads = _CANDIDATE_OTHER_LOADS[config.search_loads]
    gpu_devices: tuple[int, ...] | None = None
    if config.gpu_devices is not None:
        gpu_devices = tuple(dict.fromkeys(int(d) for d in config.gpu_devices))
        if any(d < 0 for d in gpu_devices):
            raise ValueError(f"gpu_devices entries must be >= 0, got {gpu_devices}")
        if not gpu_devices:
            gpu_devices = None
    frozen_groups = tuple(dict.fromkeys(str(g) for g in config.frozen_groups))
    unknown_frozen = [g for g in frozen_groups if g not in PARAMETER_GROUPS]
    if unknown_frozen:
        raise ValueError(f"Unknown parameter group(s) in frozen_groups: {unknown_frozen}")
    if len(frozen_groups) >= len(PARAMETER_GROUPS):
        raise ValueError("Cannot freeze all parameter groups")

    root = DEFAULT_REPO_ROOT if repo_root is None else Path(repo_root).resolve()
    work = Path(config.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    cand_root = work / "candidates"
    cand_root.mkdir(parents=True, exist_ok=True)
    ledger_path = work / "ledger.jsonl"

    baseline = load_baseline_reference(root)
    space = DesignSpace.default()
    relax_obj = config.gate_relaxation
    relax_raw = relax_obj.to_dict() if relax_obj is not None else None
    provenance = {
        **_collect_provenance(root, space, baseline, config.seed),
        "frozen_groups": list(frozen_groups),
        "gpu_devices": list(gpu_devices) if gpu_devices is not None else None,
        "proposal_gate_repair": config.proposal_gate_repair,
        "stop_patience_iters": config.stop_patience_iters,
        "stop_min_gain_kn": config.stop_min_gain_kn,
        "gate_relaxation": relax_raw,
        "search_loads": config.search_loads,
        # Gates version 18: the search's wave curve and how its poses are found.
        "wave_speeds_kn": [float(v) for v in SEARCH_WAVE_SPEEDS_KN],
        "wave_guide": bool(config.wave_guide),
        "reuse_lu": bool(config.reuse_lu),
    }
    if relax_raw is not None:
        provenance["analysis_mode"] = "gate_probe"
        provenance["promotion_ineligible"] = True

    def _write_campaign_probe_provenance() -> None:
        # Written only once this run is known to own the work directory: a resume refused for a
        # mismatched relaxation must not replace the record of the campaign that is there.
        if relax_raw is not None:
            write_json_atomic(
                work / "probe_provenance.json",
                {
                    "analysis_mode": "gate_probe",
                    "promotion_ineligible": True,
                    "gate_relaxation": relax_raw,
                },
            )

    wave_search = evaluator_fn is None and not config.skip_resistance and baseline.panel_wave is not None
    # Loads whose curve a candidate may need: the gated load, and the others when they are solved.
    guide_loads = tuple(lb for lb in SPEED_LOADS_LB if config.search_loads == "all" or lb in GATED_LOADS_LB)
    guides_raw: list[dict[str, Any] | None] = []

    def _wave_raw(guided: bool) -> dict[str, Any] | None:
        """The search's wave term for one evaluation (_wave_kwargs): SEARCH_WAVE_SPEEDS_KN, and the
        campaign's pose guides when ``guided`` and config.wave_guide. They are built from the
        baseline, or read from config.pose_guides_path (default <work_dir>/pose_guides.json) when
        its key matches, at the first guided evaluation."""
        if not wave_search:
            return None
        guides = None
        if guided and config.wave_guide:
            if not guides_raw:
                pg, status = load_or_build_pose_guides(
                    Path(config.pose_guides_path) if config.pose_guides_path is not None else work / "pose_guides.json",
                    baseline,
                    cand_root / "pose_guide_baseline",
                    guide_loads,
                    SEARCH_WAVE_SPEEDS_KN,
                    gpu_device=(gpu_devices[0] if gpu_devices else None),
                )
                print(
                    f"[rsi] pose guides ({', '.join(str(lb) for lb in guide_loads)} lb, "
                    f"{len(SEARCH_WAVE_SPEEDS_KN)} speeds, {pg.backend}): {status}",
                    flush=True,
                )
                guides_raw.append(pg.to_dict())
            guides = guides_raw[0]
        return {
            "speeds_kn": [float(v) for v in SEARCH_WAVE_SPEEDS_KN],
            "guides": guides,
            "reuse_lu": bool(config.reuse_lu) and guided,
        }

    def _eval_one(hull: Hull, c_dir: Path, *, other_loads: str = "solve", guided: bool = True) -> CandidateMetrics:
        # other_loads: see rsi.evaluator.complete_deferred_panel_wave. Set for the search's
        # candidates only (cand_other_loads); the baseline and the seed hull always get every load.
        # guided: the baseline is evaluated without the pose guide (gates version 18).
        if relax_raw is not None:
            c_dir.mkdir(parents=True, exist_ok=True)
            write_json_atomic(
                c_dir / "probe_provenance.json",
                {
                    "analysis_mode": "gate_probe",
                    "promotion_ineligible": True,
                    "gate_relaxation": relax_raw,
                },
            )
        if evaluator_fn is not None:
            return evaluator_fn(hull, c_dir, baseline)
        return _prescreen_and_evaluate(
            hull.model_dump_json(),
            str(c_dir),
            str(root),
            config.skip_resistance,
            config.pre_screen,
            gpu_device=(gpu_devices[0] if gpu_devices else None),
            relax_raw=relax_raw,
            other_loads=other_loads,
            wave_raw=_wave_raw(guided),
        )

    ledger_entries: list[dict[str, Any]] = []
    tier2_verified: dict[str, Any] = {}
    effective_seed = config.seed
    bit_gen = np.random.PCG64(effective_seed)
    rng = np.random.Generator(bit_gen)

    if config.resume:
        state, ledger_entries, pareto_raw = _validate_and_load_resume_state(work, space, baseline)
        stored_gates = str(state.provenance.get("gates_version", "1"))
        if stored_gates != GATES_VERSION:
            raise ResumeStateError(
                f"Checkpoint verdicts were produced under gates version {stored_gates}; this harness "
                f"is at gates version {GATES_VERSION}. The stored pass/fail flags are stale and would "
                "seed the search with hulls the current gates reject. Start a new campaign in a "
                "fresh work directory."
            )
        # Compared as parsed specs: a checkpoint written before multi-gate relaxation stores the
        # single-gate form {"gate": ..., "delta": ...}, which is the same relaxation.
        stored_relax_raw = state.provenance.get("gate_relaxation")
        try:
            stored_relax = (
                GateRelaxation.from_dict(stored_relax_raw) if stored_relax_raw is not None else None
            )
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ResumeStateError(
                f"Checkpoint gate_relaxation is unreadable ({stored_relax_raw!r}): {exc}. "
                "Start a new campaign in a fresh work directory."
            ) from exc
        if stored_relax != relax_obj:
            raise ResumeStateError(
                f"Checkpoint gate_relaxation mismatch ({state.provenance.get('gate_relaxation')!r} != "
                f"{provenance.get('gate_relaxation')!r}). Start a new campaign in a fresh work directory."
            )
        # A checkpoint written before the setting existed solved every load.
        stored_search_loads = str(state.provenance.get("search_loads", "all"))
        if stored_search_loads != config.search_loads:
            raise ResumeStateError(
                f"Checkpoint search_loads mismatch ({stored_search_loads!r} != {config.search_loads!r}): "
                "the ledger's candidates would have their panel-wave curves at different loads. "
                "Resume with the same --search-loads, or start a new campaign in a fresh work directory."
            )
        if evaluator_fn is None and not config.skip_resistance and baseline.panel_wave is not None:
            for key in (
                "panel_solver_sha",
                "panel_grid_family",
                "panel_precision",
                "panel_linearisation",
                "panel_grid_name",
                "panel_lowpass",
                "panel_wave_reading",
                "panel_wave_pose",
                "panel_solver_sha256",
                "wave_speeds_kn",
            ):
                if key in ("panel_solver_sha256", "wave_speeds_kn") and key not in state.provenance:
                    continue
                if state.provenance.get(key) != provenance.get(key):
                    raise ResumeStateError(
                        f"Checkpoint {key} mismatch ({state.provenance.get(key)!r} != "
                        f"{provenance.get(key)!r}). Start a new campaign in a fresh work directory."
                    )
        effective_seed = state.seed
        bit_gen.state = state.rng_state
        rng = np.random.Generator(bit_gen)
        mu = list(state.mu)
        sigma = list(state.sigma)
        evaluated_hashes = set(state.evaluated_hashes)
        start_iter = state.completed_iterations + 1
        tier2_verified = dict(pareto_raw.get("tier2_verified") or {})
        baseline_evaluated = state.baseline_evaluated
        created_utc = str(state.provenance.get("created_utc", _utc_now()))
        current_hints = AdaptationHints(
            group_scales=dict(state.adaptation_hints.get("group_scales") or {g: 1.0 for g in PARAMETER_GROUPS}),
            preferred_directions=dict(state.adaptation_hints.get("preferred_directions") or {}),
            avoid_bounds=dict(state.adaptation_hints.get("avoid_bounds") or {}),
            tight_margins=tuple(state.adaptation_hints.get("tight_margins") or ()),
        )
        eff_frozen_groups = tuple(
            dict.fromkeys(
                str(g) for g in (frozen_groups or state.provenance.get("frozen_groups") or ())
            )
        )
        frozen_groups = eff_frozen_groups
        provenance = {
            **state.provenance,
            **provenance,
            "seed": effective_seed,
            "created_utc": created_utc,
            "frozen_groups": list(frozen_groups),
        }
        final_completed = max(state.completed_iterations, config.iterations)
        prior_tier2_completed = state.tier2_completed
        _write_campaign_probe_provenance()
    else:
        _write_campaign_probe_provenance()
        final_completed = config.iterations
        prior_tier2_completed = False
        if ledger_path.exists():
            ledger_path.unlink()
        created_utc = _utc_now()
        base_vec = hull_to_vector(baseline.hull, space)
        provenance["created_utc"] = created_utc
        mu = list(base_vec)
        sigma = [0.16 * p.scale for p in space.params]
        evaluated_hashes = set()
        start_iter = 1
        baseline_evaluated = False
        current_hints = AdaptationHints()

        # Optional custom seed hull (e.g., infeasible seed recovery)
        seed_hull: Hull | None = None
        if config.seed_hull_path is not None:
            sp_path = Path(config.seed_hull_path)
            if not sp_path.is_file():
                raise FileNotFoundError(f"Seed hull file not found: {sp_path}")
            seed_hull = Hull.model_validate_json(sp_path.read_text(encoding="utf-8"))
            mu = hull_to_vector(seed_hull, space)

        # Evaluate baseline anchor first
        base_dir = cand_root / "baseline"
        # Unguided: the baseline's own curve is compared with the reference, and the guides are
        # made from it, not applied to it.
        base_metrics = _eval_one(baseline.hull, base_dir, guided=False)
        if evaluator_fn is None and not config.skip_resistance and baseline.panel_wave is not None:
            if (
                not base_metrics.valid
                or base_metrics.panel_rw_225_N is None
                or base_metrics.kn_225_exact is None
            ):
                raise RuntimeError(f"Fresh baseline panel evaluation failed: {base_metrics.error}")
            # The reference holds every speed of RESISTANCE_SPEEDS_KN; the search solves SEARCH_WAVE_SPEEDS_KN.
            ref_rw = np.asarray(baseline.panel_wave.baseline_panel_rw_N[225], dtype=float)[
                _speed_indices(SEARCH_WAVE_SPEEDS_KN)
            ]
            # None is a speed whose running pose did not settle; the reference has every speed.
            got_rw = np.asarray(
                [math.nan if x is None else float(x) for x in base_metrics.panel_rw_225_N], dtype=float
            )
            if not np.all(np.isfinite(got_rw)):
                raise RuntimeError(
                    "Fresh baseline panel_rw_225_N drifted from rsi/panel_wave_reference.json: not measured at "
                    f"{SEARCH_WAVE_SPEEDS_KN[int(np.flatnonzero(~np.isfinite(got_rw))[0])]:.2f} kn "
                    "(the running pose did not settle)"
                )
            if got_rw.shape != ref_rw.shape:
                raise RuntimeError(
                    f"Fresh baseline panel_rw_225_N has {len(got_rw)} speeds; the search solves {len(ref_rw)}"
                )
            max_rw_diff = float(np.max(np.abs(got_rw - ref_rw)))
            if max_rw_diff > 1e-3:
                raise RuntimeError(
                    f"Fresh baseline panel_rw_225_N drifted from rsi/panel_wave_reference.json "
                    f"by {max_rw_diff:.6g} N (> 1e-3 N)"
                )
            ref_kn = baseline.kn_225_exact or baseline.kn_225
            max_kn_diff = max(abs(float(base_metrics.kn_225_exact[p]) - float(ref_kn[p])) for p in ref_kn)
            if max_kn_diff > 1e-4:
                raise RuntimeError(
                    f"Fresh baseline kn_225_exact drifted from rsi/panel_wave_reference.json "
                    f"by {max_kn_diff:.6g} kn (> 1e-4 kn)"
                )
        base_gate = evaluate_gates(base_metrics, baseline, gate_relaxation=relax_obj)
        base_diag = diagnose_candidate(base_metrics, base_gate, vector=base_vec, space=space)
        base_hull_file = base_dir / "candidate.hull.json"
        if not base_hull_file.is_file():
            base_dir.mkdir(parents=True, exist_ok=True)
            base_hull_file.write_text(baseline.hull.model_dump_json(indent=2) + "\n")
        base_entry = LedgerEntry(
            candidate_id="baseline",
            iteration=0,
            index=0,
            timestamp_utc=_utc_now(),
            status="evaluated",
            design_hash=baseline.design_hash,
            hull_path=str(base_hull_file),
            vector=base_vec,
            metrics=_metrics_summary_for_ledger(base_metrics),
            gate_report=base_gate.to_dict(),
            diagnosis=base_diag.to_dict(),
            provenance=provenance,
            utility_score=_composite_utility(base_gate.objectives),
            violation_deficit=_violation_deficit(base_gate),
            rejected_stage=base_metrics.rejected_stage,
            stage_seconds=base_metrics.stage_seconds,
        ).to_dict()
        append_jsonl_atomic(ledger_path, base_entry)
        ledger_entries.append(base_entry)
        evaluated_hashes.add(baseline.design_hash)
        baseline_evaluated = True
        if seed_hull is None:
            current_hints = base_diag.hints

        # Evaluate seed_hull if distinct from baseline
        if seed_hull is not None and seed_hull.design_hash() != baseline.design_hash:
            seed_dir = cand_root / "seed_hull"
            seed_metrics = _eval_one(seed_hull, seed_dir)
            seed_gate = evaluate_gates(seed_metrics, baseline, gate_relaxation=relax_obj)
            seed_vec = hull_to_vector(seed_hull, space)
            seed_diag = diagnose_candidate(seed_metrics, seed_gate, vector=seed_vec, space=space)
            seed_file = seed_dir / "candidate.hull.json"
            if not seed_file.is_file():
                seed_dir.mkdir(parents=True, exist_ok=True)
                seed_file.write_text(seed_hull.model_dump_json(indent=2) + "\n")
            seed_entry = LedgerEntry(
                candidate_id="seed_hull",
                iteration=0,
                index=1,
                timestamp_utc=_utc_now(),
                status="evaluated",
                design_hash=seed_hull.design_hash(),
                hull_path=str(seed_file),
                vector=seed_vec,
                metrics=_metrics_summary_for_ledger(seed_metrics),
                gate_report=seed_gate.to_dict(),
                diagnosis=seed_diag.to_dict(),
                provenance=provenance,
                utility_score=_composite_utility(seed_gate.objectives),
                violation_deficit=_violation_deficit(seed_gate),
                rejected_stage=seed_metrics.rejected_stage,
                stage_seconds=seed_metrics.stage_seconds,
            ).to_dict()
            append_jsonl_atomic(ledger_path, seed_entry)
            ledger_entries.append(seed_entry)
            evaluated_hashes.add(seed_hull.design_hash())
            current_hints = seed_diag.hints

    # Save initial state before iteration loop
    def _save_checkpoint(completed_iter: int, status_str: str, tier2_done: bool) -> None:
        prov_now = {**provenance, "updated_utc": _utc_now()}
        st_obj = CampaignState(
            status=status_str,
            seed=effective_seed,
            rng_state=dict(bit_gen.state),
            target_iterations=final_completed,
            completed_iterations=completed_iter,
            population=config.population,
            tier2_top=config.tier2_top,
            tier2_completed=tier2_done,
            baseline_evaluated=baseline_evaluated,
            mu=[float(x) for x in mu],
            sigma=[float(x) for x in sigma],
            evaluated_hashes=sorted(evaluated_hashes),
            provenance=prov_now,
            adaptation_hints=current_hints.to_dict(),
        )
        write_json_atomic(work / "state.json", st_obj.to_dict())

    if not config.resume:
        _write_pareto_and_best(work, ledger_entries, tier2_verified, provenance, baseline)
        _save_checkpoint(0, "running", False)

    frozen_set = set(frozen_groups)
    frozen_anchor = {
        i: float(mu[i]) for i, spec in enumerate(space.params) if spec.group in frozen_set
    }

    # Track best utility, lowest deficit, speed gain stagnation, and proposal-repair counts across history
    best_utility = max(
        (
            float(e.get("utility_score", -1e6))
            for e in ledger_entries
            if e.get("status") == "evaluated" and (e.get("gate_report") or {}).get("passed")
        ),
        default=-1e6,
    )
    stagnation_iters = 0
    best_gain_kn = max(
        (
            float((e.get("gate_report") or {}).get("objectives", {}).get("speed_gain_kn", 0.0))
            for e in ledger_entries
            if e.get("status") == "evaluated"
            and (e.get("gate_report") or {}).get("passed")
            and int(e.get("iteration", 0)) == 0
        ),
        default=0.0,
    )
    no_gain_iters = 0
    for prev_it in sorted(
        {
            int(e["iteration"])
            for e in ledger_entries
            if isinstance(e.get("iteration"), int) and 1 <= int(e["iteration"]) < start_iter
        }
    ):
        prev_gains = [
            float((e.get("gate_report") or {}).get("objectives", {}).get("speed_gain_kn", -1e9))
            for e in ledger_entries
            if int(e.get("iteration", -1)) == prev_it
            and e.get("status") == "evaluated"
            and (e.get("gate_report") or {}).get("passed")
        ]
        prev_max = max(prev_gains, default=None)
        if prev_max is not None and prev_max > best_gain_kn + config.stop_min_gain_kn:
            best_gain_kn = prev_max
            no_gain_iters = 0
        else:
            no_gain_iters += 1

    actual_completed = start_iter - 1
    proposal_stats: dict[str, int] = {
        "stage1_checked": 0,
        "stage1_repaired": 0,
        "stage1_rejected": 0,
        "stage2_checked": 0,
        "stage2_repaired": 0,
        "stage2_rejected": 0,
        "passed_to_full_eval": 0,
    }

    with contextlib.ExitStack() as pool_stack:
        eval_pool: ProcessPoolExecutor | None = None
        if config.workers > 1 and evaluator_fn is None and start_iter <= config.iterations:
            _set_blas_env_single_thread()
            eval_pool = pool_stack.enter_context(
                ProcessPoolExecutor(
                    max_workers=min(config.workers, config.population),
                    mp_context=multiprocessing.get_context("forkserver"),
                    initializer=_init_eval_worker,
                )
            )
        gpu_executors: list[ProcessPoolExecutor] = []
        executor_devices = _gpu_executor_devices(gpu_devices, _gpu_panel_procs())
        if (
            evaluator_fn is None
            and not config.skip_resistance
            and baseline.panel_wave is not None
            and executor_devices
            and _panel_in_workers_mode() is None
            and start_iter <= config.iterations
        ):
            _set_blas_env_single_thread()
            for dev_id in executor_devices:
                gpu_executors.append(
                    pool_stack.enter_context(
                        ProcessPoolExecutor(
                            max_workers=1,
                            mp_context=multiprocessing.get_context("spawn"),
                            initializer=_init_gpu_worker,
                            initargs=(int(dev_id),),
                        )
                    )
                )
        for it in range(start_iter, config.iterations + 1):
            # Gather current Pareto vectors (preferring non-baseline feasible) and best near-feasible
            pareto_now = _update_pareto_frontier(ledger_entries)
            non_base_pareto = [e for e in pareto_now if e.get("design_hash") != baseline.design_hash]
            if non_base_pareto:
                pareto_source = non_base_pareto
            elif config.seed_hull_path is not None and it <= 2:
                # Allow diagnostic repair from custom seed_hull before falling back to baseline anchor
                pareto_source = []
            else:
                pareto_source = pareto_now
            pareto_vecs = [
                list(e["vector"])
                for e in pareto_source
                if isinstance(e.get("vector"), list) and len(e["vector"]) == len(space.params)
            ]

            near_entries = [
                e
                for e in ledger_entries
                if e.get("status") == "evaluated"
                and not (e.get("gate_report") or {}).get("passed")
                and isinstance(e.get("vector"), list)
                and len(e["vector"]) == len(space.params)
            ]
            best_near_vec: list[float] | None = None
            if near_entries:
                best_near = min(near_entries, key=lambda e: float(e.get("violation_deficit", 1e6)))
                best_near_vec = list(best_near["vector"])

            # Step 1: Sequentially propose & validate up to P distinct valid Hull candidates
            raw_proposals = _propose_candidate_vectors(
                rng,
                config.population,
                space,
                mu,
                sigma,
                current_hints,
                pareto_vecs,
                best_near_vec,
                frozen_groups=frozen_groups,
            )
            anchor_vec = pareto_vecs[0] if pareto_vecs else (best_near_vec or mu)
            lp_proposals = _propose_surrogate_lp_vectors(
                space,
                baseline,
                ledger_entries,
                anchor_vec,
                frozen_groups=frozen_groups,
                gate_relaxation=relax_obj,
            )
            if lp_proposals:
                raw_proposals = lp_proposals + raw_proposals

            iter_diag_reports: list[DiagnosticReport] = []
            if config.proposal_gate_repair:
                valid_batch = _prepare_repaired_valid_batch(
                    it=it,
                    rng=rng,
                    population=config.population,
                    space=space,
                    mu=mu,
                    sigma=sigma,
                    current_hints=current_hints,
                    pareto_vecs=pareto_vecs,
                    best_near_vec=best_near_vec,
                    frozen_groups=frozen_groups,
                    frozen_anchor=frozen_anchor,
                    baseline=baseline,
                    evaluated_hashes=evaluated_hashes,
                    eval_pool=eval_pool,
                    root=root,
                    ledger_path=ledger_path,
                    ledger_entries=ledger_entries,
                    provenance=provenance,
                    iter_diag_reports=iter_diag_reports,
                    proposal_stats=proposal_stats,
                    initial_proposals=raw_proposals,
                    gate_relaxation=relax_obj,
                )
            else:
                valid_batch = []
                err_counter = 0

                for vec, strategy in raw_proposals:
                    if len(valid_batch) >= config.population:
                        break
                    try:
                        cand_hull = vector_to_hull(vec, baseline.hull, space, clamp=True)
                    except (ValidationError, ValueError) as exc:
                        err_counter += 1
                        diag_rep = diagnose_validation_error(exc, vector=vec, space=space)
                        iter_diag_reports.append(diag_rep)
                        err_entry = LedgerEntry(
                            candidate_id=f"iter{it:03d}_err{err_counter:03d}",
                            iteration=it,
                            index=-err_counter,
                            timestamp_utc=_utc_now(),
                            status="validation_error",
                            design_hash="",
                            hull_path=None,
                            vector=[float(x) for x in vec],
                            metrics=None,
                            gate_report=None,
                            diagnosis=diag_rep.to_dict(),
                            provenance={**provenance, "strategy": strategy},
                            utility_score=-1e6,
                            violation_deficit=10.0,
                        ).to_dict()
                        append_jsonl_atomic(ledger_path, err_entry)
                        ledger_entries.append(err_entry)
                        continue

                    d_hash = cand_hull.design_hash()
                    if d_hash in evaluated_hashes:
                        err_counter += 1
                        dup_entry = LedgerEntry(
                            candidate_id=f"iter{it:03d}_dup{err_counter:03d}",
                            iteration=it,
                            index=-err_counter,
                            timestamp_utc=_utc_now(),
                            status="duplicate_skipped",
                            design_hash=d_hash,
                            hull_path=None,
                            vector=[float(x) for x in vec],
                            metrics=None,
                            gate_report=None,
                            diagnosis=DiagnosticReport(
                                feasible=False,
                                failure_modes=(),
                                primary_groups=(),
                                items=(),
                                hints=AdaptationHints(),
                                summary="Duplicate design_hash skipped before geometry evaluation.",
                            ).to_dict(),
                            provenance={**provenance, "strategy": strategy},
                        ).to_dict()
                        append_jsonl_atomic(ledger_path, dup_entry)
                        ledger_entries.append(dup_entry)
                        continue

                    evaluated_hashes.add(d_hash)
                    idx_in_pop = len(valid_batch)
                    cand_id = f"iter{it:03d}_cand{idx_in_pop:03d}"
                    valid_batch.append((idx_in_pop, cand_id, vec, cand_hull, strategy))

            # Step 2: Evaluate batch (using persistent worker pool when workers > 1)
            batch_metrics: list[CandidateMetrics] = []
            if valid_batch:
                cand_wave_raw = _wave_raw(True)
                if eval_pool is not None:
                    futures = [
                        eval_pool.submit(
                            _prescreen_and_evaluate_cpu,
                            cand_hull.model_dump_json(),
                            str(cand_root / cand_id),
                            str(root),
                            config.skip_resistance,
                            config.pre_screen,
                            relax_raw,
                            cand_other_loads,
                            cand_wave_raw,
                        )
                        for _, cand_id, _, cand_hull, _ in valid_batch
                    ]
                    cpu_results = [f.result() for f in futures]
                    if gpu_executors:
                        gpu_jobs: list[tuple[int, Any]] = []
                        resolved: list[CandidateMetrics | None] = [None] * len(cpu_results)
                        for idx_res, (m, state) in enumerate(cpu_results):
                            if state is None:
                                resolved[idx_res] = m
                            else:
                                V_arr, F_arr, rf_map = state
                                g_exec = gpu_executors[len(gpu_jobs) % len(gpu_executors)]
                                gpu_jobs.append(
                                    (
                                        idx_res,
                                        g_exec.submit(
                                            _complete_panel_wave_worker,
                                            m,
                                            V_arr,
                                            F_arr,
                                            rf_map,
                                            str(root),
                                            None,
                                            relax_raw,
                                            cand_other_loads,
                                            cand_wave_raw,
                                        ),
                                    )
                                )
                        for idx_res, g_fut in gpu_jobs:
                            resolved[idx_res] = g_fut.result()
                        batch_metrics.extend(m for m in resolved if m is not None)
                    else:
                        single_gpu = gpu_devices[0] if gpu_devices else None
                        for m, state in cpu_results:
                            if state is not None:
                                V_arr, F_arr, rf_map = state
                                m = complete_deferred_panel_wave(
                                    m,
                                    V_arr,
                                    F_arr,
                                    rf_map,
                                    baseline,
                                    gpu_device=single_gpu,
                                    other_loads=cand_other_loads,
                                    gate_relaxation=relax_obj,
                                    **_wave_kwargs(cand_wave_raw),
                                )
                            batch_metrics.append(m)
                else:
                    for _, cand_id, _, cand_hull, _ in valid_batch:
                        c_dir = cand_root / cand_id
                        batch_metrics.append(_eval_one(cand_hull, c_dir, other_loads=cand_other_loads))

            # Step 3: Gate, diagnose, and archive in deterministic order
            iter_feasible: list[dict[str, Any]] = []
            iter_evaluated: list[dict[str, Any]] = []
            for (idx_in_pop, cand_id, vec, cand_hull, strategy), m in zip(valid_batch, batch_metrics):
                c_dir = cand_root / cand_id
                c_hull_file = c_dir / "candidate.hull.json"
                if not c_hull_file.is_file():
                    c_dir.mkdir(parents=True, exist_ok=True)
                    c_hull_file.write_text(cand_hull.model_dump_json(indent=2) + "\n")
                if relax_raw is not None:
                    write_json_atomic(
                        c_dir / "probe_provenance.json",
                        {
                            "analysis_mode": "gate_probe",
                            "promotion_ineligible": True,
                            "gate_relaxation": relax_raw,
                        },
                    )

                gate_rep = evaluate_gates(m, baseline, gate_relaxation=relax_obj)
                diag_rep = diagnose_candidate(m, gate_rep, vector=vec, space=space)
                iter_diag_reports.append(diag_rep)

                util = _composite_utility(gate_rep.objectives)
                deficit = _violation_deficit(gate_rep)
                entry = LedgerEntry(
                    candidate_id=cand_id,
                    iteration=it,
                    index=idx_in_pop,
                    timestamp_utc=_utc_now(),
                    status="evaluated",
                    design_hash=cand_hull.design_hash(),
                    hull_path=str(c_hull_file),
                    vector=[round(float(x), 10) for x in vec],
                    metrics=_metrics_summary_for_ledger(m),
                    gate_report=gate_rep.to_dict(),
                    diagnosis=diag_rep.to_dict(),
                    provenance={**provenance, "strategy": strategy},
                    utility_score=util,
                    violation_deficit=deficit,
                    rejected_stage=m.rejected_stage,
                    stage_seconds=m.stage_seconds,
                ).to_dict()
                append_jsonl_atomic(ledger_path, entry)
                ledger_entries.append(entry)
                iter_evaluated.append(entry)
                if gate_rep.passed:
                    iter_feasible.append(entry)

            # Step 4: Adapt search distribution (mu, sigma, hints)
            if iter_diag_reports:
                current_hints = aggregate_diagnostics(iter_diag_reports, space)

            iter_best_util = max((float(e["utility_score"]) for e in iter_feasible), default=-1e6)
            feasible_rate = len(iter_feasible) / max(len(valid_batch), 1)
            prev_best_utility = best_utility
            improved = bool(iter_feasible and iter_best_util > prev_best_utility + 1e-9)

            if iter_feasible and iter_best_util >= best_utility:
                best_utility = iter_best_util
                sorted_feas = sorted(iter_feasible, key=lambda e: float(e["utility_score"]), reverse=True)
                top_elites = sorted_feas[: max(1, min(3, len(sorted_feas)))]
                weights = [1.0 / (k + 1) for k in range(len(top_elites))]
                w_sum = sum(weights)
                elite_mu = [
                    sum(w * float(e["vector"][j]) for w, e in zip(weights, top_elites)) / w_sum
                    for j in range(len(space.params))
                ]
                mu = space.clamp([0.65 * elite_mu[j] + 0.35 * mu[j] for j in range(len(space.params))])
            elif not non_base_pareto and iter_evaluated:
                # Move mu toward lowest violation deficit when repairing infeasible region
                best_near_iter = min(iter_evaluated, key=lambda e: float(e["violation_deficit"]))
                mu = space.clamp(
                    [
                        0.50 * float(best_near_iter["vector"][j]) + 0.50 * mu[j]
                        for j in range(len(space.params))
                    ]
                )

            for idx_f, val_f in frozen_anchor.items():
                mu[idx_f] = val_f

            stagnation_iters = 0 if improved else (stagnation_iters + 1)
            step_mult = 1.12 if improved else (0.82 if feasible_rate < 0.15 else 0.94)
            for j, spec in enumerate(space.params):
                g_scale = float(current_hints.group_scales.get(spec.group, 1.0))
                new_sig = sigma[j] * step_mult * (0.75 + 0.25 * g_scale)
                sigma[j] = min(0.40 * spec.scale, max(0.03 * spec.scale, new_sig))
            if stagnation_iters >= 10:
                sigma = [max(sigma[j], 0.16 * spec.scale) for j, spec in enumerate(space.params)]
                stagnation_iters = 0

            actual_completed = it
            iter_best_gain = max(
                (
                    float((e.get("gate_report") or {}).get("objectives", {}).get("speed_gain_kn", -1e9))
                    for e in iter_feasible
                ),
                default=None,
            )
            if iter_best_gain is not None and iter_best_gain > best_gain_kn + config.stop_min_gain_kn:
                best_gain_kn = iter_best_gain
                no_gain_iters = 0
            else:
                no_gain_iters += 1

            _write_pareto_and_best(work, ledger_entries, tier2_verified, provenance, baseline)
            if config.stop_patience_iters > 0 and no_gain_iters >= config.stop_patience_iters:
                provenance["stopped_early"] = True
                provenance["stop_reason"] = (
                    f"no speed_gain_kn improvement >= {config.stop_min_gain_kn:.6f} kn "
                    f"for {no_gain_iters} consecutive iterations"
                )
                _save_checkpoint(it, "running", False)
                break
            _save_checkpoint(it, "running", False)

    # Step 5: Optional Tier 2 top-K verification
    ran_new_iterations = start_iter <= config.iterations
    diagnostic_tier2 = bool(config.cfd_dry_run or config.quick_tier2)
    tier2_done = False
    if config.tier2_top > 0:
        frontier_now = _update_pareto_frontier(ledger_entries)
        non_base_front = [e for e in frontier_now if e.get("design_hash") != baseline.design_hash]
        candidates_to_verify = list(non_base_front if non_base_front else frontier_now)
        candidates_to_verify.sort(
            key=lambda e: (
                _composite_utility((e.get("gate_report") or {}).get("objectives") or {}),
                str(e.get("candidate_id", "")),
            ),
            reverse=True,
        )
        selected = _select_diverse_tier2_candidates(candidates_to_verify, config.tier2_top, space)

        for entry in selected:
            d_hash = str(entry["design_hash"])
            cached = tier2_verified.get(d_hash)
            if isinstance(cached, dict):
                c_seak = cached.get("seakeeping") or {}
                c_cfd = cached.get("cfd") or {}
                c_gate = cached.get("gate_report") or {}
                if (
                    not diagnostic_tier2
                    and cached.get("seakeeping_rejected")
                    and c_seak.get("valid")
                    and not c_seak.get("quick")
                ):
                    entry["tier2_seakeeping"] = c_seak
                    entry["tier2_cfd"] = None
                    entry["tier2_passed"] = False
                    if c_gate:
                        entry["gate_report"] = c_gate
                        entry["utility_score"] = _composite_utility(c_gate.get("objectives") or {})
                    if cached.get("diagnosis"):
                        entry["diagnosis"] = cached["diagnosis"]
                    continue
                if (
                    c_seak.get("valid")
                    and bool(c_seak.get("quick")) == bool(config.quick_tier2)
                    and c_cfd.get("valid")
                    and bool(c_cfd.get("dry_run")) == bool(config.cfd_dry_run)
                    and (cfd_fn is not None or (c_cfd.get("mode") or COLD_MODE) == cfd_result_mode)
                    # a paired difference is only valid against the reference it was taken on
                    and (
                        cfd_fn is not None
                        or c_cfd.get("mode") != PAIRED_MODE
                        or (c_cfd.get("mesh_info") or {}).get("reference") == current_reference_key(baseline)
                    )
                ):
                    entry["tier2_seakeeping"] = c_seak
                    entry["tier2_cfd"] = c_cfd
                    entry["tier2_passed"] = bool(
                        c_gate.get("passed")
                        and not c_seak.get("quick")
                        and not c_cfd.get("dry_run")
                    )
                    if c_gate:
                        objs = dict(c_gate.get("objectives") or {})
                        if diagnostic_tier2:
                            entry["tier2_gate_report"] = c_gate
                            if cached.get("diagnosis"):
                                entry["tier2_diagnosis"] = cached["diagnosis"]
                        else:
                            entry["gate_report"] = c_gate
                            if cached.get("diagnosis"):
                                entry["diagnosis"] = cached["diagnosis"]
                            entry["utility_score"] = _composite_utility(objs)
                    continue

            hull_path = Path(str(entry["hull_path"]))
            cand_hull = Hull.model_validate_json(hull_path.read_text(encoding="utf-8"))
            t2_dir = work / "tier2" / str(entry["candidate_id"])
            t2_dir.mkdir(parents=True, exist_ok=True)

            if seakeeping_fn is not None:
                seak = seakeeping_fn(cand_hull, t2_dir / "seakeeping", baseline)
            else:
                seak = evaluate_tier2_seakeeping(
                    cand_hull,
                    t2_dir / "seakeeping",
                    baseline,
                    quick=config.quick_tier2,
                    n_jobs=config.tier2_n_jobs,
                )

            cand_metrics = _metrics_from_dict(entry["metrics"])
            # A relaxed campaign keeps its relaxation through Tier 2: without it every hull that
            # used the relaxation would fail here on the Tier 0/1 gate it was allowed to cross.
            seak_gate = evaluate_gates(
                cand_metrics, baseline, seakeeping=seak, gate_relaxation=relax_obj
            )
            if not diagnostic_tier2 and (not seak.valid or not seak_gate.passed):
                seak_diag = diagnose_candidate(
                    cand_metrics,
                    seak_gate,
                    seakeeping=seak,
                    vector=entry.get("vector"),
                    space=space,
                )
                t2_seak_d = seak.to_dict()
                t2_gate_d = seak_gate.to_dict()
                t2_diag_d = seak_diag.to_dict()
                entry["tier2_seakeeping"] = t2_seak_d
                entry["tier2_cfd"] = None
                entry["tier2_passed"] = False
                entry["gate_report"] = t2_gate_d
                entry["diagnosis"] = t2_diag_d
                entry["utility_score"] = _composite_utility(seak_gate.objectives)
                tier2_verified[d_hash] = {
                    "candidate_id": entry["candidate_id"],
                    "design_hash": d_hash,
                    "hull_path": str(hull_path),
                    "seakeeping": t2_seak_d,
                    "cfd": None,
                    "gate_report": t2_gate_d,
                    "diagnosis": t2_diag_d,
                    "tier2_passed": False,
                    "seakeeping_rejected": True,
                }
                t2_ledger = dict(entry)
                t2_ledger["timestamp_utc"] = _utc_now()
                t2_ledger["provenance"] = {**provenance, "stage": "tier2_verification"}
                append_jsonl_atomic(ledger_path, t2_ledger)
                # A resume reads Tier 2 verdicts from pareto.json, and one CFD verdict can take an
                # hour: write it now, not after the last candidate.
                _write_pareto_and_best(work, ledger_entries, tier2_verified, provenance, baseline)
                continue

            if cfd_fn is not None:
                cfd = cfd_fn(cand_hull, t2_dir / "cfd", baseline)
            else:
                cfd = evaluate_tier2_cfd_mode(
                    cand_hull,
                    t2_dir / "cfd",
                    baseline,
                    mode=config.cfd_mode,
                    dry_run=config.cfd_dry_run,
                )

            t2_gate = evaluate_gates(
                cand_metrics, baseline, seakeeping=seak, cfd=cfd, gate_relaxation=relax_obj
            )
            t2_diag = diagnose_candidate(
                cand_metrics,
                t2_gate,
                seakeeping=seak,
                cfd=cfd,
                vector=entry.get("vector"),
                space=space,
            )
            t2_seak_d = seak.to_dict()
            t2_cfd_d = cfd.to_dict()
            t2_gate_d = t2_gate.to_dict()
            t2_diag_d = t2_diag.to_dict()

            entry["tier2_seakeeping"] = t2_seak_d
            entry["tier2_cfd"] = t2_cfd_d
            entry["tier2_passed"] = bool(
                t2_gate.passed
                and seak.valid
                and not seak.quick
                and cfd.valid
                and not cfd.dry_run
            )
            if diagnostic_tier2:
                entry["tier2_gate_report"] = t2_gate_d
                entry["tier2_diagnosis"] = t2_diag_d
            else:
                entry["gate_report"] = t2_gate_d
                entry["diagnosis"] = t2_diag_d
                entry["utility_score"] = _composite_utility(t2_gate.objectives)

            tier2_verified[d_hash] = {
                "candidate_id": entry["candidate_id"],
                "design_hash": d_hash,
                "hull_path": str(hull_path),
                "seakeeping": t2_seak_d,
                "cfd": t2_cfd_d,
                "gate_report": t2_gate_d,
                "diagnosis": t2_diag_d,
                "tier2_passed": entry["tier2_passed"],
            }
            # Record Tier 2 verification event in ledger for durability across resume
            t2_ledger = dict(entry)
            t2_ledger["timestamp_utc"] = _utc_now()
            t2_ledger["provenance"] = {**provenance, "stage": "tier2_verification"}
            append_jsonl_atomic(ledger_path, t2_ledger)
            _write_pareto_and_best(work, ledger_entries, tier2_verified, provenance, baseline)

        tier2_done = True

    final_tier2_done = (
        (tier2_done or prior_tier2_completed)
        if (config.resume and config.tier2_top == 0 and not ran_new_iterations)
        else tier2_done
    )
    frontier, best_entry = _write_pareto_and_best(
        work, ledger_entries, tier2_verified, provenance, baseline
    )
    completed_out = actual_completed if ran_new_iterations else final_completed
    _save_checkpoint(completed_out, "completed", final_tier2_done)

    eval_entries = [e for e in ledger_entries if e.get("status") == "evaluated"]
    feasible_entries = [e for e in eval_entries if (e.get("gate_report") or {}).get("passed")]
    unique_eval_hashes = {e.get("design_hash") for e in eval_entries if e.get("design_hash")}
    unique_feas_hashes = {e.get("design_hash") for e in feasible_entries if e.get("design_hash")}

    return CampaignResult(
        work_dir=str(work),
        status="completed",
        seed=effective_seed,
        completed_iterations=completed_out,
        target_iterations=final_completed,
        total_evaluations=len(unique_eval_hashes),
        feasible_count=len(unique_feas_hashes),
        pareto_count=len(frontier),
        best_candidate_id=best_entry.get("candidate_id") if best_entry else None,
        best_design_hash=best_entry.get("design_hash") if best_entry else baseline.design_hash,
        best_hull_path=str(work / "best_candidate.hull.json"),
        pareto_front=frontier,
        tier2_verified=tier2_verified,
        provenance=provenance,
        artifacts={
            "state_json": str(work / "state.json"),
            "pareto_json": str(work / "pareto.json"),
            "ledger_jsonl": str(work / "ledger.jsonl"),
            "best_candidate_hull_json": str(work / "best_candidate.hull.json"),
        },
        wave_summary=_summarize_wave_runs(eval_entries),
        proposal_summary=dict(proposal_stats) if config.proposal_gate_repair else {},
    )


def run_smoke(
    work_dir: Path,
    *,
    seed: int = 42,
    iterations: int = 2,
    population: int = 2,
    workers: int = 1,
    skip_resistance: bool = False,
    repo_root: Path | None = None,
    evaluator_fn: Callable[[Hull, Path, BaselineReference], CandidateMetrics] | None = None,
) -> CampaignResult:
    """Run a fast deterministic smoke campaign (baseline + small perturbations)."""
    cfg = CampaignConfig(
        iterations=iterations,
        population=population,
        seed=seed,
        work_dir=Path(work_dir),
        tier2_top=0,
        workers=workers,
        resume=False,
        skip_resistance=skip_resistance,
        pre_screen=False,
    )
    return run_campaign(cfg, repo_root=repo_root, evaluator_fn=evaluator_fn)


def load_campaign_status(
    work_dir: Path,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Load and validate durable campaign artifacts (state, pareto, ledger)."""
    work = Path(work_dir)
    root = DEFAULT_REPO_ROOT if repo_root is None else Path(repo_root).resolve()
    baseline = load_baseline_reference(root)
    space = DesignSpace.default()
    state, ledger_entries, pareto_raw = _validate_and_load_resume_state(work, space, baseline)

    eval_entries = [e for e in ledger_entries if e.get("status") == "evaluated"]
    unique_eval_hashes = {e.get("design_hash") for e in eval_entries if e.get("design_hash")}
    unique_feas_hashes = {
        e.get("design_hash")
        for e in eval_entries
        if (e.get("gate_report") or {}).get("passed") and e.get("design_hash")
    }
    frontier = pareto_raw.get("frontier") or []
    best_id = pareto_raw.get("best_candidate_id")
    best_hash = pareto_raw.get("best_design_hash")
    best_entry = next(
        (e for e in reversed(eval_entries) if e.get("candidate_id") == best_id),
        frontier[0] if frontier else None,
    )

    return {
        "command": "status",
        "work_dir": str(work),
        "status": state.status,
        "iteration": state.completed_iterations,
        "completed_iterations": state.completed_iterations,
        "target_iterations": state.target_iterations,
        "seed": state.seed,
        "total_evaluations": len(unique_eval_hashes),
        "ledger_records": len(ledger_entries),
        "feasible_count": len(unique_feas_hashes),
        "pareto_count": len(frontier),
        "pareto_front": frontier,
        "best_candidate": best_entry,
        "best_candidate_id": best_id,
        "best_design_hash": best_hash,
        "best_hull_path": str(work / "best_candidate.hull.json"),
        "tier2_verified": pareto_raw.get("tier2_verified") or {},
        "wave_summary": _summarize_wave_runs(eval_entries),
        "state": state.to_dict(),
        "adaptation_hints": state.adaptation_hints,
        "artifacts": {
            "state_json": str(work / "state.json"),
            "pareto_json": str(work / "pareto.json"),
            "ledger_jsonl": str(work / "ledger.jsonl"),
            "best_candidate_hull_json": str(work / "best_candidate.hull.json"),
        },
    }


__all__ = [
    "SEARCH_LOADS",
    "CampaignConfig",
    "CampaignResult",
    "CampaignState",
    "LedgerEntry",
    "ResumeStateError",
    "append_jsonl_atomic",
    "load_campaign_status",
    "run_campaign",
    "run_smoke",
    "write_json_atomic",
]
