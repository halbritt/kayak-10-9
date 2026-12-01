"""Re-measure a campaign's best hulls before any of them is called faster.

Two stages, always in this order:

1. Net drag from the wave field (``run_stage1``). Each finalist and the comparison baseline are
   solved with the lateral low-pass term on at 60 and at 80 stations, in two poses: each hull at
   its own free sinkage and trim at each speed (running), and at its static waterplane (level).
   The wave drag is read from the wave field (``rsi.panel_solver.wave_drag``) with its error
   estimate: the spread of the three readings and the change from 60 to 80 stations. The
   friction debit is added (``rsi.evaluator.charged_friction``: an increase of formula friction
   counts, a decrease earns nothing). The bar ``DRAG_BAR_N`` is applied in the running pose to
   the value plus its error. The level-pose values are reported, and a level-pose loss is
   flagged in the verdict text; it does not fail a hull. This stage decides "faster" and reads
   no seakeeping result. The twelve pressure-route grids and five grid families of gates
   versions up to 16 are gone from this module: the hull pressure integral they averaged is not
   grid-converged on this hull (rsi.gates, version 17).
2. Seakeeping gates (``run_stage2``), 18 to 40 minutes per hull, only for the hulls that cleared
   the bar in stage 1, in stage-1 ranking order. Beside the gate verdict each hull gets its change
   against the comparison baseline in every gated seakeeping measure. That change is reported and
   never fails a hull (owner, 2026-11-29: the bar is the gates against the Epic 18X).

The comparison baseline is the repository's baseline hull, or the hull file given as
``baseline_hull`` (for example the previous baseline after a promotion). The finalists are the
top of a campaign ledger, or the hull files given as ``candidates``.

``verify_finalists`` runs both and writes a summary that names, per hull, what was checked and
what was not. A hull whose seakeeping was not run is never reported as verified.

When no hull cleared the bar, stage 2 has nothing to run. The log, the summary lines and the
summary JSON then say so, with each hull's reason, and the summary does not list stage 2 as run
(``stages_run``, ``stage2_status``; per hull ``stage2`` and ``stage2_not_run_reason``).
``seakeeping_for_uncleared`` runs the seakeeping gates and the change against the comparison
baseline for those hulls as well. That is a report: such a hull stays "not verified".
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from contextlib import contextmanager
from functools import lru_cache
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np

from rsi import panel_solver as ps

# --------------------------------------------------------------------------------------------
# What is measured
# --------------------------------------------------------------------------------------------

LOAD_LB = 225.0
SPEEDS_KN: tuple[float, ...] = (5.0, 5.5, 6.2)
IDX_NO_LOSS = SPEEDS_KN.index(5.0)
IDX_GAIN = SPEEDS_KN.index(5.5)

# name -> (stations, free-surface rows, girth panels). Single precision, Dawson, lateral low-pass
# term on, free surface long enough for the wave-field readings: the Tier 1 wave term
# (rsi.evaluator.wave_term_config) on its own grid and on a finer one.
GRID_SPECS: dict[str, tuple[int, int, int]] = {
    "wf60": (60, 36, 8),
    "wf80": (80, 48, 8),
}
VALUE_GRID = "wf80"  # the values are those of this grid
SECOND_GRID = "wf60"  # the change from this grid to VALUE_GRID goes into the error estimate
# Each hull's own sinkage and trim are computed on this grid, as Tier 1 computes them, and the
# hull is then solved in that pose on both grids.
POSE_GRID = "wf60"
POSES: tuple[str, ...] = ("level", "running")
BAR_POSE = "running"
READING_KEYS: tuple[str, ...] = ("pressure_N", "wide_box_N", "close_box_N", "wave_cut_N")

# The bar a finalist must clear to be called faster than the baseline. Net drag is the wave drag
# read from the wave field plus the friction debit, finalist minus baseline, at VALUE_GRID. Its
# error is what rsi.panel_solver.wave_drag returns for the difference: the root sum of squares of
# half the range of the three readings and the change between the two grids. In the running pose
# the gain at 5.5 kn must exceed DRAG_BAR_N at the unfavourable end of the error (value plus
# error below minus the bar), and at 5.0 kn the value plus its error may not be a loss. The level
# pose is reported and a loss there is flagged; it does not fail a hull. A smaller gain is
# reported as "not resolved". Changing the bar changes what the project calls faster: an owner
# decision.
DRAG_BAR_N = 0.05

# GPU memory. The dense work takes about 73 bytes per panel squared in double precision
# (docs/panel-solver/README.md), half that in single, plus the CUDA context. The card is shared
# with other services, so "auto" sends a grid to the GPU only when it fits in what is free now,
# less a reserve, and solves it on the host otherwise.
GPU_BYTES_PER_PANEL_SQ_SINGLE = 37.0
GPU_CONTEXT_BYTES = 350 * 2**20
GPU_RESERVE_BYTES = 256 * 2**20

STAGE1_FILE = "panel_finalist_ranking.json"
SUMMARY_FILE = "finalist_verification.json"
SOLVE_CACHE_FILE = "panel_solves.jsonl"
BACKENDS = ("auto", "cupy", "numpy")
STAGES = ("all", "1", "2")

Log = Callable[[str], None]


def _print(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------------------------
# Finalist selection
# --------------------------------------------------------------------------------------------


def read_ledger(campaign_dir: Path) -> list[dict[str, Any]]:
    path = Path(campaign_dir) / "ledger.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"No ledger.jsonl in campaign directory {campaign_dir}")
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def _speed_gain(row: dict[str, Any]) -> float | None:
    try:
        val = float(row["gate_report"]["objectives"]["speed_gain_kn"])
    except (KeyError, TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def select_finalists(rows: Iterable[dict[str, Any]], top: int) -> list[dict[str, Any]]:
    """The ``top`` feasible hulls with the highest ledger speed gain among iterations >= 1.

    A candidate id that appears twice counts once (its last row). Two candidates with the same
    design hash are one hull; the first in ranking order is kept.
    """
    if top < 1:
        raise ValueError("top must be at least 1")
    by_cid: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("status") == "evaluated" and row.get("candidate_id"):
            by_cid[str(row["candidate_id"])] = row
    feasible = [
        r
        for r in by_cid.values()
        if int(r.get("iteration") or 0) >= 1
        and bool((r.get("gate_report") or {}).get("passed"))
        and _speed_gain(r) is not None
    ]
    feasible.sort(key=lambda r: (-float(_speed_gain(r)), str(r["candidate_id"])))  # type: ignore[arg-type]
    out: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for r in feasible:
        dh = str(r.get("design_hash") or r["candidate_id"])
        if dh in seen_hashes:
            continue
        seen_hashes.add(dh)
        out.append(r)
        if len(out) >= top:
            break
    return out


def _campaign_baseline_hash(rows: Iterable[dict[str, Any]]) -> str | None:
    for row in rows:
        if int(row.get("iteration") or 0) == 0 and row.get("candidate_id") == "baseline":
            return row.get("design_hash")
    return None


def _resolve_hull_path(campaign_dir: Path | None, row: dict[str, Any]) -> Path:
    listed = Path(str(row.get("hull_path") or ""))
    if listed.is_file():
        return listed
    if campaign_dir is None:
        raise FileNotFoundError(f"Hull file of {row['candidate_id']} not found: {listed}")
    local = Path(campaign_dir) / "candidates" / str(row["candidate_id"]) / "candidate.hull.json"
    if local.is_file():
        return local
    raise FileNotFoundError(f"Hull file of {row['candidate_id']} not found: {listed} or {local}")


def hull_design_hash(path: Path) -> str:
    """Design hash of a hull file."""
    from kayakgen.model.hull import Hull

    return Hull.model_validate_json(Path(path).read_text()).design_hash()


def _ledger_for_hull_file(path: Path) -> Path | None:
    """The ledger of the campaign a hull file lies in (``candidates/<id>/candidate.hull.json`` or
    a file in the campaign directory itself), or None."""
    for parent in list(Path(path).resolve().parents)[:3]:
        if (parent / "ledger.jsonl").is_file():
            return parent / "ledger.jsonl"
    return None


def _file_candidate_id(path: Path) -> str:
    name = Path(path).name
    for suffix in (".hull.json", ".json"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    if name in ("candidate", "best_candidate", ""):
        name = f"{Path(path).resolve().parent.name}_{name}".strip("_")
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name) or "candidate"


def explicit_finalists(
    paths: Sequence[Path], campaign_rows: Sequence[dict[str, Any]] = ()
) -> list[dict[str, Any]]:
    """Finalist rows for hull files named on the command line, in the order given.

    A file whose design hash is in ``campaign_rows`` or in the ledger of the campaign directory it
    lies in takes that row's candidate id, iteration and ledger speed gain, and records which
    hull that campaign searched from. Any other file is named after the file. A design hash given
    twice counts once.
    """
    out: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    used_ids: set[str] = set()
    for raw in paths:
        path = Path(raw)
        if not path.is_file():
            raise FileNotFoundError(f"Candidate hull file not found: {path}")
        try:
            d_hash = hull_design_hash(path)
        except Exception as exc:  # noqa: BLE001 - pydantic and JSON errors alike
            raise ValueError(f"Invalid candidate hull JSON {path}: {exc}") from exc
        if d_hash in seen_hashes:
            continue
        seen_hashes.add(d_hash)
        sources: list[tuple[str | None, Sequence[dict[str, Any]]]] = [(None, campaign_rows)]
        own_ledger = _ledger_for_hull_file(path)
        if own_ledger is not None:
            sources.append((str(own_ledger), read_ledger(own_ledger.parent)))
        match: dict[str, Any] | None = None
        ledger_path: str | None = None
        ledger_base: str | None = None
        for src, rows in sources:
            hits = [r for r in rows if r.get("status") == "evaluated" and r.get("design_hash") == d_hash]
            if hits:
                match, ledger_path, ledger_base = hits[-1], src, _campaign_baseline_hash(rows)
                break
        cid = str(match["candidate_id"]) if match and match.get("candidate_id") else _file_candidate_id(path)
        base_cid, n = cid, 1
        while cid in used_ids or cid == "baseline":
            n += 1
            cid = f"{base_cid}_{n}"
        used_ids.add(cid)
        out.append(
            {
                "candidate_id": cid,
                "design_hash": d_hash,
                "hull_path": str(path),
                "iteration": int(match["iteration"]) if match and match.get("iteration") is not None else None,
                "ledger_speed_gain_kn": _speed_gain(match) if match else None,
                "ledger_path": ledger_path,
                "ledger_baseline_design_hash": ledger_base,
                "in_ledger": match is not None,
            }
        )
    return out


# --------------------------------------------------------------------------------------------
# Verdict against the bar (pure)
# --------------------------------------------------------------------------------------------


def bar_definition() -> dict[str, Any]:
    """The bar as it is written into every result (promote compares a result's bar with this)."""
    return {
        "drag_bar_N": DRAG_BAR_N,
        "gain_speed_kn": SPEEDS_KN[IDX_GAIN],
        "no_loss_speed_kn": SPEEDS_KN[IDX_NO_LOSS],
        "pose": BAR_POSE,
        "reading": "wave_field",
        "value_grid": VALUE_GRID,
        "second_grid": SECOND_GRID,
        "applied_to": "value_plus_error",
        "friction": "debit_only",
    }


def wave_difference(
    hull: dict[str, dict[str, Sequence[float]]], base: dict[str, dict[str, Sequence[float]]]
) -> list[ps.WaveDrag]:
    """Wave drag of a hull less the baseline's at each of SPEEDS_KN, with the error estimate.

    ``hull`` and ``base`` are ``{grid: {reading: [newtons at each of SPEEDS_KN]}}`` for the grids
    VALUE_GRID and SECOND_GRID and the readings READING_KEYS, in one pose. Each reading is
    differenced, then combined (``WaveDrag.minus``): the value is the mean of the three
    wave-field differences on VALUE_GRID.
    """

    def drag(table: dict[str, dict[str, Sequence[float]]], i: int) -> ps.WaveDrag:
        u = SPEEDS_KN[i] * ps.KN
        second = ps.WaveDrag.from_readings(u, *(float(table[SECOND_GRID][k][i]) for k in READING_KEYS))
        return ps.WaveDrag.from_readings(u, *(float(table[VALUE_GRID][k][i]) for k in READING_KEYS), second)

    return [drag(hull, i).minus(drag(base, i)) for i in range(len(SPEEDS_KN))]


def judge_hull(
    hull_readings: dict[str, dict[str, dict[str, Sequence[float]]]],
    base_readings: dict[str, dict[str, dict[str, Sequence[float]]]],
    friction_change_N: Sequence[float],
) -> dict[str, Any]:
    """Net drag against the baseline in both poses, with its error, and the bar verdict.

    ``hull_readings`` and ``base_readings`` are ``{pose: {grid: {reading: [per speed]}}}``.
    ``friction_change_N`` is the friction formula's change at each of SPEEDS_KN (negative: the
    formula says less friction); only an increase is added to the net drag.
    """
    change = [float(x) for x in friction_change_N]
    debit = [max(x, 0.0) for x in change]
    poses_out: dict[str, Any] = {}
    for pose in POSES:
        diff = wave_difference(hull_readings[pose], base_readings[pose])
        net = [d.value_N + debit[i] for i, d in enumerate(diff)]
        poses_out[pose] = {
            "dwave_N": [float(d.value_N) for d in diff],
            "dwave_second_grid_N": [float(d.second.value_N) for d in diff],  # type: ignore[union-attr]
            "spread_N": [float(d.spread_N) for d in diff],
            "grid_N": [float(d.grid_N or 0.0) for d in diff],
            "error_N": [float(d.error_N) for d in diff],
            "dpressure_N": [float(d.pressure_N) for d in diff],
            "dnet_N": [float(x) for x in net],
            "dnet_plus_error_N": [float(net[i] + d.error_N) for i, d in enumerate(diff)],
        }
    run = poses_out[BAR_POSE]
    worst = run["dnet_plus_error_N"][IDX_GAIN]
    checks = {
        "gain_running": bool(worst < -DRAG_BAR_N),
        "no_loss_at_5kn_running": bool(run["dnet_plus_error_N"][IDX_NO_LOSS] <= 0.0),
    }
    checks["clears"] = bool(checks["gain_running"] and checks["no_loss_at_5kn_running"])
    failed: list[str] = []
    if not checks["gain_running"]:
        failed.append(
            f"gain at {SPEEDS_KN[IDX_GAIN]:g} kn not above the bar in the running pose: net "
            f"{run['dnet_N'][IDX_GAIN]:+.3f} N with error {run['error_N'][IDX_GAIN]:.3f} N"
        )
    if not checks["no_loss_at_5kn_running"]:
        failed.append(
            f"loses at {SPEEDS_KN[IDX_NO_LOSS]:g} kn in the running pose: net "
            f"{run['dnet_N'][IDX_NO_LOSS]:+.3f} N with error {run['error_N'][IDX_NO_LOSS]:.3f} N"
        )
    # Reported, never a failure: a loss at level pose at either speed of the bar.
    lvl = poses_out["level"]
    level_flags = [
        f"loses at {SPEEDS_KN[i]:g} kn at level pose: net {lvl['dnet_N'][i]:+.3f} N with error {lvl['error_N'][i]:.3f} N"
        for i in (IDX_NO_LOSS, IDX_GAIN)
        if lvl["dnet_N"][i] > 0.0
    ]
    return {
        "poses": poses_out,
        "friction_change_N": change,
        "friction_debit_N": debit,
        "bar_checks": checks,
        "clears_bar": bool(checks["clears"]),
        # Net drag at the gain speed in the running pose at the unfavourable end of its error
        # (negative is a gain). The bar asks for less than -DRAG_BAR_N.
        "worst_dnet_at_gain_speed_N": float(worst),
        "bar_failures": failed,
        "level_pose_flags": level_flags,
    }


# --------------------------------------------------------------------------------------------
# Panel solves
# --------------------------------------------------------------------------------------------


def grid_config(grid: str) -> ps.PanelConfig:
    from rsi.evaluator import wave_term_config

    return wave_term_config(GRID_SPECS[grid])


def gpu_bytes_needed(grid: str) -> int:
    """Estimate of the GPU memory one solve on ``grid`` needs, CUDA context included."""
    n = sum(grid_config(grid).n_panels())
    return int(GPU_BYTES_PER_PANEL_SQ_SINGLE * n * n) + GPU_CONTEXT_BYTES


def gpu_free_bytes() -> int | None:
    """Free memory on the first GPU as the driver reports it now, or None when there is no GPU."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return None
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        return int(float(proc.stdout.strip().splitlines()[0])) * 2**20
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _cupy_importable() -> bool:
    try:
        import cupy  # type: ignore[import-not-found]  # noqa: F401
    except Exception:  # noqa: BLE001 - a broken CUDA install must not stop a host run
        return False
    return True


def plan_devices(backend: str, free_bytes: int | None, cupy_ok: bool) -> dict[str, str]:
    """Which device each grid is solved on: ``{grid: "cupy" | "numpy"}``."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {', '.join(BACKENDS)}, got {backend!r}")
    if backend == "numpy":
        return dict.fromkeys(GRID_SPECS, "numpy")
    if backend == "cupy":
        if not cupy_ok:
            raise RuntimeError("backend 'cupy' requested but CuPy is not usable in this environment")
        return dict.fromkeys(GRID_SPECS, "cupy")
    if not cupy_ok or free_bytes is None:
        return dict.fromkeys(GRID_SPECS, "numpy")
    budget = free_bytes - GPU_RESERVE_BYTES
    return {g: ("cupy" if gpu_bytes_needed(g) <= budget else "numpy") for g in GRID_SPECS}


def _free_gpu_pool() -> None:
    try:
        import cupy as cp  # type: ignore[import-not-found]

        cp.get_default_memory_pool().free_all_blocks()
    except Exception:  # noqa: BLE001
        pass


@lru_cache(maxsize=4)
def _mesh(hull_path: str) -> tuple[np.ndarray, np.ndarray]:
    from rsi.panel_hull import hull_mesh

    return hull_mesh(Path(hull_path))


def _init_cpu_worker(threads: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["KAYAK109_PANEL_THREADS"] = str(threads)


def solve_task(task: dict[str, Any], backend: str = "numpy") -> dict[str, Any]:
    """One hull on one grid: its running pose (``kind`` "pose") or its wave-field readings.

    "pose": the hull is set free to sink and trim at each of SPEEDS_KN; the result has ``poses``,
    one ``{speed_kn, sinkage_m, trim_rad, iterations}`` per speed. "readings": the hull is held
    at ``task["poses"]``, one ``(sinkage_m, trim_rad)`` per speed (the level pose is all zeros and
    shares one assembly across the speeds), and the result has ``readings``, the lists
    READING_KEYS at each speed.
    """
    from rsi.evaluator import KG_M, PANEL_WAVE_POSE_MAX_ITERATIONS, RHO_SEAWATER

    t0 = time.monotonic()
    V, F = _mesh(task["hull_path"])
    cfg = grid_config(task["grid"])
    h0 = float(task["h0"])
    u_arr = np.asarray(SPEEDS_KN, dtype=float) * ps.KN
    out: dict[str, Any] = {"key": task["key"], "label": task.get("label", ""), "backend": backend}
    if task["kind"] == "pose":
        poses_out: list[dict[str, float]] = []
        for kn, u in zip(SPEEDS_KN, u_arr):
            res = ps.solve_free(
                V,
                F,
                float(u),
                cfg,
                volume_m3=float(task["volume_m3"]),
                vcg_m=float(V[:, 2].min()) + KG_M,
                rho=RHO_SEAWATER,
                backend=backend,
                max_iterations=PANEL_WAVE_POSE_MAX_ITERATIONS,
            )
            if not res.pose_converged:
                raise ValueError(f"the running pose of {task.get('label', '')} did not settle at {kn:g} kn")
            poses_out.append(
                {
                    "speed_kn": float(kn),
                    "sinkage_m": float(res.sinkage_m),
                    "trim_rad": float(res.trim_rad),
                    "iterations": int(res.pose_iterations or 0),
                }
            )
        out["poses"] = poses_out
    else:
        poses = [(float(s), float(t)) for s, t in task["poses"]]
        if all(p == poses[0] for p in poses):
            groups = [(list(u_arr), poses[0])]
        else:
            groups = [([float(u)], pose) for u, pose in zip(u_arr, poses)]
        drags: list[ps.WaveDrag] = []
        for speeds, (sink, trim) in groups:
            case = ps.solve_wave_field(
                ps.pose_triangles(V, F, h0 + sink, trim),
                speeds,
                cfg,
                rho=RHO_SEAWATER,
                backend=backend,
                h=h0 + sink,
                trim=trim,
            )
            drags += ps.wave_drag(case)
            del case
        readings = {k: [float(getattr(d, k)) for d in drags] for k in READING_KEYS}
        if not all(math.isfinite(v) for vals in readings.values() for v in vals):
            raise ValueError(f"non-finite wave drag for {task['key']}")
        out["readings"] = readings
    out["elapsed_s"] = round(time.monotonic() - t0, 2)
    return out


@contextmanager
def _thread_env(threads: int):
    """Thread limits the spawned host workers inherit (BLAS reads them when it loads)."""
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    saved = {k: os.environ.get(k) for k in names}
    for k in names:
        os.environ[k] = str(threads)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _load_solve_cache(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if path.is_file():
        for ln in path.read_text().splitlines():
            try:
                rec = json.loads(ln)
                out[str(rec["key"])] = rec
            except (ValueError, KeyError, TypeError):
                continue  # a line cut short by an interrupted run
    return out


def _solve_task_gpu(task: dict[str, Any]) -> dict[str, Any]:
    """One GPU solve in the GPU worker process. A failure comes back as data, not as an exception,
    because a CUDA error does not always survive the trip between processes."""
    _free_gpu_pool()
    try:
        return solve_task(task, "cupy")
    except Exception as exc:  # noqa: BLE001
        return {
            "key": task["key"],
            "error": f"{type(exc).__name__}: {exc}",
            "refused": isinstance(exc, ValueError),
        }
    finally:
        _free_gpu_pool()


def _gpu_pool() -> ProcessPoolExecutor:
    """One process that owns the CUDA context. Shutting it down gives the card's memory back, so
    the context is not held while the host solves, which take most of the time, are running."""
    return ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))


def run_solves(
    tasks: Sequence[dict[str, Any]],
    devices: dict[str, str],
    *,
    cache_path: Path,
    allow_host_fallback: bool,
    cpu_workers: int,
    cpu_threads: int,
    log: Log = _print,
) -> dict[str, dict[str, Any]]:
    """Solve every task once; results are appended to ``cache_path`` so a rerun resumes.

    Host tasks run in ``cpu_workers`` processes and GPU tasks, one at a time, in one more. A GPU
    task that fails for anything but a refused geometry is solved on the host instead when
    ``allow_host_fallback`` is set.
    """
    done = _load_solve_cache(cache_path)
    unique = {t["key"]: t for t in tasks}
    todo = [t for k, t in unique.items() if k not in done]
    if len(unique) - len(todo):
        log(f"stage 1: {len(unique) - len(todo)} of {len(unique)} panel solves reused from {cache_path}")
    if not todo:
        return done
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    gpu_tasks = [t for t in todo if devices[t["grid"]] == "cupy"]
    cpu_tasks = [t for t in todo if devices[t["grid"]] != "cupy"]
    cpu_tasks.sort(key=lambda t: -GRID_SPECS[t["grid"]][0])  # longest first
    log(f"stage 1: {len(gpu_tasks)} panel solves on the GPU, {len(cpu_tasks)} on the host")

    def record(rec: dict[str, Any]) -> None:
        done[rec["key"]] = rec
        with open(cache_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        log(f"  solved {rec.get('label', '')} [{rec['backend']}, {rec['elapsed_s']:.0f} s] ({len(done)}/{len(unique)})")

    cpu_pool: ProcessPoolExecutor | None = None
    gpu_pool: ProcessPoolExecutor | None = None
    with _thread_env(cpu_threads):
        try:
            pending: set[Future] = set()
            gpu_left = 0
            if cpu_tasks or (gpu_tasks and allow_host_fallback):
                cpu_pool = ProcessPoolExecutor(
                    max_workers=max(1, cpu_workers),
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_init_cpu_worker,
                    initargs=(cpu_threads,),
                )
                pending |= {cpu_pool.submit(solve_task, t, "numpy") for t in cpu_tasks}
            if gpu_tasks:
                gpu_pool = _gpu_pool()
                pending |= {gpu_pool.submit(_solve_task_gpu, t) for t in gpu_tasks}
                gpu_left = len(gpu_tasks)
            while pending:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in finished:
                    rec = fut.result()
                    if "error" in rec:
                        gpu_left -= 1
                        if rec["refused"] or cpu_pool is None:
                            raise ValueError(f"panel solve {unique[rec['key']]['label']} failed: {rec['error']}")
                        log(f"  GPU solve of {unique[rec['key']]['label']} failed ({rec['error']}); solving on the host")
                        pending.add(cpu_pool.submit(solve_task, unique[rec["key"]], "numpy"))
                    else:
                        gpu_left -= int(rec["backend"] == "cupy")
                        record(rec)
                if gpu_pool is not None and gpu_left == 0:
                    gpu_pool.shutdown(wait=True)
                    gpu_pool = None
        finally:
            for pool in (gpu_pool, cpu_pool):
                if pool is not None:
                    pool.shutdown(wait=True, cancel_futures=True)
    return done


def _versions() -> dict[str, Any]:
    from rsi.baseline import panel_solver_sha256
    from rsi.gates import GATES_VERSION

    out: dict[str, Any] = {
        "panel_solver_sha256": panel_solver_sha256(),
        "gates_version": GATES_VERSION,
        "numpy": np.__version__,
    }
    for mod in ("cupy", "capytaine"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            out[mod] = None
    return out


# --------------------------------------------------------------------------------------------
# Stage 1
# --------------------------------------------------------------------------------------------


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def run_stage1(
    campaign_dir: Path | None,
    out_dir: Path,
    *,
    top: int = 10,
    backend: str = "auto",
    cpu_workers: int = 3,
    cpu_threads: int = 3,
    repo_root: Path | None = None,
    baseline_hull: Path | None = None,
    candidates: Sequence[Path] = (),
    log: Log = _print,
) -> dict[str, Any]:
    """Rank the finalists by wave-field net drag and write ``panel_finalist_ranking.json``.

    The finalists are the ``top`` of the campaign ledger, or the hull files in ``candidates``
    when any are given. They are compared with the repository baseline, or with ``baseline_hull``
    when it is given. Every hull, the baseline included, is solved at its own running pose.
    """
    from rsi.baseline import DEFAULT_REPO_ROOT
    from rsi.evaluator import LB_TO_KG, RHO_SEAWATER
    from rsi.panel_hull import tier1_parts

    campaign_dir = Path(campaign_dir) if campaign_dir is not None else None
    out_dir = Path(out_dir)
    root = DEFAULT_REPO_ROOT if repo_root is None else Path(repo_root).resolve()
    if campaign_dir is None and not candidates:
        raise ValueError("Give a campaign directory or at least one candidate hull file")
    has_ledger = campaign_dir is not None and (not candidates or (campaign_dir / "ledger.jsonl").is_file())
    rows = read_ledger(campaign_dir) if has_ledger else []  # type: ignore[arg-type]
    if candidates:
        finalists = explicit_finalists(candidates, rows)
    else:
        finalists = [
            {**r, "ledger_speed_gain_kn": _speed_gain(r), "in_ledger": True}
            for r in select_finalists(rows, top)
        ]
        if not finalists:
            raise ValueError(f"No feasible hull with iteration >= 1 in {campaign_dir / 'ledger.jsonl'}")

    repo_hull_path = root / "hull" / "kayak-10-9.hull.json"
    repo_hash = hull_design_hash(repo_hull_path)
    if baseline_hull is not None:
        base_path = Path(baseline_hull)
        if not base_path.is_file():
            raise FileNotFoundError(f"Baseline hull file not found: {base_path}")
        try:
            base_hash = hull_design_hash(base_path)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Invalid baseline hull JSON {base_path}: {exc}") from exc
        log(
            f"stage 1: comparison baseline is {base_path} ({base_hash}), "
            + ("the same design as the repository baseline" if base_hash == repo_hash else "NOT the repository baseline")
        )
    else:
        base_path, base_hash = repo_hull_path, repo_hash
    campaign_base_hash = _campaign_baseline_hash(rows)
    # Whether the ledger speed gains are against the hull the drag differences are taken against.
    # None: no campaign ledger was read, or it has no baseline row.
    same_baseline = None if campaign_base_hash is None else campaign_base_hash == base_hash
    if same_baseline is False:
        log(
            "NOTE: the comparison baseline is not the hull this campaign searched from; the ledger "
            "speed gains are against the campaign's baseline, the drag differences below are "
            f"against {base_path}."
        )

    cupy_ok = backend != "numpy" and _cupy_importable()
    free = gpu_free_bytes() if cupy_ok else None
    devices = plan_devices(backend, free, cupy_ok)
    allow_fallback = backend == "auto"
    log(
        f"stage 1: {len(finalists)} finalists, backend {backend}"
        + (f", GPU free {free / 2**20:.0f} MiB" if free is not None else ", no usable GPU")
        + f", GPU grids: {[g for g, d in devices.items() if d == 'cupy'] or 'none'}"
    )

    volume = LOAD_LB * LB_TO_KG / RHO_SEAWATER
    u_arr = np.asarray(SPEEDS_KN, dtype=float) * ps.KN
    base_mesh = _mesh(str(base_path))
    base_h0 = float(ps.static_pose(*base_mesh, volume, 0.0))
    solver_sha = _versions()["panel_solver_sha256"]

    t1_base = tier1_parts(*base_mesh, LOAD_LB, u_arr, baseline=base_mesh)
    hulls: list[dict[str, Any]] = [
        {"candidate_id": "baseline", "design_hash": base_hash, "hull_path": str(base_path), "h0": base_h0}
    ]
    for rank, row in enumerate(finalists, start=1):
        path = _resolve_hull_path(campaign_dir, row)
        mesh = _mesh(str(path))
        t1 = tier1_parts(*mesh, LOAD_LB, u_arr, baseline=base_mesh)
        gain = row.get("ledger_speed_gain_kn")
        ledger_base = row.get("ledger_baseline_design_hash", campaign_base_hash) if row.get("in_ledger") else None
        hulls.append(
            {
                "candidate_id": str(row["candidate_id"]),
                "design_hash": str(row.get("design_hash")),
                "hull_path": str(path),
                "h0": float(ps.static_pose(*mesh, volume, 0.0)),
                "iteration": int(row["iteration"]) if row.get("iteration") is not None else None,
                "search_rank": rank,
                "ledger_speed_gain_kn": float(gain) if gain is not None else None,
                "in_ledger": bool(row.get("in_ledger")),
                "ledger_path": row.get("ledger_path")
                or (str(campaign_dir / "ledger.jsonl") if row.get("in_ledger") and has_ledger else None),
                # The hull the ledger speed gain was measured against, where a ledger names it.
                "ledger_baseline_design_hash": ledger_base,
                "ledger_gain_is_against_comparison_baseline": (
                    None if ledger_base is None else ledger_base == base_hash
                ),
                # The friction formula's change against the comparison baseline. judge_hull adds
                # an increase to the net drag and gives no credit for a decrease.
                "friction_change_N": [
                    float(a - b) for a, b in zip(t1["friction_by_position_N"], t1_base["friction_by_position_N"])
                ],
                "michell_delta_N": [float(a - b) for a, b in zip(t1["michell_N"], t1_base["michell_N"])],
            }
        )

    cache_path = out_dir / SOLVE_CACHE_FILE
    common = dict(
        devices=devices,
        cache_path=cache_path,
        allow_host_fallback=allow_fallback,
        cpu_workers=cpu_workers,
        cpu_threads=cpu_threads,
        log=log,
    )

    # Each hull's own running pose, on the grid Tier 1 computes it on.
    def pose_key(h: dict[str, Any]) -> str:
        sig = json.dumps([GRID_SPECS[POSE_GRID], SPEEDS_KN, LOAD_LB])
        return f"{solver_sha[:16]}|{h['design_hash']}|{POSE_GRID}|own_pose|{sig}"

    pose_tasks = [
        {
            "key": pose_key(h),
            "kind": "pose",
            "label": f"{h['candidate_id']} running pose",
            "hull_path": h["hull_path"],
            "grid": POSE_GRID,
            "h0": h["h0"],
            "volume_m3": volume,
        }
        for h in hulls
    ]
    solved = run_solves(pose_tasks, **common)
    pose_values: dict[str, dict[str, list[tuple[float, float]]]] = {}
    for h in hulls:
        own = solved[pose_key(h)]["poses"]
        h["running_pose"] = own
        pose_values[h["candidate_id"]] = {
            "level": [(0.0, 0.0)] * len(SPEEDS_KN),
            "running": [(float(q["sinkage_m"]), float(q["trim_rad"])) for q in own],
        }
        log(
            f"  {h['candidate_id']} running pose: "
            + ", ".join(
                f"{q['speed_kn']:g} kn sinkage {q['sinkage_m'] * 1000:+.2f} mm trim {q['trim_rad']:+.5f} rad"
                for q in own
            )
        )

    def key_of(h: dict[str, Any], grid: str, pose: str) -> str:
        sig = json.dumps([GRID_SPECS[grid], pose_values[h["candidate_id"]][pose], SPEEDS_KN, LOAD_LB])
        return f"{solver_sha[:16]}|{h['design_hash']}|{grid}|{pose}|wave_field|{sig}"

    tasks = [
        {
            "key": key_of(h, g, pose),
            "kind": "readings",
            "label": f"{h['candidate_id']} {g} {pose}",
            "hull_path": h["hull_path"],
            "grid": g,
            "h0": h["h0"],
            "poses": pose_values[h["candidate_id"]][pose],
        }
        for h in hulls
        for g in GRID_SPECS
        for pose in POSES
    ]
    solved = run_solves(tasks, **common)

    def table(h: dict[str, Any]) -> dict[str, dict[str, dict[str, list[float]]]]:
        return {
            pose: {g: {k: list(v) for k, v in solved[key_of(h, g, pose)]["readings"].items()} for g in GRID_SPECS}
            for pose in POSES
        }

    base_readings = table(hulls[0])
    raw = {"baseline": base_readings}
    ranked: list[dict[str, Any]] = []
    for h in hulls[1:]:
        readings = table(h)
        raw[h["candidate_id"]] = readings
        verdict = judge_hull(readings, base_readings, h["friction_change_N"])
        text = "clears the drag bar" if verdict["clears_bar"] else "not resolved"
        if verdict["level_pose_flags"]:
            text += " (flag: " + "; ".join(verdict["level_pose_flags"]) + ")"
        ranked.append(
            {
                **{k: v for k, v in h.items() if k not in ("h0", "friction_change_N")},
                "is_repository_baseline": h["design_hash"] == repo_hash,
                "is_comparison_baseline": h["design_hash"] == base_hash,
                **verdict,
                "stage1_verdict": text,
            }
        )
    ranked.sort(key=lambda r: (not r["clears_bar"], r["worst_dnet_at_gain_speed_N"], r["search_rank"]))
    for i, r in enumerate(ranked, start=1):
        r["unseen_rank"] = i  # rank after this stage; the name is from the unseen-grid check it replaced

    backends_used: dict[str, list[str]] = {}
    for t in pose_tasks + tasks:
        backends_used.setdefault(t["grid"], [])
        bk = solved[t["key"]]["backend"] if t["key"] in solved else None
        if bk is not None and bk not in backends_used[t["grid"]]:
            backends_used[t["grid"]].append(bk)
    payload = {
        "stage": 1,
        "what": (
            "net drag (wave drag read from the wave field + friction debit), finalist minus baseline, at "
            f"{GRID_SPECS[VALUE_GRID][0]} stations with the change from {GRID_SPECS[SECOND_GRID][0]} stations in "
            "its error; bar applied in the running pose to the value plus its error"
        ),
        "campaign_dir": str(campaign_dir) if campaign_dir is not None else None,
        "top": None if candidates else top,
        "selection": {
            "mode": "candidate_files" if candidates else "ledger_top",
            "top": None if candidates else top,
            "candidate_files": [str(Path(c)) for c in candidates],
        },
        "load_lb": LOAD_LB,
        "speeds_kn": list(SPEEDS_KN),
        "bar": bar_definition(),
        "grids": {g: {"nx_hull": sp[0], "ny_fs": sp[1], "nz_hull": sp[2]} for g, sp in GRID_SPECS.items()},
        "poses": list(POSES),
        "pose_grid": POSE_GRID,
        "baseline": {
            # The hull every drag difference (and stage-2 seakeeping change) is taken against.
            "design_hash": base_hash,
            "hull_path": str(base_path),
            "source": "baseline_hull" if baseline_hull is not None else "repository",
            "repository_baseline_design_hash": repo_hash,
            "is_repository_baseline": base_hash == repo_hash,
            "campaign_baseline_design_hash": campaign_base_hash,
            # True: this comparison baseline is the hull the campaign in campaign_dir searched
            # from, so its ledger gains and these differences share a baseline. False: they do
            # not. None: no campaign ledger with a baseline row was read. Finalists given as
            # files carry their own ledger's answer in ledger_gain_is_against_comparison_baseline.
            "is_campaign_baseline": same_baseline,
        },
        "baseline_running_pose": hulls[0]["running_pose"],
        "backend_requested": backend,
        "backends_used_by_grid": backends_used,
        "versions": _versions(),
        "cleared_bar": [r["candidate_id"] for r in ranked if r["clears_bar"]],
        "not_cleared": [r["candidate_id"] for r in ranked if not r["clears_bar"]],
        "finalists": ranked,
        "raw_wave_readings_N": raw,
    }
    _write_json(out_dir / STAGE1_FILE, payload)
    for r in ranked:
        log(stage1_line(r))
    return payload


def stage1_line(row: dict[str, Any]) -> str:
    def part(pose: str) -> str:
        v = row["poses"][pose]
        return (
            f"{pose} net@{SPEEDS_KN[IDX_GAIN]:g}kn {v['dnet_N'][IDX_GAIN] * 1000:+.1f}"
            f"±{v['error_N'][IDX_GAIN] * 1000:.1f} mN, @{SPEEDS_KN[IDX_NO_LOSS]:g}kn "
            f"{v['dnet_N'][IDX_NO_LOSS] * 1000:+.1f}±{v['error_N'][IDX_NO_LOSS] * 1000:.1f} mN"
        )

    debit = row.get("friction_debit_N") or [0.0] * len(SPEEDS_KN)
    change = row.get("friction_change_N") or [0.0] * len(SPEEDS_KN)
    return (
        f"{row['candidate_id']}: {row['stage1_verdict']} | "
        + " | ".join(part(pose) for pose in (BAR_POSE, *(q for q in POSES if q != BAR_POSE)))
        + f" | friction formula {change[IDX_GAIN] * 1000:+.1f} mN at {SPEEDS_KN[IDX_GAIN]:g} kn, charged "
        f"{debit[IDX_GAIN] * 1000:+.1f} mN"
    )


# --------------------------------------------------------------------------------------------
# Stage 2
# --------------------------------------------------------------------------------------------


# Tier 0/1 metrics that stage 2 computed itself, in <out>/tier01/<candidate id>/.
TIER01_METRICS_FILE = "tier01_metrics.json"


def ledger_metrics_skipped_loads(entry: dict[str, Any] | None) -> list[int]:
    """Loads whose panel-wave curve a ledger row does not have (campaign run with
    --search-loads gated, or a hull that failed a gate before its other loads were solved)."""
    metrics = (entry or {}).get("metrics") or {}
    return [int(lb) for lb in (metrics.get("panel_loads_skipped") or ())]


def ledger_metrics_search_wave(entry: dict[str, Any] | None) -> str | None:
    """Why a ledger row's wave term is the search's and not the full, unguided one (gates version
    18: rsi.evaluator.wave_term_not_full); None when it is the full one or there is no row."""
    raw = (entry or {}).get("metrics")
    if raw is None:
        return None
    from rsi.evaluator import wave_term_not_full
    from rsi.loop import _metrics_from_dict

    return wave_term_not_full(_metrics_from_dict(raw))


def _default_gate_fn(entry: dict[str, Any], baseline: Any, seakeeping: Any) -> Any:
    """The repository's gates for one hull. Tier 0/1 metrics come from the hull's ledger row; a
    hull given as a file that is in no ledger, or whose ledger row lacks loads (run_stage2 passes
    it without metrics), has them computed here, with every load."""
    from rsi.evaluator import wave_term_not_full
    from rsi.gates import evaluate_gates
    from rsi.loop import _metrics_from_dict

    # A row whose wave term is the search's (guided, ten speeds) is never judged here: verification
    # uses the full, unguided wave term (gates version 18). run_stage2 passes such a row without
    # metrics; this check keeps any other caller from using one.
    metrics = _metrics_from_dict(entry["metrics"]) if entry.get("metrics") is not None else None
    if metrics is None or wave_term_not_full(metrics) is not None:
        from kayakgen.model.hull import Hull

        from rsi.evaluator import evaluate_tier0_tier1

        hull = Hull.model_validate_json(Path(entry["hull_path"]).read_text())
        work = Path(entry["tier01_work_dir"])
        metrics = evaluate_tier0_tier1(hull, work, baseline)
        # Every load: for a hull of a campaign that solved only the gated load, this is where its
        # 230 and 265 lb speeds are computed, and where a refusal at those loads shows.
        _write_json(work / TIER01_METRICS_FILE, metrics.to_dict())
    return evaluate_gates(metrics, baseline, seakeeping=seakeeping)


def _default_seakeeping_fn(hull_path: Path, work_dir: Path, baseline: Any, n_jobs: int) -> Any:
    from kayakgen.model.hull import Hull

    from rsi.fidelity import evaluate_tier2_seakeeping

    hull = Hull.model_validate_json(Path(hull_path).read_text())
    return evaluate_tier2_seakeeping(hull, work_dir, baseline, quick=False, n_jobs=n_jobs)


# Gated seakeeping measures, all lower-is-better: field -> (label, unit, decimals of the value).
SEAKEEPING_MEASURES: dict[str, tuple[str, str, int]] = {
    "bow_dips_per_min": ("bow dips", "/min", 2),
    "seat_acc_rms_ms2": ("seat accel", " m/s2", 3),
    "roll_sig_deg": ("roll", " deg", 2),
    "pitch_sig_deg": ("pitch", " deg", 2),
}
SEAKEEPING_CHANGE_RULE = (
    "reported only: the bar is the seakeeping gates against the Epic 18X; a loss against the "
    "comparison baseline never fails a hull (owner, 2026-11-29)"
)
# rsi.gates names its seakeeping gates seakeeping_valid, seakeeping_gm_t_cm and seak_<measure>_<condition>.
SEAKEEPING_GATE_PREFIX = "seak"
PUBLISHED_SEAKEEPING_SOURCE = "published_reference"
COMPUTED_SEAKEEPING_SOURCE = "computed"


def gated_seakeeping_fields(heading: str) -> tuple[str, ...]:
    """The measures rsi.gates limits in a condition with this heading (see its seak_* gates)."""
    from rsi.gates import SEAKEEPING_ASTERN_HEADINGS

    if heading in SEAKEEPING_ASTERN_HEADINGS:
        return ("pitch_sig_deg", "bow_dips_per_min", "seat_acc_rms_ms2", "roll_sig_deg")
    return ("bow_dips_per_min", "seat_acc_rms_ms2")


def gated_seakeeping_conditions() -> list[tuple[float, str, str]]:
    """The (speed, heading, sea) conditions the Tier 2 seakeeping gates read, at 225 lb."""
    from rsi.baseline import TARGET_CAPYTAINE_HEADINGS, TARGET_CAPYTAINE_SEAS, TARGET_CAPYTAINE_SPEEDS_KN

    return [
        (float(speed), heading, sea)
        for speed in TARGET_CAPYTAINE_SPEEDS_KN
        for heading in TARGET_CAPYTAINE_HEADINGS
        for sea in TARGET_CAPYTAINE_SEAS
    ]


def _finite(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _row_map(rows: Iterable[Any]) -> dict[tuple[float, str, str], dict[str, Any]]:
    out: dict[tuple[float, str, str], dict[str, Any]] = {}
    for r in rows or ():
        if isinstance(r, dict) and _finite(r.get("speed_kn")) is not None:
            out[(float(r["speed_kn"]), str(r.get("heading")), str(r.get("sea")))] = r
    return out


def seakeeping_changes(hull_rows: Iterable[Any], baseline_rows: Iterable[Any]) -> dict[str, Any]:
    """Hull minus baseline in every gated seakeeping measure of every gated condition.

    ``pct`` is the change as a percentage of the baseline's value, None where that value is zero.
    ``worst`` names, per measure, the condition with the largest percentage increase and the one
    with the largest absolute increase (a negative number is an improvement everywhere).
    """
    hull_map, base_map = _row_map(hull_rows), _row_map(baseline_rows)
    conditions: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    for key in gated_seakeeping_conditions():
        cond = {"speed_kn": key[0], "heading": key[1], "sea": key[2]}
        h_row, b_row = hull_map.get(key), base_map.get(key)
        measures: dict[str, Any] = {}
        for name in gated_seakeeping_fields(key[1]):
            h = _finite(h_row.get(name)) if h_row is not None else None
            b = _finite(b_row.get(name)) if b_row is not None else None
            if h is None or b is None:
                missing.append({**cond, "measure": name, "missing": "hull" if h is None else "baseline"})
                continue
            measures[name] = {
                "hull": h,
                "baseline": b,
                "delta": round(h - b, 6),
                "pct": round((h / b - 1.0) * 100.0, 3) if b > 0 else None,
            }
        conditions.append({**cond, "measures": measures})
    worst: dict[str, Any] = {}
    for name in SEAKEEPING_MEASURES:
        items = [{**{k: c[k] for k in ("speed_kn", "heading", "sea")}, **c["measures"][name]} for c in conditions if name in c["measures"]]
        if not items:
            continue
        with_pct = [i for i in items if i["pct"] is not None]
        worst[name] = {
            "by_pct": max(with_pct, key=lambda i: i["pct"]) if with_pct else None,
            "by_delta": max(items, key=lambda i: i["delta"]),
            "conditions_compared": len(items),
        }
    return {"conditions": conditions, "worst": worst, "missing": missing}


def _sea_name(sea: str) -> str:
    return sea.split(" (")[0]


def _change_text(name: str, item: dict[str, Any]) -> str:
    label, unit, nd = SEAKEEPING_MEASURES[name]
    pct = f"{item['pct']:+.1f} %" if item["pct"] is not None else "n/a %"
    return (
        f"{label} {pct} ({item['delta']:+.{nd}f}{unit}: {item['hull']:.{nd}f} against {item['baseline']:.{nd}f}"
        f" at {item['speed_kn']:g} kn {item['heading']}, {_sea_name(item['sea'])})"
    )


def worst_changes_text(worst: dict[str, Any]) -> str:
    """One line: per gated measure, the worst change against the comparison baseline."""
    parts = []
    for name in SEAKEEPING_MEASURES:
        w = worst.get(name)
        if w:
            parts.append(_change_text(name, w["by_pct"] or w["by_delta"]))
    return "; ".join(parts)


def seakeeping_change_lines(changes: dict[str, Any]) -> list[str]:
    """One line per gated condition: every gated measure as value and percent."""
    lines = []
    for c in changes["conditions"]:
        cells = []
        for name, m in c["measures"].items():
            label, unit, nd = SEAKEEPING_MEASURES[name]
            pct = f"{m['pct']:+.1f} %" if m["pct"] is not None else "n/a %"
            cells.append(f"{label} {m['hull']:.{nd}f} ({m['delta']:+.{nd}f}{unit}, {pct})")
        lines.append(f"{c['speed_kn']:g} kn {c['heading']}, {_sea_name(c['sea'])}: " + ("; ".join(cells) or "no values"))
    return lines


def baseline_seakeeping(
    stage1_baseline: dict[str, Any],
    baseline: Any,
    out_dir: Path,
    *,
    n_jobs: int = 8,
    seakeeping_fn: Callable[[Path, Path, Any, int], Any] = _default_seakeeping_fn,
    log: Log = _print,
) -> dict[str, Any]:
    """Seakeeping rows of the comparison baseline at 225 lb, and where they came from.

    For the repository baseline they are the published reference that ``load_baseline_reference``
    reads (``data/rsi-seakeeping-reference.json``). For any other hull they are computed by
    ``seakeeping_fn`` (Capytaine; ``rsi.fidelity`` keeps the result in the Tier 2 cache under the
    hull's design hash, so a second run reads it back).
    """
    d_hash = stage1_baseline.get("design_hash")
    out: dict[str, Any] = {"design_hash": d_hash, "source": None, "detail": None, "rows": None, "error": None}
    # A ranking written before the comparison baseline could be chosen is against the repository's.
    if stage1_baseline.get("is_repository_baseline", True):
        from rsi.baseline import SEAKEEPING_REFERENCE_FILE

        out["source"] = PUBLISHED_SEAKEEPING_SOURCE
        out["detail"] = f"data/{SEAKEEPING_REFERENCE_FILE} (k10_9_225), as load_baseline_reference reads it"
        cap = getattr(baseline, "capytaine", None)
        if cap is None:
            out["error"] = "the baseline reference carries no seakeeping rows"
        else:
            out["rows"] = [r.to_dict() for r in cap.rows_225]
            # The file names the hull it was computed for only by this STL checksum.
            out["outer_stl_sha256"] = cap.outer_stl_sha256
        return out
    out["source"] = COMPUTED_SEAKEEPING_SOURCE
    out["detail"] = "Capytaine, same model and settings as the finalists (Tier 2 cache, keyed by design hash)"
    work = Path(out_dir) / "seakeeping" / f"comparison_baseline_{str(d_hash).split(':')[-1][:16]}"
    log(f"stage 2: seakeeping of the comparison baseline {stage1_baseline.get('hull_path')}")
    seak = seakeeping_fn(Path(str(stage1_baseline["hull_path"])), work, baseline, n_jobs)
    out["elapsed_s"] = seak.elapsed_s
    if not seak.valid:
        out["error"] = f"seakeeping of the comparison baseline failed: {seak.error}"
        return out
    out["rows"] = [dict(r) for r in seak.rows or ()]
    out["irregular_points_repaired"] = list((seak.info or {}).get("irregular_points_repaired") or [])
    return out


def run_stage2(
    stage1: dict[str, Any],
    ledger_by_cid: dict[str, dict[str, Any]],
    out_dir: Path,
    baseline: Any,
    *,
    stop_after_passes: int | None = None,
    seakeeping_for_uncleared: bool = False,
    n_jobs: int = 8,
    seakeeping_fn: Callable[[Path, Path, Any, int], Any] = _default_seakeeping_fn,
    gate_fn: Callable[[dict[str, Any], Any, Any], Any] = _default_gate_fn,
    log: Log = _print,
) -> dict[str, Any]:
    """Seakeeping gates for the hulls that cleared the stage-1 bar, in stage-1 ranking order.

    ``baseline`` is the repository's baseline reference: the gates are the repository's (the Epic
    18X floor). Each checked hull also gets its change against the comparison baseline of stage 1
    in every gated measure; that change is reported and decides nothing.

    A hull that did not clear the bar is not eligible: it is listed under ``not_eligible`` with
    its reason, and when no hull is eligible the log says that nothing was run.
    ``seakeeping_for_uncleared`` runs the same gates and the same change report for those hulls
    after the eligible ones. Their records carry ``report_only`` and are kept out of ``passed``
    and ``failed`` (see ``report_only_passed`` and ``report_only_failed``); they do not count
    towards ``stop_after_passes``.
    """
    if stop_after_passes is not None and stop_after_passes < 1:
        raise ValueError("stop_after_passes must be at least 1")
    survivors = [r for r in stage1["finalists"] if r["clears_bar"]]
    uncleared = [r for r in stage1["finalists"] if not r["clears_bar"]]
    not_eligible = [{"candidate_id": r["candidate_id"], "reason": not_cleared_reason(r)} for r in uncleared]
    if not survivors:
        log(
            f"stage 2: NO ELIGIBLE HULL: none of the {len(stage1['finalists'])} finalist(s) cleared the "
            "stage-1 drag bar, so the seakeeping gates are not run for verification"
        )
    for item in not_eligible:
        log(f"  {item['candidate_id']}: not eligible for stage 2: {item['reason']}")
    if uncleared:
        log(
            "stage 2: --seakeeping-for-uncleared: seakeeping of the hull(s) above is run as a REPORT ONLY; "
            "they stay not verified"
            if seakeeping_for_uncleared
            else "stage 2: seakeeping numbers for the hull(s) above without clearing the bar: --seakeeping-for-uncleared (report only)"
        )
    checked: list[dict[str, Any]] = []
    not_run: list[dict[str, str]] = []
    passes = 0
    comparison: dict[str, Any] | None = None
    against_repo = bool(stage1["baseline"].get("is_repository_baseline", True))
    for row, report_only in [(r, False) for r in survivors] + (
        [(r, True) for r in uncleared] if seakeeping_for_uncleared else []
    ):
        cid = row["candidate_id"]
        if not report_only and stop_after_passes is not None and passes >= stop_after_passes:
            not_run.append({"candidate_id": cid, "reason": f"stopped after {stop_after_passes} seakeeping pass(es)"})
            continue
        if comparison is None:
            comparison = baseline_seakeeping(
                stage1["baseline"], baseline, Path(out_dir), n_jobs=n_jobs, seakeeping_fn=seakeeping_fn, log=log
            )
            if comparison["error"]:
                log(f"  NOTE: no seakeeping change against the comparison baseline: {comparison['error']}")
        log(f"stage 2: seakeeping gates for {cid}" + (" (REPORT ONLY: it did not clear the drag bar)" if report_only else ""))
        seak = seakeeping_fn(Path(row["hull_path"]), Path(out_dir) / "seakeeping" / cid, baseline, n_jobs)
        entry = ledger_by_cid.get(cid)
        metrics_source = "ledger"
        skipped_loads = ledger_metrics_skipped_loads(entry)
        search_wave = ledger_metrics_search_wave(entry)
        if entry is None or entry.get("metrics") is None or skipped_loads or search_wave:
            # A hull given as a file that is in no ledger: its Tier 0/1 metrics are computed. So
            # are those of a hull whose ledger row has no panel-wave curve at some loads: the
            # partial row is not reused.
            metrics_source = "computed"
            if search_wave and not skipped_loads:
                metrics_source = f"computed (ledger row: {search_wave})"
                log(
                    f"  {cid}: {search_wave} in the search; Tier 0/1 is computed again with the full, "
                    f"unguided wave term ({Path(out_dir) / 'tier01' / cid / TIER01_METRICS_FILE})"
                )
            if skipped_loads:
                metrics_source = f"computed (ledger row has no panel-wave curve at {skipped_loads} lb)"
                log(
                    f"  {cid}: the ledger row has no panel-wave curve at {skipped_loads} lb; "
                    f"Tier 0/1 is computed again with every load "
                    f"({Path(out_dir) / 'tier01' / cid / TIER01_METRICS_FILE})"
                )
            entry = {
                "candidate_id": cid,
                "hull_path": row["hull_path"],
                "metrics": None,
                "tier01_work_dir": str(Path(out_dir) / "tier01" / cid),
            }
        report = gate_fn(entry, baseline, seak)
        violations = [v.to_dict() for v in report.violations]
        if against_repo:
            passed = bool(seak.valid and report.passed)
            not_deciding: list[str] = []
        else:
            # The other gates read the repository baseline's reference (its speeds, stability and
            # so on), which is not the hull this run compares with: after a promotion a hull is
            # slower than the new baseline by construction. They are reported and do not decide.
            deciding = [v for v in violations if str(v.get("gate", "")).startswith(SEAKEEPING_GATE_PREFIX)]
            not_deciding = [str(v.get("gate")) for v in violations if v not in deciding]
            passed = bool(seak.valid and not deciding)
        changes = (
            seakeeping_changes(getattr(seak, "rows", None) or (), comparison["rows"])
            if seak.valid and comparison["rows"] is not None
            else None
        )
        rec = {
            "candidate_id": cid,
            # True: the hull did not clear the drag bar; this is a report and verifies nothing.
            "report_only": report_only,
            "seakeeping_valid": bool(seak.valid),
            "seakeeping_error": seak.error,
            "passed": passed,
            "gm_t_cm": seak.gm_t_cm,
            "violations": violations,
            "judged_on": "all repository gates" if against_repo else "seakeeping gates only",
            "violations_not_deciding": not_deciding,
            "tier01_metrics_source": metrics_source,
            "irregular_points_repaired": list((seak.info or {}).get("irregular_points_repaired") or []),
            "elapsed_s": seak.elapsed_s,
            # Reported only; "passed" above does not read it.
            "seakeeping_vs_baseline": changes,
        }
        checked.append(rec)
        passes += int(passed and not report_only)
        log(
            f"  {cid}: seakeeping {'PASSED' if passed else 'FAILED'}"
            + (" (report only; NOT VERIFIED: it did not clear the drag bar)" if report_only else "")
            + f" violations={[v['gate'] for v in rec['violations']]}"
            f" irregular_points_repaired={len(rec['irregular_points_repaired'])}"
        )
        if changes is not None:
            log(f"  {cid}: change against the comparison baseline ({str(comparison['design_hash'])[:19]}), reported, not a gate:")
            for line in seakeeping_change_lines(changes):
                log(f"    {line}")
            log(f"  {cid}: worst per measure: {worst_changes_text(changes['worst']) or 'nothing to compare'}")
    return {
        "stage": 2,
        # The hulls stage 2 verifies: those that cleared the bar, in ranking order.
        "order": [r["candidate_id"] for r in survivors],
        "eligible": [r["candidate_id"] for r in survivors],
        "not_eligible": not_eligible,
        "seakeeping_for_uncleared": bool(seakeeping_for_uncleared),
        "stop_after_passes": stop_after_passes,
        "gates_reference": {
            "design_hash": getattr(baseline, "design_hash", None),
            "what": "the repository's gates: Epic 18X seakeeping floor and the repository baseline reference",
        },
        "seakeeping_comparison": (
            None
            if comparison is None
            else {**{k: v for k, v in comparison.items() if k != "rows"}, "rule": SEAKEEPING_CHANGE_RULE}
        ),
        "baseline_seakeeping_rows": None if comparison is None else comparison["rows"],
        "checked": checked,
        "passed": [c["candidate_id"] for c in checked if c["passed"] and not c["report_only"]],
        "failed": [c["candidate_id"] for c in checked if not c["passed"] and not c["report_only"]],
        "report_only_passed": [c["candidate_id"] for c in checked if c["passed"] and c["report_only"]],
        "report_only_failed": [c["candidate_id"] for c in checked if not c["passed"] and c["report_only"]],
        "not_run": not_run,
    }


# --------------------------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------------------------

STAGE1_ONLY_REASON = "stage 2 was not requested (--stage 1)"
NOT_CLEARED_REASON = "did not clear the drag bar in stage 1"
REPORT_ONLY_NOTE = "report only (--seakeeping-for-uncleared): the hull did not clear the drag bar and is NOT verified"


def not_cleared_reason(row: dict[str, Any]) -> str:
    """Why a stage-1 row is not eligible for stage 2: the bar checks it failed (speed, net drag
    and pose of each)."""
    failures = [str(f) for f in (row.get("bar_failures") or [])]
    return NOT_CLEARED_REASON + (f": {'; '.join(failures)}" if failures else "")


def cleared_text(row: dict[str, Any]) -> str:
    """Verdict text of a hull that cleared the bar, with its level-pose flags (which fail nothing)."""
    flags = [str(f) for f in (row.get("level_pose_flags") or [])]
    return "clears the drag bar in the running pose" + (f" (flag: {'; '.join(flags)})" if flags else "")


def build_summary(stage1: dict[str, Any], stage2: dict[str, Any] | None, *, stage: str = "all") -> dict[str, Any]:
    """Per hull: whether it cleared the bar, whether seakeeping passed, or why it was not run.

    ``stage`` is what the invocation asked for ("all", "1" or "2"). ``stages_run`` lists the
    stages that did work in this invocation: stage 1 unless its ranking was read back
    (``stage="2"``), and stage 2 only if the seakeeping of at least one hull was computed.
    ``stage2_status`` says which: "run", "report_only" (only hulls that did not clear the bar,
    with seakeeping_for_uncleared), "no_eligible_hull" or "not_requested".
    """
    checked = {c["candidate_id"]: c for c in (stage2 or {}).get("checked", [])}
    skipped = {s["candidate_id"]: s["reason"] for s in (stage2 or {}).get("not_run", [])}
    hulls: list[dict[str, Any]] = []
    for row in stage1["finalists"]:
        cid = row["candidate_id"]
        item: dict[str, Any] = {
            "candidate_id": cid,
            "design_hash": row.get("design_hash"),
            "hull_path": row.get("hull_path"),
            "unseen_rank": row.get("unseen_rank"),
            "search_rank": row.get("search_rank"),
            "clears_bar": bool(row["clears_bar"]),
            "bar_checks": row.get("bar_checks"),
            "level_pose_flags": row.get("level_pose_flags", []),
            "worst_dnet_at_gain_speed_N": row.get("worst_dnet_at_gain_speed_N"),
            "bar_failures": row.get("bar_failures", []),
            # "run": the seakeeping gates were run to verify this hull. "report_only": they were run
            # although it did not clear the bar, and verify nothing. "not_run": not run, see
            # stage2_not_run_reason.
            "stage2": "not_run",
            "stage2_not_run_reason": None,
            "seakeeping": "not_run",
            "seakeeping_not_run_reason": None,
            "seakeeping_violations": [],
            "irregular_points_repaired": [],
            # Worst change per gated measure against the comparison baseline. Reported only.
            "seakeeping_worst_vs_baseline": None,
        }
        if not row["clears_bar"] and cid in checked:
            # Run on request for a hull that is not eligible: reported, never "passed"/"failed".
            c = checked[cid]
            not_deciding = list(c.get("violations_not_deciding") or [])
            item["stage2"] = "report_only"
            item["seakeeping"] = "report_only_passed" if c["passed"] else "report_only_failed"
            item["seakeeping_violations"] = [v["gate"] for v in c["violations"] if v["gate"] not in not_deciding]
            item["violations_not_deciding"] = not_deciding
            item["irregular_points_repaired"] = c["irregular_points_repaired"]
            item["seakeeping_worst_vs_baseline"] = (c.get("seakeeping_vs_baseline") or {}).get("worst")
            why = c["seakeeping_error"] or ", ".join(item["seakeeping_violations"]) or "invalid"
            item["verdict"] = (
                f"not resolved by the wave field ({not_cleared_reason(row)}); NOT VERIFIED. Seakeeping gates, "
                f"{REPORT_ONLY_NOTE}: " + ("passed" if c["passed"] else f"FAILED ({why})")
            )
        elif not row["clears_bar"]:
            item["seakeeping_not_run_reason"] = NOT_CLEARED_REASON
            item["stage2_not_run_reason"] = not_cleared_reason(row)
            item["verdict"] = f"not resolved by the wave field ({not_cleared_reason(row)}); seakeeping not run"
        elif cid in checked:
            c = checked[cid]
            item["stage2"] = "run"
            item["seakeeping"] = "passed" if c["passed"] else "failed"
            not_deciding = list(c.get("violations_not_deciding") or [])
            item["seakeeping_violations"] = [v["gate"] for v in c["violations"] if v["gate"] not in not_deciding]
            item["violations_not_deciding"] = not_deciding
            item["irregular_points_repaired"] = c["irregular_points_repaired"]
            item["seakeeping_worst_vs_baseline"] = (c.get("seakeeping_vs_baseline") or {}).get("worst")
            if c["passed"]:
                item["verdict"] = f"{cleared_text(row)}; seakeeping gates passed"
                if not_deciding:
                    item["verdict"] += (
                        f"; other repository gates not met ({', '.join(not_deciding)}): they read the "
                        "repository baseline, not this comparison baseline, and do not decide here"
                    )
            else:
                why = c["seakeeping_error"] or ", ".join(item["seakeeping_violations"]) or "invalid"
                item["verdict"] = f"{cleared_text(row)}; REJECTED by the seakeeping gates ({why})"
        else:
            reason = skipped.get(cid, STAGE1_ONLY_REASON)
            item["seakeeping_not_run_reason"] = reason
            item["stage2_not_run_reason"] = reason
            item["verdict"] = f"{cleared_text(row)}; seakeeping NOT RUN ({reason}); not verified"
        hulls.append(item)
    ran = [h["candidate_id"] for h in hulls if h["stage2"] == "run"]
    report_only = [h["candidate_id"] for h in hulls if h["stage2"] == "report_only"]
    cleared = [h["candidate_id"] for h in hulls if h["clears_bar"]]
    if stage2 is None:
        stage2_status, stage2_note = "not_requested", STAGE1_ONLY_REASON
    elif ran:
        stage2_status = "run"
        stage2_note = f"seakeeping gates run for {len(ran)} of {len(cleared)} hull(s) that cleared the drag bar"
    else:
        # stop_after_passes is at least 1, so the first hull that cleared the bar always runs:
        # nothing ran because no hull cleared it.
        stage2_status = "report_only" if report_only else "no_eligible_hull"
        stage2_note = (
            f"stage 2 had NO ELIGIBLE HULL: none of the {len(hulls)} finalist(s) cleared the stage-1 drag "
            "bar, so no seakeeping gate was run for verification and nothing is verified"
        )
        stage2_note += (
            f". Seakeeping was computed as a report only (--seakeeping-for-uncleared) for: {', '.join(report_only)}"
            if report_only
            else ". --seakeeping-for-uncleared computes seakeeping for such hulls as a report only"
        )
    return {
        "command": "verify-finalists",
        "campaign_dir": stage1["campaign_dir"],
        "stages_requested": {"all": [1, 2], "1": [1], "2": [2]}[stage],
        # Stages that did work in this invocation (see the docstring).
        "stages_run": ([] if stage == "2" else [1]) + ([2] if ran or report_only else []),
        "stage1_source": "read back from the ranking in the output directory (--stage 2)" if stage == "2" else "computed",
        "stage2_status": stage2_status,
        "stage2_note": stage2_note,
        "stage2_run_for": ran,
        "stage2_report_only_for": report_only,
        "stage2_not_run_for": [
            {"candidate_id": h["candidate_id"], "reason": h["stage2_not_run_reason"]}
            for h in hulls
            if h["stage2"] == "not_run"
        ],
        "baseline": stage1["baseline"],
        "selection": stage1.get("selection"),
        "bar": stage1["bar"],
        "seakeeping_comparison": (stage2 or {}).get("seakeeping_comparison"),
        "cleared_bar": [h["candidate_id"] for h in hulls if h["clears_bar"]],
        "not_cleared": [h["candidate_id"] for h in hulls if not h["clears_bar"]],
        "seakeeping_passed": [h["candidate_id"] for h in hulls if h["seakeeping"] == "passed"],
        "seakeeping_failed": [h["candidate_id"] for h in hulls if h["seakeeping"] == "failed"],
        "seakeeping_not_run": [
            {"candidate_id": h["candidate_id"], "reason": h["seakeeping_not_run_reason"]}
            for h in hulls
            if h["seakeeping"] == "not_run"
        ],
        # Hulls that did not clear the bar whose seakeeping was run on request. Not verified.
        "seakeeping_report_only": [
            {"candidate_id": h["candidate_id"], "gates": "passed" if h["seakeeping"] == "report_only_passed" else "failed"}
            for h in hulls
            if h["stage2"] == "report_only"
        ],
        "verified": [h["candidate_id"] for h in hulls if h["clears_bar"] and h["seakeeping"] == "passed"],
        "hulls": hulls,
        "stage2": stage2,
        "versions": stage1.get("versions"),
    }


def summary_lines(summary: dict[str, Any]) -> list[str]:
    base = summary.get("baseline") or {}
    lines = []
    if base.get("design_hash"):
        which = "repository baseline" if base.get("is_repository_baseline", True) else "NOT the repository baseline"
        lines.append(f"comparison baseline: {base.get('hull_path', '?')} ({base['design_hash']}; {which})")
    comp = summary.get("seakeeping_comparison")
    if comp:
        lines.append(
            f"baseline seakeeping: {comp['source']} ({comp['detail']})"
            + (f"; UNAVAILABLE: {comp['error']}" if comp.get("error") else "")
        )
    for h in summary["hulls"]:
        line = f"{h['candidate_id']}: {h['verdict']}"
        worst = h.get("seakeeping_worst_vs_baseline")
        if worst:
            line += f" | worst against the baseline (reported, not a gate): {worst_changes_text(worst)}"
        elif h.get("seakeeping") in ("passed", "failed", "report_only_passed", "report_only_failed"):
            line += " | change against the baseline: not available"
        lines.append(line)
    if summary.get("stage2_status") in ("no_eligible_hull", "report_only"):
        lines.append(summary["stage2_note"])
    report_only = summary.get("seakeeping_report_only") or []
    lines.append(
        f"cleared bar: {len(summary['cleared_bar'])}/{len(summary['hulls'])}; "
        f"seakeeping passed: {len(summary['seakeeping_passed'])}, failed: {len(summary['seakeeping_failed'])}, "
        f"not run: {len(summary['seakeeping_not_run'])}"
        + (f", report only (not verified): {len(report_only)}" if report_only else "")
        + f"; verified: {summary['verified'] or 'none'}"
    )
    return lines


def _ledger_rows_for(stage1: dict[str, Any], campaign_dir: Path | None) -> dict[str, dict[str, Any]]:
    """The ledger row (Tier 0/1 metrics) of each stage-1 finalist, by candidate id.

    A finalist is matched by design hash in the ledger stage 1 found it in; a finalist chosen
    from the campaign ledger by rank is matched by candidate id, as before.
    """
    cache: dict[str, list[dict[str, Any]]] = {}

    def rows_of(ledger: Path) -> list[dict[str, Any]]:
        if str(ledger) not in cache:
            cache[str(ledger)] = (
                [r for r in read_ledger(ledger.parent) if r.get("status") == "evaluated"] if ledger.is_file() else []
            )
        return cache[str(ledger)]

    campaign_ledger = Path(campaign_dir) / "ledger.jsonl" if campaign_dir is not None else None
    by_file = (stage1.get("selection") or {}).get("mode") == "candidate_files"
    out: dict[str, dict[str, Any]] = {}
    if campaign_ledger is not None and not by_file:
        out = {str(r["candidate_id"]): r for r in rows_of(campaign_ledger)}
    for fin_row in stage1["finalists"]:
        cid = fin_row["candidate_id"]
        if cid in out:
            continue
        ledgers = [Path(p) for p in (fin_row.get("ledger_path"),) if p]
        if campaign_ledger is not None:
            ledgers.append(campaign_ledger)
        for ledger in ledgers:
            hits = [r for r in rows_of(ledger) if r.get("design_hash") == fin_row.get("design_hash")]
            if hits:
                out[cid] = hits[-1]
                break
    return out


def verify_finalists(
    campaign_dir: Path | None,
    out_dir: Path | None = None,
    *,
    baseline_hull: Path | None = None,
    candidates: Sequence[Path] = (),
    top: int = 10,
    stage: str = "all",
    stop_after_passes: int | None = None,
    seakeeping_for_uncleared: bool = False,
    backend: str = "auto",
    cpu_workers: int = 3,
    cpu_threads: int = 3,
    tier2_n_jobs: int = 8,
    repo_root: Path | None = None,
    stage1_fn: Callable[..., dict[str, Any]] = run_stage1,
    seakeeping_fn: Callable[[Path, Path, Any, int], Any] = _default_seakeeping_fn,
    gate_fn: Callable[[dict[str, Any], Any, Any], Any] = _default_gate_fn,
    log: Log = _print,
) -> dict[str, Any]:
    """Stage 1, then stage 2 for its survivors; writes and returns the summary.

    ``stage="1"`` stops after the ranking. ``stage="2"`` reuses the ranking already in
    ``out_dir`` and runs only the seakeeping gates. ``baseline_hull`` replaces the repository
    baseline as the hull the finalists are compared with; ``candidates`` are hull files to verify
    instead of the ledger's top (``campaign_dir`` may then be None, with ``out_dir`` given).

    When no hull cleared the stage-1 bar, stage 2 runs nothing; the summary says so
    (``stage2_status`` "no_eligible_hull", each hull's ``stage2_not_run_reason``) and the call
    returns normally, as it does when stage 1 and 2 are run together. ``seakeeping_for_uncleared``
    also runs the seakeeping gates and the change report for the hulls that did not clear the bar,
    as a report: none of them is verified by it.
    """
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {', '.join(STAGES)}, got {stage!r}")
    if campaign_dir is None and not candidates:
        raise ValueError("Give a campaign directory or at least one candidate hull file")
    if campaign_dir is None and out_dir is None:
        raise ValueError("An output directory is needed when no campaign directory is given")
    if seakeeping_for_uncleared and stage == "1":
        raise ValueError("seakeeping_for_uncleared needs stage 2 (stage 'all' or '2')")
    campaign_dir = Path(campaign_dir) if campaign_dir is not None else None
    out = Path(out_dir) if out_dir is not None else campaign_dir / "finalist_verification"  # type: ignore[operator]
    out.mkdir(parents=True, exist_ok=True)

    if stage == "2":
        ranking_path = out / STAGE1_FILE
        if not ranking_path.is_file():
            raise FileNotFoundError(f"--stage 2 needs the stage-1 ranking {ranking_path}; run stage 1 first")
        stage1 = json.loads(ranking_path.read_text())
    else:
        stage1 = stage1_fn(
            campaign_dir,
            out,
            top=top,
            backend=backend,
            cpu_workers=cpu_workers,
            cpu_threads=cpu_threads,
            repo_root=repo_root,
            baseline_hull=baseline_hull,
            candidates=candidates,
            log=log,
        )

    stage2: dict[str, Any] | None = None
    if stage != "1":
        from rsi.baseline import load_baseline_reference

        baseline = load_baseline_reference(repo_root)
        expected = hull_design_hash(baseline_hull) if baseline_hull is not None else baseline.design_hash
        if stage1["baseline"]["design_hash"] != expected:
            raise ValueError(
                f"The ranking in {out / STAGE1_FILE} was made against another baseline hull "
                f"({stage1['baseline']['design_hash']}, not {expected}); run stage 1 again, or pass "
                "the --baseline-hull it was made with"
            )
        ledger_by_cid = _ledger_rows_for(stage1, campaign_dir)
        stage2 = run_stage2(
            stage1,
            ledger_by_cid,
            out,
            baseline,
            stop_after_passes=stop_after_passes,
            seakeeping_for_uncleared=seakeeping_for_uncleared,
            n_jobs=tier2_n_jobs,
            seakeeping_fn=seakeeping_fn,
            gate_fn=gate_fn,
            log=log,
        )

    summary = build_summary(stage1, stage2, stage=stage)
    summary["out_dir"] = str(out)
    _write_json(out / SUMMARY_FILE, summary)
    return summary


__all__ = [
    "SEAKEEPING_MEASURES",
    "baseline_seakeeping",
    "explicit_finalists",
    "gated_seakeeping_fields",
    "hull_design_hash",
    "seakeeping_changes",
    "DRAG_BAR_N",
    "GRID_SPECS",
    "SPEEDS_KN",
    "build_summary",
    "judge_hull",
    "wave_difference",
    "plan_devices",
    "run_stage1",
    "run_stage2",
    "select_finalists",
    "verify_finalists",
]
