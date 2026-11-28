"""Re-measure a campaign's best hulls before any of them is called faster.

Two stages, always in this order:

1. Drag on panel grids the search never used (``run_stage1``). Each finalist and the repository's
   baseline hull are solved on twelve grids in two poses (level, and the baseline's computed
   running pose), the Tier 1 friction difference is added, and each finalist gets a verdict
   against ``DRAG_BAR_N``. This stage decides "faster" and reads no seakeeping result.
2. Seakeeping gates (``run_stage2``), 18 to 40 minutes per hull, only for the hulls that cleared
   the bar in stage 1, in stage-1 ranking order.

``verify_finalists`` runs both and writes a summary that names, per hull, what was checked and
what was not. A hull whose seakeeping was not run is never reported as verified.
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

# name -> (stations, free-surface rows, end clustering); 8 girth panels, single precision, Dawson.
GRID_SPECS: dict[str, tuple[int, int, float]] = {
    "g40": (40, 24, 0.80),
    "g45": (45, 27, 0.80),
    "g50": (50, 30, 0.80),
    "g55": (55, 33, 0.80),
    "g60": (60, 36, 0.80),
    "g65": (65, 39, 0.80),
    "g70": (70, 42, 0.80),
    "s42": (42, 25, 0.80),
    "s47": (47, 28, 0.80),
    "s52": (52, 31, 0.80),
    "s48_ec70": (48, 29, 0.70),
    "s53_ec85": (53, 32, 0.85),
}
SEARCH_FAMILY = "search_3grid"  # the grids the campaign scored on
FAMILIES: dict[str, tuple[str, ...]] = {
    SEARCH_FAMILY: ("g45", "g50", "g55"),
    "unseen_4grid": ("g40", "g60", "g65", "g70"),
    "full_7grid": ("g40", "g45", "g50", "g55", "g60", "g65", "g70"),
    "shifted_5grid": ("s42", "s47", "s52", "s48_ec70", "s53_ec85"),
    "all_unseen_9grid": ("g40", "g60", "g65", "g70", "s42", "s47", "s52", "s48_ec70", "s53_ec85"),
}
POSES: tuple[str, ...] = ("level", "running_common")
RUNNING_POSE_GRID = "g50"  # the baseline's sinkage and trim are computed once, on this grid

# The bar a finalist must clear to be called faster than the baseline. Net drag is the panel wave
# resistance plus the Tier 1 friction, finalist minus baseline, averaged over a grid family. The
# gain at 5.5 kn must exceed DRAG_BAR_N in BOTH poses on every family in BAR_FAMILIES (grids the
# search never used), and the hull may not lose at 5.0 kn. A smaller gain is reported as
# "not resolved". Changing the bar changes what the project calls faster: an owner decision.
DRAG_BAR_N = 0.05
BAR_FAMILIES: tuple[str, ...] = ("unseen_4grid", "shifted_5grid")
# "No loss at 5.0 kn": the net difference there may not exceed this many grid standard deviations
# of the family (a difference inside the grid scatter is not a resolved loss).
NO_LOSS_SCATTER_FACTOR = 1.0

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


def _resolve_hull_path(campaign_dir: Path, row: dict[str, Any]) -> Path:
    listed = Path(str(row.get("hull_path") or ""))
    if listed.is_file():
        return listed
    local = Path(campaign_dir) / "candidates" / str(row["candidate_id"]) / "candidate.hull.json"
    if local.is_file():
        return local
    raise FileNotFoundError(f"Hull file of {row['candidate_id']} not found: {listed} or {local}")


# --------------------------------------------------------------------------------------------
# Verdict against the bar (pure)
# --------------------------------------------------------------------------------------------


def family_stats(
    grid_rw: dict[str, Sequence[float]],
    base_rw: dict[str, Sequence[float]],
    grids: Sequence[str],
    friction_delta_N: Sequence[float],
) -> dict[str, Any]:
    """Mean and grid scatter of the wave-drag difference over ``grids``, and the net difference."""
    n = len(SPEEDS_KN)
    arr = np.asarray([[grid_rw[g][i] - base_rw[g][i] for i in range(n)] for g in grids], dtype=float)
    mean_dw = np.mean(arr, axis=0)
    std_dw = np.std(arr, axis=0, ddof=1) if len(grids) > 1 else np.zeros(n)
    dnet = mean_dw + np.asarray(friction_delta_N, dtype=float)
    return {
        "grids": list(grids),
        "mean_dw_N": [float(x) for x in mean_dw],
        "std_dw_N": [float(x) for x in std_dw],
        "dnet_N": [float(x) for x in dnet],
    }


def family_clears(level: dict[str, Any], running: dict[str, Any]) -> dict[str, bool]:
    """Whether one grid family clears the bar, from its level-pose and running-pose statistics."""
    gain = {
        "level": level["dnet_N"][IDX_GAIN] < -DRAG_BAR_N,
        "running_common": running["dnet_N"][IDX_GAIN] < -DRAG_BAR_N,
    }
    no_loss = all(
        fam["dnet_N"][IDX_NO_LOSS] <= NO_LOSS_SCATTER_FACTOR * fam["std_dw_N"][IDX_NO_LOSS]
        for fam in (level, running)
    )
    return {
        "gain_level": bool(gain["level"]),
        "gain_running_common": bool(gain["running_common"]),
        "no_loss_at_5kn": bool(no_loss),
        "clears": bool(gain["level"] and gain["running_common"] and no_loss),
    }


def judge_hull(
    hull_rw: dict[str, dict[str, Sequence[float]]],
    base_rw: dict[str, dict[str, Sequence[float]]],
    friction_delta_N: Sequence[float],
) -> dict[str, Any]:
    """Family statistics in both poses, shrink from search to unseen grids, and the bar verdict.

    ``hull_rw`` and ``base_rw`` are ``{pose: {grid: [wave drag at each of SPEEDS_KN]}}``.
    """
    poses_out: dict[str, Any] = {}
    for pose in POSES:
        fams = {
            name: family_stats(hull_rw[pose], base_rw[pose], grids, friction_delta_N)
            for name, grids in FAMILIES.items()
        }
        search = fams[SEARCH_FAMILY]["mean_dw_N"]
        shrink = {
            name: [float((fams[name]["mean_dw_N"][i] - search[i]) * 1000.0) for i in range(len(SPEEDS_KN))]
            for name in FAMILIES
            if name != SEARCH_FAMILY
        }
        poses_out[pose] = {"families": fams, "shrinkage_vs_search_mN": shrink}

    by_family = {
        name: family_clears(
            poses_out["level"]["families"][name], poses_out["running_common"]["families"][name]
        )
        for name in FAMILIES
        if name != SEARCH_FAMILY
    }
    clears = all(by_family[name]["clears"] for name in BAR_FAMILIES)
    # Smallest gain at the gain speed over both poses and the bar families (negative is a gain).
    worst = max(
        poses_out[pose]["families"][name]["dnet_N"][IDX_GAIN] for pose in POSES for name in BAR_FAMILIES
    )
    failed: list[str] = []
    for name in BAR_FAMILIES:
        chk = by_family[name]
        if not chk["gain_level"]:
            failed.append(f"{name}: gain at {SPEEDS_KN[IDX_GAIN]:g} kn not above the bar in the level pose")
        if not chk["gain_running_common"]:
            failed.append(f"{name}: gain at {SPEEDS_KN[IDX_GAIN]:g} kn not above the bar in the running pose")
        if not chk["no_loss_at_5kn"]:
            failed.append(f"{name}: loses at {SPEEDS_KN[IDX_NO_LOSS]:g} kn")
    return {
        "poses": poses_out,
        "clears_by_family": by_family,
        "clears_bar": bool(clears),
        "worst_dnet_at_gain_speed_N": float(worst),
        "bar_failures": failed,
    }


# --------------------------------------------------------------------------------------------
# Panel solves
# --------------------------------------------------------------------------------------------


def grid_config(grid: str) -> ps.PanelConfig:
    nx, ny, ec = GRID_SPECS[grid]
    return ps.PanelConfig(
        nx_hull=nx, ny_fs=ny, nz_hull=8, end_cluster=ec, precision="single", linearisation="dawson"
    )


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
    """Wave drag of one hull on one grid in one pose, at each of SPEEDS_KN.

    ``task["poses"]`` is one ``(sinkage_m, trim_rad)`` per speed; the level pose is all zeros and
    shares one assembly across the speeds.
    """
    from rsi.evaluator import RHO_SEAWATER

    t0 = time.monotonic()
    V, F = _mesh(task["hull_path"])
    cfg = grid_config(task["grid"])
    h0 = float(task["h0"])
    u_arr = np.asarray(SPEEDS_KN, dtype=float) * ps.KN
    poses = [(float(s), float(t)) for s, t in task["poses"]]
    if all(p == poses[0] for p in poses):
        sink, trim = poses[0]
        tris = ps.pose_triangles(V, F, h0 + sink, trim)
        res = ps.solve_fixed(tris, u_arr, cfg, rho=RHO_SEAWATER, backend=backend, h=h0 + sink, trim=trim)
        rw = [float(r.rw_N) for r in res]
    else:
        rw = []
        for u, (sink, trim) in zip(u_arr, poses):
            tris = ps.pose_triangles(V, F, h0 + sink, trim)
            res = ps.solve_fixed(tris, [float(u)], cfg, rho=RHO_SEAWATER, backend=backend, h=h0 + sink, trim=trim)
            rw.append(float(res[0].rw_N))
    if not all(math.isfinite(v) for v in rw):
        raise ValueError(f"non-finite wave drag for {task['key']}")
    return {
        "key": task["key"],
        "label": task.get("label", ""),
        "rw_N": rw,
        "backend": backend,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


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


def _running_pose_job(
    hull_path: str, volume_m3: float, vcg_m: float, device: str, allow_host_fallback: bool
) -> tuple[list[dict[str, float]], list[str]]:
    """The baseline's own sinkage and trim at each speed, free to sink and trim, with its log lines."""
    from rsi.evaluator import RHO_SEAWATER

    V, F = _mesh(hull_path)
    cfg = grid_config(RUNNING_POSE_GRID)
    out: list[dict[str, float]] = []
    notes: list[str] = []
    for kn in SPEEDS_KN:
        order = [device] + (["numpy"] if device == "cupy" and allow_host_fallback else [])
        res = None
        for i, bk in enumerate(order):
            if bk == "cupy":
                _free_gpu_pool()
            try:
                res = ps.solve_free(
                    V, F, kn * ps.KN, cfg, volume_m3=volume_m3, vcg_m=vcg_m, rho=RHO_SEAWATER, backend=bk
                )
                break
            except ValueError:
                raise
            except Exception as exc:  # noqa: BLE001 - out of memory or a CUDA runtime error
                if i == len(order) - 1:
                    raise RuntimeError(f"free-pose solve at {kn:g} kn failed: {type(exc).__name__}: {exc}") from None
                notes.append(f"  GPU free-pose solve at {kn:g} kn failed ({type(exc).__name__}); solved on the host")
            finally:
                if bk == "cupy":
                    _free_gpu_pool()
        assert res is not None
        if not res.pose_converged:
            raise RuntimeError(f"The baseline's running pose did not converge at {kn:g} kn")
        out.append({"speed_kn": float(kn), "sinkage_m": float(res.sinkage_m), "trim_rad": float(res.trim_rad)})
        notes.append(
            f"  baseline running pose at {kn:g} kn: sinkage {res.sinkage_m * 1000:+.2f} mm, trim {res.trim_rad:+.5f} rad"
        )
    return out, notes


def baseline_running_pose(
    hull_path: Path,
    volume_m3: float,
    vcg_m: float,
    device: str,
    *,
    allow_host_fallback: bool,
    log: Log = _print,
) -> list[dict[str, float]]:
    """Running pose of the baseline; a GPU solve runs in its own process (see ``_gpu_pool``)."""
    args = (str(hull_path), volume_m3, vcg_m, device, allow_host_fallback)
    if device == "cupy":
        with _gpu_pool() as pool:
            poses, notes = pool.submit(_running_pose_job, *args).result()
    else:
        poses, notes = _running_pose_job(*args)
    for line in notes:
        log(line)
    return poses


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
    campaign_dir: Path,
    out_dir: Path,
    *,
    top: int = 10,
    backend: str = "auto",
    cpu_workers: int = 3,
    cpu_threads: int = 3,
    repo_root: Path | None = None,
    log: Log = _print,
) -> dict[str, Any]:
    """Rank the campaign's finalists on unseen grids and write ``panel_finalist_ranking.json``."""
    from rsi.baseline import DEFAULT_REPO_ROOT, load_baseline_reference
    from rsi.evaluator import KG_M, LB_TO_KG, RHO_SEAWATER
    from rsi.panel_hull import tier1_parts

    campaign_dir, out_dir = Path(campaign_dir), Path(out_dir)
    root = DEFAULT_REPO_ROOT if repo_root is None else Path(repo_root).resolve()
    rows = read_ledger(campaign_dir)
    finalists = select_finalists(rows, top)
    if not finalists:
        raise ValueError(f"No feasible hull with iteration >= 1 in {campaign_dir / 'ledger.jsonl'}")
    baseline = load_baseline_reference(root)
    base_path = root / "hull" / "kayak-10-9.hull.json"
    campaign_base_hash = _campaign_baseline_hash(rows)
    same_baseline = campaign_base_hash == baseline.design_hash
    if not same_baseline:
        log(
            "NOTE: the repository baseline is not the hull this campaign searched from; the ledger "
            "speed gains are against the campaign's baseline, the drag differences below are "
            "against the repository's."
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

    pose_cache = out_dir / "baseline_running_pose.json"
    pose_key = f"{baseline.design_hash}|{solver_sha}|{RUNNING_POSE_GRID}|{SPEEDS_KN}"
    running: list[dict[str, float]] | None = None
    if pose_cache.is_file():
        cached = json.loads(pose_cache.read_text())
        if cached.get("key") == pose_key:
            running = cached["poses"]
            log(f"stage 1: baseline running pose reused from {pose_cache}")
    if running is None:
        running = baseline_running_pose(
            base_path,
            volume,
            float(base_mesh[0][:, 2].min()) + KG_M,
            devices[RUNNING_POSE_GRID],
            allow_host_fallback=allow_fallback,
            log=log,
        )
        _write_json(pose_cache, {"key": pose_key, "poses": running})
    pose_values = {
        "level": [(0.0, 0.0)] * len(SPEEDS_KN),
        "running_common": [(p["sinkage_m"], p["trim_rad"]) for p in running],
    }

    t1_base = tier1_parts(*base_mesh, LOAD_LB, u_arr, baseline=base_mesh)
    hulls: list[dict[str, Any]] = [
        {"candidate_id": "baseline", "design_hash": baseline.design_hash, "hull_path": str(base_path), "h0": base_h0}
    ]
    for rank, row in enumerate(finalists, start=1):
        path = _resolve_hull_path(campaign_dir, row)
        mesh = _mesh(str(path))
        t1 = tier1_parts(*mesh, LOAD_LB, u_arr, baseline=base_mesh)
        hulls.append(
            {
                "candidate_id": str(row["candidate_id"]),
                "design_hash": str(row.get("design_hash")),
                "hull_path": str(path),
                "h0": float(ps.static_pose(*mesh, volume, 0.0)),
                "iteration": int(row["iteration"]),
                "search_rank": rank,
                "ledger_speed_gain_kn": float(_speed_gain(row)),  # type: ignore[arg-type]
                "friction_delta_N": [
                    float(a - b) for a, b in zip(t1["friction_by_position_N"], t1_base["friction_by_position_N"])
                ],
                "michell_delta_N": [float(a - b) for a, b in zip(t1["michell_N"], t1_base["michell_N"])],
            }
        )

    def key_of(h: dict[str, Any], grid: str, pose: str) -> str:
        sig = json.dumps([GRID_SPECS[grid], pose_values[pose], SPEEDS_KN, LOAD_LB])
        return f"{solver_sha[:16]}|{h['design_hash']}|{grid}|{pose}|{sig}"

    tasks = [
        {
            "key": key_of(h, g, pose),
            "label": f"{h['candidate_id']} {g} {pose}",
            "hull_path": h["hull_path"],
            "grid": g,
            "h0": h["h0"],
            "poses": pose_values[pose],
        }
        for h in hulls
        for g in GRID_SPECS
        for pose in POSES
    ]
    solved = run_solves(
        tasks,
        devices,
        cache_path=out_dir / SOLVE_CACHE_FILE,
        allow_host_fallback=allow_fallback,
        cpu_workers=cpu_workers,
        cpu_threads=cpu_threads,
        log=log,
    )

    def table(h: dict[str, Any]) -> dict[str, dict[str, list[float]]]:
        return {pose: {g: list(solved[key_of(h, g, pose)]["rw_N"]) for g in GRID_SPECS} for pose in POSES}

    base_rw = table(hulls[0])
    raw = {"baseline": base_rw}
    ranked: list[dict[str, Any]] = []
    for h in hulls[1:]:
        rw = table(h)
        raw[h["candidate_id"]] = rw
        verdict = judge_hull(rw, base_rw, h["friction_delta_N"])
        ranked.append(
            {
                **{k: v for k, v in h.items() if k != "h0"},
                "is_repository_baseline": h["design_hash"] == baseline.design_hash,
                **verdict,
                "stage1_verdict": "clears the drag bar" if verdict["clears_bar"] else "not resolved",
            }
        )
    ranked.sort(key=lambda r: (not r["clears_bar"], r["worst_dnet_at_gain_speed_N"], r["search_rank"]))
    for i, r in enumerate(ranked, start=1):
        r["unseen_rank"] = i

    backends_used: dict[str, list[str]] = {}
    for t in tasks:
        backends_used.setdefault(t["grid"], [])
        bk = solved[t["key"]]["backend"]
        if bk not in backends_used[t["grid"]]:
            backends_used[t["grid"]].append(bk)
    payload = {
        "stage": 1,
        "what": "net drag (panel wave + Tier 1 friction), finalist minus baseline, on grids the search never used",
        "campaign_dir": str(campaign_dir),
        "top": top,
        "load_lb": LOAD_LB,
        "speeds_kn": list(SPEEDS_KN),
        "bar": {
            "drag_bar_N": DRAG_BAR_N,
            "gain_speed_kn": SPEEDS_KN[IDX_GAIN],
            "no_loss_speed_kn": SPEEDS_KN[IDX_NO_LOSS],
            "no_loss_scatter_factor": NO_LOSS_SCATTER_FACTOR,
            "poses": list(POSES),
            "families": list(BAR_FAMILIES),
        },
        "grids": {g: {"nx_hull": s[0], "ny_fs": s[1], "end_cluster": s[2]} for g, s in GRID_SPECS.items()},
        "families": {k: list(v) for k, v in FAMILIES.items()},
        "baseline": {
            "design_hash": baseline.design_hash,
            "hull_path": str(base_path),
            "campaign_baseline_design_hash": campaign_base_hash,
            "is_campaign_baseline": same_baseline,
        },
        "baseline_running_pose": running,
        "backend_requested": backend,
        "backends_used_by_grid": backends_used,
        "versions": _versions(),
        "cleared_bar": [r["candidate_id"] for r in ranked if r["clears_bar"]],
        "not_cleared": [r["candidate_id"] for r in ranked if not r["clears_bar"]],
        "finalists": ranked,
        "raw_panel_rw_N": raw,
    }
    _write_json(out_dir / STAGE1_FILE, payload)
    for r in ranked:
        log(stage1_line(r))
    return payload


def stage1_line(row: dict[str, Any]) -> str:
    parts = []
    for name in BAR_FAMILIES:
        lv = row["poses"]["level"]["families"][name]
        rn = row["poses"]["running_common"]["families"][name]
        parts.append(
            f"{name} net@{SPEEDS_KN[IDX_GAIN]:g}kn level {lv['dnet_N'][IDX_GAIN] * 1000:+.1f}"
            f"±{lv['std_dw_N'][IDX_GAIN] * 1000:.1f} mN, running {rn['dnet_N'][IDX_GAIN] * 1000:+.1f}"
            f"±{rn['std_dw_N'][IDX_GAIN] * 1000:.1f} mN, @{SPEEDS_KN[IDX_NO_LOSS]:g}kn level "
            f"{lv['dnet_N'][IDX_NO_LOSS] * 1000:+.1f} mN, running {rn['dnet_N'][IDX_NO_LOSS] * 1000:+.1f} mN"
        )
    return f"{row['candidate_id']}: {row['stage1_verdict']} | " + " | ".join(parts)


# --------------------------------------------------------------------------------------------
# Stage 2
# --------------------------------------------------------------------------------------------


def _default_gate_fn(entry: dict[str, Any], baseline: Any, seakeeping: Any) -> Any:
    from rsi.gates import evaluate_gates
    from rsi.loop import _metrics_from_dict

    return evaluate_gates(_metrics_from_dict(entry["metrics"]), baseline, seakeeping=seakeeping)


def _default_seakeeping_fn(hull_path: Path, work_dir: Path, baseline: Any, n_jobs: int) -> Any:
    from kayakgen.model.hull import Hull

    from rsi.fidelity import evaluate_tier2_seakeeping

    hull = Hull.model_validate_json(Path(hull_path).read_text())
    return evaluate_tier2_seakeeping(hull, work_dir, baseline, quick=False, n_jobs=n_jobs)


def run_stage2(
    stage1: dict[str, Any],
    ledger_by_cid: dict[str, dict[str, Any]],
    out_dir: Path,
    baseline: Any,
    *,
    stop_after_passes: int | None = None,
    n_jobs: int = 8,
    seakeeping_fn: Callable[[Path, Path, Any, int], Any] = _default_seakeeping_fn,
    gate_fn: Callable[[dict[str, Any], Any, Any], Any] = _default_gate_fn,
    log: Log = _print,
) -> dict[str, Any]:
    """Seakeeping gates for the hulls that cleared the stage-1 bar, in stage-1 ranking order."""
    if stop_after_passes is not None and stop_after_passes < 1:
        raise ValueError("stop_after_passes must be at least 1")
    survivors = [r for r in stage1["finalists"] if r["clears_bar"]]
    checked: list[dict[str, Any]] = []
    not_run: list[dict[str, str]] = []
    passes = 0
    for row in survivors:
        cid = row["candidate_id"]
        if stop_after_passes is not None and passes >= stop_after_passes:
            not_run.append({"candidate_id": cid, "reason": f"stopped after {stop_after_passes} seakeeping pass(es)"})
            continue
        log(f"stage 2: seakeeping gates for {cid}")
        seak = seakeeping_fn(Path(row["hull_path"]), Path(out_dir) / "seakeeping" / cid, baseline, n_jobs)
        report = gate_fn(ledger_by_cid[cid], baseline, seak)
        passed = bool(seak.valid and report.passed)
        rec = {
            "candidate_id": cid,
            "seakeeping_valid": bool(seak.valid),
            "seakeeping_error": seak.error,
            "passed": passed,
            "gm_t_cm": seak.gm_t_cm,
            "violations": [v.to_dict() for v in report.violations],
            "irregular_points_repaired": list((seak.info or {}).get("irregular_points_repaired") or []),
            "elapsed_s": seak.elapsed_s,
        }
        checked.append(rec)
        passes += int(passed)
        log(
            f"  {cid}: seakeeping {'PASSED' if passed else 'FAILED'}"
            f" violations={[v['gate'] for v in rec['violations']]}"
            f" irregular_points_repaired={len(rec['irregular_points_repaired'])}"
        )
    return {
        "stage": 2,
        "order": [r["candidate_id"] for r in survivors],
        "stop_after_passes": stop_after_passes,
        "checked": checked,
        "passed": [c["candidate_id"] for c in checked if c["passed"]],
        "failed": [c["candidate_id"] for c in checked if not c["passed"]],
        "not_run": not_run,
    }


# --------------------------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------------------------

STAGE1_ONLY_REASON = "stage 2 was not requested (--stage 1)"
NOT_CLEARED_REASON = "did not clear the drag bar in stage 1"


def build_summary(stage1: dict[str, Any], stage2: dict[str, Any] | None) -> dict[str, Any]:
    """Per hull: whether it cleared the bar, whether seakeeping passed, or why it was not run."""
    checked = {c["candidate_id"]: c for c in (stage2 or {}).get("checked", [])}
    skipped = {s["candidate_id"]: s["reason"] for s in (stage2 or {}).get("not_run", [])}
    hulls: list[dict[str, Any]] = []
    for row in stage1["finalists"]:
        cid = row["candidate_id"]
        item: dict[str, Any] = {
            "candidate_id": cid,
            "unseen_rank": row.get("unseen_rank"),
            "search_rank": row.get("search_rank"),
            "clears_bar": bool(row["clears_bar"]),
            "worst_dnet_at_gain_speed_N": row.get("worst_dnet_at_gain_speed_N"),
            "bar_failures": row.get("bar_failures", []),
            "seakeeping": "not_run",
            "seakeeping_not_run_reason": None,
            "seakeeping_violations": [],
            "irregular_points_repaired": [],
        }
        if not row["clears_bar"]:
            item["seakeeping_not_run_reason"] = NOT_CLEARED_REASON
            item["verdict"] = "not resolved on unseen grids; seakeeping not run"
        elif cid in checked:
            c = checked[cid]
            item["seakeeping"] = "passed" if c["passed"] else "failed"
            item["seakeeping_violations"] = [v["gate"] for v in c["violations"]]
            item["irregular_points_repaired"] = c["irregular_points_repaired"]
            if c["passed"]:
                item["verdict"] = "clears the drag bar in both poses; seakeeping gates passed"
            else:
                why = c["seakeeping_error"] or ", ".join(item["seakeeping_violations"]) or "invalid"
                item["verdict"] = f"clears the drag bar in both poses; REJECTED by the seakeeping gates ({why})"
        else:
            reason = skipped.get(cid, STAGE1_ONLY_REASON)
            item["seakeeping_not_run_reason"] = reason
            item["verdict"] = f"clears the drag bar in both poses; seakeeping NOT RUN ({reason}); not verified"
        hulls.append(item)
    return {
        "command": "verify-finalists",
        "campaign_dir": stage1["campaign_dir"],
        "stages_run": [1] + ([2] if stage2 is not None else []),
        "baseline": stage1["baseline"],
        "bar": stage1["bar"],
        "cleared_bar": [h["candidate_id"] for h in hulls if h["clears_bar"]],
        "not_cleared": [h["candidate_id"] for h in hulls if not h["clears_bar"]],
        "seakeeping_passed": [h["candidate_id"] for h in hulls if h["seakeeping"] == "passed"],
        "seakeeping_failed": [h["candidate_id"] for h in hulls if h["seakeeping"] == "failed"],
        "seakeeping_not_run": [
            {"candidate_id": h["candidate_id"], "reason": h["seakeeping_not_run_reason"]}
            for h in hulls
            if h["seakeeping"] == "not_run"
        ],
        "verified": [h["candidate_id"] for h in hulls if h["clears_bar"] and h["seakeeping"] == "passed"],
        "hulls": hulls,
        "stage2": stage2,
        "versions": stage1.get("versions"),
    }


def summary_lines(summary: dict[str, Any]) -> list[str]:
    lines = [f"{h['candidate_id']}: {h['verdict']}" for h in summary["hulls"]]
    lines.append(
        f"cleared bar: {len(summary['cleared_bar'])}/{len(summary['hulls'])}; "
        f"seakeeping passed: {len(summary['seakeeping_passed'])}, failed: {len(summary['seakeeping_failed'])}, "
        f"not run: {len(summary['seakeeping_not_run'])}; verified: {summary['verified'] or 'none'}"
    )
    return lines


def verify_finalists(
    campaign_dir: Path,
    out_dir: Path | None = None,
    *,
    top: int = 10,
    stage: str = "all",
    stop_after_passes: int | None = None,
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
    ``out_dir`` and runs only the seakeeping gates.
    """
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {', '.join(STAGES)}, got {stage!r}")
    campaign_dir = Path(campaign_dir)
    out = Path(out_dir) if out_dir is not None else campaign_dir / "finalist_verification"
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
            log=log,
        )

    stage2: dict[str, Any] | None = None
    if stage != "1":
        from rsi.baseline import load_baseline_reference

        baseline = load_baseline_reference(repo_root)
        if stage1["baseline"]["design_hash"] != baseline.design_hash:
            raise ValueError(
                f"The ranking in {out / STAGE1_FILE} was made against another baseline hull; run stage 1 again"
            )
        ledger_by_cid = {
            str(r["candidate_id"]): r for r in read_ledger(campaign_dir) if r.get("status") == "evaluated"
        }
        stage2 = run_stage2(
            stage1,
            ledger_by_cid,
            out,
            baseline,
            stop_after_passes=stop_after_passes,
            n_jobs=tier2_n_jobs,
            seakeeping_fn=seakeeping_fn,
            gate_fn=gate_fn,
            log=log,
        )

    summary = build_summary(stage1, stage2)
    summary["out_dir"] = str(out)
    _write_json(out / SUMMARY_FILE, summary)
    return summary


__all__ = [
    "BAR_FAMILIES",
    "DRAG_BAR_N",
    "FAMILIES",
    "GRID_SPECS",
    "SPEEDS_KN",
    "build_summary",
    "family_clears",
    "family_stats",
    "judge_hull",
    "plan_devices",
    "run_stage1",
    "run_stage2",
    "select_finalists",
    "verify_finalists",
]
