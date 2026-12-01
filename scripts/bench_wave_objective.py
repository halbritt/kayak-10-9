#!/usr/bin/env python3
"""Time the evaluation of searched hulls with the wave term read from the wave field in the running pose.

Two stages, timed apart, because a search runs them in different processes:

``cpu``: the pre-solve stage of every hull JSON, as a search worker runs it
(``rsi.loop._prescreen_and_evaluate_cpu``: one BLAS thread, stop at the first failed gate stage).
Writes the stage seconds of every hull and, for each hull that reaches the wave solve, its mesh.

``gpu``: the wave term of the meshes ``cpu`` wrote. For each speed the hull is set free to sink and
trim on one panel grid with the lateral low-pass term on, and the wave drag is read from the wave
field of the converged pose. ``--path reference`` calls the unbatched solver functions one speed
after another (``solve_free``, ``solve_wave_field``, ``wave_drag``); ``--path batched`` calls
``rsi.panel_batch``. ``--procs`` runs that many solver processes on the card at once, each taking
hulls from one queue, which is how a search shares a card.

It is a measuring tool. It changes no gate and feeds no search.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LOAD_LB = 225.0


def wave_config(stations: int) -> Any:
    from rsi import panel_solver as ps

    return ps.PanelConfig(
        nx_hull=stations,
        ny_fs=round(0.6 * stations),
        nz_hull=8,
        end_cluster=0.8,
        precision="single",
        wave_field=True,
        lowpass=ps.LOWPASS_RATE,
    )


# ---------------------------------------------------------------------------------------------
# cpu stage
# ---------------------------------------------------------------------------------------------


def _cpu_one(job: tuple[str, str, str]) -> dict[str, Any]:
    hull_path, work, mesh_dir = job
    from rsi.loop import _prescreen_and_evaluate_cpu

    hull_json = Path(hull_path).read_text()
    t0 = time.perf_counter()
    c0 = time.process_time()
    metrics, state = _prescreen_and_evaluate_cpu(hull_json, work, str(ROOT), False, True, None, "skip")
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    name = Path(hull_path).name.replace(".hull.json", "")
    out: dict[str, Any] = {
        "name": name,
        "valid": bool(metrics.valid),
        "rejected_stage": metrics.rejected_stage,
        "error": metrics.error,
        "reaches_solve": state is not None,
        "wall_s": wall,
        "cpu_s": cpu,
        "stage_seconds": dict(metrics.stage_seconds or {}),
    }
    if state is not None:
        v, f, rf = state
        np.savez(Path(mesh_dir) / f"{name}.npz", v=v, f=f, rf_225=np.asarray(rf[225], dtype=float))
    return out


def _init_cpu_worker() -> None:
    from rsi.loop import _init_eval_worker

    _init_eval_worker()


def run_cpu(args: argparse.Namespace) -> None:
    hulls = sorted(Path(args.hulls).glob("*.hull.json"))
    if args.limit:
        hulls = hulls[: args.limit]
    out = Path(args.out)
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    jobs = [(str(p), str(out / "work" / p.name.replace(".hull.json", "")), str(out / "meshes")) for p in hulls]
    t0 = time.perf_counter()
    ctx = multiprocessing.get_context("forkserver")
    with ctx.Pool(args.workers, initializer=_init_cpu_worker) as pool:
        rows = pool.map(_cpu_one, jobs, chunksize=1)
    wall = time.perf_counter() - t0
    payload = {"workers": args.workers, "hulls": len(rows), "wall_s": wall, "rows": rows}
    (out / f"cpu_w{args.workers}.json").write_text(json.dumps(payload, indent=1) + "\n")
    by: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(r["rejected_stage"] or ("pass" if r["reaches_solve"] else "invalid"), []).append(r)
    print(f"{len(rows)} hulls on {args.workers} workers in {wall:.1f} s: {3600.0 * len(rows) / wall:.0f} hulls/h")
    for key, rs in sorted(by.items()):
        stages = sorted({k for r in rs for k in r["stage_seconds"]})
        med = {k: round(float(np.median([r["stage_seconds"].get(k, 0.0) for r in rs])), 2) for k in stages}
        print(f"  {key:16s} n={len(rs):3d}  cpu {np.median([r['cpu_s'] for r in rs]):6.2f} s  wall {np.median([r['wall_s'] for r in rs]):6.2f} s  {med}")
    cpu_all = float(np.sum([r["cpu_s"] for r in rows]))
    print(f"  mean CPU per hull {cpu_all / len(rows):.2f} s; reach the solve: {sum(r['reaches_solve'] for r in rows)}")


# ---------------------------------------------------------------------------------------------
# gpu stage
# ---------------------------------------------------------------------------------------------


class _Timers:
    """Wall time inside named host functions of the solver module (they nest: listed exclusive of none)."""

    def __init__(self) -> None:
        self.t: dict[str, float] = {}
        self.n: dict[str, int] = {}

    def wrap(self, mod: Any, name: str) -> None:
        fn = getattr(mod, name)

        def timed(*a: Any, **k: Any) -> Any:
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                self.t[name] = self.t.get(name, 0.0) + time.perf_counter() - t0
                self.n[name] = self.n.get(name, 0) + 1

        setattr(mod, name, timed)


def reference_hull(
    v: np.ndarray, f: np.ndarray, speeds: np.ndarray, cfg: Any, backend: str, max_iterations: int = 30
) -> dict[str, Any]:
    """The unbatched path: one speed after another, with the solver's own functions."""
    from rsi import panel_solver as ps
    from rsi.evaluator import KG_M, LB_TO_KG, RHO_SEAWATER

    volume = LOAD_LB * LB_TO_KG / RHO_SEAWATER
    vcg = float(v[:, 2].min()) + KG_M
    rows = []
    t_free = t_field = t_read = 0.0
    for u in speeds:
        t0 = time.perf_counter()
        r = ps.solve_free(
            v, f, float(u), cfg, volume_m3=volume, vcg_m=vcg, rho=RHO_SEAWATER, backend=backend, max_iterations=max_iterations
        )
        t1 = time.perf_counter()
        tris = ps.pose_triangles(v, f, r.h_m, r.trim_rad)
        case = ps.solve_wave_field(tris, [float(u)], cfg, rho=RHO_SEAWATER, backend=backend, h=r.h_m, trim=r.trim_rad)
        t2 = time.perf_counter()
        d = ps.wave_drag(case)[0]
        t3 = time.perf_counter()
        t_free += t1 - t0
        t_field += t2 - t1
        t_read += t3 - t2
        rows.append(
            {
                "speed_mps": float(u),
                "h_m": r.h_m,
                "trim_rad": r.trim_rad,
                "sinkage_m": r.sinkage_m,
                "pose_iterations": r.pose_iterations,
                "pose_converged": r.pose_converged,
                "pressure_N": d.pressure_N,
                "wide_box_N": d.wide_box_N,
                "close_box_N": d.close_box_N,
                "wave_cut_N": d.wave_cut_N,
                "value_N": d.value_N,
            }
        )
    return {"rows": rows, "free_s": t_free, "field_s": t_field, "readings_s": t_read}


def level_hull(v: np.ndarray, f: np.ndarray, speeds: np.ndarray, cfg: Any, backend: str) -> dict[str, Any]:
    """A cheap screen: the hull held level at its static waterplane, every speed on one assembly."""
    from rsi import panel_solver as ps
    from rsi.evaluator import LB_TO_KG, RHO_SEAWATER

    h0 = ps.static_pose(v, f, LOAD_LB * LB_TO_KG / RHO_SEAWATER, 0.0)
    case = ps.solve_wave_field(ps.immersed_triangles(v, f, h0, 0.0), speeds, cfg, rho=RHO_SEAWATER, backend=backend, h=h0)
    rows = [
        {"speed_mps": d.speed_mps, "h_m": h0, "trim_rad": 0.0, "sinkage_m": 0.0, "pose_iterations": 0, "pose_converged": True,
         "pressure_N": d.pressure_N, "wide_box_N": d.wide_box_N, "close_box_N": d.close_box_N, "wave_cut_N": d.wave_cut_N,
         "value_N": d.value_N}
        for d in ps.wave_drag(case)
    ]
    return {"rows": rows}


def batched_hull(v: np.ndarray, f: np.ndarray, speeds: np.ndarray, cfg: Any, backend: str, opts: dict[str, Any]) -> dict[str, Any]:
    from rsi import panel_batch as pb
    from rsi.evaluator import KG_M, LB_TO_KG, RHO_SEAWATER

    volume = LOAD_LB * LB_TO_KG / RHO_SEAWATER
    vcg = float(v[:, 2].min()) + KG_M
    opts = dict(opts)
    if isinstance(opts.get("guide"), str):
        raw = json.loads(Path(opts["guide"]).read_text())
        by_speed = {round(g["speed_mps"], 9): g for g in raw}
        picked = [dict(by_speed[round(float(u), 9)]) for u in speeds]
        if opts.pop("no_jacobian", False):
            for g in picked:
                g["jacobian"] = None
        opts["guide"] = [pb.PoseGuide.from_dict(g) for g in picked]
    t0 = time.perf_counter()
    out = pb.running_wave_drag(v, f, speeds, cfg, volume_m3=volume, vcg_m=vcg, rho=RHO_SEAWATER, backend=backend, **opts)
    total = time.perf_counter() - t0
    return {"rows": [r.to_dict() for r in out.rows], "total_s": total, "phases": dict(out.seconds), "flow_solves": out.flow_solves}


def _gpu_worker(q_in: Any, q_out: Any, args: argparse.Namespace, opts: dict[str, Any]) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if os.environ.get("BENCH_SWITCH_INTERVAL"):
        sys.setswitchinterval(float(os.environ["BENCH_SWITCH_INTERVAL"]))
    from rsi import panel_solver as ps
    from rsi.evaluator import RESISTANCE_SPEEDS_KN

    cfg = wave_config(args.stations)
    speeds = np.asarray(args.speed_kn or RESISTANCE_SPEEDS_KN, dtype=float) * ps.KN
    timers = _Timers()
    if args.host_timers:
        for name in ("_build_grid", "hydrostatics", "static_pose", "pose_triangles", "_farfield_setup", "_farfield", "wave_cut"):
            timers.wrap(ps, name)
    pool = None
    if args.backend == "cupy":
        import cupy

        pool = cupy.get_default_memory_pool()
    q_out.put(("ready", os.getpid()))
    while True:
        item = q_in.get()
        if item is None:
            break
        name, path = item
        z = np.load(path)
        v, f = z["v"], z["f"]
        timers.t.clear()
        timers.n.clear()
        t0 = time.perf_counter()
        try:
            if args.path == "reference":
                res = reference_hull(v, f, speeds, cfg, args.backend, args.max_iterations)
            elif args.path == "level":
                res = level_hull(v, f, speeds, cfg, args.backend)
            else:
                res = batched_hull(v, f, speeds, cfg, args.backend, {"max_iterations": args.max_iterations, **opts})
            err = None
        except Exception as exc:  # noqa: BLE001 - a refused hull is a result of the bench
            res, err = {}, f"{type(exc).__name__}: {exc}"
        res.update(name=name, wall_s=time.perf_counter() - t0, error=err, host_s=dict(timers.t), host_n=dict(timers.n))
        if pool is not None:
            res["pool_peak_GiB"] = pool.total_bytes() / 2**30
            if args.free_pool:
                pool.free_all_blocks()
        q_out.put(("done", res))
    q_out.put(("bye", os.getpid()))


def _gpu_sampler(stop: threading.Event, samples: list[tuple[float, float]]) -> None:
    while not stop.is_set():
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            ).stdout.strip().splitlines()[0]
            util, mem = (float(x) for x in out.split(","))
            samples.append((util, mem))
        except Exception:  # noqa: BLE001
            pass
        stop.wait(0.5)


def run_gpu(args: argparse.Namespace) -> None:
    meshes = sorted(Path(args.meshes).glob("*.npz"))
    if args.limit:
        meshes = meshes[: args.limit]
    opts = json.loads(args.opts) if args.opts else {}
    ctx = multiprocessing.get_context("spawn")
    q_in, q_out = ctx.Queue(), ctx.Queue()
    procs = [ctx.Process(target=_gpu_worker, args=(q_in, q_out, args, opts)) for _ in range(args.procs)]
    for p in procs:
        p.start()
    for _ in procs:
        q_out.get()
    if args.warm:  # one hull through every process first: kernel compile, solver handles
        for _ in procs:
            q_in.put((meshes[0].stem, str(meshes[0])))
        for _ in procs:
            q_out.get()
    samples: list[tuple[float, float]] = []
    stop = threading.Event()
    th = threading.Thread(target=_gpu_sampler, args=(stop, samples), daemon=True)
    th.start()
    t0 = time.perf_counter()
    for m in meshes:
        q_in.put((m.stem, str(m)))
    rows = [q_out.get()[1] for _ in meshes]
    wall = time.perf_counter() - t0
    stop.set()
    th.join()
    for _ in procs:
        q_in.put(None)
    for p in procs:
        p.join()
    ok = [r for r in rows if not r["error"]]
    util = float(np.mean([s[0] for s in samples])) if samples else float("nan")
    mem = float(np.max([s[1] for s in samples])) / 1024.0 if samples else float("nan")
    print(
        f"{args.path} path, {args.procs} process(es), {len(rows)} hulls ({len(rows) - len(ok)} refused) in {wall:.1f} s: "
        f"{wall / len(rows):.2f} s/hull, {3600.0 * len(rows) / wall:.0f} solved hulls/h; GPU busy {util:.0f} %, card memory peak {mem:.1f} GiB"
    )
    if ok:
        print(f"  median per hull in its process: {np.median([r['wall_s'] for r in ok]):.2f} s; pool peak {max(r.get('pool_peak_GiB', 0.0) for r in ok):.2f} GiB")
        keys = sorted({k for r in ok for k in r if k.endswith("_s") and k != "wall_s" and isinstance(r[k], float)})
        if keys:
            print("  " + ", ".join(f"{k} {np.median([r[k] for r in ok]):.2f}" for k in keys))
        ph = sorted({k for r in ok for k in (r.get("phases") or {})})
        if ph:
            print("  phases: " + ", ".join(f"{k} {np.median([r['phases'].get(k, 0.0) for r in ok]):.3f}" for k in ph))
        hk = sorted({k for r in ok for k in r["host_s"]})
        if hk:
            print("  host functions: " + ", ".join(f"{k} {np.median([r['host_s'].get(k, 0.0) for r in ok]):.2f} s x{int(np.median([r['host_n'].get(k, 0) for r in ok]))}" for k in hk))
        its = [x["pose_iterations"] for r in ok for x in r["rows"] if x.get("pose_iterations")]
        if its:
            extra = len(its) / len(ok) if args.path == "reference" else 0.0  # the wave-field solve at the last pose
            unconv = sum(1 for r in ok for x in r["rows"] if not x.get("pose_converged"))
            print(
                f"  pose iterations per speed: mean {np.mean(its):.2f}, max {max(its)}; flow solves per hull "
                f"{np.sum(its) / len(ok) + extra:.1f}; speeds whose pose did not converge: {unconv} of {len(its)}"
            )
    for r in rows:
        if r["error"]:
            print("  refused:", r["name"], r["error"][:160])
    if args.out:
        payload = {
            "path": args.path, "procs": args.procs, "stations": args.stations, "opts": opts, "wall_s": wall,
            "gpu_busy_pct": util, "card_memory_peak_GiB": mem, "rows": rows,
        }
        Path(args.out).write_text(json.dumps(payload, indent=1) + "\n")


READINGS = ("pressure_N", "wide_box_N", "close_box_N", "wave_cut_N", "value_N")


def run_compare(args: argparse.Namespace) -> None:
    """Largest difference of every number between two result files of ``gpu``, hull by hull and speed by speed."""
    a = {r["name"]: r for r in json.loads(Path(args.a).read_text())["rows"]}
    b = {r["name"]: r for r in json.loads(Path(args.b).read_text())["rows"]}
    names = sorted(set(a) & set(b))
    worst: dict[str, float] = {}
    same = differ = 0
    for name in names:
        if a[name]["error"] or b[name]["error"]:
            if a[name]["error"] != b[name]["error"]:
                print(f"  {name}: refused differently: {a[name]['error']!r} / {b[name]['error']!r}")
                differ += 1
            else:
                same += 1
            continue
        equal = True
        for x, y in zip(a[name]["rows"], b[name]["rows"], strict=True):
            for key in ("h_m", "trim_rad", "sinkage_m", "pose_iterations", "pose_converged", *READINGS):
                if x[key] != y[key]:
                    equal = False
                    worst[key] = max(worst.get(key, 0.0), abs(float(x[key]) - float(y[key])))
        same += equal
        differ += not equal
    print(f"{len(names)} hulls in both files: {same} identical to the last bit, {differ} not")
    for key, val in sorted(worst.items()):
        unit = "N" if key.endswith("_N") else ("m" if key.endswith("_m") else ("rad" if key.endswith("_rad") else ""))
        print(f"  largest difference in {key}: {val:.3e} {unit}")


def run_guide(args: argparse.Namespace) -> None:
    """Pose guide (rsi.panel_batch.pose_guide) of one mesh, for ``gpu --opts '{"guide": FILE}'``."""
    from rsi import panel_batch as pb
    from rsi import panel_solver as ps
    from rsi.evaluator import KG_M, LB_TO_KG, RESISTANCE_SPEEDS_KN, RHO_SEAWATER

    z = np.load(args.mesh)
    v, f = z["v"], z["f"]
    speeds = np.asarray(RESISTANCE_SPEEDS_KN, dtype=float) * ps.KN
    t0 = time.perf_counter()
    guide = pb.pose_guide(
        v, f, speeds, wave_config(args.stations), volume_m3=LOAD_LB * LB_TO_KG / RHO_SEAWATER,
        vcg_m=float(v[:, 2].min()) + KG_M, rho=RHO_SEAWATER, backend=args.backend, max_iterations=args.max_iterations,
    )
    Path(args.out).write_text(json.dumps([g.to_dict() for g in guide], indent=1) + "\n")
    print(f"pose guide of {Path(args.mesh).name}: {len(guide)} speeds in {time.perf_counter() - t0:.1f} s")
    for g in guide:
        j = g.jacobian
        print(f"  {g.speed_mps / ps.KN:5.2f} kn  sinkage {1000 * g.sinkage_m:7.3f} mm  trim {g.trim_rad:+.6f} rad  J = [[{j[0][0]:+.3f} {j[0][1]:+.4f}] [{j[1][0]:+.4f} {j[1][1]:+.3f}]]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cpu")
    c.add_argument("--hulls", required=True, help="directory of *.hull.json")
    c.add_argument("--out", required=True)
    c.add_argument("--workers", type=int, default=1)
    c.add_argument("--limit", type=int, default=0)
    g = sub.add_parser("gpu")
    g.add_argument("--meshes", required=True, help="directory of the *.npz that `cpu` wrote")
    g.add_argument("--path", choices=("reference", "batched", "level"), default="reference")
    g.add_argument("--procs", type=int, default=1)
    g.add_argument("--stations", type=int, default=60)
    g.add_argument("--speed-kn", type=float, action="append")
    g.add_argument("--backend", default="cupy")
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--opts", help="JSON of keyword options for rsi.panel_batch.running_wave_drag")
    g.add_argument("--max-iterations", type=int, default=30, help="pose iterations per speed (the objective uses 30)")
    g.add_argument("--host-timers", action="store_true")
    g.add_argument("--free-pool", action="store_true", help="give the pool back to the card after every hull")
    g.add_argument("--warm", action="store_true")
    g.add_argument("--out")
    k = sub.add_parser("compare")
    k.add_argument("a")
    k.add_argument("b")
    q = sub.add_parser("guide")
    q.add_argument("--mesh", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--stations", type=int, default=60)
    q.add_argument("--backend", default="cupy")
    q.add_argument("--max-iterations", type=int, default=40)
    args = ap.parse_args()
    {"cpu": run_cpu, "gpu": run_gpu, "compare": run_compare, "guide": run_guide}[args.cmd](args)


if __name__ == "__main__":
    main()
