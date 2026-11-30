"""Time the full deferred Tier 1 panel stage on a prepared campaign mesh.

Run the same script, mesh.npz and interpreter in each checkout (select the checkout
with --repo). The mesh contains V, F and rf_225/rf_230/rf_265 from prepare_tier0_tier1_cpu.
The output records every physical panel result and the three speed tables. Supplying
--reference checks them bit for bit and exits nonzero on a different mesh, GPU or result.
The warmed panel-stage timings exclude CPU candidate preparation and the untimed
correctness instrumentation. Use campaign ledger counts for production hulls/hour.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--reps", type=int, default=5, help="timed full panel evaluations")
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))
    import cupy as cp
    import numpy as np
    from rsi import evaluator as ev, panel_solver as ps
    from rsi.baseline import load_baseline_reference

    if Path(ps.__file__).resolve() != repo / "rsi/panel_solver.py":
        raise RuntimeError("loaded a different checkout from --repo")
    baseline = load_baseline_reference(repo)
    ref = baseline.panel_wave
    if ref is None:
        raise ValueError("checkout has no panel-wave baseline")
    with np.load(args.mesh) as mesh:
        vertices, faces = mesh["V"], mesh["F"]
        friction = {lb: mesh[f"rf_{lb}"] for lb in ev.SPEED_LOADS_LB}
    mesh_sha = digest(args.mesh)
    partial = ev.CandidateMetrics(
        valid=True, error=None, design_hash=mesh_sha, hull_json_path="", mesh_resolution=(441, 129),
        skip_resistance=False, elapsed_s=0.0,
    )

    def evaluate():
        result = ev.complete_deferred_panel_wave(
            partial, vertices, faces, friction, baseline, panel_backend="cupy",
        )
        if not result.valid or result.wave_backend != "cupy":
            raise RuntimeError(result.error or f"unexpected backend {result.wave_backend!r}")
        return result

    # Capture the actual results returned to the evaluator, including its parallel calls.
    fixed = ps.solve_fixed
    batches = []

    def collect(*args, **kwargs):
        results = fixed(*args, **kwargs)
        batches.append(results)
        return results

    with patch.object(ps, "solve_fixed", collect):
        first = evaluate()
    expected_speeds = [float(s * ps.KN) for s in ev.RESISTANCE_SPEEDS_KN]
    expected_grids = {ps.PanelConfig(nx_hull=nx, ny_fs=ny, nz_hull=nz).n_panels()
                      for nx, ny, nz in ref.grid_family}
    poses = {ps.static_pose(vertices, faces, lb * ev.LB_TO_KG / ev.RHO_SEAWATER, 0.0): lb
             for lb in ev.SPEED_LOADS_LB}
    grids = {}
    for batch in batches:
        pose, nh, nf = batch[0].h_m, batch[0].n_hull, batch[0].n_fs
        key = f"{poses[pose]}/{nh}+{nf}"
        if (nh, nf) not in expected_grids or key in grids:
            raise ValueError(f"unexpected or duplicate grid {key}")
        if [r.speed_mps for r in batch] != expected_speeds:
            raise ValueError(f"incomplete speed sequence for {key}")
        records = []
        for result in batch:
            record = result.to_dict(profile=True)
            for k in ("assembly_s", "solve_s", "farfield_s"):
                del record[k]
            records.append(record)
        grids[key] = records
    if len(grids) != len(expected_grids) * len(ev.SPEED_LOADS_LB):
        raise ValueError(f"incomplete solver output: {sorted(grids)}")

    def tables(result):
        out = {}
        for lb in ev.SPEED_LOADS_LB:
            for suffix in ("", "_exact"):
                key = f"kn_{lb}{suffix}"
                speeds = getattr(result, key)
                if not speeds or set(speeds) != set(ev.POWER_LEVELS_W):
                    raise ValueError(f"incomplete speed table {key}")
                out[key] = {str(power): speed for power, speed in speeds.items()}
        return out

    physics = {"per_grid": grids, "tables": tables(first), "rw_225_N": first.panel_rw_225_N}
    device = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(device.id)
    name = props["name"]
    result = {
        "mesh_sha256": mesh_sha, "gpu": name.decode() if isinstance(name, bytes) else str(name),
        "gpu_memory_bytes": int(props["totalGlobalMem"]),
        "cupy": cp.__version__, "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "driver_version": cp.cuda.runtime.driverGetVersion(),
        "repo": str(repo), "solver_sha256": digest(Path(ps.__file__)),
        "evaluator_sha256": digest(Path(ev.__file__)), "physics": physics,
        "env": {k: v for k, v in os.environ.items()
                if k.startswith(("KAYAK109_PANEL", "KAYAK_RSI_PANEL", "CUDA_MPS_",
                                 "KAYAK_RSI_GPU_PANEL", "CUDA_VISIBLE_DEVICES"))},
    }
    if args.reference:
        old = json.loads(args.reference.read_text())
        for k in ("mesh_sha256", "gpu", "cupy", "cuda_runtime", "driver_version", "physics"):
            # Signed zero survives JSON serialization, as does every finite float's binary value.
            if json.dumps(old[k], sort_keys=True) != json.dumps(result[k], sort_keys=True):
                args.output.write_text(json.dumps(result, allow_nan=False, indent=1) + "\n")
                raise SystemExit(f"{args.output} differs from {args.reference} in {k}")
    walls = []
    for _ in range(args.reps):
        device.synchronize()
        start = time.perf_counter()
        measured = evaluate()
        device.synchronize()
        walls.append(time.perf_counter() - start)
        if tables(measured) != physics["tables"] or measured.panel_rw_225_N != physics["rw_225_N"]:
            raise ValueError("timed evaluation changed its speed tables or 225 lb resistance curve")
    result.update(wall_s=walls, median_panel_s=statistics.median(walls))
    args.output.write_text(json.dumps(result, allow_nan=False, indent=1) + "\n")
    print(f"{args.output}: median {result['median_panel_s']:.3f} s, {len(grids)} grids")


if __name__ == "__main__":
    main()
