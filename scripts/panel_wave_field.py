#!/usr/bin/env python3
"""Wave drag of kayak hulls read from the panel solver's wave field, beside the hull-pressure value.

For each hull JSON: one fixed-pose solve per station count with the lateral low-pass term on and
the free surface 1.0 waterline length behind the stern, then the three wave-field readings of
``rsi.panel_solver`` (wide momentum box, close momentum box, wave cuts) and their combination.
With ``--reference`` every reading is also printed as hull minus reference. It is a diagnostic:
nothing here feeds the gates, the evaluator or a search.

Poses: ``level`` holds each hull at its own static waterplane for the load. ``running`` applies
to every hull the sinkage and trim that the reference hull (or the first hull) takes at each
speed, free to sink and trim on the 50-station grid without the low-pass term, as
``rsi.finalists`` computes a running pose.

Usage (a GPU with CuPy is the practical backend; 80 stations need about 9 GiB of the card):

    python scripts/panel_wave_field.py --reference hull/kayak-10-9.hull.json CANDIDATE.hull.json \\
        --pose level --stations 60 80 --backend cupy --out wave_field.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rsi import panel_solver as ps  # noqa: E402
from rsi.evaluator import KG_M, LB_TO_KG, RHO_SEAWATER  # noqa: E402
from rsi.panel_hull import hull_mesh  # noqa: E402


def config(nx: int, args: argparse.Namespace) -> ps.PanelConfig:
    """The grid rule of ``rsi.finalists`` with the two options this script is about."""
    return ps.PanelConfig(
        nx_hull=nx,
        ny_fs=round(0.6 * nx),
        nz_hull=8,
        end_cluster=0.8,
        precision=args.precision,
        linearisation=args.linearisation,
        wave_field=True,
        lowpass=args.lowpass,
        lowpass_order=args.lowpass_order,
    )


def running_pose(mesh: tuple[np.ndarray, np.ndarray], volume: float, speeds: np.ndarray, backend: str) -> list[tuple[float, float]]:
    cfg = ps.PanelConfig(nx_hull=50, ny_fs=30, nz_hull=8, end_cluster=0.8, precision="single")
    poses = []
    for u in speeds:
        r = ps.solve_free(
            *mesh, float(u), cfg, volume_m3=volume, vcg_m=float(mesh[0][:, 2].min()) + KG_M, rho=RHO_SEAWATER,
            backend=backend,
        )
        if not r.pose_converged:
            raise RuntimeError(f"the running pose did not converge at {u / ps.KN:g} kn")
        poses.append((float(r.sinkage_m), float(r.trim_rad)))
    return poses


def read_hull(
    mesh: tuple[np.ndarray, np.ndarray],
    volume: float,
    speeds: np.ndarray,
    poses: list[tuple[float, float]] | None,
    args: argparse.Namespace,
) -> tuple[list[ps.WaveDrag], dict[str, Any]]:
    """Readings at the finest station count, with the next finest as the second grid."""
    h0 = float(ps.static_pose(*mesh, volume, 0.0))
    stations = sorted(args.stations, reverse=True)[:2]
    info: dict[str, Any] = {"h0_m": h0, "solve_s": {}, "panels": {}}

    def solve(nx: int, u: Any, sink: float, trim: float) -> ps.WaveField:
        t0 = time.perf_counter()
        tris = ps.pose_triangles(*mesh, h0 + sink, trim)
        case = ps.solve_wave_field(
            tris, u, config(nx, args), rho=RHO_SEAWATER, backend=args.backend, h=h0 + sink, trim=trim
        )
        info["solve_s"][str(nx)] = info["solve_s"].get(str(nx), 0.0) + time.perf_counter() - t0
        info["panels"][str(nx)] = [case.grid.hull.n, case.grid.fs.n]
        return case

    if poses is None:  # level: the speeds share one assembly
        cases = [solve(nx, speeds, 0.0, 0.0) for nx in stations]
        return ps.wave_drag(cases[0], cases[1] if len(cases) > 1 else None), info
    out = []
    for u, (sink, trim) in zip(speeds, poses):
        cases = [solve(nx, [float(u)], sink, trim) for nx in stations]
        out += ps.wave_drag(cases[0], cases[1] if len(cases) > 1 else None)
    return out, info


def line(kn: float, d: ps.WaveDrag) -> str:
    grid = "" if d.grid_N is None else f", between grids {d.grid_N:.4f}"
    return (
        f"  {kn:4.2f} kn  pressure {d.pressure_N:+8.4f}  wide box {d.wide_box_N:+8.4f}  close box {d.close_box_N:+8.4f}"
        f"  wave cuts {d.wave_cut_N:+8.4f}  |  wave field {d.value_N:+8.4f} +/- {d.error_N:.4f} N"
        f" (half range of the three {d.spread_N:.4f}{grid})"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hulls", nargs="+", type=Path, help="hull JSON files")
    ap.add_argument("--reference", type=Path, help="hull JSON every hull is compared with")
    ap.add_argument("--load-lb", type=float, default=225.0)
    ap.add_argument("--speed-kn", type=float, action="append", help="default 5.0, 5.5 and 6.2")
    ap.add_argument("--stations", type=int, nargs="+", default=[80, 60], help="the two finest are used")
    ap.add_argument("--pose", choices=("level", "running"), default="level")
    ap.add_argument("--lowpass", type=float, default=ps.LOWPASS_RATE)
    ap.add_argument("--lowpass-order", type=int, default=ps.PanelConfig().lowpass_order)
    ap.add_argument("--precision", choices=("single", "double"), default="single")
    ap.add_argument("--linearisation", choices=("dawson", "kelvin"), default="dawson")
    ap.add_argument("--backend", choices=("cupy", "numpy"), default="cupy")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    kns = args.speed_kn or [5.0, 5.5, 6.2]
    speeds = np.asarray(kns, dtype=float) * ps.KN
    volume = args.load_lb * LB_TO_KG / RHO_SEAWATER
    paths = ([args.reference] if args.reference else []) + [p for p in args.hulls if p != args.reference]
    meshes = {str(p): hull_mesh(p) for p in paths}
    poses = None
    if args.pose == "running":
        poses = running_pose(meshes[str(paths[0])], volume, speeds, args.backend)
        for kn, (sink, trim) in zip(kns, poses):
            print(f"running pose of {paths[0].name} at {kn:g} kn: sinkage {sink * 1000:+.3f} mm, trim {trim:+.6f} rad")
    payload: dict[str, Any] = {
        "command": "panel_wave_field",
        "load_lb": args.load_lb,
        "speeds_kn": kns,
        "pose": args.pose,
        "running_pose_of": str(paths[0]) if poses else None,
        "poses": poses,
        "stations": sorted(args.stations, reverse=True)[:2],
        "lowpass": args.lowpass,
        "lowpass_order": args.lowpass_order,
        "precision": args.precision,
        "linearisation": args.linearisation,
        "backend": args.backend,
        "hulls": {},
    }
    readings: dict[str, list[ps.WaveDrag]] = {}
    for p in paths:
        readings[str(p)], info = read_hull(meshes[str(p)], volume, speeds, poses, args)
        payload["hulls"][str(p)] = {"readings": [d.to_dict() for d in readings[str(p)]], **info}
        print(f"{p.name}: wave drag in newtons, {args.pose} pose, {payload['stations']} stations")
        for kn, d in zip(kns, readings[str(p)]):
            print(line(kn, d))
    if args.reference:
        ref = readings[str(args.reference)]
        for p in paths[1:]:
            diff = [d.minus(r) for d, r in zip(readings[str(p)], ref)]
            payload["hulls"][str(p)]["minus_reference"] = [d.to_dict() for d in diff]
            print(f"{p.name} minus {args.reference.name}:")
            for kn, d in zip(kns, diff):
                print(line(kn, d))
    if args.out:
        args.out.write_text(json.dumps(payload, indent=1) + "\n")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
