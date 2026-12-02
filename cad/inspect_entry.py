"""Tell a pinch from a smooth hollow on the forward waterlines of a hull.

Each shell is either an outer-shell STL in metres (+X aft) or a hull JSON, which is meshed as
rsi.evaluator meshes it (441 stations, 129 points per half section). The two gated readings,
hollow depth and pinch, come from inspect_fairness.entry_readings, which states the stretch of
each waterline they are read on (bow to mid-length, less the stem). The pinch is the worst of
six waterlines 10 mm apart. The hollow depth the gate reads (RSI gates version 17) is the deepest
between the lowest and the highest of them, on waterlines 2 mm apart and 1 mm either side of the
deepest (inspect_fairness.deepest_entry_hollow): the table gives it as ``deepest`` with its
height above the keel, beside ``depth_mm``, the worst of the six waterlines, which is what gates
version 16 read. The other columns are read on the pinch stretch and are for judging the limits:

- turn_max: largest outward turn across adjoining 50 mm spans (positive = hollow);
- chg100: largest change of turn between places 100 mm apart;
- spike: the turn at a place less the mean of the turns 100 mm either side of it;
- vs_nbr: the turn of a waterline less the mean of the waterlines 10 mm below and above it;
- len_m: length of the deepest hollow; curvature and its rate are in entry.json.

    python cad/inspect_entry.py v0.2.6=hull/kayak-10-9.hull.json old=old-021.stl --out build/entry
    python cad/inspect_entry.py --arm-bests ~/.cache/kayak-10-9/campaigns/<name>/arm_bests.json
    python cad/inspect_entry.py --glob '<campaign>/node_*/arm_entry_x*/stage*/best*.hull.json'
"""

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inspect_fairness import (
    ENTRY_PINCH_RUN_IN_M,
    ENTRY_PINCH_START_AFT_M,
    ENTRY_STRING_START_AFT_M,
    cut_line,
    deepest_entry_hollow,
    entry_band_mesh,
    entry_hollow_heights,
    entry_readings,
    string_gap,
    turn_change,
    turns,
)

STEP_M = 0.002
SPAN_M = 0.05
HEIGHTS_M = (0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1016, 0.13, 0.16)
# Heights the RSI pinch gate reads (rsi.evaluator.ENTRY_HEIGHTS_M). The hollow gate reads the
# band between the lowest and the highest of them (rsi.evaluator.ENTRY_HOLLOW_BAND_M).
GATED_HEIGHTS_M = (0.05, 0.06, 0.07, 0.08, 0.09, 0.1016)
GAP_EDGE_MM = 0.005  # a hollow's length is measured where the string gap exceeds this


def load_shell(path):
    path = Path(path)
    if path.suffix.lower() == ".stl":
        return trimesh.load_mesh(path)
    from deck_geometry import SculptedKayakSurface

    surface = SculptedKayakSurface(path, n_stations=441, n_hull_half=129)
    shell = trimesh.util.concatenate(
        (surface.build_hull_shell(), surface.build_deck_shell(cut_openings=False))
    )
    shell.merge_vertices(merge_tex=True, merge_norm=True)
    return shell


def _peak(values, aft, mask, signed=True):
    v = np.where(mask, values if signed else np.abs(values), np.nan)
    if not np.isfinite(v).any():
        return None, None
    i = int(np.nanargmax(v))
    return float(v[i]), float(aft[i])


def read_waterline(aft, y):
    """Readings of one waterline; ``aft`` in metres aft of the bow, ``y`` half-breadth in metres."""
    finite = np.flatnonzero(np.isfinite(y))
    if len(finite) == 0 or not np.isfinite(y[finite[0] :]).all():
        return {}, None, None
    i0 = finite[0]
    zone = aft >= max(ENTRY_PINCH_START_AFT_M, aft[i0] + ENTRY_PINCH_RUN_IN_M) - 1e-9
    out = {"line_starts_aft_m": float(aft[i0])}
    try:
        (
            out["hollow_depth_mm"],
            out["hollow_depth_aft_m"],
            out["pinch_deg"],
            out["pinch_aft_m"],
        ) = entry_readings(aft, y, STEP_M)
    except ValueError:
        return {}, None, None
    turn = turns(y, STEP_M, SPAN_M)
    out["turn_max_deg"], out["turn_max_aft_m"] = _peak(turn, aft, zone)
    # The readings of the gates of versions up to 15, on this grid (the evaluator's own values
    # are CandidateMetrics.entry_zone_max_turn_deg and fwd_wl_max_turn_deg).
    out["old_entry_turn_deg"], _ = _peak(turn, aft, (aft >= 0.40) & (aft <= 0.70))
    out["old_fwd_turn_deg"], _ = _peak(turn, aft, (aft >= 0.695) & (aft <= 1.025))
    change = turn_change(turn, STEP_M, 0.10)
    out["turn_change_100mm_deg"], _ = _peak(change, aft, zone, signed=False)
    n = round(0.10 / STEP_M)
    spike = np.full_like(turn, np.nan)
    spike[n:-n] = turn[n:-n] - 0.5 * (turn[: -2 * n] + turn[2 * n :])
    out["outward_spike_deg"], out["outward_spike_aft_m"] = _peak(spike, aft, zone)
    # Curvature of the line (positive = hollow) and its rate of change, from the same differences.
    out["hollow_curvature_max_per_m"] = float(np.radians(out["turn_max_deg"]) / SPAN_M)
    out["curvature_rate_max_per_m2"] = float(np.radians(out["pinch_deg"]) / SPAN_M / 0.05)
    start = max(i0, int(np.searchsorted(aft, ENTRY_STRING_START_AFT_M - 1e-9)))
    gap = np.zeros_like(y)
    gap[start:] = 1000.0 * string_gap(aft[start:], y[start:])
    i = lo = hi = int(np.argmax(gap))
    while lo > 0 and gap[lo - 1] > GAP_EDGE_MM:
        lo -= 1
    while hi < len(gap) - 1 and gap[hi + 1] > GAP_EDGE_MM:
        hi += 1
    out["hollow_length_m"] = float(aft[hi] - aft[lo]) if gap[i] > GAP_EDGE_MM else 0.0
    # The stem's own hollow, forward of the string's start.
    out["stem_gap_mm"] = float(1000.0 * string_gap(aft[i0:], y[i0:])[: max(start - i0, 1)].max())
    return out, turn, zone


def inspect(mesh):
    bow, stern = mesh.bounds[:, 0]
    keel = mesh.bounds[0, 2]
    x = np.arange(bow + 0.001, 0.5 * (bow + stern), STEP_M)
    aft = x - bow
    lines, turn_of, zone_of = {}, {}, {}
    for z in HEIGHTS_M:
        lines[f"{z:g}"], turn_of[z], zone_of[z] = read_waterline(aft, cut_line(mesh, x, [0, 1], keel + z))
    # A pinch is local in height too.
    ladder = GATED_HEIGHTS_M
    for below, z, above in zip(ladder[:-2], ladder[1:-1], ladder[2:]):
        if any(turn_of[h] is None for h in (below, z, above)):
            continue
        local = turn_of[z] - 0.5 * (turn_of[below] + turn_of[above])
        r = lines[f"{z:g}"]
        r["turn_above_neighbours_deg"], r["turn_above_neighbours_aft_m"] = _peak(
            local, aft, zone_of[below] & zone_of[z] & zone_of[above]
        )
    worst = {}
    for key in WORST_KEYS:
        # The entry-zone gate of versions up to 15 did not read the 50 mm waterline.
        heights = GATED_HEIGHTS_M[1:] if key == "old_entry_turn_deg" else GATED_HEIGHTS_M
        vals = [(lines[f"{z:g}"].get(key), z) for z in heights if lines[f"{z:g}"].get(key) is not None]
        if vals:
            v, z = max(vals)
            worst[key] = v
            worst[key + "_height_m"] = z
            where = key.rsplit("_", 1)[0] + "_aft_m"
            if where in lines[f"{z:g}"]:
                worst[where] = lines[f"{z:g}"][where]
    # The hollow where it is deepest, as rsi.evaluator reads it for the gate.
    band = entry_band_mesh(mesh, float(x[-1]) + STEP_M, keel + GATED_HEIGHTS_M[0] - 1e-6, keel + GATED_HEIGHTS_M[-1] + 1e-6)

    def hollow_at(z):
        return entry_readings(aft, cut_line(band, x, [0, 1], keel + z), STEP_M)[:2]

    depth, height, where = deepest_entry_hollow(hollow_at, entry_hollow_heights(GATED_HEIGHTS_M[0], GATED_HEIGHTS_M[-1]))
    worst["deepest_hollow_mm"] = depth
    worst["deepest_hollow_height_m"] = height
    worst["deepest_hollow_aft_m"] = where
    return {"length_m": float(stern - bow), "gated_heights_worst": worst, "waterlines": lines}


WORST_KEYS = (
    "hollow_depth_mm",
    "pinch_deg",
    "old_entry_turn_deg",
    "old_fwd_turn_deg",
    "turn_max_deg",
    "turn_change_100mm_deg",
    "outward_spike_deg",
    "turn_above_neighbours_deg",
    "hollow_length_m",
    "hollow_curvature_max_per_m",
    "curvature_rate_max_per_m2",
    "stem_gap_mm",
)


def _fmt(v, nd=3):
    if v is None:
        return "   -  " if nd == 3 else "  - "
    return f"{v:+.{nd}f}" if nd == 3 else f"{v:.{nd}f}"


def _row(g):
    return (
        f"{_fmt(g('deepest_hollow_mm'), 2)} {_fmt((g('deepest_hollow_height_m') or 0) * 1000 or None, 2)}  "
        f"{_fmt(g('hollow_depth_mm'), 2)}  {_fmt(g('hollow_depth_aft_m'), 2)}  {_fmt(g('hollow_length_m'), 2)}"
        f"  {_fmt(g('pinch_deg'), 2)}  {_fmt(g('pinch_aft_m'), 2)}  {_fmt(g('turn_change_100mm_deg'), 2)}"
        f"  {_fmt(g('outward_spike_deg'))}  {_fmt(g('turn_above_neighbours_deg'))}"
        f"  {_fmt(g('turn_max_deg'))}  {_fmt(g('turn_max_aft_m'), 2)}"
        f"  {_fmt(g('old_entry_turn_deg'))}  {_fmt(g('old_fwd_turn_deg'))}  {_fmt(g('stem_gap_mm'), 2)}"
    )


COLUMNS = "deepest @mm  depth_mm  @m  len_m  pinch   @m  chg100   spike  vs_nbr  turn_max   @m  old_entry old_fwd stem_mm"


def print_report(label, report):
    print(f"\n{label}: per waterline")
    print(f"  height  start  {COLUMNS}")
    for z, r in report["waterlines"].items():
        print(f"  {float(z) * 1000:6.1f}  {_fmt(r.get('line_starts_aft_m'), 2)}   {_row(r.get)}")


def print_table(reports):
    print("\nWorst reading over the gated waterlines (50 to 101.6 mm above the keel); deepest: the hollow gate's reading")
    width = max(len(label) for label in reports) + 1
    print(f"{'hull':<{width}} {COLUMNS}")
    for label, rep in reports.items():
        print(f"{label:<{width}} {_row(rep['gated_heights_worst'].get)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("shell", nargs="*", help="label=outer-shell.stl or label=hull.json")
    parser.add_argument("--arm-bests", type=Path, help="campaign arm_bests.json: adds each arm's best hull")
    parser.add_argument("--glob", action="append", default=[], help="adds every hull JSON or STL matching")
    parser.add_argument("--out", type=Path, help="directory for entry.json")
    parser.add_argument("--per-line", action="store_true", help="print every waterline of every hull")
    args = parser.parse_args()
    shells = [tuple(arg.split("=", 1)) for arg in args.shell]
    if args.arm_bests:
        for arm, row in json.loads(args.arm_bests.read_text()).items():
            if row.get("exists", True) and Path(row["hull"]).exists():
                shells.append((f"arm {arm} {row['candidate_id']}", row["hull"]))
    for pattern in args.glob:
        for match in sorted(glob.glob(str(Path(pattern).expanduser()), recursive=True)):
            parts = Path(match).parts
            shells.append(("/".join(parts[-4:-1]) if len(parts) > 4 else match, match))
    if not shells:
        parser.error("no shell given")
    reports = {}
    for label, filename in shells:
        reports[label] = {"path": str(filename), **inspect(load_shell(filename))}
        if args.per_line:
            print_report(label, reports[label])
    print_table(reports)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "entry.json").write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
