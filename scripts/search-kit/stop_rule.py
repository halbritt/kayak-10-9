#!/usr/bin/env python3
"""Stop rule of the deep search: every seed chain's best gain so far has moved less than 0.0002 kn
over its last three stages (best after stage k against best after stage k-3). Reads the pulled
progress.json files under node_*/arm_*/ next to this script. Exit 0 when the rule is met.

A chain that was moved from one node to another is in more than one node_* directory. It is one
chain: the copy with the most stages counts (the newest file when they are equal), and the line
says which directory it came from.
"""
import glob
import json
import os
import sys

TOL = 0.0002


def chains(here: str) -> dict:
    """arm directory name -> (bests per stage, node directory), one entry per seed chain."""
    out = {}
    for f in sorted(glob.glob(here + "/node_*/arm_*/progress.json")):
        p = json.load(open(f))
        b = [s["best_gain_kn_so_far"] for s in p["stages"] if s.get("best_gain_kn_so_far") is not None]
        node, arm = f.split("/")[-3:-1]
        key = (len(p["stages"]), os.path.getmtime(f))
        if arm not in out or key > out[arm][2]:
            out[arm] = (b, node, key)
    return {arm: (b, node) for arm, (b, node, _) in out.items()}


def main(here: str) -> int:
    met = []
    for arm, (b, node) in sorted(chains(here).items()):
        name = f"{arm} ({node})"
        if len(b) < 4:
            print(f"{name}: {len(b)} stages, bests {[round(x, 5) for x in b]}: too few stages")
            met.append(False)
            continue
        move = b[-1] - b[-4]
        print(f"{name}: {len(b)} stages, best {b[-1]:+.5f}, moved {move:+.5f} over the last three stages: {'settled' if move < TOL else 'still moving'}")
        met.append(move < TOL)
    ok = bool(met) and all(met)
    print("STOP RULE MET" if ok else "stop rule not met")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))))
