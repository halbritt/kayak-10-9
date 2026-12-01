#!/usr/bin/env python3
"""Run an RSI campaign as stages that each restart from the best hull so far with a fresh step size.

One campaign of the present loop lets its step size fall as gates reject proposals (campaign
k109_rsi_v10_panelwave: 0.005 to 0.0006 on the waterline parameters). Each stage here is a normal
`kayak109-rsi run`, seeded with the best feasible hull of all earlier stages; every hull is still
scored and gated against the repository baseline. Stops launching stages when the next one would
not finish before the deadline. Writes progress.json after every stage.

Gates version 18 (k109_rsi_v18_wave): every stage of every chain reads the pose guides from one file,
ROOT/../pose_guides.json by default (--pose-guides), made from the baseline at the first guided
evaluation and rebuilt only when its key changes. A stage that was cut off (the driver or the node
killed; its work directory has a state.json but progress.json has no entry for it) is resumed with
`rsi run --resume` from its last completed iteration instead of being started again.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import time
from pathlib import Path


def local_path(recorded: str, root: Path) -> Path:
    """Where a recorded hull file is on this host. A chain that was moved to another node (results
    pulled, then pushed to a new one) keeps the paths of the host that wrote them; the part from
    the stage directory on is the same under this chain's own directory."""
    p = Path(recorded)
    if p.is_file():
        return p
    parts = p.parts
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].startswith("stage") and parts[i][5:].isdigit():
            moved = root.joinpath(*parts[i:])
            if moved.is_file():
                return moved
    raise FileNotFoundError(f"{recorded}: not found, and not under {root} either")


def best_of(ledger: Path):
    best = None
    n = feas = 0
    if not ledger.is_file():
        return None, 0, 0
    for line in ledger.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("iteration", 0) < 1 and r.get("candidate_id") != "seed_hull":
            continue
        n += 1
        g = r.get("gate_report") or {}
        if not g.get("passed"):
            continue
        feas += 1
        gain = float(g["objectives"]["speed_gain_kn"])
        if best is None or gain > best["gain"]:
            best = {"gain": gain, "candidate_id": r["candidate_id"], "hull_path": r["hull_path"],
                    "kn_225_exact": (r.get("metrics") or {}).get("kn_225_exact"), "design_hash": r.get("design_hash")}
    return best, n, feas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--python", required=True)
    ap.add_argument("--deadline-utc", required=True, help="YYYY-MM-DDTHH:MM, no stage is started that cannot end by then")
    ap.add_argument("--iterations", type=int, default=40)
    ap.add_argument("--population", type=int, default=24)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=2026112813)
    ap.add_argument("--max-stages", type=int, default=999)
    ap.add_argument("--extra-args-file", type=Path, help="Read before every stage: extra `rsi run` options, space separated")
    ap.add_argument("--pose-guides", type=Path, default=None,
                    help="pose-guide file shared by every stage (default: ROOT/../pose_guides.json)")
    a = ap.parse_args()
    guides = a.pose_guides or (a.root.parent / "pose_guides.json")
    deadline = dt.datetime.strptime(a.deadline_utc, "%Y-%m-%dT%H:%M").replace(tzinfo=dt.timezone.utc)
    a.root.mkdir(parents=True, exist_ok=True)
    prog_path = a.root / "progress.json"
    prog = json.loads(prog_path.read_text()) if prog_path.is_file() else {"stages": [], "best": None}
    last_dur = None
    for k in range(len(prog["stages"]) + 1, a.max_stages + 1):
        now = dt.datetime.now(dt.timezone.utc)
        need = (last_dur or 0) * 1.25 + 600
        if (deadline - now).total_seconds() < need:
            prog["stopped"] = f"deadline: {round((deadline - now).total_seconds())} s left, next stage needs about {round(need)} s"
            break
        work = a.root / f"stage{k:02d}"
        cmd = [a.python, "-m", "rsi", "run", "--iterations", str(a.iterations), "--population", str(a.population),
               "--workers", str(a.workers), "--seed", str(a.seed + k), "--work-dir", str(work), "--freeze-group", "topsides",
               "--pose-guides", str(guides)]
        extra = a.extra_args_file.read_text().split() if a.extra_args_file and a.extra_args_file.is_file() else []
        cmd += extra
        resumed = (work / "state.json").is_file()
        if resumed:  # cut off before progress.json recorded it: continue from its checkpoint
            cmd += ["--resume"]
        best = prog.get("best")
        first_seed = a.root / "seed_for_stage01.hull.json"
        if not best and k == 1 and first_seed.is_file():  # optional seed supplied by the launcher
            cmd += ["--seed-hull", str(first_seed)]
        if best:
            seed = a.root / f"seed_for_stage{k:02d}.hull.json"
            seed.write_text(local_path(best["hull_path"], a.root).read_text())
            cmd += ["--seed-hull", str(seed)]
        t0 = time.time()
        with open(a.root / f"stage{k:02d}.log", "a" if resumed else "w") as log:
            rc = subprocess.run(cmd, cwd=a.repo, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy()).returncode
        last_dur = time.time() - t0
        sb, n, feas = best_of(work / "ledger.jsonl")
        if sb and (not best or sb["gain"] > best["gain"]):
            prog["best"] = {**sb, "stage": k}
        prog["stages"].append({"stage": k, "rc": rc, "seconds": round(last_dur), "evaluated": n, "feasible": feas,
                               "stage_best_gain_kn": sb["gain"] if sb else None, "stage_best_id": sb["candidate_id"] if sb else None,
                               "best_gain_kn_so_far": prog["best"]["gain"] if prog.get("best") else None,
                               "seeded_from": best["candidate_id"] + f"@stage{best['stage']}" if best else "baseline", "extra_args": extra,
                               "resumed": resumed,
                               "ended_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
        prog["total_evaluated"] = sum(s["evaluated"] for s in prog["stages"])
        prog_path.write_text(json.dumps(prog, indent=1))
        print(json.dumps(prog["stages"][-1]), flush=True)
        if rc != 0:
            prog["stopped"] = f"stage {k} exited {rc}"
            break
    prog_path.write_text(json.dumps(prog, indent=1))


if __name__ == "__main__":
    main()
