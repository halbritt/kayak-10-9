#!/usr/bin/env python3
"""Run the arms in arms.json at the same time, each as its own chain of stages, until the deadline.

A single search leaves cores idle: after the quick meshing and gate phase of an iteration its workers
wait while the few surviving hulls get their wave solve (campaign k109_rsi_v13_cloud: 549 s of
worker time per stage would have fitted in 1,241 s of wall time). Several searches side by side fill
those gaps. Each run is one arm with one random seed ("replica"), 24 hulls per iteration on 24
workers, in ROOT/arm_<name>[_rN]/, driven by stage_driver.py one stage at a time. The number of
runs is chosen from the core count unless --runs is given; runs are dealt to the arms in turn, so
extra runs become independent repeats of an arm. With several GPUs each run uses one of them.

Between stages a run honours ROOT/PAUSE (update_node.sh) and ROOT/arms_enabled.txt (comma-separated
arm names, overrides --arms). No stage is started that is not expected to end before the deadline.

k109_rsi_v18_wave (gates version 18): every run and stage shares the pose guides in
ROOT/pose_guides.json. Run k starts from ROOT/seeds/chain_<k mod seeds>.hull.json when its directory
has no seed yet (start_*.sh puts them there). The GPU settings of a host (solver processes per run,
CUDA streams, memory cap per process) come from the environment that start_<host>.sh sets.
A runner that is started again continues every chain where it stopped (stage_driver.py resumes a
stage that was cut off).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = threading.Lock()


def log(obj: dict) -> None:
    with LOCK:
        print(json.dumps({"utc": dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S"), **obj}), flush=True)


def enabled_arms(a) -> list[dict]:
    arms = json.loads((HERE / "arms.json").read_text())["arms"]
    f = a.root / "arms_enabled.txt"
    want = (f.read_text().strip() if f.is_file() else a.arms).split(",")
    return arms if want == [""] else [x for x in arms if x["name"] in want]


def run_chain(a, slot: int, deadline: dt.datetime) -> None:
    """One run: slot k works on arm (k mod arms), replica (k div arms)."""
    while True:
        # Hold here, before the arm is chosen, so a change of arms_enabled.txt made during the pause applies.
        while (a.root / "PAUSE").is_file():
            (a.root / f"PAUSED_{slot}").write_text("")
            time.sleep(5)
        (a.root / f"PAUSED_{slot}").unlink(missing_ok=True)
        arms = enabled_arms(a)
        if not arms:
            time.sleep(30)
            continue
        arm = arms[slot % len(arms)]
        rep = slot // len(arms)
        all_names = [x["name"] for x in json.loads((HERE / "arms.json").read_text())["arms"]]
        root = a.root / (f"arm_{arm['name']}" + (f"_r{rep}" if rep else ""))
        root.mkdir(parents=True, exist_ok=True)
        seed0 = a.root / "seed_for_stage01.hull.json"
        chain_seeds = sorted((HERE / "seeds").glob("chain_*.hull.json"))
        if not (root / "seed_for_stage01.hull.json").exists():
            if chain_seeds:  # chain k starts from seed k mod n
                (root / "seed_for_stage01.hull.json").write_text(chain_seeds[slot % len(chain_seeds)].read_text())
            elif seed0.is_file():
                (root / "seed_for_stage01.hull.json").write_text(seed0.read_text())
        prog = json.loads((root / "progress.json").read_text()) if (root / "progress.json").is_file() else {"stages": []}
        if prog["stages"] and prog["stages"][-1]["rc"] != 0:
            log({"run": root.name, "stop": "last stage failed"})
            return
        need = 1.25 * prog["stages"][-1]["seconds"] if prog["stages"] else a.first_stage_seconds
        left = (deadline - dt.datetime.now(dt.timezone.utc)).total_seconds()
        if left < need:
            log({"run": root.name, "stop": "deadline", "left_s": round(left), "need_s": round(need)})
            return
        extra = a.common_args.split()
        if a.gpus:
            extra += ["--gpu-devices", str(a.gpus[slot % len(a.gpus)])]
        if arm["relax"]:
            extra += ["--relax-gate", ",".join(arm["relax"]), "--relax-by", ",".join(repr(float(v)) for v in arm["relax"].values())]
        (root / "next_stage_args.txt").write_text(" ".join(extra))
        done = len(prog["stages"])
        cmd = [sys.executable, str(HERE / "stage_driver.py"), "--root", str(root), "--repo", str(a.repo), "--python", a.python,
               "--deadline-utc", "2099-01-01T00:00", "--iterations", str(a.iterations), "--population", str(a.population),
               "--workers", str(a.workers), "--seed", str(a.seed + 1000 * all_names.index(arm["name"]) + 100000 * rep),
               "--max-stages", str(done + 1), "--extra-args-file", str(root / "next_stage_args.txt"),
               "--pose-guides", str(a.root / "pose_guides.json")]
        with open(root / "driver.log", "a") as lg:
            rc = subprocess.run(cmd, env=os.environ.copy(), stdout=lg, stderr=subprocess.STDOUT).returncode
        p = json.loads((root / "progress.json").read_text()) if (root / "progress.json").is_file() else {"stages": []}
        last = p["stages"][-1] if p["stages"] else {}
        log({"run": root.name, "stage": last.get("stage"), "rc": rc, "seconds": last.get("seconds"), "hulls": last.get("evaluated"),
             "feasible": last.get("feasible"), "best_so_far": last.get("best_gain_kn_so_far")})
        if rc != 0 or len(p["stages"]) <= done:
            log({"run": root.name, "stop": "driver made no stage"})
            return


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--python", required=True)
    ap.add_argument("--deadline-utc", required=True)
    ap.add_argument("--population", type=int, default=24)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--iterations", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2026112914)
    ap.add_argument("--first-stage-seconds", type=int, default=2400)
    ap.add_argument("--arms", default="", help="comma-separated subset of arm names (default: all)")
    ap.add_argument("--runs", type=int, default=0, help="searches running at once (default: from the core count)")
    ap.add_argument("--cores-per-run", type=float, default=4.5,
                    help="average busy cores of one 24-worker run (measured 3.9 to 5.3 on a 24-thread host "
                         "with three runs, 2026-11-29); sets the default number of runs")
    ap.add_argument("--runs-per-gpu", type=int, default=5,
                    help="cap on runs per GPU: three runs kept a 3090 Ti about 80 %% busy (shared with another "
                         "user of the card) at 2,880 hulls an hour")
    ap.add_argument("--gb-per-run", type=float, default=11.0, help="memory of one run (measured 10.3 GB)")
    ap.add_argument("--slot-offset", type=int, default=0,
                    help="first run slot: a second runner started with --slot-offset N --runs M adds M runs "
                         "to a node where N are already going, without a restart")
    ap.add_argument("--gpus", default="", help="comma-separated CUDA device ids; runs are dealt to them in turn")
    ap.add_argument("--common-args", default="", help="extra `rsi run` options for every run")
    a = ap.parse_args()
    a.gpus = [int(x) for x in a.gpus.split(",") if x.strip() != ""]
    deadline = dt.datetime.strptime(a.deadline_utc, "%Y-%m-%dT%H:%M").replace(tzinfo=dt.timezone.utc)
    a.root.mkdir(parents=True, exist_ok=True)
    if a.runs:
        runs = a.runs
    else:
        runs = round((os.cpu_count() or 1) / a.cores_per_run)
        if a.gpus:
            runs = min(runs, a.runs_per_gpu * len(a.gpus))
        try:
            mem_gb = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
            runs = min(runs, int((mem_gb - 8) / a.gb_per_run))
        except (ValueError, OSError):
            pass
        runs = max(1, runs)
    log({"start": True, "runs": runs, "slot_offset": a.slot_offset, "arms": [x["name"] for x in enabled_arms(a)], "cores": os.cpu_count(), "gpus": a.gpus})
    threads = [threading.Thread(target=run_chain, args=(a, k, deadline), daemon=False) for k in range(a.slot_offset, a.slot_offset + runs)]
    for i, t in enumerate(threads):
        t.start()
        time.sleep(20 if i < len(threads) - 1 else 0)  # stagger the start-up evaluations
    for t in threads:
        t.join()
    log({"done": True})


if __name__ == "__main__":
    main()
