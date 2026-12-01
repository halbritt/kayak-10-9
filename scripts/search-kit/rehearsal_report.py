#!/usr/bin/env python3
"""Summarise a run directory of this kit (the rehearsal, or a node's pulled results).

usage: rehearsal_report.py DIR
Per chain and stage: hulls evaluated, hulls that reached the wave solve, hulls that passed every
gate, best gain, whether the stage was resumed; ledger checks after a resume (no candidate twice,
iterations without a gap); hulls per hour over the time the runner was up; GPU busy from gpu.csv.
"""
import collections
import datetime as dt
import glob
import json
import os
import sys

root = sys.argv[1]


def t(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


tot = collections.Counter()
stamps = []
for arm in sorted(glob.glob(os.path.join(root, "arm_*"))):
    prog = json.load(open(os.path.join(arm, "progress.json"))) if os.path.isfile(os.path.join(arm, "progress.json")) else {"stages": []}
    done = {s["stage"]: s for s in prog["stages"]}
    for led in sorted(glob.glob(os.path.join(arm, "stage*/ledger.jsonl"))):
        stage = int(led.split("/stage")[-1].split("/")[0])
        rows = [json.loads(x) for x in open(led) if x.strip()]
        cand = [r for r in rows if r.get("iteration", 0) >= 1 and r.get("status") == "evaluated"]
        ids = [r["candidate_id"] for r in rows]
        dup = [i for i, c in collections.Counter(ids).items() if c > 1]
        iters = sorted({r["iteration"] for r in cand})
        gap = [i for i in range(1, max(iters) + 1) if i not in iters] if iters else []
        wave = [r for r in cand if ((r.get("metrics") or {}).get("stage_seconds") or {}).get("panel_solve", 0) > 0]
        passed = [r for r in cand if (r.get("gate_report") or {}).get("passed")]
        guided = [r for r in wave if all(v.get("guided") for v in ((r.get("metrics") or {}).get("panel_wave_readings") or {}).values())]
        best = max((r["gate_report"]["objectives"]["speed_gain_kn"] for r in passed), default=None)
        base = next((r for r in rows if r["candidate_id"] == "baseline"), None)
        base_gain = base["gate_report"]["objectives"].get("speed_gain_kn") if base else None
        stamps += [t(r["timestamp_utc"]) for r in rows if r.get("timestamp_utc")]
        s = done.get(stage, {})
        print(f"{os.path.basename(arm)} stage{stage:02d}: {len(cand)} hulls, {len(wave)} reached the wave solve "
              f"({len(guided)} guided), {len(passed)} passed, best {best if best is None else f'{best:+.5f}'} kn, "
              f"baseline gain {base_gain}, iterations {iters[-1] if iters else 0}, "
              f"{'finished' if s else 'NOT FINISHED'}{', resumed' if s.get('resumed') else ''}"
              f"{', DUPLICATE ids ' + str(dup) if dup else ''}{', iteration gap ' + str(gap) if gap else ''}")
        tot.update(hulls=len(cand), wave=len(wave), passed=len(passed))
launches = [json.loads(x) for x in open(os.path.join(root, "launches.jsonl"))] if os.path.isfile(os.path.join(root, "launches.jsonl")) else []
print(f"total: {tot['hulls']} hulls, {tot['wave']} reached the wave solve, {tot['passed']} passed every gate "
      f"({100.0 * tot['passed'] / max(1, tot['hulls']):.1f} %)")
if stamps:
    span = (max(stamps) - min(stamps)).total_seconds()
    print(f"ledger span {span / 60:.1f} min (first to last row, including the stop): "
          f"{3600 * tot['hulls'] / span:.0f} hulls/h, {3600 * tot['wave'] / span:.0f} wave solves/h")
gpu = os.path.join(root, "gpu.csv")  # written by the first form of rehearse.sh
if os.path.isfile(gpu):
    vals = []
    for line in open(gpu):
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 3 and p[1].endswith("%"):
            vals.append((float(p[1].rstrip(" %")), float(p[2].split()[0])))
    if vals:
        print(f"GPU (whole card, every user of it): busy {sum(v for v, _ in vals) / len(vals):.0f} % mean over "
              f"{len(vals)} samples, memory peak {max(m for _, m in vals):.0f} MiB")


def steady_samples(root, warm_up_s=180):
    """Samples of samples.csv taken while the search was up and past its start-up: from warm_up_s
    after a `start` or `restart` mark to the next `kill` or `stop` mark. Each: (load, [busy %], [MiB])."""
    marks = [x.split() for x in open(os.path.join(root, "marks.txt"))] if os.path.isfile(os.path.join(root, "marks.txt")) else []
    windows, begin = [], None
    for name, epoch, *_ in marks:
        if name in ("start", "restart"):
            begin = int(epoch) + warm_up_s
        elif name in ("kill", "stop") and begin is not None:
            windows.append((begin, int(epoch)))
            begin = None
    out = []
    for line in open(os.path.join(root, "samples.csv")):
        p = line.strip().split(",")
        if len(p) != 3 or not p[2]:
            continue
        try:
            when, load = int(p[0]), float(p[1])
            cards = [tuple(float(v) for v in c.split(",")) for c in p[2].split(";")]
        except ValueError:
            continue
        if any(a <= when <= b for a, b in windows):
            out.append((load, [c[0] for c in cards], [c[1] for c in cards]))
    return out


if os.path.isfile(os.path.join(root, "samples.csv")):
    ss = steady_samples(root)
    if ss:
        load = sum(s[0] for s in ss) / len(ss)
        n_gpu = len(ss[0][1])
        busy = [sum(s[1][i] for s in ss) / len(ss) for i in range(n_gpu)]
        peak = [max(s[2][i] for s in ss) for i in range(n_gpu)]
        print(f"while searching ({len(ss)} samples, start-up left out): load average {load:.1f} of {os.cpu_count()} threads; "
              f"GPU busy {', '.join(f'{b:.0f} %' for b in busy)}; GPU memory peak {', '.join(f'{m:.0f} MiB' for m in peak)}")
        runs = launches[-1]["runs"] if launches else None
        if runs:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import node_profile
            threads, ram_gib, free = node_profile.read_node()
            if free:  # read on the node itself, after the stop, so the cards are idle
                try:
                    t = node_profile.tune(runs, load, sum(busy) / n_gpu, threads, ram_gib, free)
                    print(f"room for chains: {t['runs_fit']} (now {runs}; CPU {t['by_cpu']}, GPU {t['by_gpu']}, memory {t['by_memory']}; "
                          f"bound by {t['bound_by']}). To use it: RUNS_OVERRIDE={t['runs_fit']} with start.sh, then test again.")
                except ValueError as e:
                    print(f"room for chains: not computed ({e})")
    else:
        print("samples.csv has no sample from a time the search was up (see marks.txt)")
