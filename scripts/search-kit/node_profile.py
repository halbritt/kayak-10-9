#!/usr/bin/env python3
"""Search settings for a node, derived from the node's own hardware (start.sh profile `rented`).

A rented node is whatever could be had that day: one card or several, 48 or 96 GB, 24 or 96
threads. This module reads the node (threads, memory, free memory of every GPU) and gives the
settings start.sh needs, with the measurement behind each rule. Nothing here is a limit of the
search: the settings change how fast hulls are evaluated, not which hulls pass.

    node_profile.py                 print the settings as JSON
    node_profile.py --shell         print them as shell assignments for start.sh
    node_profile.py --runs N        the same for N seed chains (start.sh RUNS_OVERRIDE)
    node_profile.py --tune RUNS LOAD GPU_BUSY_PCT
                                    after a test: the number of chains the measured load and GPU
                                    use have room for

Rules, and what they rest on (2026-12-01, gates version 18):

- One seed chain ("run") is one `rsi run` with its evaluation workers and its own solver
  processes on one GPU.
- 12 threads per run to start with: the evaluation work of a run keeps about 3 threads busy on
  average (2.7 to 5.3 measured on three hosts) and every solver process one more. It is a
  starting point: `--tune` reads a test and says how many runs fit.
- A run with 10 threads or more gets one evaluation worker per hull of an iteration (24): the
  workers wait most of the time, so more of them than threads does no harm. A run with fewer
  threads gets one worker per thread, less one.
- At most 4 runs per GPU to start with.
- Up to 4 solver processes per run, as many as the card's memory and the run's threads allow.
  A wave solve takes about 6 s and spends most of it on one host thread, and an iteration sends
  5 to 8 of its 24 hulls to it; with one solver process those solves wait in line and were about
  three quarters of an iteration's time (two 96 GB cards, 81 threads, 2026-12-01).
- The run's own process holds GPU memory too: it solves the baseline and the seed hull at every
  stage start, and with one solver process on the first card it does every solve. It is counted
  like a solver process (5.7 GiB measured at a 5 GiB cap).
- A solver process is capped at 8 GiB of GPU memory, or at 5 GiB (the least that held grid wf60
  with two solves in flight) when that lets a run have more solver processes. It holds about
  0.5 GiB beside its cap (8.0 to 8.3 GiB measured at 8), and 2 GiB of the card are left free.
- A run needs about 7 GiB of main memory (10.3 GiB measured for 24 workers).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

THREADS_PER_RUN = 12
START_RUNS_PER_GPU = 4
CAP_GIB_ROOMY = 8
CAP_GIB_TIGHT = 5
GPU_GIB_BESIDE_CAP = 0.5
GPU_HEADROOM_GIB = 2
MAX_SOLVER_PROCS = 4
THREADS_OF_A_RUNS_WORKERS = 3
FULL_WORKERS_FROM_THREADS = 10
POPULATION = 24
RAM_GIB_PER_RUN = 7
RAM_GIB_SYSTEM = 8
MIN_WORKERS = 4
# --tune fills the node to these levels and no further.
TARGET_LOAD_FRACTION = 0.85
TARGET_GPU_BUSY = 0.85


class NoFit(ValueError):
    """The node cannot run even one chain."""


def _runs_on_fullest_gpu(runs: int, gpus: int) -> int:
    return -(-runs // gpus)  # runs are dealt to the cards in turn


def solver_procs_on_card(free_mib: int, cap_gib: int) -> int:
    """Processes with a capped memory pool that one card holds."""
    return max(0, int((free_mib / 1024 - GPU_HEADROOM_GIB) // (cap_gib + GPU_GIB_BESIDE_CAP)))


def gpu_procs_of_a_run(solver_procs: int, n_gpu: int) -> int:
    """Processes of one run that hold GPU memory: its solver processes and the run's own process.
    With one solver process on a one-card node the run's own process is the solver (rsi.loop)."""
    return 1 if solver_procs == 1 and n_gpu == 1 else solver_procs + 1


def memory_limit_runs(ram_gib: float, gpu_free_mib: list[int]) -> int:
    """Most chains the node's memory holds, at the tight solver cap and one solver process each."""
    each = gpu_procs_of_a_run(1, len(gpu_free_mib))
    per_gpu = min(solver_procs_on_card(free, CAP_GIB_TIGHT) // each for free in gpu_free_mib)
    by_ram = int((ram_gib - RAM_GIB_SYSTEM) // RAM_GIB_PER_RUN)
    return max(0, min(per_gpu * len(gpu_free_mib), by_ram))


def derive(threads: int, ram_gib: float, gpu_free_mib: list[int], runs: int | None = None) -> dict:
    """Settings for a node with `threads` hardware threads, `ram_gib` of memory and one entry of
    free memory (MiB) per GPU. `runs` forces the number of chains (it must still fit the memory)."""
    if not gpu_free_mib:
        raise NoFit("no GPU: the gates-18 search needs one (the wave solve on the host takes hours)")
    n_gpu = len(gpu_free_mib)
    limit = memory_limit_runs(ram_gib, gpu_free_mib)
    if limit < 1:
        raise NoFit(f"not enough memory for one chain: GPUs free {gpu_free_mib} MiB, main memory {ram_gib:.0f} GiB")
    why = []
    if runs is None:
        by_cpu = max(1, threads // THREADS_PER_RUN)
        by_gpu = START_RUNS_PER_GPU * n_gpu
        runs = min(by_cpu, by_gpu, limit)
        why.append(f"start: {by_cpu} by threads ({threads} / {THREADS_PER_RUN}), {by_gpu} by GPU count, {limit} by memory")
    else:
        if runs < 1:
            raise NoFit("runs must be at least 1")
        if runs > limit:
            raise NoFit(f"{runs} chains asked, memory holds {limit}")
        why.append(f"{runs} chains asked for; memory holds {limit}")
    on_gpu = _runs_on_fullest_gpu(runs, n_gpu)
    threads_per_run = threads // runs
    by_threads = max(1, threads_per_run - THREADS_OF_A_RUNS_WORKERS)
    procs, cap = 0, CAP_GIB_ROOMY
    for c in (CAP_GIB_ROOMY, CAP_GIB_TIGHT):  # the roomy cap unless the tight one allows more processes
        held = solver_procs_on_card(min(gpu_free_mib), c) // on_gpu  # processes one run may hold on its card
        fit = [p for p in range(1, min(MAX_SOLVER_PROCS, by_threads) + 1) if gpu_procs_of_a_run(p, n_gpu) <= held]
        if fit and fit[-1] > procs:
            procs, cap = fit[-1], c
    if threads_per_run >= FULL_WORKERS_FROM_THREADS:
        workers = POPULATION
    else:
        workers = max(MIN_WORKERS, threads_per_run - 1)
    why.append(f"{procs} solver processes a run: {by_threads} by threads, "
               f"{solver_procs_on_card(min(gpu_free_mib), cap) // on_gpu} processes a run by GPU memory at {cap} GiB "
               f"(the run's own process is one of them), at most {MAX_SOLVER_PROCS}")
    return {
        "runs": runs,
        "workers": workers,
        "population": POPULATION,
        "solver_procs_per_run": procs,
        "gpus": ",".join(str(i) for i in range(n_gpu)),
        "cap_gib": cap,
        "need_gib": -int(-(on_gpu * gpu_procs_of_a_run(procs, n_gpu) * (cap + GPU_GIB_BESIDE_CAP)) // 1) + GPU_HEADROOM_GIB,
        "memory_limit_runs": limit,
        "node": {"threads": threads, "ram_gib": round(ram_gib, 1), "gpu_free_mib": gpu_free_mib},
        "why": "; ".join(why),
    }


def tune(runs: int, load_average: float, gpu_busy_pct: float, threads: int, ram_gib: float,
         gpu_free_mib_idle: list[int]) -> dict:
    """Chains the node has room for, from a test with `runs` chains: its load average and the mean
    busy share of the GPUs. Assumes both grow in proportion to the number of chains, which holds
    until one of them is full; so test again after a change. Never more than the memory holds."""
    if runs < 1 or load_average <= 0 or gpu_busy_pct <= 0:
        raise ValueError("need a test with at least one chain, a load average and a GPU busy share above zero")
    by_cpu = int(TARGET_LOAD_FRACTION * threads / (load_average / runs))
    by_gpu = int(TARGET_GPU_BUSY * 100.0 / (gpu_busy_pct / runs))
    limit = memory_limit_runs(ram_gib, gpu_free_mib_idle)
    fit = max(1, min(by_cpu, by_gpu, limit))
    bound = min((by_cpu, "CPU"), (by_gpu, "GPU"), (limit, "memory"))[1]
    return {"runs_now": runs, "runs_fit": fit, "by_cpu": by_cpu, "by_gpu": by_gpu, "by_memory": limit, "bound_by": bound}


def container_limits(cpu_max: str | None, memory_max: str | None) -> tuple[float | None, float | None]:
    """Threads and GiB a container may use, from the text of the cgroup files cpu.max
    ("QUOTA PERIOD" or "max PERIOD") and memory.max (bytes or "max"). None where there is no limit.
    A container node shows the whole machine's threads and memory to the usual calls."""
    cpus = mem = None
    try:
        quota, period = (cpu_max or "").split()
        if quota != "max":
            cpus = int(quota) / int(period)
    except ValueError:
        pass
    try:
        if memory_max and memory_max.strip() != "max":
            mem = int(memory_max) / 2**30
    except ValueError:
        pass
    return cpus, mem


def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def read_node() -> tuple[int, float, list[int]]:
    threads = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    ram_gib = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
    cpus, mem = container_limits(_read("/sys/fs/cgroup/cpu.max"), _read("/sys/fs/cgroup/memory.max"))
    if cpus is not None:
        threads = max(1, min(threads, int(cpus)))
    if mem is not None:
        ram_gib = min(ram_gib, mem)
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        free = [int(x) for x in out.split()]
    except (OSError, subprocess.CalledProcessError, ValueError):
        free = []
    return threads, ram_gib, free


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shell", action="store_true", help="print shell assignments for start.sh")
    ap.add_argument("--runs", type=int, default=None, help="force the number of chains")
    ap.add_argument("--tune", nargs=3, metavar=("RUNS", "LOAD", "GPU_BUSY_PCT"), help="read a test; see the module text")
    a = ap.parse_args()
    threads, ram_gib, free = read_node()
    try:
        if a.tune:
            print(json.dumps(tune(int(a.tune[0]), float(a.tune[1]), float(a.tune[2]), threads, ram_gib, free)))
            return
        s = derive(threads, ram_gib, free, a.runs)
    except NoFit as e:
        print(f"node_profile: {e}", file=sys.stderr)
        sys.exit(1)
    if a.shell:
        print(f"RUNS={s['runs']}; WORKERS={s['workers']}; POP={s['population']}; PROCS={s['solver_procs_per_run']}; "
              f"GPUS={s['gpus']}; CAP_GIB={s['cap_gib']}; NEED_GIB={s['need_gib']}; PIN=\"\"")
    else:
        print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
