#!/usr/bin/env python3
"""Seed chains of a results directory that have stopped writing hulls.

    stalled_chains.py DIR [SECONDS]     (default 1200)

Prints one line per chain whose newest ledger file is older than SECONDS, and exits 1 when there
is one; exits 0 when every chain has written a hull within that time. Use it while the runner is
up: a chain between stages is quiet for about three minutes, and a wave solve that went to the
host instead of the GPU was quiet for fifty (2026-12-01). The age is read from the files' times,
so the node's clock and this host's must agree to well within SECONDS.
"""
import glob
import os
import sys
import time


def stalled(root: str, seconds: float, now: float | None = None) -> list[tuple[str, float]]:
    """(chain, seconds since its last hull) for every chain quiet for longer than `seconds`."""
    now = time.time() if now is None else now
    out = []
    for chain in sorted(glob.glob(os.path.join(root, "arm_*"))):
        ledgers = glob.glob(os.path.join(chain, "stage*", "ledger.jsonl"))
        if not ledgers:
            continue  # not started: nothing to be quiet about yet
        age = now - max(os.path.getmtime(f) for f in ledgers)
        if age > seconds:
            out.append((os.path.basename(chain), age))
    return out


if __name__ == "__main__":
    found = stalled(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1200.0)
    for chain, age in found:
        print(f"{chain}: no hull written for {age / 60:.0f} min")
    sys.exit(1 if found else 0)
