"""Measure campaign hulls/hour over one fixed wall-clock window in a node's RSI ledgers.

Run against one node directory containing arm_*/stage*/ledger.jsonl. The count covers
evaluated proposals, including early CPU gate rejections, and excludes iteration-zero
baseline/seed setup and duplicate skips. Each evaluated row belongs to exactly one
half-open UTC window. Use the same window length in both arms of a comparison.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path


def utc_time(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.utcoffset() is None:
        raise ValueError(f"timestamp requires an explicit UTC offset: {value}")
    return parsed.astimezone(timezone.utc)


def measure(root, end, minutes):
    start = end - timedelta(minutes=minutes)
    paths = sorted(root.glob("arm_*/stage*/ledger.jsonl"))
    if not paths:
        raise ValueError(f"found no arm_*/stage*/ledger.jsonl under {root}")
    sources = {}
    revisions = Counter()
    outcomes = Counter()
    excluded = Counter()
    panel_loads = Counter()
    ids = set()
    selected = hashlib.sha256()
    for path in paths:
        source = str(path.relative_to(root))
        count = 0
        with path.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                if not line.endswith(b"\n"):
                    raise ValueError(f"incomplete ledger line at {source}:{number}; retry")
                row = json.loads(line)
                stamp = utc_time(row["timestamp_utc"])
                if not start <= stamp < end:
                    continue
                if row["iteration"] < 1 or row["status"] != "evaluated":
                    excluded["iteration_zero" if row["iteration"] < 1 else row["status"]] += 1
                    continue
                key = (source, row["candidate_id"])
                if key in ids:
                    raise ValueError(f"duplicate evaluated candidate {key}")
                ids.add(key)
                count += 1
                selected.update(source.encode() + b"\0" + line)
                prov = row["provenance"]
                revisions[(prov["kayak_10_9_sha"], prov["panel_solver_sha256"],
                           prov.get("kayak_10_9_dirty"), prov["gates_version"])] += 1
                metrics = row["metrics"]
                stage = row["rejected_stage"]
                outcomes[stage or ("completed" if metrics["valid"] else "invalid")] += 1
                if metrics.get("wave_backend"):
                    loads = [str(lb) for lb in (225, 230, 265) if metrics.get(f"kn_{lb}_exact")]
                    panel_loads[f"{metrics['wave_backend']}/" + ",".join(loads)] += 1
        if count:
            sources[source] = count
    return {
        "node_dir": str(root), "start_inclusive": start.isoformat(), "end_exclusive": end.isoformat(),
        "window_minutes": minutes, "evaluated": len(ids),
        "hulls_per_hour": len(ids) * 60.0 / minutes, "rejected_or_completed": dict(outcomes),
        "panel_tables_by_backend_and_load_lb": dict(panel_loads), "excluded": dict(excluded),
        "by_revision": [
            {"repo_sha": repo, "solver_sha256": solver, "repo_dirty": dirty,
             "gates_version": gates, "evaluated": n}
            for (repo, solver, dirty, gates), n in revisions.items()
        ],
        "by_stage_ledger": sources, "evaluated_rows_sha256": selected.hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node_dir", type=Path)
    parser.add_argument("--end", type=utc_time, required=True,
                        help="exclusive end, e.g. 2026-11-30T04:00:00Z")
    parser.add_argument("--minutes", type=int, default=10)
    args = parser.parse_args()
    if args.minutes < 1 or args.end > datetime.now(timezone.utc):
        parser.error("select a positive window ending in the past")
    print(json.dumps(measure(args.node_dir, args.end, args.minutes), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
