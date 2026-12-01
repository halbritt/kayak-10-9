#!/usr/bin/env python3
"""Write rsi/panel_wave_reference.json: the baseline hull under the Tier 1 wave term.

The wave term (rsi.baseline PANEL_WAVE_*, gates version 17): one Dawson solve on the 60-station
grid in single precision with the lateral low-pass term on, read from its wave field, with the
hull at its own free sinkage and trim at each speed. The file holds the settings, the baseline's
wave resistance at every load and speed (the running-pose value the objective uses, and beside it
the three wave-field readings, the level-pose value and the hull-pressure value), the baseline's
speed tables, and Michell's values for comparison. It leaves ``data/kayak-10-9-specs.json``
untouched.

The baseline is evaluated once, as every candidate is (rsi.evaluator), so a fresh evaluation of
the baseline reproduces this file. It needs data/rsi-friction-reference.json
(scripts/build_rsi_friction_reference.py) and a GPU: on the host one load takes hours.

Usage:
    python scripts/build_rsi_panel_wave_reference.py [--backend auto|cupy|numpy]
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rsi.baseline import (  # noqa: E402
    PANEL_WAVE_REFERENCE_FILE,
    PANEL_WAVE_REFERENCE_VERSION,
    PanelWaveReference,
    load_baseline_reference,
    panel_config_defaults,
    panel_solver_sha256,
)
from rsi.evaluator import (  # noqa: E402
    KG_M,
    LB_TO_KG,
    PANEL_WAVE_GRID_FAMILY,
    PANEL_WAVE_LINEARISATION,
    PANEL_WAVE_PRECISION,
    RESISTANCE_SPEEDS_KN,
    RHO_SEAWATER,
    SPEED_LOADS_LB,
    _ensure_cad_on_path,
    _michell_fast_curve,
    complete_deferred_panel_wave,
    prepare_tier0_tier1_cpu,
)
from rsi.panel_solver import KN  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="auto", choices=("auto", "cupy", "numpy"))
    args = ap.parse_args()

    uncal = load_baseline_reference(ROOT, with_panel_wave_reference=False)
    u_arr = RESISTANCE_SPEEDS_KN * KN
    # The settings alone: the evaluator reads nothing else of the reference while it evaluates.
    settings = PanelWaveReference(
        version=PANEL_WAVE_REFERENCE_VERSION,
        grid_family=PANEL_WAVE_GRID_FAMILY,
        precision=PANEL_WAVE_PRECISION,
        linearisation=PANEL_WAVE_LINEARISATION,
        speeds_kn=tuple(float(v) for v in RESISTANCE_SPEEDS_KN),
        baseline_panel_rw_N={},
        baseline_michell_rw_N={},
        michell_kn_225=dict(uncal.kn_225),
        michell_kn_225_exact=dict(uncal.kn_225_exact or uncal.kn_225),
    )
    base = replace(uncal, panel_wave=settings)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        partial, state = prepare_tier0_tier1_cpu(uncal.hull, Path(tmp), base, defer_panel_wave=True)
        assert state is not None and partial.michell_rw_225_N is not None, partial.error
        V, F, rf_by_load = state
        _ensure_cad_on_path()
        from hydro import G, float_at, half_breadth_grid  # noqa: E402

        cg = np.array([0.0, 0.0, float(V[:, 2].min()) + KG_M])
        mic_by_load: dict[str, list[float]] = {}
        for lb in SPEED_LOADS_LB:
            r_up = float_at(V, F, lb * LB_TO_KG, RHO_SEAWATER, cg, free_trim=False)
            xs, zs, Y = half_breadth_grid(r_up["tris"], 401, 81)
            mic_by_load[str(lb)] = [float(x) for x in _michell_fast_curve(xs, zs, Y, u_arr, RHO_SEAWATER, g=G, ntheta=4000)]
        full = complete_deferred_panel_wave(partial, V, F, rf_by_load, base, panel_backend=args.backend)

    assert full.valid, full.error
    assert full.kn_225 and full.kn_225_exact and full.kn_265 and full.kn_265_exact and full.kn_230 and full.kn_230_exact
    readings = full.panel_wave_readings
    assert readings is not None and sorted(readings) == sorted(SPEED_LOADS_LB)
    for lb, rec in readings.items():
        # The reference carries every speed: a baseline speed that is not measured is an error here.
        assert all(rec["running"]["pose_converged"]), f"{lb} lb: running pose not settled at some speed"
        # ... and is the full, unguided wave term (gates version 18).
        assert not rec["guided"] and not rec["reuse_lu"], f"{lb} lb: the reference must be unguided"
    from rsi.loop import _panel_solver_sha  # noqa: E402

    payload = {
        "version": PANEL_WAVE_REFERENCE_VERSION,
        "design_hash": uncal.design_hash,
        "panel_solver_git_sha": _panel_solver_sha(ROOT),
        "panel_solver_sha256": panel_solver_sha256(),
        # Since gates version 18 the running pose goes through rsi/panel_batch.py (recorded, not
        # checked on load: without options it gives the bits of the solver's per-speed calls).
        "panel_batch_sha256": hashlib.sha256((ROOT / "rsi" / "panel_batch.py").read_bytes()).hexdigest(),
        "panel_config_defaults": panel_config_defaults(),
        "mesh_resolution": [441, 129],
        "grid_name": settings.grid_name,
        "grid_family": [list(g) for g in settings.grid_family],
        "precision": settings.precision,
        "linearisation": settings.linearisation,
        "lowpass": settings.lowpass,
        "reading": settings.reading,
        "pose": settings.pose,
        "pose_max_iterations": settings.pose_max_iterations,
        # The most flow solves the baseline's pose needed at any speed, per load: how close the
        # baseline itself comes to pose_max_iterations. A change of this shows in a rebuild.
        "baseline_pose_iterations_max": {
            str(lb): int(max(readings[lb]["running"]["pose_iterations"])) for lb in sorted(readings)
        },
        "quadrature": None,
        "backends_used": sorted(str(full.wave_backend).split("+")),
        "speeds_kn": [float(v) for v in RESISTANCE_SPEEDS_KN],
        # What the objective uses: wave field, running pose.
        "baseline_panel_rw_N": {str(lb): list(readings[lb]["running"]["value_N"]) for lb in sorted(readings)},
        # Reported beside it: the same reading at level pose, and every reading of both poses.
        "baseline_level_rw_N": {str(lb): list(readings[lb]["level"]["value_N"]) for lb in sorted(readings)},
        "baseline_readings": {str(lb): readings[lb] for lb in sorted(readings)},
        "baseline_michell_rw_N": mic_by_load,
        "michell_kn_225": {str(k): v for k, v in sorted(uncal.kn_225.items())},
        "michell_kn_225_exact": {str(k): v for k, v in sorted((uncal.kn_225_exact or uncal.kn_225).items())},
        "baseline_kn_225": {str(k): v for k, v in sorted(full.kn_225.items())},
        "baseline_kn_225_exact": {str(k): v for k, v in sorted(full.kn_225_exact.items())},
        "baseline_kn_265": {str(k): v for k, v in sorted(full.kn_265.items())},
        "baseline_kn_265_exact": {str(k): v for k, v in sorted(full.kn_265_exact.items())},
        "baseline_kn_230": {str(k): v for k, v in sorted(full.kn_230.items())},
        "baseline_kn_230_exact": {str(k): v for k, v in sorted(full.kn_230_exact.items())},
    }
    out_path = ROOT / "rsi" / PANEL_WAVE_REFERENCE_FILE
    out_path.write_text(json.dumps(payload, indent=1) + "\n")
    print("WROTE", out_path, "backends=", payload["backends_used"], f"in {time.monotonic() - t0:.0f} s")
    print("  stage seconds:", full.stage_seconds)
    print("  225 lb wave-field running-pose kn:", full.kn_225_exact)
    print("  225 lb michell kn:", uncal.kn_225_exact)
    run = readings[225]["running"]
    print("  225 lb pose iterations per speed:", run["pose_iterations"])


if __name__ == "__main__":
    main()
