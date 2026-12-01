"""Whether this host can run the Tier 1 wave term on its production grid.

Since gates version 17 the wave term sets each hull free to sink and trim at each of 18 speeds on
the 60-station grid and reads the wave field there: about 125 flow solves a load. On a GPU that is
one to two minutes a load. On the host it is hours (one 60-station solve with its readings took
70 s on numpy, 2026-11-30), so a test that evaluates a hull at the production grid is skipped
where there is no CUDA device with room. A skip is not a pass: run those tests on a GPU.
"""

from __future__ import annotations

import os
import unittest

NEEDED_FREE_BYTES = 7 * 2**30  # the level-pose solve of 18 speeds takes about 5.5 GiB


def wave_gpu_missing() -> str | None:
    """None when the production wave term can run on a GPU here, otherwise the reason."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return "CUDA_VISIBLE_DEVICES is empty"
    try:
        import cupy

        cupy.cuda.Device(0).compute_capability
        free = cupy.cuda.Device(0).mem_info[0]
    except Exception as exc:  # noqa: BLE001 - any import or driver failure means no usable device
        return f"no usable CUDA device: {type(exc).__name__}: {exc}"
    if free < NEEDED_FREE_BYTES:
        return f"the GPU has {free / 2**30:.1f} GiB free; the production wave term needs {NEEDED_FREE_BYTES / 2**30:.0f}"
    return None


def require_wave_gpu() -> None:
    """Skip the calling test (pytest or unittest) unless the production wave term can run on a GPU."""
    why = wave_gpu_missing()
    if why is not None:
        raise unittest.SkipTest(
            f"{why}. This test evaluates a hull at the production wave grid (gates version 17), which takes "
            "hours on the host. A skip is not a pass: run it on a GPU"
        )


def baseline_tier01_metrics(ref, work_dir, **kwargs):
    """Tier 0/1 metrics of the BASELINE hull, for tests whose subject is not the wave solver.

    With a GPU this is ``evaluate_tier0_tier1(ref.hull, work_dir, ref)``: the real evaluation.

    Without one, the hull's whole host stage runs for real (mesh, fairness, hydrostatics,
    stability, friction and the no-credit rule) and the wave term is taken from the stored
    reference, which holds this same hull's readings at every load and speed
    (``ref.panel_wave.baseline_readings``). The speed tables, the gates and everything built on
    them (probes, diagnosis, comparison, promotion) then run on proximal as on a GPU host. What
    this does not check is that a fresh wave solve reproduces the stored reference; that is
    tests/test_rsi_panel_wave_tier1.py::test_panel_wave_reference_and_baseline_self_consistency,
    which needs the GPU. ``wave_backend`` of the result says which was used ("reference").
    """
    from unittest import mock

    import numpy as np

    import rsi.evaluator as ev

    if wave_gpu_missing() is None:
        return ev.evaluate_tier0_tier1(ref.hull, work_dir, ref, **kwargs)
    pw = ref.panel_wave
    assert pw is not None and pw.baseline_readings is not None

    def stored_waves(_v, _f, load_lb, _u, *, detail=None, **_kw):
        lb = int(load_lb)
        if detail is not None:
            detail.update(pw.baseline_readings[lb])
        return np.asarray(pw.baseline_panel_rw_N[lb], dtype=float), {"reference"}

    panel_kwargs = {k: kwargs.pop(k) for k in ("panel_other_loads",) if k in kwargs}
    kwargs.pop("panel_backend", None)
    kwargs.pop("gpu_device", None)
    partial, state = ev.prepare_tier0_tier1_cpu(ref.hull, work_dir, ref, defer_panel_wave=True, **kwargs)
    if state is None:
        return partial
    V, F, rf_by_load = state
    with mock.patch.object(ev, "solve_panel_wave_curve", stored_waves):
        return ev.complete_deferred_panel_wave(
            partial, V, F, rf_by_load, ref, other_loads=panel_kwargs.get("panel_other_loads", "solve")
        )


def stored_curve_at(ref, load_lb, u_arr):
    """The stored reference's running-pose wave drag of the baseline at the speeds ``u_arr`` (m/s).

    For stand-ins of rsi.evaluator.solve_panel_wave_curve in campaign tests: since gates version 18
    the search asks for SEARCH_WAVE_SPEEDS_KN (ten of the reference's eighteen speeds), and the
    baseline itself and every verification for all eighteen.
    """
    import numpy as np

    import rsi.evaluator as ev
    from rsi import panel_solver as ps

    idx = ev._speed_indices(np.asarray(u_arr, dtype=float) / ps.KN)
    return np.asarray(ref.panel_wave.baseline_panel_rw_N[int(load_lb)], dtype=float)[idx]


def fake_pose_guides(monkeypatch):
    """Replace rsi.evaluator.build_pose_guides with guides made without a solve.

    A campaign makes its pose guides from the baseline on the production grid at its first guided
    evaluation (gates version 18); a test whose wave term is a stand-in has no use for that solve.
    Returns the list of the load sets the guides were asked for.
    """
    import rsi.evaluator as ev
    from rsi import panel_batch as pb
    from rsi import panel_solver as ps

    asked = []

    def build(baseline, work_dir, loads, speeds_kn, **_kw):
        asked.append(tuple(loads))
        by_load = {int(lb): tuple(pb.PoseGuide(float(kn) * ps.KN, 0.004, 0.001) for kn in speeds_kn) for lb in loads}
        return ev.PoseGuides(key=ev.pose_guide_key(baseline, loads, speeds_kn), by_load=by_load, backend="fake")

    monkeypatch.setattr(ev, "build_pose_guides", build)
    return asked
