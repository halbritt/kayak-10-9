"""Unit tests for Item G: cheap-first early stop, optional Michell, skipped Tier-0 hydro/GZ, and stage timings."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from rsi.baseline import load_baseline_reference
from rsi.diagnose import diagnose_candidate
from rsi.evaluator import (
    STAGE_KEYS,
    CandidateMetrics,
    LoadEvalMetrics,
    prepare_tier0_tier1_cpu,
)
from rsi.gates import GATES_VERSION, evaluate_gates
from rsi.genome import DesignSpace, hull_to_vector, vector_to_hull
from rsi.loop import CampaignConfig, _metrics_from_dict, _violation_deficit, run_campaign
from rsi.promote import _compute_deltas, build_hydro_3load_payload

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_early_stop_geometric_gates_matches_full_and_skips_downstream(tmp_path: Path) -> None:
    ref = load_baseline_reference(REPO_ROOT, with_panel_wave_reference=False)
    space = DesignSpace.default()
    vec = hull_to_vector(ref.hull, space)
    idx = space.index_by_name()
    # Aggressive forward fullness fails the mesh-only geometric gates.
    vec[idx["wl_a1"]] = space.params[idx["wl_a1"]].upper
    vec[idx["wl_a2"]] = space.params[idx["wl_a2"]].upper
    bad_hull = vector_to_hull(vec, ref.hull, space, clamp=True)

    full_m, _ = prepare_tier0_tier1_cpu(
        bad_hull,
        tmp_path / "full",
        ref,
        skip_resistance=True,
        fast_tier0=False,
        stop_early=False,
        skip_tier0_hydro_gz=True,
    )
    early_m, state = prepare_tier0_tier1_cpu(
        bad_hull,
        tmp_path / "early",
        ref,
        skip_resistance=True,
        fast_tier0=True,
        stop_early=True,
        include_michell=False,
        skip_tier0_hydro_gz=True,
    )

    assert state is None
    assert early_m.valid is True
    assert early_m.rejected_stage == "geometric_gates"
    assert early_m.loads is None
    assert early_m.kn_225 is None
    assert early_m.stage_seconds is not None
    assert set(early_m.stage_seconds) == set(STAGE_KEYS)
    assert early_m.stage_seconds["hydrostatics"] == 0.0
    assert early_m.stage_seconds["gz"] == 0.0
    assert early_m.stage_seconds["friction"] == 0.0

    full_rep = evaluate_gates(full_m, ref)
    early_rep = evaluate_gates(early_m, ref)
    assert full_rep.passed is False
    assert early_rep.passed is False

    early_viol_gates = [v.gate for v in early_rep.violations]
    assert "load_225_present" not in early_viol_gates
    assert "kn_225_missing" not in early_viol_gates
    assert any(g in early_viol_gates for g in ("entry_hollow_depth_mm", "entry_pinch_deg", "kayakgen_waterline_hollow"))
    for gate_name in early_viol_gates:
        assert early_rep.margins[gate_name] == pytest.approx(full_rep.margins[gate_name], abs=1e-12)

    diag = diagnose_candidate(early_m, early_rep, vector=vec, space=space)
    assert diag.feasible is False
    assert len(diag.primary_groups) >= 1
    assert _violation_deficit(early_rep) > 0.25

    roundtrip = _metrics_from_dict(early_m.to_dict())
    assert roundtrip.rejected_stage == "geometric_gates"
    assert roundtrip.stage_seconds == early_m.stage_seconds


def test_gates_stage_aware_hydrostatics_and_gz_roundtrip(tmp_path: Path) -> None:
    del tmp_path
    ref = load_baseline_reference(REPO_ROOT, with_panel_wave_reference=False)
    base225 = ref.loads[225]
    l_225_no_gz = LoadEvalMetrics(
        load_lb=225,
        t_cm=8.8,
        draft_mm=88.0,
        bwl_cm=48.0,
        wet_m2=2.3,
        gm_cm=base225.gm_cm - 0.50,  # fail gm_225_cm cleanly
        gz_mm=None,
        lcg_m=float(base225.lcg_m),
    )
    m_hydro = CandidateMetrics(
        valid=True,
        error=None,
        design_hash=ref.design_hash,
        hull_json_path="h.json",
        mesh_resolution=(441, 129),
        elapsed_s=2.1,
        skip_resistance=False,
        is_watertight=True,
        is_volume=True,
        n_faces=100,
        z_min_m=0.0,
        l_oa_m=5.47,
        usca_4in_pct=9.1,
        usca_4in_pct_exact=9.1,
        l4_m=5.445,
        foot_clear_height_m=0.30,
        foot_clear_width_m=0.32,
        waterline_hollow_max_deg=0.01,
        has_surface_fairing=True,
        fwd_wl_max_turn_deg=ref.fairness.fwd_wl_turn_max_deg - 0.1,
        entry_zone_max_turn_deg=0.0,
        entry_hollow_depth_mm=0.13,
        entry_pinch_max_deg=0.15,
        buttock_0075_peak_deg=0.0,
        forebody_max_keel_groove_mm=0.0,
        forebody_min_k=ref.fairness.forebody_k_min_per_m + 0.1,
        forebody_max_abs_dk_ds=5.0,
        transition_dB_per_20cm=(1.0, 1.0),
        catch_widths_mm=tuple((ref.floors.catch_widths_mm or ())),
        loads={225: l_225_no_gz},
        rejected_stage="hydrostatics",
        stage_seconds={"mesh": 1.0, "geometric_gates": 0.5, "hydrostatics": 0.6, "gz": 0.0, "friction": 0.0, "panel_solve": 0.0, "total": 2.1},
    )
    rep_h = evaluate_gates(m_hydro, ref)
    assert rep_h.passed is False
    assert [v.gate for v in rep_h.violations] == ["gm_225_cm"]
    rt = _metrics_from_dict(m_hydro.to_dict())
    assert rt.loads is not None and rt.loads[225].gz_mm is None
    assert _compute_deltas(rt, ref, None, None)["loads"]["225"]["gz_mm"] is None
    assert build_hydro_3load_payload(rt)["load_225"]["gz_mm"] == []

    # Now fail only gz_225_10_mm at stage "gz"
    l_225_bad_gz = replace(
        l_225_no_gz,
        gm_cm=float(base225.gm_cm),
        gz_mm=(base225.gz_mm[0] - 0.5, base225.gz_mm[1], base225.gz_mm[2]),
    )
    m_gz = replace(m_hydro, loads={225: l_225_bad_gz}, rejected_stage="gz")
    rep_g = evaluate_gates(m_gz, ref)
    assert rep_g.passed is False
    assert [v.gate for v in rep_g.violations] == ["gz_225_10_mm"]
    assert "kn_225_missing" not in {v.gate for v in rep_g.violations}


def test_campaign_skips_michell_tier0_hydro_gz_and_records_stage_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rsi.evaluator as ev_mod

    ref = load_baseline_reference(REPO_ROOT)
    assert GATES_VERSION == "18"
    assert ref.panel_wave is not None

    from wave_gpu import fake_pose_guides, stored_curve_at

    monkeypatch.setattr(
        ev_mod,
        "solve_panel_wave_curve",
        lambda _v, _f, load_lb, u_arr, **_kw: (stored_curve_at(ref, load_lb, u_arr), {"cupy"}),
    )
    fake_pose_guides(monkeypatch)

    work = tmp_path / "camp"
    res = run_campaign(
        CampaignConfig(
            iterations=1,
            population=1,
            workers=1,
            seed=7,
            work_dir=work,
            pre_screen=False,
            frozen_groups=("topsides",),
        ),
        repo_root=REPO_ROOT,
    )
    assert res.status == "completed"
    rows = [json.loads(ln) for ln in (work / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 2
    for row in rows:
        ss = row.get("stage_seconds")
        assert isinstance(ss, dict)
        assert set(ss) == set(STAGE_KEYS)
        assert all(isinstance(ss[k], (int, float)) and ss[k] >= 0.0 for k in STAGE_KEYS)
        assert ss["total"] > 0.0
        m = row["metrics"]
        assert m["michell_rw_225_N"] is None
        assert m["michell_kn_225"] is None
        assert m["michell_kn_225_exact"] is None
        assert m["kg_high_angle_gz_mm"] is None
        assert m["kg_sinkage_m"] is None


def test_free_trim_gz_computes_each_pose_once_and_returns_the_same_levers() -> None:
    import trimesh
    from scipy.optimize import root
    from scipy.spatial.transform import Rotation

    from rsi import evaluator as ev

    ev._ensure_cad_on_path()
    from check_fairing_controls import immersed

    box = trimesh.creation.box(extents=(4.0, 0.6, 0.4))
    box.apply_translation((0.0, 0.0, 0.2))  # keel on z = 0
    volume = 100.0 / 1025.0
    upright_height = volume / (4.0 * 0.6)
    lcg, z0 = 0.05, 0.0  # off centre, so every heel angle settles at a trim

    def levers_as_before_the_poses_were_kept(immersed_fn) -> tuple[float, ...]:
        cg = np.array([lcg, 0.0, z0 + ev.KG_M], dtype=float)
        out = []
        for deg in ev.HEEL_DEGS:
            heel = Rotation.from_euler("x", deg, degrees=True)

            def balance(pose, heel=heel):
                rot = heel * Rotation.from_euler("y", float(pose[1]))
                vol, buoyancy = immersed_fn(box, rot, float(pose[0]))
                lever = rot.apply(cg) - buoyancy
                return [vol / volume - 1.0, float(lever[0])]

            sol = root(balance, [upright_height, 0.0])
            assert sol.success and float(np.max(np.abs(balance(sol.x)))) <= 1e-6
            rot = heel * Rotation.from_euler("y", float(sol.x[1]))
            _, buoyancy = immersed_fn(box, rot, float(sol.x[0]))
            out.append(float(1000.0 * (rot.apply(cg) - buoyancy)[1]))
        return tuple(out)

    def counting(log: list[bytes]):
        def immersed_fn(mesh, rotation, height):
            log.append(rotation.as_quat().tobytes() + np.float64(height).tobytes())
            return immersed(mesh, rotation, height)

        return immersed_fn

    before_log: list[bytes] = []
    after_log: list[bytes] = []
    want = levers_as_before_the_poses_were_kept(counting(before_log))
    got = ev._solve_free_trim_gz_mm(box, counting(after_log), volume, upright_height, lcg, z0)

    assert got == want  # the same floats, not close ones
    assert all(abs(g) > 1.0 for g in got)
    assert len(set(after_log)) == len(after_log)
    assert set(after_log) == set(before_log)
    assert len(before_log) > len(after_log)
