"""Finalist verification: selection, the drag bar, and the stage order. No solver runs here."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from rsi import finalists as fin
from rsi.cli import app


def _row(cid: str, iteration: int, gain: float, *, passed: bool = True, design_hash: str | None = None) -> dict[str, Any]:
    return {
        "candidate_id": cid,
        "iteration": iteration,
        "status": "evaluated",
        "design_hash": design_hash or f"hash:{cid}",
        "hull_path": f"/nonexistent/{cid}.hull.json",
        "metrics": {"valid": True},
        "gate_report": {"passed": passed, "objectives": {"speed_gain_kn": gain}},
    }


def test_select_finalists_takes_the_top_feasible_hulls_after_iteration_zero() -> None:
    rows = [
        _row("baseline", 0, 9.0),  # iteration 0 never counts, whatever its gain
        _row("a", 1, 0.010),
        _row("b", 2, 0.030),
        _row("infeasible", 2, 0.090, passed=False),
        _row("c", 3, 0.020),
        _row("b_twin", 3, 0.025, design_hash="hash:b"),  # the same hull as b under another id
        _row("d", 3, -0.005),
        {"candidate_id": "failed", "iteration": 2, "status": "error"},
        {**_row("no_gain", 2, 0.0), "gate_report": {"passed": True, "objectives": {}}},
    ]
    assert [r["candidate_id"] for r in fin.select_finalists(rows, 3)] == ["b", "c", "a"]
    assert [r["candidate_id"] for r in fin.select_finalists(rows, 10)] == ["b", "c", "a", "d"]
    # a candidate re-evaluated later counts once, by its last row
    assert [r["candidate_id"] for r in fin.select_finalists(rows + [_row("a", 4, 0.040)], 1)] == ["a"]
    with pytest.raises(ValueError):
        fin.select_finalists(rows, 0)


def _readings(wave: tuple[float, float, float], *, spread: float = 0.0, grid_change: float = 0.0) -> dict:
    """Readings of one hull in one pose: ``{grid: {reading: [per speed]}}``.

    The three wave-field readings on the value grid have the mean ``wave`` and a half range of
    ``spread`` at 5.5 kn; the second grid reads ``grid_change`` more at 5.5 kn.
    """
    def one(extra: float, half: float) -> dict[str, list[float]]:
        w = [wave[0], wave[1] + extra, wave[2]]
        return {
            "pressure_N": [x + 0.4 for x in w],
            "wide_box_N": [w[0], w[1] + half, w[2]],
            "close_box_N": list(w),
            "wave_cut_N": [w[0], w[1] - half, w[2]],
        }

    return {fin.VALUE_GRID: one(0.0, spread), fin.SECOND_GRID: one(grid_change, 0.0)}


BASE_WAVE = (1.3, 3.5, 9.0)


def _pair(
    d_running: tuple[float, float, float],
    d_level: tuple[float, float, float] = (0.0, -0.10, 0.0),
    **running_error: float,
) -> tuple[dict, dict]:
    """Hull and baseline readings whose wave drag differs by ``d_running`` and ``d_level``."""
    base = {pose: _readings(BASE_WAVE) for pose in fin.POSES}
    hull = {
        "running": _readings(tuple(b + d for b, d in zip(BASE_WAVE, d_running)), **running_error),
        "level": _readings(tuple(b + d for b, d in zip(BASE_WAVE, d_level))),
    }
    return hull, base


def test_bar_is_applied_in_the_running_pose_to_the_value_plus_its_error() -> None:
    assert fin.SPEEDS_KN == (5.0, 5.5, 6.2)
    assert fin.DRAG_BAR_N == 0.05
    assert fin.GRID_SPECS == {"wf60": (60, 36, 8), "wf80": (80, 48, 8)}
    assert (fin.VALUE_GRID, fin.SECOND_GRID, fin.POSE_GRID, fin.BAR_POSE) == ("wf80", "wf60", "wf60", "running")
    no_friction = [0.0, 0.0, 0.0]

    # A gain of 0.08 N with no error clears.
    clear = fin.judge_hull(*_pair((-0.01, -0.08, 0.0)), no_friction)
    assert clear["clears_bar"] is True and clear["bar_failures"] == [] and clear["level_pose_flags"] == []
    assert clear["bar_checks"] == {"gain_running": True, "no_loss_at_5kn_running": True, "clears": True}
    run = clear["poses"]["running"]
    assert run["dwave_N"][1] == pytest.approx(-0.08) and run["error_N"][1] == pytest.approx(0.0)
    assert run["dpressure_N"][1] == pytest.approx(-0.08), "the hull-pressure difference is shown beside it"
    assert clear["worst_dnet_at_gain_speed_N"] == pytest.approx(-0.08)

    # The same gain with readings that spread 0.04 N: -0.08 + 0.04 is not beyond the bar.
    spread = fin.judge_hull(*_pair((-0.01, -0.08, 0.0), spread=0.04), no_friction)
    assert spread["poses"]["running"]["dwave_N"][1] == pytest.approx(-0.08)
    assert spread["poses"]["running"]["spread_N"][1] == pytest.approx(0.04)
    assert spread["worst_dnet_at_gain_speed_N"] == pytest.approx(-0.04)
    assert spread["clears_bar"] is False and spread["bar_checks"]["gain_running"] is False
    assert any("not above the bar in the running pose" in msg and "error 0.040" in msg for msg in spread["bar_failures"])

    # The same gain that moves 0.04 N between 60 and 80 stations: not beyond the bar either.
    moved = fin.judge_hull(*_pair((-0.01, -0.08, 0.0), grid_change=0.04), no_friction)
    assert moved["poses"]["running"]["grid_N"][1] == pytest.approx(0.04)
    assert moved["poses"]["running"]["dwave_second_grid_N"][1] == pytest.approx(-0.04)
    assert moved["clears_bar"] is False
    # Both at once combine as a root sum of squares; 0.02 and 0.02 leave the gain beyond the bar.
    both = fin.judge_hull(*_pair((-0.01, -0.08, 0.0), spread=0.02, grid_change=0.02), no_friction)
    assert both["poses"]["running"]["error_N"][1] == pytest.approx(0.02 * 2**0.5)
    assert both["worst_dnet_at_gain_speed_N"] == pytest.approx(-0.08 + 0.02 * 2**0.5) and both["clears_bar"] is True

    # A gain at 5.5 kn bought with a loss at 5.0 kn does not clear.
    lose = fin.judge_hull(*_pair((+0.02, -0.08, 0.0)), no_friction)
    assert lose["clears_bar"] is False and lose["bar_checks"]["no_loss_at_5kn_running"] is False
    assert any("loses at 5 kn in the running pose" in msg for msg in lose["bar_failures"])

    # Exactly the bar is not "more than" the bar.
    edge = fin.judge_hull(*_pair((0.0, -fin.DRAG_BAR_N, 0.0)), no_friction)
    assert edge["clears_bar"] is False


def test_friction_is_a_debit_never_a_credit() -> None:
    # An increase of formula friction takes the wave gain back.
    charged = fin.judge_hull(*_pair((-0.01, -0.08, 0.0)), [0.0, 0.04, 0.0])
    assert charged["friction_debit_N"] == [0.0, 0.04, 0.0]
    assert charged["poses"]["running"]["dnet_N"][1] == pytest.approx(-0.04) and charged["clears_bar"] is False
    # A decrease does not make a wave loss into a gain, or a small gain into a cleared bar.
    credited = fin.judge_hull(*_pair((-0.01, -0.03, 0.0)), [-0.5, -0.5, -0.5])
    assert credited["friction_change_N"] == [-0.5, -0.5, -0.5] and credited["friction_debit_N"] == [0.0, 0.0, 0.0]
    assert credited["poses"]["running"]["dnet_N"][1] == pytest.approx(-0.03) and credited["clears_bar"] is False


def test_a_level_pose_loss_is_flagged_and_does_not_fail_the_hull() -> None:
    out = fin.judge_hull(*_pair((-0.01, -0.08, 0.0), d_level=(0.0, +0.06, 0.0)), [0.0, 0.0, 0.0])
    assert out["clears_bar"] is True and out["bar_failures"] == []
    assert out["poses"]["level"]["dnet_N"][1] == pytest.approx(0.06)
    assert out["level_pose_flags"] == ["loses at 5.5 kn at level pose: net +0.060 N with error 0.000 N"]
    assert fin.cleared_text(out) == (
        "clears the drag bar in the running pose (flag: loses at 5.5 kn at level pose: net +0.060 N with error 0.000 N)"
    )
    # A level-pose gain alone is not a gain.
    level_only = fin.judge_hull(*_pair((-0.01, -0.02, 0.0), d_level=(0.0, -0.20, 0.0)), [0.0, 0.0, 0.0])
    assert level_only["clears_bar"] is False and level_only["level_pose_flags"] == []


def test_the_old_grid_families_are_gone_from_the_verdict() -> None:
    for name in ("FAMILIES", "BAR_FAMILIES", "SEARCH_FAMILY", "family_stats", "family_clears"):
        assert not hasattr(fin, name)
    bar = fin.bar_definition()
    assert bar["pose"] == "running" and bar["applied_to"] == "value_plus_error" and bar["reading"] == "wave_field"
    assert bar["friction"] == "debit_only" and (bar["value_grid"], bar["second_grid"]) == ("wf80", "wf60")
    cfg = fin.grid_config("wf80")
    assert (cfg.nx_hull, cfg.ny_fs, cfg.nz_hull) == (80, 48, 8)
    assert cfg.lowpass == fin.ps.LOWPASS_RATE and cfg.wave_field is True and cfg.precision == "single"


def test_auto_backend_uses_the_gpu_only_for_grids_that_fit_in_free_memory() -> None:
    assert set(fin.plan_devices("numpy", 24 * 2**30, True).values()) == {"numpy"}
    assert set(fin.plan_devices("auto", None, True).values()) == {"numpy"}
    assert set(fin.plan_devices("auto", 24 * 2**30, False).values()) == {"numpy"}
    assert set(fin.plan_devices("auto", 24 * 2**30, True).values()) == {"cupy"}
    assert set(fin.plan_devices("auto", 300 * 2**20, True).values()) == {"numpy"}
    tight = fin.plan_devices("auto", fin.gpu_bytes_needed("wf60") + fin.GPU_RESERVE_BYTES, True)
    assert tight["wf60"] == "cupy" and tight["wf80"] == "numpy"
    with pytest.raises(RuntimeError):
        fin.plan_devices("cupy", 24 * 2**30, False)
    with pytest.raises(ValueError):
        fin.plan_devices("gpu", None, True)


@dataclass
class _Seak:
    valid: bool = True
    error: str | None = None
    gm_t_cm: float = 30.0
    elapsed_s: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Violation:
    gate: str

    def to_dict(self) -> dict[str, Any]:
        return {"gate": self.gate}


@dataclass
class _Gate:
    passed: bool
    violations: list[_Violation] = field(default_factory=list)


def _stage1(rows: list[tuple[str, bool]]) -> dict[str, Any]:
    """A stage-1 result in ranking order: (candidate id, cleared the bar)."""
    return {
        "campaign_dir": "/nonexistent/campaign",
        "baseline": {"design_hash": "hash:base"},
        "bar": fin.bar_definition(),
        "finalists": [
            {
                "candidate_id": cid,
                "hull_path": f"/nonexistent/{cid}.hull.json",
                "clears_bar": ok,
                "unseen_rank": i,
                "search_rank": i,
                "bar_failures": [] if ok else ["loses at 5 kn in the running pose: net +0.020 N with error 0.000 N"],
            }
            for i, (cid, ok) in enumerate(rows, start=1)
        ],
    }


def _stage2_stubs(fail: set[str], calls: list[str]):
    def seakeeping_fn(hull_path: Path, work_dir: Path, baseline: Any, n_jobs: int) -> _Seak:
        cid = Path(hull_path).name.split(".")[0]
        calls.append(cid)
        assert work_dir.name == cid
        return _Seak(info={"irregular_points_repaired": [{"omega": 7.5}] if cid == "s1" else []})

    def gate_fn(entry: dict[str, Any], baseline: Any, seak: _Seak) -> _Gate:
        bad = entry["candidate_id"] in fail
        return _Gate(passed=not bad, violations=[_Violation("seakeeping_bow_dip")] if bad else [])

    return seakeeping_fn, gate_fn


def test_stage2_runs_only_stage1_survivors_in_ranking_order(tmp_path: Path) -> None:
    stage1 = _stage1([("s1", True), ("s2", True), ("x1", False), ("s3", True), ("x2", False)])
    ledger = {cid: {"candidate_id": cid} for cid in ("s1", "s2", "s3", "x1", "x2")}
    calls: list[str] = []
    seak_fn, gate_fn = _stage2_stubs({"s2"}, calls)
    stage2 = fin.run_stage2(stage1, ledger, tmp_path, object(), seakeeping_fn=seak_fn, gate_fn=gate_fn, log=lambda _: None)
    assert calls == ["s1", "s2", "s3"]
    assert stage2["passed"] == ["s1", "s3"] and stage2["failed"] == ["s2"] and stage2["not_run"] == []
    assert stage2["checked"][0]["irregular_points_repaired"] == [{"omega": 7.5}]
    assert stage2["checked"][1]["irregular_points_repaired"] == []

    summary = fin.build_summary(stage1, stage2)
    assert summary["cleared_bar"] == ["s1", "s2", "s3"]
    assert summary["seakeeping_passed"] == summary["verified"] == ["s1", "s3"]
    assert summary["seakeeping_failed"] == ["s2"]
    assert summary["seakeeping_not_run"] == [
        {"candidate_id": "x1", "reason": fin.NOT_CLEARED_REASON},
        {"candidate_id": "x2", "reason": fin.NOT_CLEARED_REASON},
    ]
    by_cid = {h["candidate_id"]: h for h in summary["hulls"]}
    assert "REJECTED" in by_cid["s2"]["verdict"] and "seakeeping_bow_dip" in by_cid["s2"]["verdict"]
    assert by_cid["s1"]["irregular_points_repaired"] == [{"omega": 7.5}]
    json.dumps(summary, allow_nan=False)


def test_stage2_does_not_reuse_a_ledger_row_without_every_load(tmp_path: Path) -> None:
    """A hull of a --search-loads gated campaign has no 230 and 265 lb panel-wave curve in its
    ledger row. Stage 2 has its Tier 0/1 computed again (the gate function gets no metrics and a
    work directory) and says so; a complete row is reused."""
    stage1 = _stage1([("s1", True), ("s2", True)])
    ledger = {
        "s1": {"candidate_id": "s1", "metrics": {"valid": True, "kn_265": None, "panel_loads_skipped": [230, 265]}},
        "s2": {"candidate_id": "s2", "metrics": {"valid": True, "kn_265": {"90": 5.0}}},
    }
    seen: dict[str, dict[str, Any]] = {}
    seak_fn, _ = _stage2_stubs(set(), [])

    def gate_fn(entry: dict[str, Any], baseline: Any, seak: Any) -> _Gate:
        seen[entry["candidate_id"]] = entry
        return _Gate(passed=True, violations=[])

    notes: list[str] = []
    stage2 = fin.run_stage2(stage1, ledger, tmp_path, object(), seakeeping_fn=seak_fn, gate_fn=gate_fn, log=notes.append)

    assert seen["s1"]["metrics"] is None
    assert seen["s1"]["tier01_work_dir"] == str(tmp_path / "tier01" / "s1")
    assert seen["s1"]["hull_path"] == stage1["finalists"][0]["hull_path"]
    assert seen["s2"] is ledger["s2"]
    by_cid = {r["candidate_id"]: r for r in stage2["checked"]}
    assert by_cid["s1"]["tier01_metrics_source"] == "computed (ledger row has no panel-wave curve at [230, 265] lb)"
    assert by_cid["s2"]["tier01_metrics_source"] == "ledger"
    said = [n for n in notes if "no panel-wave curve at [230, 265] lb" in n]
    assert len(said) == 1 and "s1" in said[0] and "computed again with every load" in said[0]
    assert fin.ledger_metrics_skipped_loads(ledger["s1"]) == [230, 265]
    assert fin.ledger_metrics_skipped_loads(ledger["s2"]) == [] and fin.ledger_metrics_skipped_loads(None) == []


def test_stage2_stops_after_the_requested_passes_and_says_what_was_not_run(tmp_path: Path) -> None:
    stage1 = _stage1([("s1", True), ("s2", True), ("s3", True), ("s4", True)])
    ledger = {cid: {"candidate_id": cid} for cid in ("s1", "s2", "s3", "s4")}
    calls: list[str] = []
    seak_fn, gate_fn = _stage2_stubs({"s1"}, calls)
    stage2 = fin.run_stage2(
        stage1, ledger, tmp_path, object(), stop_after_passes=2, seakeeping_fn=seak_fn, gate_fn=gate_fn, log=lambda _: None
    )
    assert calls == ["s1", "s2", "s3"]  # s1 failed, so two passes needed s2 and s3
    assert [n["candidate_id"] for n in stage2["not_run"]] == ["s4"]
    summary = fin.build_summary(stage1, stage2)
    s4 = summary["hulls"][3]
    assert s4["seakeeping"] == "not_run" and "NOT RUN" in s4["verdict"] and "not verified" in s4["verdict"]
    assert summary["verified"] == ["s2", "s3"]


def test_stage1_only_never_reports_a_hull_as_seakeeping_verified(tmp_path: Path) -> None:
    stage1 = _stage1([("s1", True), ("x1", False)])
    seen: dict[str, Any] = {}

    def stage1_fn(campaign_dir: Path, out_dir: Path, **kw: Any) -> dict[str, Any]:
        seen.update(kw, out_dir=out_dir)
        return stage1

    def must_not_run(*args: Any) -> Any:
        raise AssertionError("stage 2 ran although --stage 1 was requested")

    summary = fin.verify_finalists(
        tmp_path, top=2, stage="1", backend="numpy", stage1_fn=stage1_fn, seakeeping_fn=must_not_run, gate_fn=must_not_run
    )
    assert seen["top"] == 2 and seen["backend"] == "numpy" and seen["out_dir"] == tmp_path / "finalist_verification"
    assert summary["stages_run"] == [1] and summary["stage2"] is None
    assert summary["cleared_bar"] == ["s1"] and summary["verified"] == [] and summary["seakeeping_passed"] == []
    assert summary["seakeeping_not_run"] == [
        {"candidate_id": "s1", "reason": fin.STAGE1_ONLY_REASON},
        {"candidate_id": "x1", "reason": fin.NOT_CLEARED_REASON},
    ]
    text = "\n".join(fin.summary_lines(summary))
    assert "NOT RUN" in text and "verified: none" in text
    assert "seakeeping gates passed" not in text and "REAL GAIN" not in text
    written = json.loads((tmp_path / "finalist_verification" / fin.SUMMARY_FILE).read_text())
    assert written["seakeeping_not_run"] == summary["seakeeping_not_run"]

    with pytest.raises(ValueError):
        fin.verify_finalists(tmp_path, stage="3", stage1_fn=stage1_fn)
    with pytest.raises(FileNotFoundError):  # stage 2 alone needs a ranking on disk
        fin.verify_finalists(tmp_path, tmp_path / "empty", stage="2")


def test_cli_verify_finalists_rejects_bad_arguments(tmp_path: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["verify-finalists", "--campaign-dir", str(tmp_path)])
    assert res.exit_code == 2 and "ledger.jsonl" in res.output
    (tmp_path / "ledger.jsonl").write_text("")
    for extra in (["--stage", "3"], ["--backend", "gpu"], ["--top", "0"]):
        res = runner.invoke(app, ["verify-finalists", "--campaign-dir", str(tmp_path), *extra])
        assert res.exit_code == 2, res.output
    # an empty ledger has no finalists; nothing is solved
    res = runner.invoke(app, ["verify-finalists", "--campaign-dir", str(tmp_path), "--stage", "1", "--backend", "numpy"])
    assert res.exit_code == 1 and "No feasible hull" in res.output


def test_solves_already_on_disk_are_reused_and_a_cut_line_is_ignored(tmp_path: Path) -> None:
    cache = tmp_path / fin.SOLVE_CACHE_FILE
    done = [{"key": f"k{i}", "label": f"hull g{i}", "rw_N": [1.0, 2.0, 3.0], "backend": "numpy", "elapsed_s": 1.0} for i in range(2)]
    cache.write_text("".join(json.dumps(r) + "\n" for r in done) + '{"key": "k2", "rw_')
    tasks = [{"key": f"k{i}", "grid": "wf80", "label": ""} for i in range(2)] * 2
    notes: list[str] = []
    out = fin.run_solves(
        tasks, {"wf80": "cupy"}, cache_path=cache, allow_host_fallback=False, cpu_workers=1, cpu_threads=1, log=notes.append
    )
    assert set(out) == {"k0", "k1"} and out["k1"]["rw_N"] == [1.0, 2.0, 3.0]
    assert notes == [f"stage 1: 2 of 2 panel solves reused from {cache}"]


# --------------------------------------------------------------------------------------------
# Comparison baseline (--baseline-hull), hull files (--candidate), seakeeping changes
# --------------------------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_HULL = REPO_ROOT / "hull" / "kayak-10-9.hull.json"


def _variant_hull(tmp_path: Path, name: str, sheer_aft_exp: float) -> tuple[Path, str]:
    """A hull file that differs from the repository baseline in one parameter; (path, design hash)."""
    from kayakgen.model.hull import Hull

    from rsi.genome import DesignSpace, vector_to_hull

    space = DesignSpace.default()
    base = Hull.model_validate_json(REPO_HULL.read_text())
    vec = space.baseline_vector()
    vec[space.index_by_name()["sheer_aft_exp"]] = sheer_aft_exp
    hull = vector_to_hull(vec, base, space)
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(hull.model_dump_json(indent=2) + "\n")
    return path, hull.design_hash()


def _fake_stage1_solvers(monkeypatch: pytest.MonkeyPatch, seen: dict[str, Any]) -> None:
    """Replace every solver stage 1 calls; the drag of a hull depends on its file alone."""
    import numpy as np

    from rsi import panel_hull

    def gain_of(hull_path: str) -> float:
        return -0.08 if "fast" in Path(hull_path).name else 0.0

    monkeypatch.setattr(fin, "_cupy_importable", lambda: False)
    monkeypatch.setattr(fin, "_mesh", lambda p: (np.array([[0.0, 0.0, -0.1]]), np.zeros((0, 3), dtype=int)))
    monkeypatch.setattr(fin.ps, "static_pose", lambda *a, **k: 0.1)
    monkeypatch.setattr(fin, "_versions", lambda: {"panel_solver_sha256": "f" * 64})
    monkeypatch.setattr(
        panel_hull,
        "tier1_parts",
        lambda *a, **k: {"friction_by_position_N": [1.0, 1.0, 1.0], "michell_N": [1.0, 1.0, 1.0]},
    )

    def run_solves(tasks: list[dict[str, Any]], devices: dict[str, str], **k: Any) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for t in tasks:
            if t["kind"] == "pose":
                # Every hull is set free at its own pose, on the pose grid.
                assert t["grid"] == fin.POSE_GRID
                seen.setdefault("pose_hulls", []).append(t["hull_path"])
                poses = [{"speed_kn": kn, "sinkage_m": 0.001, "trim_rad": 0.0, "iterations": 5} for kn in fin.SPEEDS_KN]
                out[t["key"]] = {"key": t["key"], "poses": poses, "backend": "numpy"}
            else:
                seen.setdefault("solved_hulls", set()).add(t["hull_path"])
                seen.setdefault("solved", set()).add((t["grid"], tuple(tuple(q) for q in t["poses"])))
                wave = [3.0, 4.0 + gain_of(t["hull_path"]), 6.0]
                readings = {key: list(wave) for key in fin.READING_KEYS}
                out[t["key"]] = {"key": t["key"], "readings": readings, "backend": "numpy"}
        return out

    monkeypatch.setattr(fin, "run_solves", run_solves)



def test_stage1_compares_hull_files_with_a_given_baseline_hull(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    _fake_stage1_solvers(monkeypatch, seen)
    old_base, old_hash = _variant_hull(tmp_path, "previous_baseline.hull.json", 2.004)
    fast, fast_hash = _variant_hull(tmp_path, "stage_best_fast.hull.json", 2.006)
    # A hull inside another campaign's directory, known to that campaign's ledger.
    slow, slow_hash = _variant_hull(tmp_path, "old_campaign/candidates/iter007_cand001/candidate.hull.json", 2.008)
    ledger_rows = [
        {**_row("baseline", 0, 0.0, design_hash=old_hash)},
        {**_row("iter007_cand001", 7, 0.031, design_hash=slow_hash), "hull_path": str(slow)},
    ]
    (tmp_path / "old_campaign" / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ledger_rows))

    out = tmp_path / "out"
    stage1 = fin.run_stage1(
        None, out, backend="numpy", baseline_hull=old_base, candidates=[fast, slow, fast], log=lambda _: None
    )

    repo_hash = fin.hull_design_hash(REPO_HULL)
    base = stage1["baseline"]
    assert base["design_hash"] == old_hash != repo_hash
    assert base["hull_path"] == str(old_base) and base["source"] == "baseline_hull"
    assert base["repository_baseline_design_hash"] == repo_hash and base["is_repository_baseline"] is False
    # No campaign directory was read, so nothing can be said about "the campaign's baseline".
    assert base["campaign_baseline_design_hash"] is None and base["is_campaign_baseline"] is None
    # Every hull is solved at its own running pose, and the repository hull was never solved.
    assert sorted(seen["pose_hulls"]) == sorted([str(old_base), str(fast), str(slow)])
    assert sorted(seen["solved_hulls"]) == sorted([str(old_base), str(fast), str(slow)])
    level, running = ((0.0, 0.0),) * 3, ((0.001, 0.0),) * 3
    assert seen["solved"] == {(g, pose) for g in ("wf60", "wf80") for pose in (level, running)}
    assert [q["sinkage_m"] for q in stage1["baseline_running_pose"]] == [0.001] * 3

    assert stage1["selection"] == {"mode": "candidate_files", "top": None, "candidate_files": [str(fast), str(slow), str(fast)]}
    by_cid = {r["candidate_id"]: r for r in stage1["finalists"]}
    assert set(by_cid) == {"stage_best_fast", "iter007_cand001"}  # the repeated file counts once
    f, s = by_cid["stage_best_fast"], by_cid["iter007_cand001"]
    assert f["design_hash"] == fast_hash and f["clears_bar"] is True and f["unseen_rank"] == 1
    assert f["in_ledger"] is False and f["ledger_speed_gain_kn"] is None and f["iteration"] is None
    assert f["ledger_gain_is_against_comparison_baseline"] is None
    assert s["clears_bar"] is False and s["iteration"] == 7 and s["ledger_speed_gain_kn"] == pytest.approx(0.031)
    assert s["ledger_path"] == str((tmp_path / "old_campaign" / "ledger.jsonl").resolve())
    assert s["ledger_baseline_design_hash"] == old_hash and s["ledger_gain_is_against_comparison_baseline"] is True
    assert json.loads((out / fin.STAGE1_FILE).read_text())["baseline"] == base

    # Stage 2 finds the ledger row of the hull that has one, by design hash.
    assert set(fin._ledger_rows_for(stage1, None)) == {"iter007_cand001"}
    summary = fin.build_summary(stage1, None)
    assert summary["baseline"] == base and summary["selection"]["mode"] == "candidate_files"
    assert summary["hulls"][0]["design_hash"] == fast_hash
    assert summary["hulls"][0]["bar_checks"]["gain_running"] is True
    text = "\n".join(fin.summary_lines(summary))
    assert old_hash in text and "NOT the repository baseline" in text

    with pytest.raises(FileNotFoundError):
        fin.run_stage1(None, out, backend="numpy", candidates=[tmp_path / "missing.hull.json"], log=lambda _: None)
    with pytest.raises(ValueError):
        fin.run_stage1(None, out, backend="numpy", log=lambda _: None)


def test_is_campaign_baseline_is_about_the_comparison_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    _fake_stage1_solvers(monkeypatch, seen)
    old_base, old_hash = _variant_hull(tmp_path, "previous_baseline.hull.json", 2.004)
    cand, cand_hash = _variant_hull(tmp_path, "camp/candidates/c1/candidate.hull.json", 2.006)
    camp = tmp_path / "camp"
    rows = [_row("baseline", 0, 0.0, design_hash=old_hash), {**_row("c1", 1, 0.02, design_hash=cand_hash), "hull_path": str(cand)}]
    (camp / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    # Against the repository baseline, which this campaign did not search from.
    notes: list[str] = []
    repo = fin.run_stage1(camp, tmp_path / "o1", top=1, backend="numpy", log=notes.append)["baseline"]
    assert repo["source"] == "repository" and repo["is_repository_baseline"] is True
    assert repo["design_hash"] == repo["repository_baseline_design_hash"] == fin.hull_design_hash(REPO_HULL)
    assert repo["campaign_baseline_design_hash"] == old_hash and repo["is_campaign_baseline"] is False
    assert any("not the hull this campaign searched from" in n for n in notes)
    assert str(REPO_HULL) in seen["pose_hulls"]

    # Against the hull the campaign did search from.
    notes.clear()
    stage1 = fin.run_stage1(camp, tmp_path / "o2", top=1, backend="numpy", baseline_hull=old_base, log=notes.append)
    assert stage1["baseline"]["is_campaign_baseline"] is True and stage1["baseline"]["is_repository_baseline"] is False
    assert not any("not the hull this campaign searched from" in n for n in notes)
    assert stage1["finalists"][0]["ledger_gain_is_against_comparison_baseline"] is True
    assert stage1["selection"] == {"mode": "ledger_top", "top": 1, "candidate_files": []}


def test_stage2_refuses_a_ranking_made_against_another_baseline(tmp_path: Path) -> None:
    old_base, old_hash = _variant_hull(tmp_path, "previous_baseline.hull.json", 2.004)
    out = tmp_path / "out"
    out.mkdir()
    stage1 = _stage1([("s1", True)])
    stage1["baseline"] = {"design_hash": old_hash, "hull_path": str(old_base), "is_repository_baseline": False}
    (out / fin.STAGE1_FILE).write_text(json.dumps(stage1))
    calls: list[str] = []
    seak_fn, gate_fn = _stage2_stubs(set(), calls)

    def seak_any(hull_path: Path, work_dir: Path, baseline: Any, n_jobs: int) -> _Seak:
        return _SeakRows() if "comparison_baseline" in work_dir.name else seak_fn(hull_path, work_dir, baseline, n_jobs)

    with pytest.raises(ValueError, match="another baseline hull"):  # no --baseline-hull: the repository's
        fin.verify_finalists(None, out, stage="2", candidates=[old_base], seakeeping_fn=seak_any, gate_fn=gate_fn, log=lambda _: None)
    summary = fin.verify_finalists(
        None, out, stage="2", baseline_hull=old_base, candidates=[old_base], seakeeping_fn=seak_any, gate_fn=gate_fn, log=lambda _: None
    )
    assert calls == ["s1"] and summary["verified"] == ["s1"] and summary["baseline"]["design_hash"] == old_hash
    with pytest.raises(ValueError):
        fin.verify_finalists(None, None, candidates=[old_base])


def _seak_rows(scale: dict[tuple[float, str], dict[str, float]] | None = None) -> list[dict[str, Any]]:
    """One row per gated condition with round baseline values, scaled per (speed, heading)."""
    rows = []
    for speed, heading, sea in fin.gated_seakeeping_conditions():
        vals = {"bow_dips_per_min": 4.0, "seat_acc_rms_ms2": 0.5, "roll_sig_deg": 2.0, "pitch_sig_deg": 5.0, "heave_sig_cm": 9.0}
        for name, factor in ((scale or {}).get((speed, heading)) or {}).items():
            vals[name] *= factor
        rows.append({"speed_kn": speed, "heading": heading, "sea": sea, **vals})
    return rows


def test_seakeeping_changes_cover_the_gated_measures_as_value_and_percent() -> None:
    base = _seak_rows()
    hull = _seak_rows(
        {
            (5.7, "head"): {"bow_dips_per_min": 1.063, "seat_acc_rms_ms2": 0.98},
            (4.5, "head"): {"bow_dips_per_min": 1.02, "roll_sig_deg": 3.0},  # roll is not gated in head seas
            (4.5, "following"): {"roll_sig_deg": 1.10, "pitch_sig_deg": 0.9},
        }
    )
    ch = fin.seakeeping_changes(hull, base)
    assert len(ch["conditions"]) == 16 and ch["missing"] == []
    head = next(c for c in ch["conditions"] if c["speed_kn"] == 5.7 and c["heading"] == "head")
    assert set(head["measures"]) == {"bow_dips_per_min", "seat_acc_rms_ms2"}
    assert head["measures"]["bow_dips_per_min"] == {"hull": pytest.approx(4.252), "baseline": 4.0, "delta": pytest.approx(0.252), "pct": pytest.approx(6.3)}
    astern = next(c for c in ch["conditions"] if c["heading"] == "stern_quarter")
    assert set(astern["measures"]) == {"pitch_sig_deg", "bow_dips_per_min", "seat_acc_rms_ms2", "roll_sig_deg"}

    worst = ch["worst"]
    assert set(worst) == set(fin.SEAKEEPING_MEASURES)
    assert worst["bow_dips_per_min"]["by_pct"]["pct"] == pytest.approx(6.3)
    assert (worst["bow_dips_per_min"]["by_pct"]["speed_kn"], worst["bow_dips_per_min"]["by_pct"]["heading"]) == (5.7, "head")
    assert worst["seat_acc_rms_ms2"]["by_pct"]["pct"] == pytest.approx(0.0)  # the worst is "no change"
    assert worst["roll_sig_deg"]["by_pct"]["pct"] == pytest.approx(10.0)  # the ungated head-sea roll is not read
    assert worst["roll_sig_deg"]["conditions_compared"] == 8 and worst["bow_dips_per_min"]["conditions_compared"] == 16
    assert worst["pitch_sig_deg"]["by_pct"]["pct"] == pytest.approx(0.0)
    line = fin.worst_changes_text(worst)
    assert "bow dips +6.3 % (+0.25/min: 4.25 against 4.00 at 5.7 kn head, " in line
    assert "roll +10.0 % (+0.20 deg" in line and "pitch +0.0 %" in line and "seat accel +0.0 %" in line
    assert len(fin.seakeeping_change_lines(ch)) == 16

    # A zero baseline value has no percentage; the absolute change still shows. A missing row is named.
    zero = [dict(r, bow_dips_per_min=0.0) for r in base]
    ch0 = fin.seakeeping_changes(hull, zero)
    assert ch0["worst"]["bow_dips_per_min"]["by_pct"] is None
    assert ch0["worst"]["bow_dips_per_min"]["by_delta"]["delta"] == pytest.approx(4.252)
    assert "bow dips n/a % (+4.25/min" in fin.worst_changes_text(ch0["worst"])
    cut = fin.seakeeping_changes(hull[1:], base)
    assert {m["missing"] for m in cut["missing"]} == {"hull"} and len(cut["missing"]) == 2
    json.dumps(ch0, allow_nan=False)


def test_gated_measures_are_the_ones_the_gates_limit() -> None:
    """Every seak_<measure>_<condition> gate rsi.gates writes has a reported change, and no other."""
    import inspect

    from rsi import gates

    src = inspect.getsource(gates.evaluate_gates)
    gate_field = {"pitch": "pitch_sig_deg", "bow_dips": "bow_dips_per_min", "seat_acc": "seat_acc_rms_ms2", "roll": "roll_sig_deg"}
    for short, name in gate_field.items():
        assert f'f"seak_{short}_{{tag}}"' in src and name in fin.SEAKEEPING_MEASURES
    assert src.count('f"seak_') - src.count('f"seak_missing_') - src.count('f"seak_floor_missing_') == 6  # 4 astern + 2 ahead
    for heading in gates.SEAKEEPING_ASTERN_HEADINGS:
        assert set(fin.gated_seakeeping_fields(heading)) == set(gate_field.values())
    for heading in ("head", "bow_quarter"):
        assert set(fin.gated_seakeeping_fields(heading)) == {"bow_dips_per_min", "seat_acc_rms_ms2"}
    assert {c[1] for c in fin.gated_seakeeping_conditions()} == {"head", "bow_quarter", *gates.SEAKEEPING_ASTERN_HEADINGS}


@dataclass
class _SeakRows(_Seak):
    rows: tuple[dict[str, Any], ...] = ()


def test_stage2_reports_the_change_against_the_published_reference_and_never_fails_on_it(tmp_path: Path) -> None:
    from rsi.baseline import load_baseline_reference

    ref = load_baseline_reference()
    stage1 = _stage1([("worse", True), ("gatefail", True)])
    stage1["baseline"] = {"design_hash": ref.design_hash, "hull_path": str(REPO_HULL), "is_repository_baseline": True, "source": "repository"}
    published = {(r.speed_kn, r.heading, r.sea): r.to_dict() for r in ref.capytaine.rows_225}
    calls: list[str] = []

    def seak_fn(hull_path: Path, work_dir: Path, baseline: Any, n_jobs: int) -> _SeakRows:
        calls.append(work_dir.name)
        rows = []
        for key in fin.gated_seakeeping_conditions():
            row = dict(published[key])
            row["bow_dips_per_min"] *= 1.5  # far worse than our own baseline in every condition
            rows.append(row)
        return _SeakRows(rows=tuple(rows))

    def gate_fn(entry: dict[str, Any], baseline: Any, seak: Any) -> _Gate:
        bad = entry["candidate_id"] == "gatefail"
        return _Gate(passed=not bad, violations=[_Violation("seak_bow_dips_5.7kn_head_steep")] if bad else [])

    notes: list[str] = []
    stage2 = fin.run_stage2(stage1, {}, tmp_path, ref, seakeeping_fn=seak_fn, gate_fn=gate_fn, log=notes.append)
    # The published reference is read; the baseline's seakeeping is not computed.
    assert calls == ["worse", "gatefail"]
    comp = stage2["seakeeping_comparison"]
    assert comp["source"] == fin.PUBLISHED_SEAKEEPING_SOURCE and "rsi-seakeeping-reference.json" in comp["detail"]
    assert comp["design_hash"] == ref.design_hash and comp["error"] is None and "reported only" in comp["rule"]
    assert comp["outer_stl_sha256"] == ref.capytaine.outer_stl_sha256
    # +50 % bow dips against our own baseline is reported and does not fail the hull.
    assert stage2["passed"] == ["worse"] and stage2["failed"] == ["gatefail"]
    worse = stage2["checked"][0]
    assert worse["passed"] is True and worse["judged_on"] == "all repository gates"
    assert worse["seakeeping_vs_baseline"]["worst"]["bow_dips_per_min"]["by_pct"]["pct"] == pytest.approx(50.0)
    assert worse["seakeeping_vs_baseline"]["worst"]["seat_acc_rms_ms2"]["by_pct"]["pct"] == pytest.approx(0.0)
    assert any("worst per measure: bow dips +50.0 %" in n for n in notes)
    assert sum("kn head, " in n or "kn following, " in n for n in notes) >= 8  # the per-condition lines

    summary = fin.build_summary(stage1, stage2)
    assert summary["verified"] == ["worse"] and summary["seakeeping_comparison"] == comp
    h = summary["hulls"][0]
    assert h["seakeeping_worst_vs_baseline"]["bow_dips_per_min"]["by_pct"]["pct"] == pytest.approx(50.0)
    lines = fin.summary_lines(summary)
    line = next(ln for ln in lines if ln.startswith("worse:"))
    assert "seakeeping gates passed" in line and "reported, not a gate" in line
    for label in ("bow dips +50.0 %", "seat accel +0.0 %", "roll ", "pitch "):
        assert label in line
    assert any(ln.startswith("baseline seakeeping: published_reference") for ln in lines)
    assert "REJECTED" in next(ln for ln in lines if ln.startswith("gatefail:"))
    json.dumps(summary, allow_nan=False)


def test_stage2_computes_the_seakeeping_of_another_baseline_hull(tmp_path: Path) -> None:
    stage1 = _stage1([("s1", True), ("s2", True)])
    stage1["baseline"] = {
        "design_hash": "sha256:" + "ab" * 32,
        "hull_path": "/nonexistent/previous_baseline.hull.json",
        "is_repository_baseline": False,
        "source": "baseline_hull",
    }
    calls: list[tuple[str, str]] = []

    def seak_fn(hull_path: Path, work_dir: Path, baseline: Any, n_jobs: int) -> _SeakRows:
        calls.append((Path(hull_path).name, work_dir.name))
        if "previous_baseline" in Path(hull_path).name:
            return _SeakRows(rows=tuple(_seak_rows()))
        return _SeakRows(rows=tuple(_seak_rows({(5.7, "head"): {"bow_dips_per_min": 1.063}})))

    def gate_fn(entry: dict[str, Any], baseline: Any, seak: Any) -> _Gate:
        # s2 is slower than the hull now in the repository: a repository gate, not a seakeeping gate.
        if entry["candidate_id"] == "s2":
            return _Gate(passed=False, violations=[_Violation("kn_225_60w")])
        return _Gate(passed=True)

    stage2 = fin.run_stage2(stage1, {}, tmp_path, object(), seakeeping_fn=seak_fn, gate_fn=gate_fn, log=lambda _: None)
    # The baseline is solved once, first, in its own directory named by its design hash.
    assert calls == [
        ("previous_baseline.hull.json", "comparison_baseline_" + "ab" * 8),
        ("s1.hull.json", "s1"),
        ("s2.hull.json", "s2"),
    ]
    comp = stage2["seakeeping_comparison"]
    assert comp["source"] == fin.COMPUTED_SEAKEEPING_SOURCE and comp["design_hash"] == "sha256:" + "ab" * 32
    assert "Tier 2 cache" in comp["detail"] and comp["error"] is None
    assert len(stage2["baseline_seakeeping_rows"]) == 16
    for rec in stage2["checked"]:
        assert rec["seakeeping_vs_baseline"]["worst"]["bow_dips_per_min"]["by_pct"]["pct"] == pytest.approx(6.3)
        assert rec["judged_on"] == "seakeeping gates only" and rec["tier01_metrics_source"] == "computed"
    assert stage2["passed"] == ["s1", "s2"]
    assert stage2["checked"][1]["violations_not_deciding"] == ["kn_225_60w"]
    summary = fin.build_summary(stage1, stage2)
    s2 = summary["hulls"][1]
    assert s2["seakeeping"] == "passed" and s2["seakeeping_violations"] == [] and "kn_225_60w" in s2["verdict"]
    assert "do not decide here" in s2["verdict"]

    # A baseline whose seakeeping fails leaves the gate verdicts standing and says why there is no change.
    def seak_bad_base(hull_path: Path, work_dir: Path, baseline: Any, n_jobs: int) -> _SeakRows:
        if "previous_baseline" in Path(hull_path).name:
            return _SeakRows(valid=False, error="lid mesh failed")
        return _SeakRows(rows=tuple(_seak_rows()))

    stage2 = fin.run_stage2(stage1, {}, tmp_path, object(), seakeeping_fn=seak_bad_base, gate_fn=gate_fn, log=lambda _: None)
    assert "lid mesh failed" in stage2["seakeeping_comparison"]["error"]
    assert stage2["checked"][0]["passed"] is True and stage2["checked"][0]["seakeeping_vs_baseline"] is None
    text = "\n".join(fin.summary_lines(fin.build_summary(stage1, stage2)))
    assert "UNAVAILABLE" in text and "change against the baseline: not available" in text

    # No survivor: nothing is solved, the baseline included.
    calls.clear()
    none = _stage1([("x1", False)])
    none["baseline"] = stage1["baseline"]
    stage2 = fin.run_stage2(none, {}, tmp_path, object(), seakeeping_fn=seak_fn, gate_fn=gate_fn, log=lambda _: None)
    assert calls == [] and stage2["seakeeping_comparison"] is None


def test_cli_verify_finalists_accepts_hull_files_and_a_baseline_hull(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["verify-finalists"])
    assert res.exit_code == 2 and "--campaign-dir" in res.output
    res = runner.invoke(app, ["verify-finalists", "--candidate", str(REPO_HULL)])
    assert res.exit_code == 2 and "--out-dir" in res.output
    for flag in ("--baseline-hull", "--candidate"):
        other = "--candidate" if flag == "--baseline-hull" else "--baseline-hull"
        res = runner.invoke(
            app, ["verify-finalists", "--out-dir", str(tmp_path), flag, str(tmp_path / "missing.hull.json"), other, str(REPO_HULL)]
        )
        assert res.exit_code == 2 and f"{flag} file not found" in res.output

    seen: dict[str, Any] = {}

    def fake_verify(campaign_dir: Any, out_dir: Any, **kw: Any) -> dict[str, Any]:
        seen.update(kw, campaign_dir=campaign_dir, out_dir=out_dir)
        return {**fin.build_summary(_stage1([("s1", True)]), None), "out_dir": str(out_dir)}

    monkeypatch.setattr(fin, "verify_finalists", fake_verify)
    a, b = tmp_path / "a.hull.json", tmp_path / "b.hull.json"
    for p in (a, b):
        p.write_text("{}")
    res = runner.invoke(
        app,
        ["verify-finalists", "--out-dir", str(tmp_path / "o"), "--baseline-hull", str(REPO_HULL), "--candidate", str(a), "--candidate", str(b), "--stage", "1"],
    )
    assert res.exit_code == 0, res.output
    assert seen["campaign_dir"] is None and seen["baseline_hull"] == REPO_HULL and seen["candidates"] == [a, b]
    assert "NOT RUN" in res.output


# --- stage 2 with no hull that cleared the bar, and seakeeping of such hulls as a report ---


def _uncleared_ranking(out: Path) -> dict[str, Any]:
    """A ranking on disk, against the repository baseline, in which no hull cleared the bar."""
    from rsi.baseline import load_baseline_reference

    stage1 = _stage1([("x1", False), ("x2", False)])
    stage1["baseline"] = {"design_hash": load_baseline_reference().design_hash, "is_repository_baseline": True}
    stage1["finalists"][0]["bar_failures"] = [
        "unseen_4grid: gain at 5.5 kn not above the bar in the level pose",
        "shifted_5grid: gain at 5.5 kn not above the bar in the running pose",
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / fin.STAGE1_FILE).write_text(json.dumps(stage1))
    return stage1


def test_stage2_alone_with_no_eligible_hull_says_so_and_does_not_claim_it_ran(tmp_path: Path) -> None:
    out = tmp_path / "out"
    _uncleared_ranking(out)
    log: list[str] = []

    def must_not_run(*args: Any) -> Any:
        raise AssertionError("seakeeping ran for a hull that did not clear the bar")

    summary = fin.verify_finalists(
        None, out, stage="2", candidates=[REPO_HULL], seakeeping_fn=must_not_run, gate_fn=must_not_run, log=log.append
    )
    # the log names the situation and each hull's reason
    text = "\n".join(log)
    assert "NO ELIGIBLE HULL" in text and "none of the 2 finalist(s) cleared the stage-1 drag bar" in text
    assert "x1: not eligible for stage 2: did not clear the drag bar in stage 1: unseen_4grid: gain at 5.5 kn" in text
    assert "running pose" in text and "x2: not eligible for stage 2" in text and "--seakeeping-for-uncleared" in text

    # the summary does not say that stage 1 or stage 2 ran
    assert summary["stages_requested"] == [2] and summary["stages_run"] == []
    assert summary["stage1_source"].startswith("read back")
    assert summary["stage2_status"] == "no_eligible_hull" and "NO ELIGIBLE HULL" in summary["stage2_note"]
    assert summary["stage2_run_for"] == [] and summary["stage2_report_only_for"] == []
    assert [n["candidate_id"] for n in summary["stage2_not_run_for"]] == ["x1", "x2"]
    assert "level pose" in summary["stage2_not_run_for"][0]["reason"]
    assert "loses at 5 kn" in summary["stage2_not_run_for"][1]["reason"]
    assert summary["verified"] == [] and summary["seakeeping_passed"] == [] and summary["seakeeping_failed"] == []
    for hull in summary["hulls"]:
        assert hull["stage2"] == "not_run" and hull["seakeeping"] == "not_run"
        assert hull["stage2_not_run_reason"].startswith(fin.NOT_CLEARED_REASON + ": ")
        assert hull["seakeeping_not_run_reason"] == fin.NOT_CLEARED_REASON
        assert "seakeeping not run" in hull["verdict"]
    assert "5.5 kn not above the bar in the level pose" in summary["hulls"][0]["verdict"]
    stage2 = summary["stage2"]
    assert stage2["eligible"] == [] and stage2["checked"] == [] and stage2["seakeeping_for_uncleared"] is False
    assert [n["candidate_id"] for n in stage2["not_eligible"]] == ["x1", "x2"]

    lines = "\n".join(fin.summary_lines(summary))
    assert "stage 2 had NO ELIGIBLE HULL" in lines and "verified: none" in lines and "--seakeeping-for-uncleared" in lines
    written = json.loads((out / fin.SUMMARY_FILE).read_text())
    assert written["stages_run"] == [] and written["stage2_status"] == "no_eligible_hull"
    assert written["hulls"][0]["stage2_not_run_reason"] == summary["hulls"][0]["stage2_not_run_reason"]


def test_stages_run_lists_only_what_ran(tmp_path: Path) -> None:
    calls: list[str] = []
    seak_fn, gate_fn = _stage2_stubs(set(), calls)
    none_cleared = _stage1([("x1", False)])
    both = fin.build_summary(none_cleared, fin.run_stage2(none_cleared, {}, tmp_path, object(), seakeeping_fn=seak_fn, gate_fn=gate_fn, log=lambda _: None))
    # --stage all behaves the same when no hull cleared the bar: stage 1 ran, stage 2 did not
    assert both["stages_requested"] == [1, 2] and both["stages_run"] == [1] and both["stage2_status"] == "no_eligible_hull"
    assert calls == []

    some = _stage1([("s1", True), ("x1", False)])
    stage2 = fin.run_stage2(some, {}, tmp_path, object(), seakeeping_fn=seak_fn, gate_fn=gate_fn, log=lambda _: None)
    ran = fin.build_summary(some, stage2)
    assert ran["stages_run"] == [1, 2] and ran["stage2_status"] == "run" and ran["stage2_run_for"] == ["s1"]
    assert fin.build_summary(some, stage2, stage="2")["stages_run"] == [2]
    by_cid = {h["candidate_id"]: h for h in ran["hulls"]}
    assert by_cid["s1"]["stage2"] == "run" and by_cid["x1"]["stage2"] == "not_run"
    assert "NO ELIGIBLE" not in "\n".join(fin.summary_lines(ran))
    only1 = fin.build_summary(some, None, stage="1")
    assert only1["stages_run"] == [1] and only1["stage2_status"] == "not_requested"
    assert {h["candidate_id"]: h["stage2_not_run_reason"] for h in only1["hulls"]}["s1"] == fin.STAGE1_ONLY_REASON


def test_seakeeping_for_uncleared_is_a_report_and_verifies_nothing(tmp_path: Path) -> None:
    out = tmp_path / "out"
    _uncleared_ranking(out)
    calls: list[str] = []
    log: list[str] = []
    seak_fn, gate_fn = _stage2_stubs({"x2"}, calls)

    def seak_rows(hull_path: Path, work_dir: Path, baseline: Any, n_jobs: int) -> _Seak:
        seak_fn(hull_path, work_dir, baseline, n_jobs)
        return _SeakRows(rows=tuple(_seak_rows({(5.5, "head"): {"seat_acc_rms_ms2": 1.10}})))

    summary = fin.verify_finalists(
        None, out, stage="2", candidates=[REPO_HULL], seakeeping_for_uncleared=True,
        seakeeping_fn=seak_rows, gate_fn=gate_fn, log=log.append,
    )
    assert calls == ["x1", "x2"], "the seakeeping of the hulls that did not clear the bar was computed"
    text = "\n".join(log)
    assert "NO ELIGIBLE HULL" in text and "REPORT ONLY" in text and "NOT VERIFIED" in text
    assert "change against the comparison baseline" in text

    stage2 = summary["stage2"]
    assert stage2["seakeeping_for_uncleared"] is True and stage2["eligible"] == []
    assert stage2["passed"] == [] and stage2["failed"] == [], "a report is neither a pass nor a fail of stage 2"
    assert stage2["report_only_passed"] == ["x1"] and stage2["report_only_failed"] == ["x2"]
    assert all(c["report_only"] is True for c in stage2["checked"])
    assert stage2["checked"][0]["seakeeping_vs_baseline"]["conditions"], "the change against the baseline is reported"

    assert summary["stages_run"] == [2] and summary["stage2_status"] == "report_only"
    assert summary["stage2_run_for"] == [] and summary["stage2_report_only_for"] == ["x1", "x2"]
    assert summary["verified"] == [] and summary["seakeeping_passed"] == [] and summary["seakeeping_failed"] == []
    assert summary["seakeeping_not_run"] == [] and summary["cleared_bar"] == []
    assert summary["seakeeping_report_only"] == [
        {"candidate_id": "x1", "gates": "passed"},
        {"candidate_id": "x2", "gates": "failed"},
    ]
    x1, x2 = summary["hulls"]
    assert x1["stage2"] == "report_only" and x1["seakeeping"] == "report_only_passed" and x1["clears_bar"] is False
    assert "NOT VERIFIED" in x1["verdict"] and "report only" in x1["verdict"] and "not resolved" in x1["verdict"]
    assert x1["seakeeping_worst_vs_baseline"], "numbers for a held hull"
    assert x2["seakeeping"] == "report_only_failed" and x2["seakeeping_violations"] == ["seakeeping_bow_dip"]
    assert "FAILED (seakeeping_bow_dip)" in x2["verdict"]
    lines = "\n".join(fin.summary_lines(summary))
    assert "report only (not verified): 2" in lines and "verified: none" in lines and "NO ELIGIBLE HULL" in lines
    assert "worst against the baseline" in lines

    # promote reads the hull's bar verdict, which a report does not change
    assert json.loads((out / fin.SUMMARY_FILE).read_text())["hulls"][0]["clears_bar"] is False


def test_report_only_hulls_do_not_count_as_passes(tmp_path: Path) -> None:
    stage1 = _stage1([("s1", True), ("s2", True), ("x1", False)])
    calls: list[str] = []
    seak_fn, gate_fn = _stage2_stubs(set(), calls)
    stage2 = fin.run_stage2(
        stage1, {}, tmp_path, object(), stop_after_passes=1, seakeeping_for_uncleared=True,
        seakeeping_fn=seak_fn, gate_fn=gate_fn, log=lambda _: None,
    )
    assert calls == ["s1", "x1"], "eligible hulls first; the stop applies to them only"
    assert stage2["passed"] == ["s1"] and stage2["report_only_passed"] == ["x1"]
    assert [n["candidate_id"] for n in stage2["not_run"]] == ["s2"]
    summary = fin.build_summary(stage1, stage2)
    assert summary["verified"] == ["s1"] and summary["stage2_status"] == "run"
    assert summary["stage2_run_for"] == ["s1"] and summary["stage2_report_only_for"] == ["x1"]
    # without the option nothing changes for a hull that did not clear the bar
    calls.clear()
    plain = fin.run_stage2(stage1, {}, tmp_path, object(), seakeeping_fn=seak_fn, gate_fn=gate_fn, log=lambda _: None)
    assert calls == ["s1", "s2"] and plain["report_only_passed"] == [] and plain["seakeeping_for_uncleared"] is False


def test_cli_stage2_with_no_eligible_hull_exits_as_stage_all_does(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    stage1 = _stage1([("x1", False)])

    def fake_verify(campaign_dir: Any, out_dir: Any, **kw: Any) -> dict[str, Any]:
        seen.update(kw)
        stage2 = fin.run_stage2(stage1, {}, tmp_path, object(), log=kw["log"])
        return {**fin.build_summary(stage1, stage2, stage=kw["stage"]), "out_dir": str(out_dir)}

    monkeypatch.setattr(fin, "verify_finalists", fake_verify)
    runner = CliRunner()
    base = ["verify-finalists", "--out-dir", str(tmp_path / "o"), "--candidate", str(REPO_HULL)]
    codes = {}
    for stage in ("2", "all"):
        res = runner.invoke(app, [*base, "--stage", stage])
        codes[stage] = res.exit_code
        assert "NO ELIGIBLE HULL" in res.output and "x1: not eligible for stage 2" in res.output
        assert "stage 2 had NO ELIGIBLE HULL" in res.output and "verified: none" in res.output
        assert seen["seakeeping_for_uncleared"] is False
    assert codes == {"2": 0, "all": 0}, "a completed run exits 0; 'verified' in the summary says what was verified"
    res = runner.invoke(app, [*base, "--stage", "2", "--seakeeping-for-uncleared"])
    assert res.exit_code == 0 and seen["seakeeping_for_uncleared"] is True
    res = runner.invoke(app, [*base, "--stage", "1", "--seakeeping-for-uncleared"])
    assert res.exit_code == 2 and "needs stage 2" in res.output
    monkeypatch.undo()
    with pytest.raises(ValueError, match="needs stage 2"):
        fin.verify_finalists(None, tmp_path / "o", stage="1", candidates=[REPO_HULL], seakeeping_for_uncleared=True)
