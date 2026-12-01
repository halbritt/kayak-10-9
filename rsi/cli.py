"""Typer CLI for Kayak 10.9 Recursive Self-Improvement Environment."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Any

from pydantic import ValidationError
import typer

from rsi.baseline import load_baseline_reference
from rsi.diagnose import diagnose_candidate, diagnose_validation_error
from rsi.evaluator import evaluate_tier0_tier1
from rsi.fidelity import evaluate_tier2_seakeeping
from rsi.paired_cfd import CFD_MODES, DEFAULT_RERUN_FLAGGED, RERUN_SHIFTS_X_M, evaluate_tier2_cfd_mode
from rsi.gates import GateRelaxation, evaluate_gates
from rsi.genome import DesignSpace, hull_to_vector
from rsi.loop import (
    SEARCH_LOADS,
    CampaignConfig,
    ResumeStateError,
    load_campaign_status,
    parse_gpu_devices,
    run_campaign,
    run_smoke,
    write_json_atomic,
)
from rsi.promote import (
    augment_metrics_dict,
    build_hydro_3load_payload,
    compare_candidate,
    load_candidate_hull,
    promote_candidate,
)

ALLOW_FOREIGN_CFD_HELP = (
    "Accept a paired CFD result whose reference was built by another solver binary than the one "
    "that ran the candidate (different interFoam sha256), or by one that is not recorded. Without "
    "it such a result is reported with the finding cfd_reference_solver (no CFD result fails a "
    "hull since gates version 17). Recorded in the summary JSON "
    "(cfd_reference_solver, foreign_cfd_reference_allowed) and in the follow-up list"
)
CFD_MODE_HELP = (
    "Tier 2 CFD: 'paired' compares with the baseline on one mesh from one flow state; "
    "'cold' meshes the hull alone and runs it from rest. Reported only: since gates version 17 "
    "no CFD result fails a hull."
)
# compare and promote: free-surface CFD is not part of them unless asked for.
NO_CFD = "none"
REPORTED_CFD_MODES = (NO_CFD, *CFD_MODES)
REPORTED_CFD_MODE_HELP = (
    "Free-surface CFD to run and REPORT beside the gates: 'none' (default), 'paired' (against the "
    "baseline on one mesh from one flow state, with the solver identity of its reference) or 'cold'. "
    "Since gates version 17 its result never fails or blocks a hull: the paired screen cannot "
    "measure differences of the size a search works with"
)

app = typer.Typer(
    name="kayak109-rsi",
    help="Kayak 10.9 recursive self-improvement CLI.",
    no_args_is_help=True,
    add_completion=False,
)


def default_work_dir() -> Path:
    env_dir = os.environ.get("KAYAK109_WORK_DIR")
    if env_dir:
        return Path(env_dir)
    xdg = os.environ.get("XDG_CACHE_HOME")
    cache_base = Path(xdg) if xdg else (Path.home() / ".cache")
    return cache_base / "kayak-10-9" / "work"


def _resolve_work_dir(work_dir: Path | None) -> Path:
    return default_work_dir() if work_dir is None else Path(work_dir)


def _emit_output(
    payload: dict[str, Any],
    *,
    out: Path | None = None,
    json_out: Path | None = None,
    emit_json: bool = False,
    human_summary: str | None = None,
) -> None:
    targets: list[Path] = []
    if out is not None:
        targets.append(Path(out))
    if json_out is not None and Path(json_out) not in targets:
        targets.append(Path(json_out))
    for path in targets:
        write_json_atomic(path, payload)

    if emit_json or not targets:
        typer.echo(json.dumps(payload, indent=2, allow_nan=False))
    elif human_summary:
        typer.echo(human_summary)


def _err(msg: str, code: int = 1) -> None:
    typer.echo(f"Error: {msg}", err=True)
    raise typer.Exit(code=code)


@app.command()
def evaluate(
    hull: Annotated[Path, typer.Option("--hull", help="Path to candidate *.hull.json")],
    out: Annotated[Path | None, typer.Option("--out", help="Output JSON path")] = None,
    json_out: Annotated[Path | None, typer.Option("--json-out", help="Output JSON path alias")] = None,
    tier: Annotated[int, typer.Option("--tier", help="Evaluation tier: 1 or 2")] = 1,
    work_dir: Annotated[Path | None, typer.Option("--work-dir", help="SSD3 scratch work directory")] = None,
    emit_json: Annotated[bool, typer.Option("--json", help="Emit JSON to stdout")] = False,
    skip_resistance: Annotated[bool, typer.Option("--skip-resistance", help="Skip resistance curve")] = False,
    quick_tier2: Annotated[bool, typer.Option("--quick-tier2", help="Use quick subset for Capytaine Tier 2")] = False,
    cfd_dry_run: Annotated[bool, typer.Option("--cfd-dry-run", help="Stage OpenFOAM without solving")] = False,
    cfd_mode: Annotated[str, typer.Option("--cfd-mode", help=CFD_MODE_HELP)] = "paired",
    tier2_n_jobs: Annotated[int, typer.Option("--tier2-n-jobs", help="Capytaine worker threads")] = 12,
    gpu_device: Annotated[int | None, typer.Option("--gpu-device", help="CUDA device ID for Tier 1 panel solver")] = None,
) -> None:
    """Evaluate a hull JSON against Tier 0/1 (and optionally Tier 2) gates."""
    if tier not in (1, 2):
        _err(f"--tier must be 1 or 2, got {tier}", code=2)
    if cfd_mode not in CFD_MODES:
        _err(f"--cfd-mode must be one of {', '.join(CFD_MODES)}, got {cfd_mode}", code=2)
    if not hull.is_file():
        _err(f"Hull file not found: {hull}", code=2)

    work = _resolve_work_dir(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    baseline = load_baseline_reference()

    try:
        cand_hull = load_candidate_hull(hull)
    except ValidationError as exc:
        diag = diagnose_validation_error(exc)
        payload = {
            "command": "evaluate",
            "valid": False,
            "passed": False,
            "tier": tier,
            "hull_path": str(hull),
            "error": str(exc),
            "diagnostic": diag.to_dict(),
        }
        _emit_output(payload, out=out, json_out=json_out, emit_json=emit_json)
        raise typer.Exit(code=1) from exc
    except Exception as exc:  # noqa: BLE001
        _err(f"Failed to load hull JSON {hull}: {exc}", code=1)

    d_hash = cand_hull.design_hash()
    eval_dir = work / "evaluate" / d_hash.split(":")[-1][:16]
    if gpu_device is not None and gpu_device < 0:
        _err(f"--gpu-device must be >= 0, got {gpu_device}", code=2)
    metrics = evaluate_tier0_tier1(
        cand_hull,
        eval_dir,
        baseline,
        skip_resistance=skip_resistance,
        gpu_device=gpu_device,
    )

    seakeeping = None
    cfd = None
    if tier == 2 and metrics.valid:
        seakeeping = evaluate_tier2_seakeeping(
            cand_hull,
            eval_dir / "seakeeping",
            baseline,
            quick=quick_tier2,
            n_jobs=tier2_n_jobs,
        )
        cfd = evaluate_tier2_cfd_mode(
            cand_hull,
            eval_dir / "cfd",
            baseline,
            mode=cfd_mode,
            dry_run=cfd_dry_run,
        )

    gate_report = evaluate_gates(metrics, baseline, seakeeping=seakeeping, cfd=cfd)
    space = DesignSpace.default()
    vec: list[float] | None = None
    try:
        vec = hull_to_vector(cand_hull, space)
    except Exception:  # noqa: BLE001
        vec = None
    diagnostic = diagnose_candidate(
        metrics,
        gate_report,
        seakeeping=seakeeping,
        cfd=cfd,
        vector=vec,
        space=space,
    )

    tier2_exec_ok = True
    if tier == 2:
        tier2_exec_ok = bool(
            seakeeping is not None
            and seakeeping.valid
            and cfd is not None
            and cfd.valid
        )
    overall_valid = bool(metrics.valid and tier2_exec_ok)

    gates_dict = gate_report.to_dict()
    payload = {
        "command": "evaluate",
        "valid": overall_valid,
        "passed": gate_report.passed,
        "tier": tier,
        "hull_path": str(hull),
        "design_hash": d_hash,
        "metrics": augment_metrics_dict(metrics),
        "hydro_3load": build_hydro_3load_payload(metrics),
        "gates": gates_dict,
        "gate_report": gates_dict,
        "seakeeping": seakeeping.to_dict() if seakeeping is not None else None,
        "cfd": cfd.to_dict() if cfd is not None else None,
        "diagnostic": diagnostic.to_dict(),
    }
    _emit_output(
        payload,
        out=out,
        json_out=json_out,
        emit_json=emit_json,
        human_summary=(
            f"evaluate valid={overall_valid} passed={gate_report.passed} "
            f"SR_4in={metrics.sr_4in} USCA={metrics.usca_4in_pct}%"
        ),
    )
    if not overall_valid:
        raise typer.Exit(code=1)


@app.command()
def smoke(
    work_dir: Annotated[Path | None, typer.Option("--work-dir", help="SSD3 scratch work directory")] = None,
    out: Annotated[Path | None, typer.Option("--out", help="Output JSON path")] = None,
    json_out: Annotated[Path | None, typer.Option("--json-out", help="Output JSON path alias")] = None,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic RNG seed")] = 42,
    iterations: Annotated[int, typer.Option("--iterations", help="Smoke iterations (>= 1)")] = 2,
    population: Annotated[int, typer.Option("--population", help="Smoke population (>= 1)")] = 2,
    workers: Annotated[int, typer.Option("--workers", help="Parallel evaluation workers")] = 1,
    skip_resistance: Annotated[bool, typer.Option("--skip-resistance", help="Skip resistance curve")] = False,
    emit_json: Annotated[bool, typer.Option("--json", help="Emit JSON to stdout")] = False,
) -> None:
    """Run deterministic baseline + perturbation smoke verification."""
    if iterations < 1 or population < 1 or workers < 1:
        _err("iterations, population, and workers must be >= 1", code=2)
    work = _resolve_work_dir(work_dir)
    result = run_smoke(
        work,
        seed=seed,
        iterations=iterations,
        population=population,
        workers=workers,
        skip_resistance=skip_resistance,
    )
    payload = {"command": "smoke", **result.to_dict()}
    _emit_output(
        payload,
        out=out,
        json_out=json_out,
        emit_json=emit_json,
        human_summary=(
            f"smoke completed: evals={result.total_evaluations} "
            f"feasible={result.feasible_count} pareto={result.pareto_count}"
        ),
    )
    if result.feasible_count < 1:
        raise typer.Exit(code=1)


@app.command()
def run(
    iterations: Annotated[int, typer.Option("--iterations", help="Target total iterations (>= 1)")] = 5,
    population: Annotated[int, typer.Option("--population", help="Candidates per iteration (>= 1)")] = 6,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic RNG seed")] = 42,
    work_dir: Annotated[Path | None, typer.Option("--work-dir", help="SSD3 scratch work directory")] = None,
    tier2_top: Annotated[int, typer.Option("--tier2-top", help="Top Pareto hulls to verify with Tier 2")] = 0,
    workers: Annotated[int, typer.Option("--workers", help="Parallel Tier 0/1 workers")] = 1,
    resume: Annotated[bool, typer.Option("--resume", help="Resume from existing checkpoint in work_dir")] = False,
    seed_hull: Annotated[Path | None, typer.Option("--seed-hull", help="Optional starting hull JSON")] = None,
    out: Annotated[Path | None, typer.Option("--out", help="Output JSON path")] = None,
    json_out: Annotated[Path | None, typer.Option("--json-out", help="Output JSON path alias")] = None,
    emit_json: Annotated[bool, typer.Option("--json", help="Emit JSON to stdout")] = False,
    quick_tier2: Annotated[bool, typer.Option("--quick-tier2", help="Use quick subset for Capytaine Tier 2")] = False,
    cfd_dry_run: Annotated[bool, typer.Option("--cfd-dry-run", help="Stage OpenFOAM without solving")] = False,
    cfd_mode: Annotated[str, typer.Option("--cfd-mode", help=CFD_MODE_HELP)] = "paired",
    skip_resistance: Annotated[bool, typer.Option("--skip-resistance", help="Skip resistance curve")] = False,
    tier2_n_jobs: Annotated[int, typer.Option("--tier2-n-jobs", help="Capytaine worker threads")] = 12,
    freeze_group: Annotated[
        list[str] | None,
        typer.Option("--freeze-group", help="Parameter group(s) to hold fixed at initial/seed values"),
    ] = None,
    gpu_devices: Annotated[
        str | None,
        typer.Option("--gpu-devices", help="Comma-separated CUDA device IDs for panel solver (e.g. '0' or '0,1')"),
    ] = None,
    proposal_gate_repair: Annotated[
        bool,
        typer.Option("--proposal-gate-repair", help="Pre-screen and contract-repair geometrically invalid proposals before panel solve"),
    ] = False,
    stop_patience: Annotated[
        int,
        typer.Option("--stop-patience", help="Early-stop after this many iterations without --stop-min-gain-kn improvement (0 disables)"),
    ] = 0,
    stop_min_gain_kn: Annotated[
        float,
        typer.Option("--stop-min-gain-kn", help="Minimum speed_gain_kn improvement to reset --stop-patience"),
    ] = 0.0005,
    relax_gate: Annotated[
        str | None,
        typer.Option(
            "--relax-gate",
            help=(
                "Analysis-only gate-cost probe (promotion-ineligible): gate name to relax, or a "
                "comma-separated list of gate names"
            ),
        ),
    ] = None,
    relax_by: Annotated[
        str | None,
        typer.Option(
            "--relax-by",
            help=(
                "Analysis-only gate-cost probe: positive relaxation delta for --relax-gate in that "
                "gate's own unit, or a comma-separated list with one delta per gate"
            ),
        ),
    ] = None,
    search_loads: Annotated[
        str,
        typer.Option(
            "--search-loads",
            help=(
                "Loads whose panel-wave curve the search computes for each candidate. 'all': 225, 230 "
                "and 265 lb. 'gated': only the gated load (225 lb), about one third of the panel-solver "
                "time; the 230 and 265 lb speeds of the candidates are left empty in the ledger "
                "(panel_loads_skipped) and are computed by verify-finalists, compare and promote. The "
                "gates and the search read only 225 lb, so the search is the same, except that a hull "
                "the solver would refuse at 230 or 265 lb is found at verification instead of in the "
                "search. The baseline and the seed hull always get every load"
            ),
        ),
    ] = "all",
    wave_guide: Annotated[
        bool,
        typer.Option(
            "--wave-guide/--no-wave-guide",
            help=(
                "Start and step each candidate's running-pose iteration from the baseline's (gates "
                "version 18; on by default). The guides are made once per campaign and kept in "
                "<work_dir>/pose_guides.json. The baseline itself is always evaluated unguided"
            ),
        ),
    ] = True,
    reuse_lu: Annotated[
        bool,
        typer.Option(
            "--reuse-lu/--no-reuse-lu",
            help=(
                "Reuse LU factors across the poses of one speed (rsi.panel_batch; on by default since "
                "gates version 18). The baseline is always solved with fresh factorisations"
            ),
        ),
    ] = True,
    pose_guides: Annotated[
        Path | None,
        typer.Option(
            "--pose-guides",
            help=(
                "File of the pose guides (default <work_dir>/pose_guides.json). Stages and seed chains "
                "of one deep search can share one file; it is rebuilt when its key (solver files, grid, "
                "loads, speeds, baseline hull) does not match"
            ),
        ),
    ] = None,
) -> None:
    """Execute or resume a multi-iteration recursive self-improvement campaign."""
    if search_loads not in SEARCH_LOADS:
        _err(f"--search-loads must be one of {', '.join(SEARCH_LOADS)}, got {search_loads}", code=2)
    if iterations < 1 or population < 1 or tier2_top < 0 or workers < 1 or stop_patience < 0:
        _err("Invalid numeric campaign bounds", code=2)
    if (relax_gate is None) != (relax_by is None):
        _err("--relax-gate and --relax-by must be specified together", code=2)
    parsed_relaxation: GateRelaxation | None = None
    if relax_gate is not None and relax_by is not None:
        gate_names = [tok.strip() for tok in relax_gate.split(",")]
        delta_toks = [tok.strip() for tok in relax_by.split(",")]
        if len(gate_names) != len(delta_toks):
            _err(
                f"--relax-gate names {len(gate_names)} gates but --relax-by gives "
                f"{len(delta_toks)} deltas; the lists must have equal length",
                code=2,
            )
        try:
            parsed_relaxation = GateRelaxation(gate_names, [float(tok) for tok in delta_toks])
        except ValueError as exc:
            _err(f"Invalid --relax-gate/--relax-by: {exc}", code=2)
    try:
        parsed_gpu_devices = parse_gpu_devices(gpu_devices)
    except ValueError as exc:
        _err(str(exc), code=2)
    if cfd_mode not in CFD_MODES:
        _err(f"--cfd-mode must be one of {', '.join(CFD_MODES)}, got {cfd_mode}", code=2)
    if seed_hull is not None and not seed_hull.is_file():
        _err(f"Seed hull file not found: {seed_hull}", code=2)

    work = _resolve_work_dir(work_dir)
    cfg = CampaignConfig(
        iterations=iterations,
        population=population,
        seed=seed,
        work_dir=work,
        tier2_top=tier2_top,
        workers=workers,
        resume=resume,
        seed_hull_path=seed_hull,
        skip_resistance=skip_resistance,
        quick_tier2=quick_tier2,
        cfd_dry_run=cfd_dry_run,
        cfd_mode=cfd_mode,
        tier2_n_jobs=tier2_n_jobs,
        frozen_groups=tuple(freeze_group or ()),
        gpu_devices=parsed_gpu_devices,
        proposal_gate_repair=proposal_gate_repair,
        stop_patience_iters=stop_patience,
        stop_min_gain_kn=stop_min_gain_kn,
        gate_relaxation=parsed_relaxation,
        search_loads=search_loads,
        wave_guide=wave_guide,
        reuse_lu=reuse_lu,
        pose_guides_path=pose_guides,
    )
    try:
        result = run_campaign(cfg)
    except (ResumeStateError, FileNotFoundError, ValidationError, ValueError) as exc:
        _err(str(exc), code=1)

    payload = {"command": "run", **result.to_dict()}
    ws = result.wave_summary or {}
    wave_note = (
        f" gpu_fallbacks={ws.get('gpu_fallback_count', 0)} "
        f"panel_refused={ws.get('panel_wave_refused_count', 0)}"
    )
    _emit_output(
        payload,
        out=out,
        json_out=json_out,
        emit_json=emit_json,
        human_summary=(
            f"run completed: iters={result.completed_iterations}/{result.target_iterations} "
            f"evals={result.total_evaluations} feasible={result.feasible_count} "
            f"pareto={result.pareto_count} best={result.best_candidate_id}{wave_note}"
        ),
    )


@app.command()
def status(
    work_dir: Annotated[Path | None, typer.Option("--work-dir", help="SSD3 campaign work directory")] = None,
    emit_json: Annotated[bool, typer.Option("--json", help="Emit JSON to stdout")] = False,
    out: Annotated[Path | None, typer.Option("--out", help="Output JSON path")] = None,
    json_out: Annotated[Path | None, typer.Option("--json-out", help="Output JSON path alias")] = None,
) -> None:
    """Inspect durable campaign state, Pareto frontier, and best candidate."""
    work = _resolve_work_dir(work_dir)
    try:
        payload = load_campaign_status(work)
    except ResumeStateError as exc:
        _err(str(exc), code=1)

    ws = payload.get("wave_summary") or {}
    wave_note = (
        f" gpu_fallbacks={ws.get('gpu_fallback_count', 0)} "
        f"panel_refused={ws.get('panel_wave_refused_count', 0)}"
    )
    _emit_output(
        payload,
        out=out,
        json_out=json_out,
        emit_json=emit_json,
        human_summary=(
            f"status={payload['status']} iter={payload['completed_iterations']}/"
            f"{payload['target_iterations']} evals={payload['total_evaluations']} "
            f"feasible={payload['feasible_count']} pareto={payload['pareto_count']} "
            f"best={payload['best_candidate_id']}{wave_note}"
        ),
    )


@app.command()
def compare(
    candidate: Annotated[Path, typer.Option("--candidate", help="Candidate *.hull.json path")],
    work_dir: Annotated[Path | None, typer.Option("--work-dir", help="SSD3 scratch work directory")] = None,
    out: Annotated[Path | None, typer.Option("--out", help="Output JSON path")] = None,
    json_out: Annotated[Path | None, typer.Option("--json-out", help="Output JSON path alias")] = None,
    tier2: Annotated[bool, typer.Option("--tier2", help="Include Tier 2 Capytaine & OpenFOAM")] = False,
    quick_tier2: Annotated[bool, typer.Option("--quick-tier2", help="Use quick Capytaine subset")] = False,
    cfd_dry_run: Annotated[bool, typer.Option("--cfd-dry-run", help="Stage OpenFOAM without solving")] = False,
    cfd_mode: Annotated[str, typer.Option("--cfd-mode", help=REPORTED_CFD_MODE_HELP)] = NO_CFD,
    skip_resistance: Annotated[bool, typer.Option("--skip-resistance", help="Skip resistance curve")] = False,
    tier2_n_jobs: Annotated[int, typer.Option("--tier2-n-jobs", help="Capytaine worker threads")] = 12,
    allow_foreign_cfd_reference: Annotated[
        bool, typer.Option("--allow-foreign-cfd-reference", help=ALLOW_FOREIGN_CFD_HELP)
    ] = False,
    emit_json: Annotated[bool, typer.Option("--json", help="Emit JSON to stdout")] = False,
) -> None:
    """Compare a candidate hull against baseline v0.2.3 metrics and gates."""
    if not candidate.is_file():
        _err(f"Candidate file not found: {candidate}", code=2)
    if cfd_mode not in REPORTED_CFD_MODES:
        _err(f"--cfd-mode must be one of {', '.join(REPORTED_CFD_MODES)}, got {cfd_mode}", code=2)

    work = _resolve_work_dir(work_dir)
    baseline = load_baseline_reference()
    try:
        cand_hull = load_candidate_hull(candidate)
    except Exception as exc:  # noqa: BLE001
        _err(f"Invalid candidate hull JSON {candidate}: {exc}", code=1)

    report = compare_candidate(
        cand_hull,
        baseline,
        work,
        candidate_path=candidate,
        tier2=tier2,
        quick_seakeeping=quick_tier2,
        cfd_dry_run=cfd_dry_run,
        cfd_mode=None if cfd_mode == NO_CFD else cfd_mode,
        skip_resistance=skip_resistance,
        tier2_n_jobs=tier2_n_jobs,
        allow_foreign_cfd_reference=allow_foreign_cfd_reference,
    )
    payload = {"command": "compare", **report.to_dict()}
    solver_line = report.cfd_reference_solver_line()
    _emit_output(
        payload,
        out=out,
        json_out=json_out,
        emit_json=emit_json,
        human_summary=(
            f"compare passed={report.passed} promotion_eligible={report.promotion_eligible} "
            f"delta_SR={report.deltas['class_form']['sr_4in_exact']} "
            f"delta_speed_kn={report.deltas['kn_225']['mean_speed_gain_kn']}"
            + (f"\n{solver_line}" if solver_line else "")
        ),
    )

    # Tier 2 has run when the seakeeping gates have. CFD is reported when asked for and decides
    # nothing, so a CFD run that failed does not fail the command.
    tier2_exec_ok = True
    if tier2:
        tier2_exec_ok = bool(report.seakeeping is not None and report.seakeeping.valid)
    if not report.metrics.valid or not tier2_exec_ok:
        raise typer.Exit(code=1)


@app.command()
def promote(
    candidate: Annotated[Path, typer.Option("--candidate", help="Candidate *.hull.json path")],
    work_dir: Annotated[Path | None, typer.Option("--work-dir", help="SSD3 scratch work directory")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Check gates and preview without modifying repo")] = False,
    apply: Annotated[
        bool,
        typer.Option(
            "--apply",
            help="Atomically update hull/kayak-10-9.hull.json if all Tier 0/1+2 gates pass and "
            "--finalist-verification shows the unseen-grid drag check cleared",
        ),
    ] = False,
    finalist_verification: Annotated[
        Path | None,
        typer.Option(
            "--finalist-verification",
            help="finalist_verification.json (or panel_finalist_ranking.json) written by verify-finalists. "
            "--apply refuses unless it shows this candidate's design hash cleared the drag bar in both "
            "poses against the baseline now in the repository",
        ),
    ] = None,
    skip_unseen_grid_check: Annotated[
        bool,
        typer.Option(
            "--skip-unseen-grid-check",
            help="With --apply: apply without the unseen-grid drag check. Recorded in the summary JSON "
            "and in the follow-up list",
        ),
    ] = False,
    allow_foreign_cfd_reference: Annotated[
        bool, typer.Option("--allow-foreign-cfd-reference", help=ALLOW_FOREIGN_CFD_HELP)
    ] = False,
    tier2: Annotated[bool, typer.Option("--tier2", help="Run/verify Tier 2 Capytaine & OpenFOAM")] = False,
    quick_tier2: Annotated[bool, typer.Option("--quick-tier2", help="Use quick Capytaine subset (disallowed for --apply)")] = False,
    cfd_dry_run: Annotated[bool, typer.Option("--cfd-dry-run", help="Stage OpenFOAM only (disallowed for --apply)")] = False,
    cfd_mode: Annotated[str, typer.Option("--cfd-mode", help=REPORTED_CFD_MODE_HELP)] = NO_CFD,
    cfd_rerun_flagged: Annotated[
        int,
        typer.Option(
            "--cfd-rerun-flagged",
            min=0,
            max=len(RERUN_SHIFTS_X_M),
            help="Paired CFD: how often a speed whose run left the baseline's flow state is run again "
            "(skin moved a few micrometres along the stream). The speed is accepted only if a repeat "
            "stays in the baseline's flow state and settles; 0 never repeats",
        ),
    ] = DEFAULT_RERUN_FLAGGED,
    tier2_n_jobs: Annotated[int, typer.Option("--tier2-n-jobs", help="Capytaine worker threads")] = 12,
    refresh_references: Annotated[
        bool,
        typer.Option(
            "--refresh-references",
            help="With --apply: after the hull is replaced, run scripts/build_rsi_friction_reference.py "
            "and scripts/build_rsi_panel_wave_reference.py (minutes). Published data is never regenerated",
        ),
    ] = False,
    out: Annotated[Path | None, typer.Option("--out", help="Output JSON path")] = None,
    json_out: Annotated[Path | None, typer.Option("--json-out", help="Output JSON path alias")] = None,
    emit_json: Annotated[bool, typer.Option("--json", help="Emit JSON to stdout")] = False,
) -> None:
    """Safely verify and optionally promote a candidate hull to hull/kayak-10-9.hull.json.

    --apply replaces the hull file only; the summary then lists everything else that is derived
    from the baseline hull and the commands that regenerate it.

    The gates here do not include the finalist drag check (wave-field net drag at 60 and 80
    stations with its error; called the unseen-grid drag check since gates versions up to 16).
    --apply therefore also needs --finalist-verification (from verify-finalists, against the
    current baseline), or --skip-unseen-grid-check, which is recorded. A dry run reports the
    state of that check.

    Free-surface CFD is not part of promotion (gates version 17). --cfd-mode paired or cold runs
    it and reports its result; it never fails or blocks the hull.
    """
    if dry_run and apply:
        _err("Cannot pass both --dry-run and --apply", code=2)
    if skip_unseen_grid_check and not apply:
        _err("--skip-unseen-grid-check requires --apply", code=2)
    if finalist_verification is not None and not finalist_verification.is_file():
        _err(f"--finalist-verification file not found: {finalist_verification}", code=2)
    if refresh_references and not apply:
        _err("--refresh-references requires --apply", code=2)
    if not candidate.is_file():
        _err(f"Candidate file not found: {candidate}", code=2)
    if cfd_mode not in REPORTED_CFD_MODES:
        _err(f"--cfd-mode must be one of {', '.join(REPORTED_CFD_MODES)}, got {cfd_mode}", code=2)

    eff_dry_run = not apply
    work = _resolve_work_dir(work_dir)
    try:
        report = promote_candidate(
            candidate,
            work,
            dry_run=eff_dry_run,
            apply=apply,
            tier2=tier2,
            quick_seakeeping=quick_tier2,
            cfd_dry_run=cfd_dry_run,
            cfd_mode=None if cfd_mode == NO_CFD else cfd_mode,
            cfd_rerun_flagged=cfd_rerun_flagged,
            tier2_n_jobs=tier2_n_jobs,
            refresh_reference_files=refresh_references,
            finalist_verification=finalist_verification,
            skip_unseen_grid_check=skip_unseen_grid_check,
            allow_foreign_cfd_reference=allow_foreign_cfd_reference,
        )
    except Exception as exc:  # noqa: BLE001
        _err(f"Promotion check failed: {exc}", code=1)

    payload = {"command": "promote", **report.to_dict()}
    solver_line = report.comparison.cfd_reference_solver_line()
    follow_up = [report.unseen_grid_line(), *([solver_line] if solver_line else []), *report.follow_up_lines()]
    json_on_stdout = emit_json or (out is None and json_out is None)
    _emit_output(
        payload,
        out=out,
        json_out=json_out,
        emit_json=emit_json,
        human_summary="\n".join(
            [
                f"promote dry_run={report.dry_run} applied={report.applied} "
                f"passed={report.passed} eligible={report.promotion_eligible}: {report.reason}",
                *([] if json_on_stdout else follow_up),
            ]
        ),
    )
    if json_on_stdout:  # keep stdout parseable; the follow-up must still be seen
        for line in follow_up:
            typer.echo(line, err=True)

    if apply:
        if not report.applied:
            raise typer.Exit(code=1)
        if any(not run["ok"] for run in report.reference_refresh):
            _err("the hull was promoted, but a reference builder failed; see the follow-up list", code=1)
    else:
        if not report.comparison.metrics.valid or not report.passed:
            raise typer.Exit(code=1)


__all__ = ["app", "default_work_dir"]


@app.command("panel-wave")
def panel_wave(
    hull: Annotated[Path, typer.Option("--hull", help="Path to a *.hull.json")],
    baseline: Annotated[
        Path | None,
        typer.Option("--baseline", help="Second *.hull.json; differences are hull minus baseline"),
    ] = None,
    speed_kn: Annotated[list[float] | None, typer.Option("--speed-kn", help="Speed in knots (repeatable)")] = None,
    load_lb: Annotated[float, typer.Option("--load-lb", help="Displacement in pounds")] = 225.0,
    fixed: Annotated[bool, typer.Option("--fixed", help="Hold the static pose (no sinkage, no trim)")] = False,
    nx: Annotated[int, typer.Option("--nx", help="Panels along the waterline")] = 60,
    nz: Annotated[int, typer.Option("--nz", help="Panels along the girth of a half section")] = 8,
    ny: Annotated[int, typer.Option("--ny", help="Free-surface rows on one side")] = 36,
    half_width: Annotated[float, typer.Option("--half-width", help="Free-surface half width, waterline lengths")] = 0.6,
    downstream: Annotated[float, typer.Option("--downstream", help="Free surface behind the stern, waterline lengths")] = 0.5,
    end_cluster: Annotated[float, typer.Option("--end-cluster", help="Station clustering at the waterline ends, 0 to <1")] = 0.8,
    linearisation: Annotated[str, typer.Option("--linearisation", help="'dawson' or 'kelvin'")] = "dawson",
    farfield: Annotated[bool, typer.Option("--farfield", help="Also compute the control-surface estimate")] = False,
    backend: Annotated[str, typer.Option("--backend", help="'numpy' or 'cupy'")] = "numpy",
    out: Annotated[Path | None, typer.Option("--out", help="Output JSON path")] = None,
    emit_json: Annotated[bool, typer.Option("--json", help="Emit JSON to stdout")] = False,
) -> None:
    """Wave resistance of a hull from the free-surface panel solver, beside the Tier 1 parts.

    A diagnostic: it does not feed the gates, the campaign loop or promotion.
    """
    from rsi.panel_hull import evaluate_hull
    from rsi.panel_solver import PanelConfig

    for path in (hull, baseline):
        if path is not None and not path.is_file():
            _err(f"Hull file not found: {path}", code=2)
    if linearisation not in ("dawson", "kelvin"):
        _err(f"--linearisation must be 'dawson' or 'kelvin', got {linearisation}", code=2)
    if backend not in ("numpy", "cupy"):
        _err(f"--backend must be 'numpy' or 'cupy', got {backend}", code=2)
    speeds = list(speed_kn) if speed_kn else [5.5, 6.2]
    cfg = PanelConfig(
        nx_hull=nx,
        nz_hull=nz,
        ny_fs=ny,
        half_width=half_width,
        downstream=downstream if not farfield else max(downstream, 1.25),
        end_cluster=end_cluster,
        linearisation=linearisation,
        farfield=farfield,
    )
    try:
        report = evaluate_hull(
            hull, speeds, cfg, load_lb=load_lb, baseline_json=baseline, free=not fixed, backend=backend
        )
    except (ValueError, RuntimeError) as exc:
        _err(f"panel solve failed: {exc}", code=1)
    payload = {"command": "panel-wave", **report}
    lines = []
    for i, kn in enumerate(speeds):
        r = report["candidate"]["panel"][i]
        line = (
            f"{kn:g} kn: panel wave {r['rw_N']:.3f} N, Michell {report['candidate']['tier1']['michell_N'][i]:.3f} N, "
            f"friction {report['candidate']['tier1']['friction_by_position_N'][i]:.3f} N"
        )
        if "difference_N" in report:
            d = report["difference_N"][i]
            line += (
                f"; minus baseline: panel {d['panel_wave']:+.4f} N, Michell {d['michell_wave']:+.4f} N, "
                f"friction {d['friction_by_position']:+.4f} N"
            )
        lines.append(line)
    _emit_output(payload, out=out, emit_json=emit_json, human_summary="\n".join(lines))


@app.command("verify-finalists")
def verify_finalists_cmd(
    campaign_dir: Annotated[
        Path | None,
        typer.Option(
            "--campaign-dir",
            help="Campaign directory holding ledger.jsonl. Optional when --candidate and --out-dir are given",
        ),
    ] = None,
    top: Annotated[
        int,
        typer.Option("--top", help="Feasible hulls with the highest ledger speed gain to verify (not used with --candidate)"),
    ] = 10,
    baseline_hull: Annotated[
        Path | None,
        typer.Option(
            "--baseline-hull",
            help="Compare with this *.hull.json instead of the repository baseline, for example the "
            "previous baseline after a promotion. Its seakeeping is computed (Tier 2 cache) for the "
            "stage-2 changes. The summary records its design hash",
        ),
    ] = None,
    candidate: Annotated[
        list[Path] | None,
        typer.Option(
            "--candidate",
            help="A *.hull.json to verify (repeatable). With it the ledger's top hulls are not used; "
            "a file found in a campaign ledger keeps its candidate id and Tier 0/1 metrics",
        ),
    ] = None,
    out_dir: Annotated[
        Path | None,
        typer.Option("--out-dir", help="Output directory (default: <campaign-dir>/finalist_verification)"),
    ] = None,
    stage: Annotated[
        str,
        typer.Option(
            "--stage",
            help="'1': wave-field drag ranking only; '2': seakeeping gates from the ranking already "
            "in --out-dir; 'all': stage 1, then stage 2 for the hulls that cleared the drag bar",
        ),
    ] = "all",
    stop_after_passes: Annotated[
        int | None,
        typer.Option("--stop-after-passes", help="Stop stage 2 once this many hulls passed the seakeeping gates"),
    ] = None,
    seakeeping_for_uncleared: Annotated[
        bool,
        typer.Option(
            "--seakeeping-for-uncleared",
            help="Stage 2 also runs the seakeeping gates and the change against the comparison baseline "
            "for hulls that did NOT clear the drag bar. Report only: such a hull stays not verified, "
            "and promote does not accept it",
        ),
    ] = False,
    backend: Annotated[
        str,
        typer.Option(
            "--backend",
            help="Panel solver device. 'auto' uses the GPU only for grids that fit in the memory "
            "free now and the host for the rest; 'cupy' or 'numpy' force one",
        ),
    ] = "auto",
    cpu_workers: Annotated[int, typer.Option("--cpu-workers", help="Host processes for panel solves")] = 3,
    cpu_threads: Annotated[int, typer.Option("--cpu-threads", help="Threads per host process")] = 3,
    tier2_n_jobs: Annotated[int, typer.Option("--tier2-n-jobs", help="Capytaine worker threads")] = 8,
    emit_json: Annotated[bool, typer.Option("--json", help="Emit the summary JSON to stdout")] = False,
) -> None:
    """Re-measure a campaign's best hulls: net drag from the wave field first, then seakeeping.

    Stage 1 decides whether a hull is faster than the comparison baseline (the repository
    baseline, or --baseline-hull) and reads no seakeeping result: wave drag read from the wave
    field at 60 and 80 stations plus the friction debit, each hull at its own running pose and
    at level pose. The bar (0.05 N at 5.5 kn, no loss at 5.0 kn) is applied in the running pose
    to the value plus its error; a level-pose loss is flagged and fails nothing. It needs a GPU
    with about 7 GiB free; on the host it takes hours. Stage 2 runs the seakeeping
    gates (Epic 18X floor) only for the hulls that cleared the stage-1 bar, and reports each
    hull's change against the comparison baseline in every gated seakeeping measure. That change
    is reported only: it never fails a hull.

    If no hull cleared the bar, stage 2 has nothing to run: the output says so, with each hull's
    reason, and the exit code is 0 as for any completed run (read "verified" in the summary).
    --seakeeping-for-uncleared computes the seakeeping of such hulls anyway, as a report.

    promote --apply reads the result: pass it the finalist_verification.json written here.
    """
    from rsi import finalists as fin

    candidates = list(candidate or [])
    if campaign_dir is None and not candidates:
        _err("Give --campaign-dir, or --candidate with --out-dir", code=2)
    if campaign_dir is None and out_dir is None:
        _err("--out-dir is required when --campaign-dir is not given", code=2)
    if not candidates and not (campaign_dir / "ledger.jsonl").is_file():  # type: ignore[operator]
        _err(f"No ledger.jsonl in campaign directory {campaign_dir}", code=2)
    for label, path in [("--baseline-hull", baseline_hull), *(("--candidate", c) for c in candidates)]:
        if path is not None and not path.is_file():
            _err(f"{label} file not found: {path}", code=2)
    if stage not in fin.STAGES:
        _err(f"--stage must be one of {', '.join(fin.STAGES)}, got {stage}", code=2)
    if backend not in fin.BACKENDS:
        _err(f"--backend must be one of {', '.join(fin.BACKENDS)}, got {backend}", code=2)
    if seakeeping_for_uncleared and stage == "1":
        _err("--seakeeping-for-uncleared needs stage 2: use --stage all or --stage 2", code=2)
    if top < 1 or cpu_workers < 1 or cpu_threads < 1 or (stop_after_passes is not None and stop_after_passes < 1):
        _err("--top, --cpu-workers, --cpu-threads and --stop-after-passes must be at least 1", code=2)

    progress = (lambda msg: typer.echo(msg, err=True)) if emit_json else typer.echo
    try:
        summary = fin.verify_finalists(
            campaign_dir,
            out_dir,
            baseline_hull=baseline_hull,
            candidates=candidates,
            top=top,
            stage=stage,
            stop_after_passes=stop_after_passes,
            seakeeping_for_uncleared=seakeeping_for_uncleared,
            backend=backend,
            cpu_workers=cpu_workers,
            cpu_threads=cpu_threads,
            tier2_n_jobs=tier2_n_jobs,
            log=progress,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        _err(f"verify-finalists failed: {exc}", code=1)
    lines = fin.summary_lines(summary) + [f"wrote {Path(summary['out_dir']) / fin.SUMMARY_FILE}"]
    typer.echo(json.dumps(summary, indent=2, allow_nan=False) if emit_json else "\n".join(lines))


@app.command("stamp-cfd-reference")
def stamp_cfd_reference_cmd(
    reference_dir: Annotated[
        Path | None,
        typer.Option(
            "--reference-dir",
            help="A paired-CFD reference directory (cfdref_<key>). Default: the reference of the "
            "baseline now in the repository, under the reference root",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Overwrite an identity that names another binary, or stamp with another OpenFOAM path"),
    ] = False,
    emit_json: Annotated[bool, typer.Option("--json", help="Emit the result as JSON")] = False,
) -> None:
    """Record THIS host's solver binary in an existing paired-CFD reference (its meta.json).

    For a reference built before the solver identity was recorded: such a reference is "unknown"
    and promote/compare refuse its results without --allow-foreign-cfd-reference. Run this on the
    host that built the reference, with the OpenFOAM installation that built it. It records what
    this host runs now (interFoam sha256, Build string, package, platform, hostname) and cannot
    tell whether that binary is the one that ran then: that is yours to know. A reference copied
    to another host keeps the stamp, and is then refused there as built by a different binary.
    """
    from rsi.paired_cfd import current_reference_key, resolve_cfd_reference_root, stamp_reference_identity

    if reference_dir is None:
        reference_dir = resolve_cfd_reference_root() / current_reference_key(load_baseline_reference())
    try:
        result = stamp_reference_identity(reference_dir, force=force)
    except (ValueError, RuntimeError, OSError) as exc:
        _err(f"stamp-cfd-reference failed: {exc}", code=1)
    ident = result["solver_identity"]
    if emit_json:
        typer.echo(json.dumps({"command": "stamp-cfd-reference", **result}, indent=2, allow_nan=False))
        return
    typer.echo(
        f"{result['reference_dir']}: "
        + ("recorded" if result["changed"] else "already records")
        + f" interFoam sha256 {ident['interfoam_sha256']} (Build {ident.get('build')}, {ident.get('package')}, "
        f"{ident.get('platform')}, host {ident.get('hostname')})"
    )


if __name__ == "__main__":
    app()
