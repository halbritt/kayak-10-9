"""Tier 2 CFD as a paired comparison: baseline and candidate on one mesh, from one flow state.

The cold-start screen (``rsi.fidelity.evaluate_tier2_cfd``) meshes every hull separately and starts
every run from rest. Its 500-step reading sits on a start-up transient of more than 1 N that differs
from hull to hull, and separate meshes differ by cut-cell pattern. Measured on 2026-11-26: the same
candidate read +0.56 N against v0.2.3 over steps 350-500 and -0.13 N over steps 1500-2000.

Here the baseline is run once from rest for ``ref_steps`` and then settled for ``settle_steps``
with the water level pinned at the outlet and a sponge at both ends of the tank (the reference
state). To judge a
candidate, the reference mesh is moved onto the candidate's skin (``openfoam_morph``), the
candidate continues from the reference flow state for ``pair_steps``, and its drag history is
compared step for step with the baseline continued from the same state for the same steps. Mesh
connectivity, wall spacing and decomposition are common to both. Drift in the reference can still
bias the difference if the two flows respond at different rates.

Why the settling: the start from rest leaves the tank's water level and waves several metres long
in motion. 1 mm of level is 15.6 N of vertical force, and a surface slope of 1 mm per metre over
the hull is 1 N of drag (the boat's weight times the slope). With the case's own outlet (mean
velocity prescribed, level free) v0.2.3's drag went from 18.2 N to 15.5 N between steps 2050 and
2400 and back to 18.3 N by 3600. A difference taken while the baseline moves 0.01 N per step is
contaminated by any lag between the two runs. Damping vertical velocity in zones did not help:
long waves are nearly horizontal motion. The excursion also appeared with the outlet level pinned
from the start. Its cause remains open.

A candidate must come from the same parametric surface as the baseline (same STL topology).
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from kayakgen.model.hull import Hull

from rsi.baseline import BaselineReference
from rsi.fidelity import (
    CfdMetrics,
    _atomic_write_json,
    _ensure_cad_on_path,
    evaluate_tier2_cfd,
    openfoam_bashrc_present,
    openfoam_case_runner,
    resolve_openfoam_bashrc,
    resolve_tier2_cache_root,
    stage_openfoam_case,
    stage_posed_hull_stl,
)

# In every cache key. Raise it whenever a change in this file alters what a reference or a pair
# result holds (stages, text edits of case files, the difference itself); the keys do not hash this
# file, because a reference costs hours and a comment must not discard it.
PAIRED_SCHEMA_VERSION = 1
PAIRED_MODE = "paired_warm_start"
COLD_MODE = "cold_start"
# What a caller asks for: "paired" (default) or "cold" (each hull meshed alone and run from rest).
CFD_MODES = ("paired", "cold")
HULL_NAME = "candidate"
_CONSTANT_FILES = ("g", "transportProperties", "turbulenceProperties")
# Sponge at both ends of the tank of cad/openfoam_dicts.py (x = -8..13.12, hull at x = -2.74..2.74):
# velocity is pulled towards the uniform stream at a rate w * frequency * blend, where blend rises
# from 0 at radius1 to 1 at radius2 from the origin, the middle of the tank. Damping therefore
# starts at x = -5.04 and x = 10.16 and is full at the inlet and the outlet.
SPONGE_ORIGIN = (2.56, 0.0, 0.0)
SPONGE_RADIUS1_M = 7.6
SPONGE_RADIUS2_M = 10.56
SPONGE_W = 20
REFERENCE_VELOCITY_FIELD = "URef"
KNOT_MPS = 0.514444

# --- Branch change: the candidate's flow leaves the baseline's flow state -----------------------
# A paired difference is a measurement only while both runs stay in the same flow state. In one of
# seven kept 5.5 kn pairs (k109_rsi_v13_cloud promote_stage06, hull db34f5374425b29c, 2026-11-28)
# the candidate left it between steps 4386 and 4600: pressure drag -0.6 N, vertical force -10 N,
# pitch moment -10 N.m, cell-mean k -14 %, while a sibling hull 0.06 mm away (promote_stage05,
# 096b37dcb356d66f) stayed. That reading is a failed measurement, not hull physics.
#
# Three indicators, all on candidate minus baseline at matching steps over the last tail_steps
# (600), from force.dat and moment.dat:
#   * drift of the vertical-force difference (second half of the tail minus the first);
#   * drift of the pitch-moment difference (same halves);
#   * the largest move between adjacent BRANCH_BLOCK_STEPS-step means of the drag difference.
# Measured with this code on the stored histories of all seven kept pairs, both speeds
# (tests/fixtures/paired_cfd_branch_pairs.json holds their 100-step means; diagnosis scripts in
# ~/.cache/kayak-10-9/cfd-jump-diagnosis/, t9_detector.py):
#
#                             failed pair   largest of the other 13 pair runs
#   vertical-force drift         -7.59 N    +1.78 N   (5.5 kn; 6.2 kn at most 0.31 N)
#   pitch-moment drift           -6.63 N.m  +1.06 N.m (5.5 kn; 6.2 kn at most 0.36 N.m)
#   100-step drag move            0.538 N    0.154 N  (5.5 kn; 6.2 kn at most 0.031 N)
#
# Each limit sits near the geometric middle of its gap, so that it is about twice the largest
# value of a run that stayed and about half the value of the run that left:
#   4.0 N    = 2.2 x 1.78 N    = 7.59 N    / 1.9
#   2.5 N.m  = 2.4 x 1.06 N.m  = 6.63 N.m  / 2.7
#   0.30 N   = 1.9 x 0.154 N   = 0.538 N   / 1.8
# A speed is flagged when any one indicator exceeds its limit: a wrongly flagged speed costs one
# repeat run, an unflagged branch change is a wrong drag reading. The limits rest on one failed
# pair and are not hull tolerances; change them only with new measured pairs, never to get a hull
# through. The mean vertical-force and pitch-moment differences do not separate the failed pair
# (they range over -2.5..+0.8 N and -5.7..+11.9 N.m between hulls that stayed), so a change of
# flow state that is complete before the tail begins is not seen by these indicators.
BRANCH_BLOCK_STEPS = 100
BRANCH_VERTICAL_DRIFT_LIMIT_N = 4.0
BRANCH_PITCH_DRIFT_LIMIT_NM = 2.5
BRANCH_BLOCK_JUMP_LIMIT_N = 0.30
# In the pair result key (not the reference key): a result stored before the indicators existed
# must not be read back as an unflagged one.
BRANCH_CHECK_VERSION = 1
# A flagged speed is run again with the candidate's skin moved rigidly along the stream (x) by
# these amounts, one per repeat, in this order. Why this mechanism: baseline state, mesh
# connectivity, decomposition and step numbers stay exactly those of the baseline's continuation,
# so the pairing is untouched (a new decomposition or a one-step offset would change it, and the
# reference keeps fields of the state step only). The tank is uniform along x between the sponges
# (which start 2.3 m ahead of and 7.4 m behind the hull), so a shift of micrometres changes no
# force by a measurable amount; a shift in z would change displacement (15.6 N per mm), one in y
# would break the symmetry plane. The shift is far below the 0.06 mm that separated the failed
# pair from its sibling. It is fixed, so a repeat gives the same result every time.
# Not yet run with the real solver: whether a shift this small is enough to keep a run from
# leaving the baseline's flow state is unverified.
RERUN_SHIFTS_X_M = (5.0e-6, -5.0e-6, 8.0e-6, -8.0e-6)
DEFAULT_RERUN_FLAGGED = 1
# |drag_delta_drift_N| a repeat must meet to be accepted; the same number as
# rsi.gates.CFD_PAIRED_DRIFT_TOL_N (tests/test_rsi_paired_cfd.py holds the two together).
RERUN_SETTLED_TOL_N = 0.15


@dataclass(frozen=True)
class PairedCfdSettings:
    """Everything a paired result depends on besides the two hulls."""

    speeds_kn: tuple[float, ...] = (5.5, 6.2)
    ref_steps: int = 2000  # steps of the baseline from rest, with the case's own settings
    settle_steps: int = 2000  # further steps with max_co and the settling treatment (see below)
    # Steps baseline and candidate both run from the reference state, and how many of the last of
    # them are averaged. The flow passes the hull once in about 300 steps at max_co 50, and the
    # baseline's drag swings about 0.3 N with a period near 300 steps; a lag between the two runs
    # then gives an error that averages out over whole periods. So: one pass discarded, two
    # periods averaged.
    pair_steps: int = 900
    tail_steps: int = 600
    np_ranks: int = 6
    # Settling treatment: the level is pinned at the outlet (p_rgh = 0, velocity and water fraction
    # free) and the end sponge runs at w * frequency, 3 per second at 0.15. 0 leaves the case's own
    # outlet and no sponge, and then no settling stage makes sense either.
    sponge_frequency: float = 0.15
    # Local-time-step Courant limit of the pair runs. The reference run from rest keeps the case's
    # own value (10). At 10 the step near the hull is about 3 ms and one pass of the hull takes
    # about 650 steps: 153 air cells over the bow wave are limited by the water they take in, and
    # the 5 % step smoothing spreads their limit over the whole hull. 50 raised the median step
    # 2.5 times and stayed stable; relaxing the smoothing to 0.2 diverged within 150 steps.
    max_co: float = 50.0
    morph_r0_m: float = 0.02
    morph_radius_m: float = 0.2

    def __post_init__(self) -> None:
        if not self.speeds_kn:
            raise ValueError("at least one speed is required")
        if self.ref_steps < 2 or self.pair_steps < 2 or self.np_ranks < 1:
            raise ValueError("ref_steps and pair_steps must be >= 2 and np_ranks >= 1")
        if self.settle_steps < 0 or self.sponge_frequency < 0.0:
            raise ValueError("settle_steps and sponge_frequency must not be negative")
        if (self.settle_steps > 0) != (self.sponge_frequency > 0.0):
            raise ValueError("settle_steps and sponge_frequency must be both zero or both positive")
        if self.max_co <= 0.0:
            raise ValueError("max_co must be positive")
        if not 2 <= self.tail_steps <= self.pair_steps or self.tail_steps % 2:
            raise ValueError("tail_steps must be even and between 2 and pair_steps")

    @property
    def state_step(self) -> int:
        """Step number of the reference state."""
        return self.ref_steps + self.settle_steps

    @property
    def end_step(self) -> int:
        """Step number at which a pair run ends."""
        return self.ref_steps + self.settle_steps + self.pair_steps


@dataclass(frozen=True)
class CfdReference:
    """The baseline's reference state and its continuation, on disk."""

    root: Path
    key: str
    key_obj: dict[str, Any]
    stl_path: Path
    posed: dict[str, Any]
    state_dirs: dict[str, Path]
    baseline_force_files: dict[str, Path]
    settle_drift_N: dict[str, float]
    # The solver binary that built this reference (``solver_identity``), or None when that is not
    # known: built before the identity was recorded and not stamped, or built in parts by
    # different binaries.
    solver_identity: dict[str, Any] | None = None


def resolve_cfd_reference_root() -> Path:
    """Where the baseline's reference lives. Not the result cache: it is a prerequisite that costs
    hours, so switching the result cache off must not make every candidate build its own."""
    env = os.environ.get("KAYAK_RSI_CFD_REFERENCE_ROOT", "").strip()
    if env:
        return Path(env)
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    return (Path(xdg) if xdg else Path.home() / ".cache") / "kayak-10-9" / "cfd-reference"


@contextlib.contextmanager
def _reference_lock(ref_root: Path) -> Any:
    """One builder at a time: a second process must not wipe a stage the first is running."""
    ref_root.mkdir(parents=True, exist_ok=True)
    with open(ref_root / ".lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _same_skin(stl_a: Path, stl_b: Path) -> bool:
    """Same triangles? The STL writer stamps the time into the header, so file hashes differ."""
    return Path(stl_a).read_bytes()[80:] == Path(stl_b).read_bytes()[80:]


def speed_key(speed_kn: float) -> str:
    return f"{speed_kn:.1f}kn"


def _speed_tag(speed_kn: float) -> str:
    return f"{speed_kn:.1f}kn".replace(".", "p")


def _run_tag(speed_kn: float) -> str:
    return f"run_{HULL_NAME}_{_speed_tag(speed_kn)}"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _source_digest(*module_names: str) -> str:
    _ensure_cad_on_path()
    import importlib

    h = hashlib.sha256()
    for name in module_names:
        h.update(Path(importlib.import_module(name).__file__).read_bytes())
    return h.hexdigest()[:16]


def _case_settings_digest() -> str:
    """Digest of what builds and runs the reference case, so a change there gets a new reference."""
    return _source_digest("openfoam_dicts", "run_openfoam_cfd")


def reference_key(
    baseline_design_hash: str,
    settings: PairedCfdSettings,
    bashrc: Path,
    mesh_resolution: tuple[int, int] = (441, 129),
) -> tuple[str, dict[str, Any]]:
    key_obj = {
        "solver": "openfoam_cfd_reference",
        "schema_version": PAIRED_SCHEMA_VERSION,
        "baseline_design_hash": baseline_design_hash,
        "speeds_kn": [float(s) for s in settings.speeds_kn],
        "ref_steps": int(settings.ref_steps),
        "settle_steps": int(settings.settle_steps),
        "pair_steps": int(settings.pair_steps),
        "max_co": float(settings.max_co),
        "sponge": [float(settings.sponge_frequency), SPONGE_W, list(SPONGE_ORIGIN), SPONGE_RADIUS1_M, SPONGE_RADIUS2_M],
        "outlet_pinned": settings.sponge_frequency > 0.0,
        "np_ranks": int(settings.np_ranks),
        "mesh_resolution": [int(mesh_resolution[0]), int(mesh_resolution[1])],
        "case_settings": _case_settings_digest(),
        "bashrc": str(bashrc),
    }
    digest = hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode("utf-8")).hexdigest()[:24]
    return f"cfdref_{digest}", key_obj


# --- Which solver binary built a reference, and which one ran a candidate -------------------------
# The reference key holds the OpenFOAM install path ("bashrc"), which does not identify the solver.
# On 2026-11-29 two hosts had the same path, the same package version (openfoam2606 2606.0~rc2-1)
# and the same "Build: _481094f-20260618", but different interFoam binaries (sha256 b1c3459610eab2ff
# on the Ubuntu 24.04 rented nodes, 9be7b1cf5d0da58a on proximal's Ubuntu 26.04 build). A reference
# copied from one to the other was accepted, and a candidate continuation was then paired with a
# baseline continuation computed by another binary.
#
# The key itself is unchanged, because a reference costs hours and those that exist must stay
# usable. Instead the reference's meta.json records ``solver_identity`` when it is built (every
# stage.json records the binary that ran that stage), a pair result records the binary that ran
# the candidate, and the two interFoam sha256 digests must be equal for the pair to count
# (rsi.gates, cfd_reference_solver). A reference without a recorded identity is "unknown", which is
# refused like a mismatch; ``stamp_reference_identity`` records it afterwards, on the host that
# built the reference. ``allow_foreign_reference`` accepts a mismatch or an unknown identity and
# is recorded in the result.
#
# A host whose own build differs can run the reference's binary in a container image
# (KAYAK_RSI_OPENFOAM_CONTAINER, cad/foam_exec.py, docker/openfoam2606-noble/); the identity is
# then that of the image's interFoam, read inside the image.
SOLVER_BINARY = "interFoam"
IDENTITY_MATCH = "match"
IDENTITY_MISMATCH = "mismatch"
IDENTITY_UNKNOWN = "unknown"
ALLOW_FOREIGN_FLAG = "--allow-foreign-cfd-reference"
STAMP_COMMAND = "python -m rsi stamp-cfd-reference"


def _foam_shell(bashrc: Path, shell_cmd: str, timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
    """Run a short shell command with the OpenFOAM environment of ``bashrc`` (on this host, or in
    the image of KAYAK_RSI_OPENFOAM_CONTAINER)."""
    _ensure_cad_on_path()
    from foam_exec import foam_argv

    return subprocess.run(
        foam_argv(bashrc, shell_cmd, 'setup=$1; cmd=$2; source "$setup" "" >/dev/null 2>&1; eval "$cmd"'),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


_CONTAINER_PROBE = (
    f'p=$(command -v {SOLVER_BINARY}) && p=$(readlink -f "$p") && [ -f "$p" ] || exit 3; '
    'echo "path=$p"; echo "sha256=$(sha256sum "$p" | cut -d" " -f1)"; '
    'echo "owner=$(dpkg-query -S "$p" 2>/dev/null | head -n1)"; '
    'name=$(dpkg-query -S "$p" 2>/dev/null | head -n1 | sed "s/: .*//; s/,.*//"); '
    '[ -n "$name" ] && echo "package=$(dpkg-query -W -f=\'${Package} ${Version}\' "$name")"; '
    'echo "os=$(. /etc/os-release && echo "$PRETTY_NAME")"; '
    f'{SOLVER_BINARY} -help 2>&1 | sed -n "s/^Build:[[:space:]]*/build=/p" | head -n1'
)


def _container_solver_identity(bashrc: str, image: str) -> tuple[tuple[str, Any], ...]:
    """The identity of the interFoam that ``bashrc`` resolves inside ``image``, read in the image."""
    from foam_exec import image_id

    found = _foam_shell(Path(bashrc), _CONTAINER_PROBE, timeout=300)
    fields = dict(ln.split("=", 1) for ln in found.stdout.splitlines() if "=" in ln)
    digest = fields.get("sha256", "")
    if found.returncode != 0 or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise RuntimeError(
            f"{SOLVER_BINARY} not found in the OpenFOAM environment of {bashrc} in container image {image} "
            f"(rc={found.returncode}): {(found.stderr or found.stdout).strip()[-400:]}"
        )
    return (
        ("binary", SOLVER_BINARY),
        ("interfoam_sha256", digest),
        ("interfoam_path", fields.get("path")),
        ("build", fields.get("build") or None),
        ("package", fields.get("package") or None),
        ("platform", f"{fields.get('os') or 'unknown OS'} in a container on {platform.platform()}"),
        ("hostname", socket.gethostname()),
        ("bashrc", str(bashrc)),
        ("container_image", image),
        ("container_image_id", image_id(image)),
    )


@lru_cache(maxsize=8)
def _solver_identity_cached(bashrc: str, image: str | None = None) -> tuple[tuple[str, Any], ...]:
    if image is not None:
        return _container_solver_identity(bashrc, image)
    found = _foam_shell(Path(bashrc), f'p=$(command -v {SOLVER_BINARY}) && readlink -f "$p"')
    lines = found.stdout.strip().splitlines()
    binary = Path(lines[-1]) if found.returncode == 0 and lines else None
    if binary is None or not binary.is_file():
        raise RuntimeError(f"{SOLVER_BINARY} not found in the OpenFOAM environment of {bashrc}")
    digest = hashlib.sha256()
    with open(binary, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    build: str | None = None
    package: str | None = None
    try:  # the banner the solver prints: "Build: _481094f-20260618"
        banner = _foam_shell(Path(bashrc), f"{SOLVER_BINARY} -help 2>&1")
        match = re.search(r"^Build:\s*(\S.*?)\s*$", banner.stdout, re.M)
        build = match.group(1) if match else None
    except (OSError, subprocess.SubprocessError):
        pass
    try:  # Debian package that owns the binary, where there is one
        owner = subprocess.run(["dpkg-query", "-S", str(binary)], capture_output=True, text=True, timeout=30, check=False)
        if owner.returncode == 0 and ":" in owner.stdout:
            name = owner.stdout.split(": ", 1)[0].split(",")[0].strip()
            ver = subprocess.run(
                ["dpkg-query", "-W", "-f=${Package} ${Version}", name], capture_output=True, text=True, timeout=30, check=False
            )
            package = ver.stdout.strip() or None if ver.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        pass
    return (
        ("binary", SOLVER_BINARY),
        ("interfoam_sha256", digest.hexdigest()),
        ("interfoam_path", str(binary)),
        ("build", build),
        ("package", package),
        ("platform", platform.platform()),
        ("hostname", socket.gethostname()),
        ("bashrc", str(bashrc)),
    )


def solver_identity(bashrc: Path) -> dict[str, Any]:
    """Which solver this host runs for the OpenFOAM environment of ``bashrc``.

    ``interfoam_sha256`` (the digest of the interFoam executable the environment resolves) is
    what two identities are compared by. ``build`` (the solver's "Build:" banner), ``package``
    (the Debian package and version that own the binary), ``platform`` and ``hostname`` say where
    it came from; they were equal on two hosts whose binaries differed, so they decide nothing.
    The digest covers the executable only, not the OpenFOAM libraries it loads. Raises
    RuntimeError when the environment has no interFoam.

    With KAYAK_RSI_OPENFOAM_CONTAINER set (cad/foam_exec.py) the solver is the one in that image,
    whose digest is computed inside the image; ``container_image`` and ``container_image_id`` then
    say which image it was.
    """
    _ensure_cad_on_path()
    from foam_exec import container_image

    return dict(_solver_identity_cached(str(bashrc), container_image()))


def identity_digest(identity: Any) -> str | None:
    """The interFoam sha256 of a recorded identity, or None when it holds none."""
    digest = identity.get("interfoam_sha256") if isinstance(identity, dict) else None
    return digest if isinstance(digest, str) and digest else None


def _host_identity(bashrc: Path) -> tuple[dict[str, Any] | None, str | None]:
    """This host's solver identity, or (None, why it could not be read)."""
    try:
        return solver_identity(bashrc), None
    except Exception as exc:  # noqa: BLE001 - no solver, no bash: the pair is then "unknown"
        return None, f"{type(exc).__name__}: {exc}"


def read_reference_identity(ref_dir: Path) -> dict[str, Any] | None:
    """The solver identity recorded in a reference's meta.json, or None (identity unknown)."""
    meta = _read_stage(Path(ref_dir) / "meta.json") or {}
    ident = meta.get("solver_identity")
    return dict(ident) if identity_digest(ident) is not None else None


def _describe_identity(identity: Any) -> str:
    digest = identity_digest(identity)
    if digest is None:
        return "not recorded"
    extra = [str(identity[k]) for k in ("build", "package", "platform", "hostname") if identity.get(k)]
    return f"interFoam sha256 {digest}" + (f" ({', '.join(extra)})" if extra else "")


def identity_check(
    ref_key: str,
    reference: dict[str, Any] | None,
    candidate: dict[str, Any] | None,
    *,
    candidate_note: str | None = None,
) -> dict[str, Any]:
    """Compare the binary that built a reference with the binary that ran (or will run) a candidate.

    ``status`` is "match" when both interFoam digests are recorded and equal, "mismatch" when
    both are recorded and differ, and "unknown" when either is missing. ``detail`` is the
    sentence shown to the user; it names both digests.
    """
    ref_sha, cand_sha = identity_digest(reference), identity_digest(candidate)
    both = f"reference: {_describe_identity(reference)}; candidate run: {_describe_identity(candidate)}"
    if ref_sha is not None and ref_sha == cand_sha:
        status, detail = IDENTITY_MATCH, f"paired-CFD reference {ref_key} and the candidate run used the same solver binary ({both})"
    elif ref_sha is not None and cand_sha is not None:
        status = IDENTITY_MISMATCH
        detail = (
            f"paired-CFD reference {ref_key} was built by a different solver binary than the one that "
            f"ran the candidate ({both}). A difference between two binaries' continuations is not a "
            f"measurement of the hull: run the pair on the host that built the reference, rebuild the "
            f"reference here, or accept it with {ALLOW_FOREIGN_FLAG} (recorded)"
        )
    else:
        status = IDENTITY_UNKNOWN
        missing = []
        if ref_sha is None:
            missing.append(
                "the reference does not record the solver binary that built it "
                f"(record it on the host that built it: {STAMP_COMMAND})"
            )
        if cand_sha is None:
            missing.append(candidate_note or "the solver binary that ran the candidate is not recorded")
        detail = (
            f"paired-CFD reference {ref_key}: solver identity UNKNOWN ({both}): {'; '.join(missing)}. "
            f"Whether baseline and candidate were computed by the same binary cannot be shown; "
            f"accept it with {ALLOW_FOREIGN_FLAG} (recorded)"
        )
    return {
        "reference_key": ref_key,
        "status": status,
        "reference_interfoam_sha256": ref_sha,
        "candidate_interfoam_sha256": cand_sha,
        "reference": dict(reference) if ref_sha is not None else None,
        "candidate": dict(candidate) if cand_sha is not None else None,
        "detail": detail,
    }


def _identity_block(check: dict[str, Any], allow_foreign: bool) -> dict[str, Any]:
    """What a pair result stores under ``mesh_info["solver_identity"]``."""
    return {**check, "foreign_reference_allowed": bool(allow_foreign and check["status"] != IDENTITY_MATCH)}


def result_identity_status(cfd: CfdMetrics) -> dict[str, Any]:
    """The solver-identity verdict of a stored paired result, as rsi.gates judges it.

    A result stored before identities were recorded has no block: both digests are None and the
    status is "unknown". ``allowed`` says the result carries the recorded override.
    """
    info = cfd.mesh_info if isinstance(cfd.mesh_info, dict) else {}
    block = info.get("solver_identity")
    block = block if isinstance(block, dict) else {}
    ref_sha = block.get("reference_interfoam_sha256")
    cand_sha = block.get("candidate_interfoam_sha256")
    ref_sha = ref_sha if isinstance(ref_sha, str) and ref_sha else None
    cand_sha = cand_sha if isinstance(cand_sha, str) and cand_sha else None
    if ref_sha is not None and ref_sha == cand_sha:
        status = IDENTITY_MATCH
    elif ref_sha is not None and cand_sha is not None:
        status = IDENTITY_MISMATCH
    else:
        status = IDENTITY_UNKNOWN
    return {
        "reference_key": info.get("reference"),
        "status": status,
        "reference_interfoam_sha256": ref_sha,
        "candidate_interfoam_sha256": cand_sha,
        "allowed": bool(status != IDENTITY_MATCH and block.get("foreign_reference_allowed") is True),
        "detail": block.get("detail")
        or "the stored paired result records no solver identity (it was computed before identities were recorded)",
    }


def allow_foreign_reference(cfd: CfdMetrics) -> CfdMetrics:
    """``cfd`` with the override recorded, for a paired result whose identities do not match.

    This is what ``--allow-foreign-cfd-reference`` does to a result that was read back from disk
    instead of being computed. A matching result, and anything but a valid paired result, is
    returned as it is.
    """
    if cfd.mode != PAIRED_MODE or not cfd.valid or cfd.dry_run:
        return cfd
    verdict = result_identity_status(cfd)
    if verdict["status"] == IDENTITY_MATCH:
        return cfd
    info = dict(cfd.mesh_info) if isinstance(cfd.mesh_info, dict) else {}
    block = dict(info["solver_identity"]) if isinstance(info.get("solver_identity"), dict) else {}
    block.update(
        {
            "status": verdict["status"],
            "reference_interfoam_sha256": verdict["reference_interfoam_sha256"],
            "candidate_interfoam_sha256": verdict["candidate_interfoam_sha256"],
            "detail": verdict["detail"],
            "foreign_reference_allowed": True,
        }
    )
    info["solver_identity"] = block
    return replace(cfd, mesh_info=info)


def clear_foreign_allowance(cfd: CfdMetrics) -> CfdMetrics:
    """``cfd`` without a recorded override. The override belongs to the invocation that asked for
    it: a result read back from disk must not carry an earlier invocation's into the gates."""
    info = cfd.mesh_info if isinstance(cfd.mesh_info, dict) else None
    block = info.get("solver_identity") if info is not None else None
    if not isinstance(block, dict) or not block.get("foreign_reference_allowed"):
        return cfd
    return replace(cfd, mesh_info={**info, "solver_identity": {**block, "foreign_reference_allowed": False}})


def stamp_reference_identity(ref_dir: Path, bashrc: Path | None = None, *, force: bool = False) -> dict[str, Any]:
    """Record THIS host's solver identity in an existing reference's meta.json.

    For a reference built before identities were recorded. Run it on the host that built the
    reference, with the OpenFOAM installation that built it: it records what this host runs
    today and cannot tell whether that is what ran then. Only meta.json changes; the key and the
    stages stay as they are. A reference that already records another binary is refused unless
    ``force`` is set. Returns ``{"reference_dir", "previous", "solver_identity", "changed"}``.
    """
    ref_dir = Path(ref_dir)
    meta_path = ref_dir / "meta.json"
    meta = _read_stage(meta_path)
    key_obj = (meta or {}).get("key")
    if meta is None or not isinstance(key_obj, dict) or key_obj.get("solver") != "openfoam_cfd_reference":
        raise ValueError(f"{ref_dir} is not a finished paired-CFD reference (no meta.json with a reference key)")
    resolved = resolve_openfoam_bashrc(bashrc)
    recorded_bashrc = key_obj.get("bashrc")
    if recorded_bashrc and str(resolved) != str(recorded_bashrc) and not force:
        raise ValueError(
            f"the reference was built with the OpenFOAM environment {recorded_bashrc}, not {resolved}; "
            "stamp it with that environment (or force)"
        )
    with _reference_lock(ref_dir):
        meta = _read_stage(meta_path) or meta
        previous = meta.get("solver_identity") if identity_digest(meta.get("solver_identity")) else None
        ident = solver_identity(resolved)
        if previous is not None and identity_digest(previous) != ident["interfoam_sha256"] and not force:
            raise ValueError(
                f"{ref_dir} already records {_describe_identity(previous)}; this host runs "
                f"{_describe_identity(ident)}. Not overwritten (force to overwrite)"
            )
        changed = previous is None or identity_digest(previous) != ident["interfoam_sha256"]
        if changed:
            stamped = {**ident, "source": "stamp", "stamped_utc": _utc_now()}
            _atomic_write_json(meta_path, {**meta, "solver_identity": stamped})
        else:
            stamped = dict(previous)  # type: ignore[arg-type]
    return {"reference_dir": str(ref_dir), "previous": previous, "solver_identity": stamped, "changed": changed}


def _pair_key(
    hull: Hull, ref_key: str, settings: PairedCfdSettings
) -> tuple[str, dict[str, Any]]:
    key_obj = {
        "solver": "openfoam_cfd_paired",
        "schema_version": PAIRED_SCHEMA_VERSION,
        "design_hash": hull.design_hash(),
        "reference": ref_key,
        "tail_steps": int(settings.tail_steps),
        "morph": asdict(_morph_settings(settings)),
        "morph_code": _source_digest("openfoam_morph"),
        "branch_check": BRANCH_CHECK_VERSION,
    }
    digest = hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode("utf-8")).hexdigest()[:24]
    return f"cfdpair_{digest}", key_obj


def _morph_settings(settings: PairedCfdSettings) -> Any:
    _ensure_cad_on_path()
    from openfoam_morph import MorphSettings

    return MorphSettings(r0_m=settings.morph_r0_m, radius_m=settings.morph_radius_m)


def _log_finished(log_path: Path, end_step: int) -> bool:
    if not log_path.is_file():
        return False
    txt = log_path.read_text(errors="replace")
    return bool(re.search(rf"^Time = {end_step}\s*$", txt, re.M) and re.search(r"^End\s*$", txt, re.M))


def _read_stage(path: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def read_force_history(force_dat: Path) -> dict[str, np.ndarray]:
    """Full-hull force history from a half-model ``force.dat``.

    ``total``, ``pressure`` and ``viscous`` are drag (x); ``vertical`` is the total force in z.
    """
    _ensure_cad_on_path()
    from run_openfoam_cfd import _parse_forces

    steps, fp, fv = _parse_forces(Path(force_dat))
    if len(steps) == 0:
        raise ValueError(f"empty force history in {force_dat}")
    return {
        "step": np.rint(steps).astype(int),
        "pressure": fp[:, 0],
        "viscous": fv[:, 0],
        "total": fp[:, 0] + fv[:, 0],
        "vertical": fp[:, 2] + fv[:, 2],
    }


def read_pair_history(force_dat: Path) -> dict[str, np.ndarray]:
    """``read_force_history`` plus ``pitch_moment``: the full-hull moment about y from the
    ``moment.dat`` the forces function object writes beside ``force.dat`` (same columns)."""
    _ensure_cad_on_path()
    from run_openfoam_cfd import _parse_forces

    out = read_force_history(force_dat)
    moment_dat = Path(force_dat).with_name("moment.dat")
    if not moment_dat.is_file():
        raise FileNotFoundError(f"no moment history beside {force_dat}")
    steps, mp, mv = _parse_forces(moment_dat)
    if len(steps) != len(out["step"]) or not np.array_equal(np.rint(steps).astype(int), out["step"]):
        raise ValueError(f"{moment_dat} does not cover the steps of {force_dat}")
    out["pitch_moment"] = mp[:, 1] + mv[:, 1]
    return out


def paired_force_delta(
    base: dict[str, np.ndarray], cand: dict[str, np.ndarray], tail_steps: int
) -> dict[str, Any]:
    """Candidate minus baseline at matching steps, averaged over the last ``tail_steps``.

    ``drag_delta_drift_N`` is the second half of the tail minus the first half: how much the
    difference was still moving when the run ended.
    """
    common, ib, ic = np.intersect1d(base["step"], cand["step"], return_indices=True)
    if len(common) < tail_steps:
        raise ValueError(
            f"baseline and candidate share {len(common)} steps; {tail_steps} are needed"
        )
    if common[-1] != base["step"][-1] or common[-1] != cand["step"][-1]:
        raise ValueError("baseline and candidate force histories do not end at the same step")
    ib, ic = ib[-tail_steps:], ic[-tail_steps:]
    d_tot = cand["total"][ic] - base["total"][ib]
    half = tail_steps // 2
    return {
        "drag_delta_N": float(d_tot.mean()),
        "drag_delta_pressure_N": float((cand["pressure"][ic] - base["pressure"][ib]).mean()),
        "drag_delta_viscous_N": float((cand["viscous"][ic] - base["viscous"][ib]).mean()),
        "drag_delta_drift_N": float(d_tot[half:].mean() - d_tot[:half].mean()),
        "drag_delta_std_N": float(d_tot.std()),
        "baseline_drag_N": float(base["total"][ib].mean()),
        "drag_total_N": float(cand["total"][ic].mean()),
        "drag_std_N": float(cand["total"][ic].std()),
        "first_step": int(common[-tail_steps]),
        "last_step": int(common[-1]),
    }


def branch_change_indicators(
    base: dict[str, np.ndarray], cand: dict[str, np.ndarray], tail_steps: int
) -> dict[str, Any]:
    """Did the candidate's flow leave the baseline's flow state during the averaging window?

    All three indicators are taken on candidate minus baseline at matching steps over the last
    ``tail_steps``. See ``BRANCH_*`` above for what they are and where the limits come from.
    ``drag_delta_block_jump_N`` is None when the tail holds fewer than two blocks; a history
    without ``vertical`` or ``pitch_moment`` is an error, never an unflagged result.
    """
    common, ib, ic = np.intersect1d(base["step"], cand["step"], return_indices=True)
    if len(common) < tail_steps:
        raise ValueError(
            f"baseline and candidate share {len(common)} steps; {tail_steps} are needed"
        )
    ib, ic = ib[-tail_steps:], ic[-tail_steps:]
    half = tail_steps // 2

    def _drift(name: str) -> float:
        d = cand[name][ic] - base[name][ib]
        return float(d[half:].mean() - d[:half].mean())

    vertical = _drift("vertical")
    pitch = _drift("pitch_moment")
    n_blocks = tail_steps // BRANCH_BLOCK_STEPS
    jump: float | None = None
    if n_blocks >= 2:
        d_tot = (cand["total"][ic] - base["total"][ib])[-n_blocks * BRANCH_BLOCK_STEPS :]
        means = d_tot.reshape(n_blocks, BRANCH_BLOCK_STEPS).mean(axis=1)
        jump = float(np.abs(np.diff(means)).max())
    values = (vertical, pitch) if jump is None else (vertical, pitch, jump)
    if not all(np.isfinite(v) for v in values):
        raise ValueError("force or moment history is not finite over the averaging window")
    exceeded = [
        name
        for name, value, limit in (
            ("vertical_delta_drift_N", vertical, BRANCH_VERTICAL_DRIFT_LIMIT_N),
            ("pitch_delta_drift_Nm", pitch, BRANCH_PITCH_DRIFT_LIMIT_NM),
            ("drag_delta_block_jump_N", jump, BRANCH_BLOCK_JUMP_LIMIT_N),
        )
        if value is not None and abs(value) > limit
    ]
    return {
        "vertical_delta_drift_N": vertical,
        "pitch_delta_drift_Nm": pitch,
        "drag_delta_block_jump_N": jump,
        "branch_change": bool(exceeded),
        "branch_change_indicators_exceeded": exceeded,
    }


def prepare_pair_case(
    state_case: Path,
    dst: Path,
    start_step: int,
    end_step: int,
    *,
    max_co: float | None = None,
    u_mps: float | None = None,
) -> None:
    """Copy a finished decomposed run at ``start_step`` into a case that continues to ``end_step``.

    ``max_co`` replaces the case's local-time-step Courant limit; ``None`` keeps it. A state that
    was settled with the sponge needs the stream speed ``u_mps`` for the sponge's reference field.
    """
    state_case, dst = Path(state_case), Path(dst)
    procs = sorted(p for p in state_case.glob("processor*") if p.is_dir())
    if not procs:
        raise FileNotFoundError(f"no processor directories in {state_case}")
    for p in procs:
        if not (p / str(start_step)).is_dir():
            raise FileNotFoundError(f"{p} has no time directory {start_step}")
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "logs").mkdir(parents=True)
    (dst / "constant").mkdir()
    shutil.copytree(state_case / "system", dst / "system")
    for name in _CONSTANT_FILES:
        shutil.copyfile(state_case / "constant" / name, dst / "constant" / name)
    has_sponge = (state_case / "constant" / "fvOptions").is_file()
    if has_sponge:  # a settled state: the sponge stays on
        if u_mps is None:
            raise ValueError(f"{state_case} was settled with a sponge; its stream speed is needed")
        shutil.copyfile(state_case / "constant" / "fvOptions", dst / "constant" / "fvOptions")
    for p in procs:
        shutil.copytree(p / "constant", dst / p.name / "constant")
        orig = dst / p.name / "constant" / "polyMesh" / "points.orig"
        if orig.exists():  # the state itself must be an unmoved mesh
            raise ValueError(f"{p} holds a moved mesh; a reference state must not")
        shutil.copytree(p / str(start_step), dst / p.name / str(start_step))

    ctrl_path = dst / "system" / "controlDict"
    ctrl = ctrl_path.read_text()
    for pattern, repl in (
        (r"startFrom\s+(?:startTime|latestTime);", "startFrom latestTime;"),
        (r"stopAt\s+endTime;\s*endTime\s+\d+;", f"stopAt endTime; endTime {end_step};"),
        # interFoam writes fields when the step number is a multiple of the interval, not at the
        # end of a run. The end step itself is the one interval that always writes there, once.
        (r"writeControl\s+timeStep;\s*writeInterval\s+\d+;\s*purgeWrite",
         f"writeControl timeStep; writeInterval {end_step}; purgeWrite"),
    ):
        ctrl, n = re.subn(pattern, repl, ctrl)
        if n != 1:
            raise ValueError(f"controlDict of {state_case} does not have the expected layout: {pattern}")
    ctrl_path.write_text(ctrl)
    if max_co is not None:
        sol_path = dst / "system" / "fvSolution"
        sol, n = re.subn(r"\bmaxCo\s+[0-9.eE+-]+;", f"maxCo {max_co:g};", sol_path.read_text())
        if n != 1:
            raise ValueError(f"fvSolution of {state_case} does not set maxCo exactly once")
        sol_path.write_text(sol)
    if has_sponge:
        write_reference_velocity(dst, start_step, float(u_mps))


_FIELD_HEAD = "FoamFile { version 2.0; format ascii; class %s; object %s; }\n"


def _outlet_block(text: str, path: Path) -> tuple[int, int]:
    m = re.search(r"\n    outlet\n    \{\n", text)
    if m is None:
        raise ValueError(f"{path} has no outlet patch")
    return m.end(), text.index("\n    }", m.end())


def write_reference_velocity(case_dir: Path, step: int, u_mps: float) -> None:
    """Write the uniform stream the sponge pulls towards as ``URef`` in every processor's ``step``.

    interFoam does not write that field with its results, so every start state needs it again.
    """
    stream = f"({u_mps:.6f} 0 0)"
    procs = sorted(p for p in Path(case_dir).glob("processor*") if p.is_dir())
    for proc in procs:
        u_path = proc / str(step) / "U"
        text = u_path.read_text()
        patches = re.findall(r"\n    (\w+)\n    \{\n\s+type\s+(\w+);", text[text.index("boundaryField") :])
        if not patches:
            raise ValueError(f"{u_path} has no boundary patches")
        blocks = []
        for name, kind in patches:
            if kind == "symmetryPlane":
                blocks.append(f"    {name} {{ type symmetryPlane; }}")
            else:
                kept = "processor" if kind == "processor" else "calculated"
                blocks.append(f"    {name} {{ type {kept}; value uniform {stream}; }}")
        (proc / str(step) / REFERENCE_VELOCITY_FIELD).write_text(
            _FIELD_HEAD % ("volVectorField", REFERENCE_VELOCITY_FIELD)
            + f"dimensions [0 1 -1 0 0 0 0];\ninternalField uniform {stream};\n"
            + "boundaryField\n{\n" + "\n".join(blocks) + "\n}\n"
        )


def pin_outlet_level(case_dir: Path, step: int, u_mps: float) -> None:
    """Fix the water level at the outlet in the fields of ``step``.

    The case's own outlet prescribes the mean water velocity and leaves the level free, which let
    the tank's level wander for thousands of steps. Here p_rgh is 0 at the outlet (hydrostatic with
    the surface at z = 0), and velocity and water fraction leave freely.
    """
    edits = {
        "U": (
            (r"type\s+outletPhaseMeanVelocity;", f"type            inletOutlet;\n        inletValue      uniform ({u_mps:.6f} 0 0);"),
            (r"\n\s+Umean\s+[^;]+;", ""),
            (r"\n\s+alpha\s+alpha\.water;", ""),
        ),
        "p_rgh": ((r"type\s+zeroGradient;", "type            fixedValue;\n        value           uniform 0;"),),
        "alpha.water": (
            (r"type\s+variableHeightFlowRate;", "type            zeroGradient;"),
            (r"\n\s+lowerBound\s+[^;]+;", ""),
            (r"\n\s+upperBound\s+[^;]+;", ""),
        ),
    }
    for proc in sorted(p for p in Path(case_dir).glob("processor*") if p.is_dir()):
        for name, subs in edits.items():
            path = proc / str(step) / name
            text = path.read_text()
            a, b = _outlet_block(text, path)
            block = text[a:b]
            for pattern, repl in subs:
                block, n = re.subn(pattern, repl, block)
                if n != 1:
                    raise ValueError(f"outlet of {path} is not the case's own outlet: {pattern}")
            path.write_text(text[:a] + block + text[b:])


def apply_settle_treatment(case_dir: Path, step: int, u_mps: float, sponge_frequency: float) -> None:
    """Turn a prepared case into a settling run: outlet level pinned, sponge at both ends."""
    case_dir = Path(case_dir)
    (case_dir / "constant" / "fvOptions").write_text(
        _FIELD_HEAD % ("dictionary", "fvOptions")
        + "spongeEnds\n{\n    type acousticDampingSource; selectionMode all;\n"
        + f"    frequency {sponge_frequency:g}; w {SPONGE_W}; URef {REFERENCE_VELOCITY_FIELD}; U U;\n"
        + "    origin (%g %g %g); " % SPONGE_ORIGIN
        + f"radius1 {SPONGE_RADIUS1_M:g}; radius2 {SPONGE_RADIUS2_M:g};\n}}\n"
    )
    ctrl_path = case_dir / "system" / "controlDict"
    ctrl, n = re.subn(
        r"functions\s*\{\n",
        "functions\n{\n    readURef { type readFields; libs (fieldFunctionObjects); "
        f"fields ({REFERENCE_VELOCITY_FIELD}); readOnStart true; writeControl none; }}\n",
        ctrl_path.read_text(),
    )
    if n != 1:
        raise ValueError(f"controlDict of {case_dir} has no functions block")
    ctrl_path.write_text(ctrl)
    pin_outlet_level(case_dir, step, u_mps)
    write_reference_velocity(case_dir, step, u_mps)


def run_pair_case(case_dir: Path, bashrc: Path, end_step: int, np_ranks: int) -> Path:
    """Run interFoam on a prepared pair case and return its force history file."""
    _ensure_cad_on_path()
    from foam_exec import run_foam as _run_foam

    case_dir = Path(case_dir)
    cmd = f"mpirun -np {np_ranks} interFoam -parallel > logs/interFoam.log 2>&1"
    rc = _run_foam(bashrc, case_dir, cmd, case_dir / "logs" / "pipeline.log")
    log = case_dir / "logs" / "interFoam.log"
    if rc != 0 or not _log_finished(log, end_step):
        tail = log.read_text(errors="replace")[-1500:] if log.is_file() else ""
        raise RuntimeError(f"interFoam failed in {case_dir} (rc={rc}):\n{tail}")
    files = sorted((case_dir / "postProcessing" / "forces").glob("*/force.dat"))
    if not files:
        raise FileNotFoundError(f"no force.dat written in {case_dir}")
    return files[-1]


def _drop_fields(case_dir: Path) -> None:
    """Remove meshes and fields of a finished pair case; logs and force histories stay."""
    for p in Path(case_dir).glob("processor*"):
        if p.is_dir():
            shutil.rmtree(p)


def _map_speeds(fn: Any, settings: PairedCfdSettings) -> list[Any]:
    """Run the speeds one after the other.

    Two 6-rank runs at once on the 6-core host took 3.0 s per step each; one alone took 1.37 s
    (2026-11-26), so running them together gains nothing and takes every thread.
    """
    return [fn(sp) for sp in settings.speeds_kn]


def _cold_stage_complete(cold: Path, key: str, settings: PairedCfdSettings) -> bool:
    stage = _read_stage(cold / "stage.json")
    if stage is None or stage.get("key") != key:
        return False
    if not (cold / f"{HULL_NAME}.stl").is_file() or not (cold / "cfd_manifest.json").is_file():
        return False
    for sp in settings.speeds_kn:
        run = cold / _run_tag(sp)
        if not _log_finished(run / "logs" / "interFoam.log", settings.ref_steps):
            return False
        if not (run / "processor0" / str(settings.ref_steps)).is_dir():
            return False
    return True


def _force_file_of(case: Path, key: str, end_step: int) -> Path | None:
    """The force history a finished stage recorded, if it is there and reaches ``end_step``."""
    stage = _read_stage(case / "stage.json")
    if stage is None or stage.get("key") != key or not stage.get("force_file"):
        return None
    force = case / str(stage["force_file"])
    try:
        return force if int(read_force_history(force)["step"][-1]) == end_step else None
    except (OSError, ValueError):
        return None


def _settle_stage_complete(case: Path, key: str, state_step: int) -> bool:
    if _force_file_of(case, key, state_step) is None:
        return False
    procs = [p for p in case.glob("processor*") if p.is_dir()]
    return bool(procs) and all((p / str(state_step)).is_dir() for p in procs)


def settle_drift(force_dat: Path, window: int = 200) -> float:
    """Mean drag of the last ``window`` steps minus the ``window`` before: was it still moving?"""
    total = read_force_history(force_dat)["total"]
    window = min(window, len(total) // 2)
    return float(total[-window:].mean() - total[-2 * window : -window].mean())


def ensure_cfd_reference(
    baseline_hull: Hull,
    settings: PairedCfdSettings,
    bashrc: Path,
    root: Path,
) -> CfdReference:
    """Build (or find) the baseline's reference under ``root``; one process at a time."""
    key, _ = reference_key(baseline_hull.design_hash(), settings, bashrc)
    with _reference_lock(Path(root) / key):
        return _ensure_cfd_reference(baseline_hull, settings, bashrc, root)


def _ensure_cfd_reference(
    baseline_hull: Hull,
    settings: PairedCfdSettings,
    bashrc: Path,
    root: Path,
) -> CfdReference:
    """Build (or find) the baseline's reference state and its continuation under ``root``.

    Three stages, each skipped when its outputs are complete:

    * ``cold/``: from rest to ``ref_steps`` with the case's own settings, the same procedure as the
      cold-start screen;
    * ``settle/<speed>/``: on to ``state_step`` with ``max_co``, the outlet level pinned and the
      end sponge. Its last fields are the reference state;
    * ``pair_base/<speed>/``: the baseline on to ``end_step``, the history every candidate is
      compared with.
    """
    _ensure_cad_on_path()
    cfd_runner = openfoam_case_runner()
    build_mesh, run_interfoam_case = cfd_runner.build_mesh, cfd_runner.run_interfoam_case

    key, key_obj = reference_key(baseline_hull.design_hash(), settings, bashrc)
    ref_root = Path(root) / key
    cold = ref_root / "cold"
    state_step, end_step = settings.state_step, settings.end_step

    def _built_by() -> dict[str, Any] | None:
        """The binary that runs a stage here; None (unknown) when it cannot be read."""
        return _host_identity(bashrc)[0]

    if not _cold_stage_complete(cold, key, settings):
        if cold.exists():
            shutil.rmtree(cold)
        with contextlib.redirect_stdout(sys.stderr):
            manifest = stage_openfoam_case(
                baseline_hull,
                cold,
                speeds_kn=settings.speeds_kn,
                end_steps=settings.ref_steps,
                np_ranks=settings.np_ranks,
                bashrc=bashrc,
                hull_name=HULL_NAME,
            )
            build_mesh(HULL_NAME, cold, bashrc, np_ranks=settings.np_ranks)
            _map_speeds(
                lambda sp: run_interfoam_case(
                    HULL_NAME,
                    sp,
                    manifest["posed"],
                    cold,
                    bashrc,
                    end_steps=settings.ref_steps,
                    np_ranks=settings.np_ranks,
                ),
                settings,
            )
        _atomic_write_json(
            cold / "stage.json",
            {"key": key, "completed_utc": _utc_now(), "source": "live_openfoam", "solver_identity": _built_by()},
        )
        if not _cold_stage_complete(cold, key, settings):
            raise RuntimeError(f"reference run from rest did not complete in {cold}")

    manifest = json.loads((cold / "cfd_manifest.json").read_text(encoding="utf-8"))
    # The mesh was built on the skin in cold/. If the surface generator has changed since, the
    # baseline staged today differs from it, and every candidate would be moved from the wrong skin.
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(sys.stderr):
        stage_posed_hull_stl(baseline_hull, Path(tmp), hull_name=HULL_NAME)
        if not _same_skin(Path(tmp) / f"{HULL_NAME}.stl", cold / f"{HULL_NAME}.stl"):
            raise ValueError(
                f"the reference in {ref_root} was built on another baseline skin than the one staged "
                "today; remove that directory to rebuild it"
            )

    def _stage(case: Path, force_file: Path) -> None:
        _atomic_write_json(
            case / "stage.json",
            {
                "key": key,
                "completed_utc": _utc_now(),
                "source": "live_openfoam",
                "force_file": str(force_file.relative_to(case)),
                "solver_identity": _built_by(),
            },
        )

    def _settle(sp: float) -> None:
        case = ref_root / "settle" / _speed_tag(sp)
        if _settle_stage_complete(case, key, state_step):
            return
        prepare_pair_case(cold / _run_tag(sp), case, settings.ref_steps, state_step, max_co=settings.max_co)
        apply_settle_treatment(case, settings.ref_steps, sp * KNOT_MPS, settings.sponge_frequency)
        _stage(case, run_pair_case(case, bashrc, state_step, settings.np_ranks))

    def _continue(sp: float) -> None:
        case = ref_root / "pair_base" / _speed_tag(sp)
        if _force_file_of(case, key, end_step) is not None:
            return
        prepare_pair_case(
            state_dirs[speed_key(sp)], case, state_step, end_step, max_co=settings.max_co, u_mps=sp * KNOT_MPS
        )
        force_file = run_pair_case(case, bashrc, end_step, settings.np_ranks)
        _drop_fields(case)
        _stage(case, force_file)

    if settings.settle_steps > 0:
        _map_speeds(_settle, settings)
        state_dirs = {speed_key(sp): ref_root / "settle" / _speed_tag(sp) for sp in settings.speeds_kn}
    else:
        state_dirs = {speed_key(sp): cold / _run_tag(sp) for sp in settings.speeds_kn}
    _map_speeds(_continue, settings)

    force_files: dict[str, Path] = {}
    drift: dict[str, float] = {}
    for sp in settings.speeds_kn:
        case = ref_root / "pair_base" / _speed_tag(sp)
        force = _force_file_of(case, key, end_step)
        if force is None:
            raise RuntimeError(f"baseline continuation did not complete in {case}")
        force_files[speed_key(sp)] = force
        drift[speed_key(sp)] = settle_drift(force, window=settings.tail_steps)
    stage_files = [cold / "stage.json"]
    if settings.settle_steps > 0:
        stage_files += [ref_root / "settle" / _speed_tag(sp) / "stage.json" for sp in settings.speeds_kn]
    stage_files += [ref_root / "pair_base" / _speed_tag(sp) / "stage.json" for sp in settings.speeds_kn]
    identity, note = _reference_identity_from_stages(
        [(_read_stage(f) or {}).get("solver_identity") for f in stage_files],
        (_read_stage(ref_root / "meta.json") or {}).get("solver_identity"),
    )
    meta: dict[str, Any] = {"key": key_obj, "updated_utc": _utc_now(), "solver_identity": identity}
    if note:
        meta["solver_identity_note"] = note
    _atomic_write_json(ref_root / "meta.json", meta)
    return CfdReference(
        root=ref_root,
        key=key,
        key_obj=key_obj,
        stl_path=cold / f"{HULL_NAME}.stl",
        posed=dict(manifest["posed"]),
        state_dirs=state_dirs,
        baseline_force_files=force_files,
        settle_drift_N=drift,
        solver_identity=identity,
    )


def _reference_identity_from_stages(
    stage_identities: list[Any], recorded: Any
) -> tuple[dict[str, Any] | None, str | None]:
    """The identity a reference's meta.json holds, from its stages and what meta.json held before.

    * every stage records the same binary: that binary (source "build");
    * no stage records one (a reference built before identities were recorded): what meta.json
      already held, which is a stamp or nothing;
    * some stages record one and some do not: the stamp, if every recorded stage agrees with it
      (a stamped reference finished later on the same binary); otherwise nothing;
    * stages record different binaries: nothing.

    "Nothing" is the unknown identity, with a note that says why.
    """
    digests = [identity_digest(i) for i in stage_identities]
    known = sorted({d for d in digests if d is not None})
    recorded = dict(recorded) if identity_digest(recorded) is not None else None
    if not known:
        return recorded, None
    if len(known) > 1:
        return None, f"stages of this reference were run by different solver binaries: {', '.join(known)}"
    if all(d is not None for d in digests):
        first = next(i for i in stage_identities if identity_digest(i) is not None)
        return {**first, "source": "build"}, None
    if recorded is not None and identity_digest(recorded) == known[0]:
        return recorded, None
    return None, (
        f"some stages of this reference were run by {known[0]} and the others do not record their "
        "solver binary"
    )


def _wants_rerun(speed: Any, rerun_flagged: int) -> bool:
    """Is this stored speed result flagged with repeats still left under ``rerun_flagged``?"""
    if not isinstance(speed, dict) or not isinstance(speed.get("attempts"), list) or not speed["attempts"]:
        return True  # nothing usable stored for this speed: it has to be run
    return speed.get("branch_change") is not False and len(speed["attempts"]) - 1 < rerun_flagged


def _invalid(
    error: str,
    t0: float,
    bashrc: Path,
    work: Path,
    out_json: Path,
    *,
    dry_run: bool = False,
    posed: dict[str, Any] | None = None,
    mesh_info: dict[str, Any] | None = None,
) -> CfdMetrics:
    return CfdMetrics(
        valid=False,
        error=error,
        dry_run=dry_run,
        elapsed_s=round(time.monotonic() - t0, 3),
        bashrc=str(bashrc),
        bashrc_exists=openfoam_bashrc_present(bashrc),
        staging_dir=str(work),
        posed=posed,
        mesh_info=mesh_info,
        output_json_path=str(out_json),
        mode=PAIRED_MODE,
    )


def evaluate_tier2_cfd_paired(
    hull: Hull,
    work_dir: Path,
    baseline: BaselineReference,
    *,
    settings: PairedCfdSettings | None = None,
    bashrc: Path | None = None,
    reference_root: Path | None = None,
    keep_fields: bool = False,
    rerun_flagged: int = DEFAULT_RERUN_FLAGGED,
    allow_foreign_reference: bool = False,
) -> CfdMetrics:
    """Drag of ``hull`` relative to the baseline, both on one mesh from one flow state.

    The reference and the candidate's continuation must come from the same solver binary (see
    ``solver_identity``). A reference built by another binary, or one whose binary is not
    recorded, gives an invalid result that names both digests, before anything is run.
    ``allow_foreign_reference`` accepts it; the result then records the override under
    ``mesh_info["solver_identity"]["foreign_reference_allowed"]``.

    A speed whose run left the baseline's flow state (``branch_change_indicators``) is run again
    up to ``rerun_flagged`` times, each time with the next shift of ``RERUN_SHIFTS_X_M``. The
    first repeat that is unflagged and settled becomes the speed's result. If none is, the speed
    keeps the first run's numbers with ``branch_change`` true, which rsi.gates never passes.
    Every run is listed under the speed's ``attempts``.
    """
    t0 = time.monotonic()
    settings = settings or PairedCfdSettings()
    if not 0 <= int(rerun_flagged) <= len(RERUN_SHIFTS_X_M):
        raise ValueError(f"rerun_flagged must be between 0 and {len(RERUN_SHIFTS_X_M)}, got {rerun_flagged}")
    rerun_flagged = int(rerun_flagged)
    work = Path(work_dir)
    resolved_bashrc = resolve_openfoam_bashrc(bashrc)
    out_json = work / "openfoam_cfd_metrics.json"
    if not openfoam_bashrc_present(resolved_bashrc):
        return _invalid(f"OpenFOAM bashrc not found: {resolved_bashrc}", t0, resolved_bashrc, work, out_json)

    baseline_hull = baseline.hull
    cache_root = resolve_tier2_cache_root()
    ref_root = Path(reference_root) if reference_root is not None else resolve_cfd_reference_root()
    ref_key, _ = reference_key(baseline.design_hash, settings, resolved_bashrc)
    pair_key, pair_key_obj = _pair_key(hull, ref_key, settings)
    ref_dir = ref_root / ref_key
    host, host_error = _host_identity(resolved_bashrc)
    host_note = (
        None if host is not None else f"the solver binary of this host could not be identified ({host_error})"
    )

    def _refused(check: dict[str, Any]) -> CfdMetrics:
        return _invalid(
            check["detail"],
            t0,
            resolved_bashrc,
            work,
            out_json,
            mesh_info={
                "reference": ref_key,
                "reference_dir": str(ref_dir),
                "solver_identity": _identity_block(check, False),
            },
        )

    # A stored result whose flagged speeds have repeats left under ``rerun_flagged`` is not final:
    # its finished speeds and attempts are kept and only the missing repeats are run.
    prior: dict[str, Any] | None = None
    if cache_root is not None:
        cached = _read_stage(cache_root / pair_key / "openfoam_cfd_metrics.json")
        if cached is not None and not isinstance(cached.get("speeds"), dict):
            cached = None
        meta = _read_stage(cache_root / pair_key / "meta.json")
        if cached is not None and meta is not None and meta.get("key") == pair_key_obj:
            prior = cached
        # The binary that ran the stored candidate, and the reference's binary: as recorded in
        # the reference now (it may have been stamped since), else as the result stored it.
        stored_block = ((prior or {}).get("mesh_info") or {}).get("solver_identity")
        stored_block = stored_block if isinstance(stored_block, dict) else {}
        stored_cand = stored_block.get("candidate")
        if prior is not None and not any(
            _wants_rerun(prior["speeds"].get(speed_key(sp)), rerun_flagged) for sp in settings.speeds_kn
        ):
            ref_ident = read_reference_identity(ref_dir) or stored_block.get("reference")
            check = identity_check(ref_key, ref_ident, stored_cand)
            if check["status"] == IDENTITY_MATCH or allow_foreign_reference:
                stored_payload = {
                    **prior,
                    "mesh_info": {
                        **(prior.get("mesh_info") or {}),
                        "solver_identity": _identity_block(check, allow_foreign_reference),
                    },
                }
                work.mkdir(parents=True, exist_ok=True)
                (work / f"{HULL_NAME}.hull.json").write_text(hull.model_dump_json(indent=2) + "\n")
                _atomic_write_json(out_json, stored_payload)
                return CfdMetrics(
                    valid=True,
                    error=None,
                    dry_run=False,
                    elapsed_s=round(time.monotonic() - t0, 3),
                    bashrc=str(resolved_bashrc),
                    bashrc_exists=True,
                    staging_dir=str(work),
                    posed=stored_payload.get("posed"),
                    mesh_info=stored_payload.get("mesh_info"),
                    speeds=stored_payload.get("speeds"),
                    output_json_path=str(out_json),
                    mode=PAIRED_MODE,
                )
            here = identity_check(ref_key, ref_ident, host, candidate_note=host_note)
            if identity_digest(stored_cand) is not None or here["status"] != IDENTITY_MATCH:
                return _refused(check)
            # The stored result does not say which binary ran the candidate (it predates the
            # record), and this host runs the binary that built the reference: run it again here.
            print(
                f"paired CFD: the stored result {pair_key} does not record the solver binary that ran "
                "the candidate; running it again with this host's binary, which built the reference",
                file=sys.stderr,
            )
            prior = None
        elif prior is not None:
            # Repeats are added to a stored result only if this host's binary ran its other
            # attempts (or the user accepts a result that does not say).
            same_binary = host is not None and identity_digest(stored_cand) == host["interfoam_sha256"]
            if not same_binary and not (allow_foreign_reference and identity_digest(stored_cand) is None):
                prior = None

    # A finished reference is checked before anything is run on it.
    if (ref_dir / "meta.json").is_file():
        check = identity_check(ref_key, read_reference_identity(ref_dir), host, candidate_note=host_note)
        if check["status"] != IDENTITY_MATCH and not allow_foreign_reference:
            return _refused(check)

    posed: dict[str, Any] | None = None
    try:
        _ensure_cad_on_path()
        from openfoam_morph import (
            SurfaceMorph,
            morph_case_points,
            read_binary_stl,
            surface_change_report,
        )

        with contextlib.redirect_stdout(sys.stderr):
            reference = ensure_cfd_reference(baseline_hull, settings, resolved_bashrc, ref_root)
        # Again, now that the reference is complete: one built or finished here records this
        # host's binary, one whose stages came from different binaries records none.
        check = identity_check(ref_key, reference.solver_identity, host, candidate_note=host_note)
        if check["status"] != IDENTITY_MATCH and not allow_foreign_reference:
            return _refused(check)
        with contextlib.redirect_stdout(sys.stderr):
            work.mkdir(parents=True, exist_ok=True)
            (work / f"{HULL_NAME}.hull.json").write_text(hull.model_dump_json(indent=2) + "\n")
            posed = stage_posed_hull_stl(hull, work, hull_name=HULL_NAME)

        base_tri = read_binary_stl(reference.stl_path)
        cand_tri = read_binary_stl(work / f"{HULL_NAME}.stl")
        morph_settings = _morph_settings(settings)
        end_step = settings.end_step
        morphs: dict[float, Any] = {}

        def _attempt(sp: float, number: int) -> tuple[dict[str, Any], dict[str, Any]]:
            """One continuation of the candidate at ``sp``; ``number`` 0 is the unshifted skin."""
            shift_x = 0.0 if number == 0 else float(RERUN_SHIFTS_X_M[number - 1])
            name = f"pair_{_speed_tag(sp)}" + (f"_rerun{number}" if number else "")
            case = work / name
            prepare_pair_case(
                reference.state_dirs[speed_key(sp)],
                case,
                settings.state_step,
                end_step,
                max_co=settings.max_co,
                u_mps=sp * KNOT_MPS,
            )
            if shift_x not in morphs:  # one morph serves every speed
                morphs[shift_x] = SurfaceMorph(
                    base_tri, cand_tri + np.array([shift_x, 0.0, 0.0]), morph_settings
                )
            moved = morph_case_points(case, morphs[shift_x])
            force_file = run_pair_case(case, resolved_bashrc, end_step, settings.np_ranks)
            base_hist = read_pair_history(reference.baseline_force_files[speed_key(sp)])
            cand_hist = read_pair_history(force_file)
            delta = paired_force_delta(base_hist, cand_hist, settings.tail_steps)
            delta.update(branch_change_indicators(base_hist, cand_hist, settings.tail_steps))
            if not keep_fields:
                _drop_fields(case)
            delta["attempt"] = number
            delta["skin_shift_x_m"] = shift_x
            delta["case"] = name
            delta["settled"] = bool(abs(delta["drag_delta_drift_N"]) <= RERUN_SETTLED_TOL_N)
            return delta, moved

        def _solve(sp: float) -> tuple[str, dict[str, Any], dict[str, Any] | None]:
            stored = prior["speeds"].get(speed_key(sp)) if prior is not None else None
            moved: dict[str, Any] | None = None
            if isinstance(stored, dict) and isinstance(stored.get("attempts"), list) and stored["attempts"]:
                if not _wants_rerun(stored, rerun_flagged):
                    return speed_key(sp), stored, None
                attempts = [dict(a) for a in stored["attempts"]]
            else:
                first, moved = _attempt(sp, 0)
                attempts = [first]
            chosen = attempts[0]
            if chosen["branch_change"]:
                while len(attempts) - 1 < rerun_flagged:
                    repeat, _ = _attempt(sp, len(attempts))
                    attempts.append(repeat)
                    if not repeat["branch_change"] and repeat["settled"]:
                        chosen = repeat
                        break
            result = {"hull": HULL_NAME, "speed_kn": float(sp), **chosen}
            # No accepted repeat: the first run's numbers stay, flagged.
            result["branch_change"] = bool(attempts[0]["branch_change"] and chosen is attempts[0])
            result["attempts"] = attempts
            return speed_key(sp), result, moved

        with contextlib.redirect_stdout(sys.stderr):
            solved = _map_speeds(_solve, settings)

        payload = {
            "mode": PAIRED_MODE,
            "posed": posed,
            "mesh_info": {
                "reference": reference.key,
                "reference_dir": str(reference.root),
                # Difference between the final two means of the baseline continuation. Each
                # uses tail_steps or half the available history, whichever is shorter.
                "baseline_drift_N": reference.settle_drift_N,
                # Which binary built the reference and which ran this candidate (rsi.gates,
                # cfd_reference_solver).
                "solver_identity": _identity_block(check, allow_foreign_reference),
                "settings": asdict(settings),
                "surface_change": surface_change_report(base_tri, cand_tri),
                "mesh_move": next(
                    (m for _, _, m in solved if m is not None),
                    (prior.get("mesh_info") or {}).get("mesh_move") if prior is not None else None,
                ),
                "branch_limits": {
                    "vertical_delta_drift_N": BRANCH_VERTICAL_DRIFT_LIMIT_N,
                    "pitch_delta_drift_Nm": BRANCH_PITCH_DRIFT_LIMIT_NM,
                    "drag_delta_block_jump_N": BRANCH_BLOCK_JUMP_LIMIT_N,
                    "block_steps": BRANCH_BLOCK_STEPS,
                    "rerun_settled_tol_N": RERUN_SETTLED_TOL_N,
                    "rerun_flagged": rerun_flagged,
                },
            },
            "speeds": {k: v for k, v, _ in solved},
        }
        _atomic_write_json(out_json, payload)
        elapsed = round(time.monotonic() - t0, 3)
        if cache_root is not None:
            _atomic_write_json(cache_root / pair_key / "openfoam_cfd_metrics.json", payload)
            _atomic_write_json(
                cache_root / pair_key / "meta.json",
                {"source": "live_openfoam", "created_utc": _utc_now(), "elapsed_s": elapsed, "key": pair_key_obj},
            )
        return CfdMetrics(
            valid=True,
            error=None,
            dry_run=False,
            elapsed_s=elapsed,
            bashrc=str(resolved_bashrc),
            bashrc_exists=True,
            staging_dir=str(work),
            posed=posed,
            mesh_info=payload["mesh_info"],
            speeds=payload["speeds"],
            output_json_path=str(out_json),
            mode=PAIRED_MODE,
        )
    except Exception as exc:  # noqa: BLE001
        return _invalid(f"paired OpenFOAM comparison failed: {exc}", t0, resolved_bashrc, work, out_json, posed=posed)


def expected_result_mode(cfd_mode: str, dry_run: bool) -> str:
    """The ``CfdMetrics.mode`` a request for ``cfd_mode`` produces."""
    if cfd_mode not in CFD_MODES:
        raise ValueError(f"cfd_mode must be one of {CFD_MODES}, got {cfd_mode!r}")
    return COLD_MODE if (dry_run or cfd_mode == "cold") else PAIRED_MODE


def evaluate_tier2_cfd_mode(
    hull: Hull,
    work_dir: Path,
    baseline: BaselineReference,
    *,
    mode: str = "paired",
    dry_run: bool = False,
    rerun_flagged: int = DEFAULT_RERUN_FLAGGED,
    allow_foreign_reference: bool = False,
) -> CfdMetrics:
    """Tier 2 CFD in the requested mode. A dry run only stages the cold-start case.

    ``rerun_flagged`` and ``allow_foreign_reference`` apply to the paired mode only (see
    ``evaluate_tier2_cfd_paired``).
    """
    if expected_result_mode(mode, dry_run) == COLD_MODE:
        return evaluate_tier2_cfd(hull, work_dir, baseline, dry_run=dry_run)
    return evaluate_tier2_cfd_paired(
        hull, work_dir, baseline, rerun_flagged=rerun_flagged, allow_foreign_reference=allow_foreign_reference
    )


def paired_result_is_assessed(cfd: CfdMetrics, *, stayed: bool = True) -> bool:
    """Does every speed of a paired result carry a branch-change verdict?

    False for a result stored before the indicators existed. With ``stayed`` (default) also false
    when a speed is flagged: such a result is not reused as it is, and the evaluation runs (or
    repeats) what is missing.
    """
    speeds = cfd.speeds if isinstance(cfd.speeds, dict) else {}
    verdicts = [sp.get("branch_change") if isinstance(sp, dict) else None for sp in speeds.values()]
    if not verdicts or not all(isinstance(v, bool) for v in verdicts):
        return False
    return not (stayed and any(verdicts))


def current_reference_key(baseline: BaselineReference) -> str:
    """Key of the reference a paired result must have been taken against to be valid today."""
    return reference_key(baseline.design_hash, PairedCfdSettings(), resolve_openfoam_bashrc())[0]
