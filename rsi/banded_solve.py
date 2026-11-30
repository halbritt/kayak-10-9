"""A faster stand-in for kayakgen's section-fairing band solve, with bit-identical results.

kayakgen builds every faired hull section (``DistributionV2Geometry._faired_half_section``) by
solving one 385-row system of seven diagonals with ``kayakgen.model.geometry._solve_d3_banded``.
That function runs its LDL^T elimination as a Python loop over numpy scalars and two-element
numpy rows: about 7 ms of CPU time a solve. One evaluation of a hull solves 842 of them (441
stations of the fairing net and 401 stations of the form metrics), which was 6.1 s of the 22.4 s
of CPU time before the panel solve, measured on one searched hull on 2026-11-30.

``solve_d3_banded`` does the same IEEE-754 double operations in the same order, on Python floats
held in lists: about 0.7 ms a solve. Python float arithmetic and numpy float64 arithmetic are the
same operations, so every returned bit is the same. Where the two would differ (a zero pivot,
which numpy turns into inf or nan and Python raises on, or inputs that are not float64 arrays of
the expected shape) the call goes to kayakgen's own function. The one difference left is that
numpy warns about an overflow or an invalid operation and Python floats do not.

This is a replacement at run time of a private function of another repository, not an edit of
it. It is installed only when the source text of kayakgen's function is the text this module was
checked against (``KAYAKGEN_SOURCE_SHA256``); after any change to that function kayakgen's own
code runs again and tests/test_rsi_banded_solve.py fails until the two are compared again. The
same change inside kayakgen would make this module unnecessary. Set ``KAYAK109_BAND_SOLVE`` to
``kayakgen`` to leave kayakgen's function in place.
"""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import inspect
import os

import numpy as np

BAND_SOLVE_ENV = "KAYAK109_BAND_SOLVE"
# SHA-256 of inspect.getsource(kayakgen.model.geometry._solve_d3_banded) at kayak-gen 7273205.
KAYAKGEN_SOURCE_SHA256 = "d880f4758d95b07378598de1082834f0a17db74d7981d90ea1e7412d44c12aa3"

_KAYAKGEN_SOLVE: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None


def _kayakgen_solve() -> Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """kayakgen's own function, whether or not the stand-in is installed."""
    if _KAYAKGEN_SOLVE is not None:
        return _KAYAKGEN_SOLVE
    from kayakgen.model import geometry

    return geometry._solve_d3_banded


def _is_float64(arr: object, ndim: int) -> bool:
    return isinstance(arr, np.ndarray) and arr.dtype == np.float64 and arr.ndim == ndim


def solve_d3_banded(fid: np.ndarray, lw: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve (diag(fid) + D3.T @ diag(lw) @ D3) X = rhs; same bits as kayakgen's function."""
    m = len(fid) if _is_float64(fid, 1) else 0
    shapes_ok = (
        m >= 4
        and _is_float64(lw, 1)
        and len(lw) == m - 3
        and _is_float64(rhs, 2)
        and rhs.shape[0] == m
        and rhs.shape[1] >= 1
    )
    if not shapes_ok:
        return _kayakgen_solve()(fid, lw, rhs)

    # The band of the matrix: the same array statements as kayakgen.
    d0 = fid.copy()
    d0[:-3] += lw
    d0[1:-2] += 9.0 * lw
    d0[2:-1] += 9.0 * lw
    d0[3:] += lw
    d1 = np.zeros(m - 1)
    d1[:-2] -= 3.0 * lw
    d1[1:-1] -= 9.0 * lw
    d1[2:] -= 3.0 * lw
    d2 = np.zeros(m - 2)
    d2[:-1] += 3.0 * lw
    d2[1:] += 3.0 * lw
    p0: list[float] = d0.tolist()
    p1: list[float] = d1.tolist()
    p2: list[float] = d2.tolist()
    p3: list[float] = (-lw).tolist()

    l1 = [0.0] * (m - 1)
    l2 = [0.0] * (m - 2)
    l3 = [0.0] * (m - 3)
    try:
        # LDL^T elimination. Rows m-3 and m-2 have fewer entries below the diagonal.
        for j in range(m - 3):
            dj = p0[j]
            v1 = p1[j]
            a1 = v1 / dj
            l1[j] = a1
            p0[j + 1] -= a1 * v1
            v2 = p2[j]
            a2 = v2 / dj
            l2[j] = a2
            p0[j + 2] -= a2 * v2
            p1[j + 1] -= a1 * v2
            v3 = p3[j]
            a3 = v3 / dj
            l3[j] = a3
            p0[j + 3] -= a3 * v3
            p1[j + 2] -= a2 * v3
            p2[j + 1] -= a1 * v3
        dj = p0[m - 3]
        v1 = p1[m - 3]
        a1 = v1 / dj
        l1[m - 3] = a1
        p0[m - 2] -= a1 * v1
        v2 = p2[m - 3]
        a2 = v2 / dj
        l2[m - 3] = a2
        p0[m - 1] -= a2 * v2
        p1[m - 2] -= a1 * v2
        v1 = p1[m - 2]
        a1 = v1 / p0[m - 2]
        l1[m - 2] = a1
        p0[m - 1] -= a1 * v1

        cols: list[list[float]] = []
        for o in rhs.T.tolist():
            # Forward substitution, division by the diagonal, back substitution.
            for j in range(m - 3):
                oj = o[j]
                o[j + 1] -= l1[j] * oj
                o[j + 2] -= l2[j] * oj
                o[j + 3] -= l3[j] * oj
            oj = o[m - 3]
            o[m - 2] -= l1[m - 3] * oj
            o[m - 1] -= l2[m - 3] * oj
            o[m - 1] -= l1[m - 2] * o[m - 2]
            o = [x / d for x, d in zip(o, p0, strict=True)]
            o[m - 2] -= l1[m - 2] * o[m - 1]
            o[m - 3] = (o[m - 3] - l1[m - 3] * o[m - 2]) - l2[m - 3] * o[m - 1]
            for j in range(m - 4, -1, -1):
                o[j] = ((o[j] - l1[j] * o[j + 1]) - l2[j] * o[j + 2]) - l3[j] * o[j + 3]
            cols.append(o)
    except ZeroDivisionError:
        return _kayakgen_solve()(fid, lw, rhs)
    return np.array(cols, dtype=float).T.copy()


def kayakgen_source_sha256() -> str | None:
    """SHA-256 of the source text of kayakgen's function, or None when it cannot be read."""
    try:
        text = inspect.getsource(_kayakgen_solve())
    except (OSError, TypeError):
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def install_kayakgen_band_solve() -> str:
    """Put ``solve_d3_banded`` in place of kayakgen's function; say what was done.

    Returns ``"installed"``, ``"disabled"`` (``KAYAK109_BAND_SOLVE=kayakgen``) or ``"stale"``
    (kayakgen's function is not the one this module was checked against, so it is left alone).
    """
    global _KAYAKGEN_SOLVE
    from kayakgen.model import geometry

    if os.environ.get(BAND_SOLVE_ENV, "").strip().lower() == "kayakgen":
        if _KAYAKGEN_SOLVE is not None:
            geometry._solve_d3_banded = _KAYAKGEN_SOLVE
            _KAYAKGEN_SOLVE = None
        return "disabled"
    if geometry._solve_d3_banded is solve_d3_banded:
        return "installed"
    if kayakgen_source_sha256() != KAYAKGEN_SOURCE_SHA256:
        return "stale"
    _KAYAKGEN_SOLVE = geometry._solve_d3_banded
    geometry._solve_d3_banded = solve_d3_banded
    return "installed"
