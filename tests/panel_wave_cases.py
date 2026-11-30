"""Thin-hull cases with an exact answer, shared by the panel solver's wave-field tests."""

from __future__ import annotations

import numpy as np

from rsi import panel_solver as ps


def thin_twin(
    hollow_at: float, hollow_width: float, shoulder_at: float, shoulder_width: float, mesh_nx: int = 240
) -> dict[str, object]:
    """A thin Wigley hull and a twin with a 6 % hollow in the entry and a fuller shoulder, same volume.

    Positions and widths are in hull lengths from the bow. With the uniform stream as base flow
    and a hull this thin, Michell's integral is the exact wave resistance of each hull, so it is
    the exact answer for their difference too.
    """
    from rsi.evaluator import _michell_fast_curve

    beam, draft, hollow = 0.005, 0.0625, 0.06

    def factor(x: np.ndarray) -> np.ndarray:
        xi = np.linspace(-0.5, 0.5, 20001)
        b = 1.0 - (2.0 * xi) ** 2

        def bell(t: np.ndarray, at: float, width: float) -> np.ndarray:
            return np.exp(-(((t + 0.5 - at) / width) ** 2))

        fill = hollow * np.trapezoid(b * bell(xi, hollow_at, hollow_width), xi)
        fill /= np.trapezoid(b * bell(xi, shoulder_at, shoulder_width), xi)
        return 1.0 - hollow * bell(x, hollow_at, hollow_width) + fill * bell(x, shoulder_at, shoulder_width)

    xs = np.linspace(-0.5, 0.5, 1601)
    zs = np.linspace(-draft, 0.0, 161)
    yy = 0.5 * beam * (1.0 - (2.0 * xs[:, None]) ** 2) * (1.0 - (zs[None, :] / draft) ** 2)

    def michell(speeds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        base = _michell_fast_curve(xs, zs, yy, speeds, 1000.0, g=ps.G)
        return base, _michell_fast_curve(xs, zs, yy * factor(xs)[:, None], speeds, 1000.0, g=ps.G) - base

    v, f = ps.wigley_mesh(beam_ratio=beam, nx=mesh_nx, nz=48)
    twin = v.copy()
    twin[:, 1] *= factor(v[:, 0])
    return {"hull": ps.pose_triangles(v, f, 0.0), "twin": ps.pose_triangles(twin, f, 0.0), "michell": michell}


# The twin of the design study: a hollow 0.035 lengths wide, 0.07 from the bow. A grid needs 60
# stations to carry the waves that make its difference; the GPU tests use it.
NARROW_TWIN = dict(hollow_at=0.07, hollow_width=0.035, shoulder_at=0.20, shoulder_width=0.06)
# The same change twice as long, which 24 stations resolve at Fn 0.45.
BROAD_TWIN = dict(hollow_at=0.14, hollow_width=0.07, shoulder_at=0.33, shoulder_width=0.10)
