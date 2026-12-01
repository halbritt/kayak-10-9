"""GPU backend of the panel solver (CuPy) against the numpy backend.

Skipped where CuPy or a CUDA device is missing: the repository's default environment does not
install the ``gpu`` extra. A skip is not a pass; run these in an environment that has CuPy.
The grids are small so the run fits beside other users of the card (about 0.2 GiB).
"""

from __future__ import annotations

import math

import pytest

from rsi import panel_solver as ps

cupy = pytest.importorskip("cupy")
try:
    cupy.cuda.Device(0).compute_capability
except Exception as exc:  # noqa: BLE001 - any driver failure means there is no usable device
    pytest.skip(f"no usable CUDA device: {exc}", allow_module_level=True)

# Stated tolerances, relative, on wave resistance and on the dynamic vertical force.
DOUBLE_MATCH = 1e-9  # same arithmetic, different order of summation and LU pivoting
SINGLE_MATCH = 2e-3  # single precision on either backend against double precision


@pytest.fixture(scope="module")
def wigley() -> tuple:
    v, f = ps.wigley_mesh()
    return ps.pose_triangles(v, f, 0.0), [0.35 * math.sqrt(ps.G), 0.45 * math.sqrt(ps.G)]


def _solve(wigley: tuple, backend: str, precision: str = "double", **kw: object) -> list[ps.PanelResult]:
    cfg = ps.PanelConfig(nx_hull=24, ny_fs=14, nz_hull=6, precision=precision, pair_budget=60_000, **kw)
    return ps.solve_fixed(wigley[0], wigley[1], cfg, rho=1000.0, backend=backend)


def test_gpu_double_precision_matches_numpy(wigley: tuple) -> None:
    cpu = _solve(wigley, "numpy")
    gpu = _solve(wigley, "cupy")
    for a, b in zip(cpu, gpu):
        assert b.backend == "cupy"
        assert b.rw_N == pytest.approx(a.rw_N, rel=DOUBLE_MATCH)
        assert b.fz_dyn_N == pytest.approx(a.fz_dyn_N, rel=DOUBLE_MATCH)
        assert b.my_dyn_Nm == pytest.approx(a.my_dyn_Nm, rel=DOUBLE_MATCH, abs=1e-12)
        assert b.rw_waterline_N == pytest.approx(a.rw_waterline_N, rel=1e-7)


def test_gpu_control_surface_estimate_matches_numpy(wigley: tuple) -> None:
    cpu = _solve(wigley, "numpy", farfield=True, downstream=1.0)
    gpu = _solve(wigley, "cupy", farfield=True, downstream=1.0)
    for a, b in zip(cpu, gpu):
        assert b.rw_farfield_N == pytest.approx(a.rw_farfield_N, rel=1e-7)


def test_gpu_single_precision_is_close_to_double(wigley: tuple) -> None:
    ref = _solve(wigley, "numpy")
    for backend in ("numpy", "cupy"):
        for a, b in zip(ref, _solve(wigley, backend, "single")):
            assert b.rw_N == pytest.approx(a.rw_N, rel=SINGLE_MATCH)
            assert b.fz_dyn_N == pytest.approx(a.fz_dyn_N, rel=SINGLE_MATCH)


def test_gpu_free_run_reaches_the_same_pose() -> None:
    v, f = ps.wigley_mesh()
    volume = ps.hydrostatics(ps.pose_triangles(v, f, 0.0))["vol"]
    cfg = ps.PanelConfig(nx_hull=20, ny_fs=8, nz_hull=6, pair_budget=60_000)
    kw = dict(volume_m3=volume, vcg_m=0.0, rho=1000.0)
    a = ps.solve_free(v, f, 0.35 * math.sqrt(ps.G), cfg, backend="numpy", **kw)
    b = ps.solve_free(v, f, 0.35 * math.sqrt(ps.G), cfg, backend="cupy", **kw)
    assert b.pose_converged and b.pose_iterations == a.pose_iterations
    assert b.sinkage_m == pytest.approx(a.sinkage_m, rel=1e-7)
    assert b.rw_N == pytest.approx(a.rw_N, rel=1e-7)


@pytest.mark.parametrize("coplanar", [False, True])
@pytest.mark.parametrize(
    ("stations", "pair_budget"),
    [
        (20, 8000),  # 160 hull panels, chunks of 50 points: cuBLAS adds the edge products one by one
        (48, 250_000),  # 384 hull panels: it adds them as two fused pairs, as on every working grid
        (48, 8000),  # the same panels in chunks of 20 points
        (20, 160),  # one point to a chunk: the kernel steps aside where neither order is the einsum's
    ],
)
def test_fused_influence_preserves_the_float32_bits_of_the_array_operations(
    wigley, monkeypatch, coplanar, stations, pair_budget
):
    """Compare before the dense solve, which can hide an altered edge term.

    The kernel computes the velocity influence of a block in one pass: edge logarithms, solid
    angle, the sum over the four edges, the scaling, and the image's mirroring and addition.
    The reference is the same block by CuPy's array operations.
    """
    import numpy as np

    grid = ps._build_grid(wigley[0], ps.PanelConfig(nx_hull=stations, ny_fs=12))
    # Exercise both curved and horizontal panels, incomplete launch blocks and different
    # last-chunk sizes. The coplanar shortcut is meaningful on the horizontal panel set.
    panels = grid.fs if coplanar else grid.hull
    points = panels.centre[1::3] if coplanar else grid.fs_pts[2::7]
    points = cupy.asarray(points, dtype=cupy.float32)
    kwargs = dict(coplanar=coplanar, dtype=np.float32, pair_budget=pair_budget)
    image = dict(sign=(1.0, -1.0, 1.0))
    fused = ps._influence_block(cupy, points, panels, **kwargs)
    fused_sum = ps._influence_block(cupy, points, panels, add_to=fused.copy(), **image, **kwargs)
    monkeypatch.setattr(ps, "_gpu_edge_kernel", lambda xp: None)
    reference = ps._influence_block(cupy, points, panels, **kwargs)
    reference_sum = ps._influence_block(cupy, points, panels, add_to=reference.copy(), **image, **kwargs)
    cupy.testing.assert_array_equal(fused.view(cupy.uint32), reference.view(cupy.uint32))
    cupy.testing.assert_array_equal(fused_sum.view(cupy.uint32), reference_sum.view(cupy.uint32))
    # the image is the block at the mirrored points, mirrored back
    mirror = cupy.asarray(image["sign"], dtype=cupy.float32)
    plain = ps._influence_block(cupy, points * mirror, panels, **kwargs) * mirror
    cupy.testing.assert_array_equal((reference + plain).view(cupy.uint32), reference_sum.view(cupy.uint32))


def test_the_edge_sum_order_is_found_for_working_grids() -> None:
    """At 60 stations (480 hull and 5,760 surface panels) the kernel must not have to step aside."""
    for panels, points in ((480, 520), (480, 40), (5760, 43), (5760, 41), (5760, 7)):
        assert ps._edge_sum_order(cupy, panels, points) in (0, 1), (panels, points)


def test_influence_checks_shapes_before_cuda_launch(wigley):
    from dataclasses import replace
    import numpy as np

    grid = ps._build_grid(wigley[0], ps.PanelConfig(nx_hull=20, ny_fs=12))
    points = grid.fs_pts[:4]
    with pytest.raises(ValueError, match="influence points"):
        ps.velocity_influence(cupy, points[:, :2], grid.hull, dtype=np.float32)
    with pytest.raises(ValueError, match="four 3D corners"):
        ps.velocity_influence(cupy, points, replace(grid.hull, corners=grid.hull.corners[:-1]), dtype=np.float32)


def _fs_operator_by_array_operations(f3, ca, cb, cc, coef, order):
    lmat = ca[:, :, None] * ps._d_xi(cupy, f3, upstream_zero=True)
    lmat += cb[:, :, None] * ps._d_eta(cupy, f3)
    lmat += cc[:, :, None] * f3
    if coef is not None:
        lmat += coef[:, :, None] * ps._lateral_lowpass(cupy, f3, order)
    return lmat


@pytest.mark.parametrize(
    ("nxf", "ny", "n", "order"),
    [
        (12, 7, 33, 6),  # the solver's default order
        (12, 7, 33, 2),
        (9, 11, 20, 8),  # the largest order the kernel takes
        (6, 3, 17, 6),  # fewer rows across than the low-pass reaches
        (5, 4, 9, 4),
        (12, 7, 33, None),  # no low-pass term
    ],
)
def test_fused_free_surface_operator_preserves_the_float32_bits_of_the_array_operations(nxf, ny, n, order):
    import numpy as np

    rng = np.random.default_rng(nxf * 100 + ny)
    f3 = cupy.asarray(rng.standard_normal((nxf, ny, n)), dtype=cupy.float32)
    f3[0, 0, :4] = 0.0  # signed zeros through the first column, where the difference is zero
    ca, cb, cc, coef = (cupy.asarray(rng.standard_normal((nxf, ny)), dtype=cupy.float32) for _ in range(4))
    coef = None if order is None else coef
    fused = ps._free_surface_operator(cupy, f3, ca, cb, cc, coef, order or 6)
    reference = _fs_operator_by_array_operations(f3, ca, cb, cc, coef, order or 6)
    cupy.testing.assert_array_equal(fused.view(cupy.uint32), reference.view(cupy.uint32))


def test_fused_free_surface_operator_on_a_working_grid(wigley):
    """The operator as solve_fixed builds it at 60 stations, from the real influence of the surface."""
    import numpy as np

    cfg = ps.PanelConfig(nx_hull=60, ny_fs=36, nz_hull=8, precision="single", lowpass=ps.LOWPASS_RATE)
    grid = ps._build_grid(wigley[0], cfg)
    v = ps.velocity_influence(cupy, grid.fs_pts, grid.hull, dtype=np.float32)
    f3 = cupy.ascontiguousarray(v[:, :, 0] + 0.3 * v[:, :, 1]).reshape(grid.nxf, grid.ny, grid.hull.n)
    xc = cupy.asarray(grid.fs_pts[:, 0], dtype=cupy.float32).reshape(grid.nxf, grid.ny)
    yc = cupy.asarray(grid.fs_pts[:, 1], dtype=cupy.float32).reshape(grid.nxf, grid.ny)
    ca, cb, cc = ps._d_xi(cupy, xc, upstream_zero=False), ps._d_eta(cupy, yc), xc * yc
    coef = ca * np.float32(cfg.lowpass / grid.lwl)
    fused = ps._free_surface_operator(cupy, f3, ca, cb, cc, coef, cfg.lowpass_order)
    reference = _fs_operator_by_array_operations(f3, ca, cb, cc, coef, cfg.lowpass_order)
    cupy.testing.assert_array_equal(fused.view(cupy.uint32), reference.view(cupy.uint32))
