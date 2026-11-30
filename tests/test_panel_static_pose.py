"""The optimized heave solve must preserve the reference panel mesh for each load."""

import numpy as np
import pytest
from scipy.optimize import brentq

from rsi import panel_solver as ps


@pytest.mark.parametrize(("trim", "reverse"), [(0.0, False), (0.03, False), (-0.03, True)])
def test_heave_matches_full_clipped_triangle_volume(trim: float, reverse: bool) -> None:
    v, f = ps.wigley_mesh(nx=42, nz=16)
    # Mix faces that meet the plane with fully immersed faces. The volume sum
    # must also work for a consistently inward-oriented hull.
    f = f[np.random.default_rng(42).permutation(len(f))]
    if reverse:
        f = f[:, ::-1]
    rotated_z = (v @ ps._rot_trim(trim).T)[:, 2]
    for h in (0.0, 0.0023, -0.0091):
        volume = ps.hydrostatics(ps.pose_triangles(v, f, h, trim))["vol"]
        expected = brentq(
            lambda z: ps.hydrostatics(ps.pose_triangles(v, f, z, trim))["vol"] - volume,
            rotated_z.min() + 1e-6,
            rotated_z.max() - 1e-6,
            xtol=1e-11,
        )
        assert ps.static_pose(v, f, volume, trim) == expected
