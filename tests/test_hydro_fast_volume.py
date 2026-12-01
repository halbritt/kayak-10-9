"""cad/hydro.py: the volume-only path of the sinkage search gives the bits of the full one."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cad"))

import hydro  # noqa: E402

from rsi.panel_hull import hull_mesh  # noqa: E402


@pytest.fixture(scope="module")
def mesh() -> tuple[np.ndarray, np.ndarray]:
    return hull_mesh(ROOT / "hull" / "kayak-10-9.hull.json")


def test_immersed_volume_gives_the_bits_of_immersed(mesh) -> None:
    v, f = mesh
    rng = np.random.default_rng(11)
    z0 = float(v[:, 2].min())
    for faces in (f, f[:, ::-1]):  # either orientation: the sign is kept, as immersed keeps it
        for _ in range(25):
            heel, trim = rng.uniform(-0.6, 0.6), rng.uniform(-0.05, 0.05)
            h = z0 + rng.uniform(0.02, 0.2)
            assert hydro.immersed_volume(v, faces, heel, trim, h) == hydro.immersed(v, faces, heel, trim, h)["vol"]
    assert hydro.immersed_volume(v, f, 0.0, 0.0, z0 - 1.0) == hydro.immersed(v, f, 0.0, 0.0, z0 - 1.0)["vol"] == 0.0


@pytest.mark.parametrize("heel", [0.0, 0.35])
def test_float_at_with_the_fast_volume_is_the_same_to_the_last_bit(mesh, monkeypatch, heel) -> None:
    v, f = mesh
    cg = np.array([float(np.mean(v[:, 0])), 0.0, float(v[:, 2].min()) + 0.25])
    monkeypatch.setenv(hydro.FAST_VOLUME_ENV, "0")
    plain = hydro.float_at(v, f, 102.0, hydro.RHO_SEAWATER, cg, heel=heel)
    monkeypatch.delenv(hydro.FAST_VOLUME_ENV, raising=False)  # on by default
    fast = hydro.float_at(v, f, 102.0, hydro.RHO_SEAWATER, cg, heel=heel)
    for key in ("vol", "trim", "h", "GZ", "dx", "awp", "IT", "IL"):
        assert fast[key] == plain[key], key
    assert np.array_equal(fast["B"], plain["B"]) and np.array_equal(fast["tris"], plain["tris"])


def test_the_fast_volume_is_on_by_default_and_the_switch_turns_it_off(monkeypatch) -> None:
    monkeypatch.delenv(hydro.FAST_VOLUME_ENV, raising=False)
    assert hydro.fast_volume_enabled()
    for off in ("0", "false", "no", "OFF"):
        monkeypatch.setenv(hydro.FAST_VOLUME_ENV, off)
        assert not hydro.fast_volume_enabled()
    monkeypatch.setenv(hydro.FAST_VOLUME_ENV, "1")
    assert hydro.fast_volume_enabled()
    monkeypatch.setenv(hydro.FAST_VOLUME_ENV, "maybe")
    with pytest.raises(ValueError, match="must be 1 or 0"):
        hydro.fast_volume_enabled()
