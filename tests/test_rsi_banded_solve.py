"""rsi.banded_solve returns the same bits as kayakgen's section-fairing band solve."""

from __future__ import annotations

from collections.abc import Iterator
import os
from pathlib import Path

from kayakgen.model import geometry
from kayakgen.model.hull import Hull
import numpy as np
import pytest

from rsi import banded_solve as bs
from rsi import evaluator  # noqa: F401  (importing it installs the stand-in)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and a.flags.c_contiguous == b.flags.c_contiguous
        and a.tobytes() == b.tobytes()
    )


@pytest.fixture
def reinstall() -> Iterator[None]:
    """Leave the stand-in as the environment asks for it, whatever the test did.

    Ask for it before ``monkeypatch`` so that it runs after the patches are undone.
    """
    yield
    bs.install_kayakgen_band_solve()


def _section_system(rng: np.random.Generator, m: int, columns: int, constant_lw: bool):
    fid = 1.0 + 400.0 * rng.random(m) ** 5 + 25.0 * rng.random(m) ** 4
    if m >= 8:
        fid[:3] = fid[-3:] = 1e8
        fid[m // 2] = 1e8
    lam = 10.0 ** rng.uniform(-3.0, 9.0)
    lw = np.full(m - 3, lam) if constant_lw else lam * rng.random(m - 3)
    rhs = fid[:, None] * rng.normal(size=(m, columns))
    return fid, lw, rhs


def test_stand_in_returns_the_same_bits_as_kayakgen() -> None:
    kayakgen_solve = bs._kayakgen_solve()
    assert kayakgen_solve is not bs.solve_d3_banded
    rng = np.random.default_rng(20261130)
    # 385 rows and two columns is the system of every faired section.
    sizes = [4, 5, 6, 7, 8, 9, 16, 61, 385, 385, 385, 385]
    for trial in range(120):
        m = sizes[trial % len(sizes)]
        fid, lw, rhs = _section_system(rng, m, 1 + trial % 3, constant_lw=trial % 2 == 0)
        kept = [arr.copy() for arr in (fid, lw, rhs)]
        want = kayakgen_solve(fid, lw, rhs)
        got = bs.solve_d3_banded(fid, lw, rhs)
        assert _same_bits(got, want), f"trial {trial}: {m} rows"
        # Neither function changes its arguments.
        assert all(_same_bits(a, b) for a, b in zip((fid, lw, rhs), kept, strict=True))


def test_inputs_the_stand_in_does_not_handle_go_to_kayakgen() -> None:
    kayakgen_solve = bs._kayakgen_solve()
    rng = np.random.default_rng(7)
    fid, lw, rhs = _section_system(rng, 12, 2, constant_lw=True)
    with np.errstate(all="ignore"):
        # A zero pivot: numpy returns inf and nan where Python floats raise.
        zero_fid, zero_lw = np.zeros(12), np.zeros(9)
        assert _same_bits(
            bs.solve_d3_banded(zero_fid, zero_lw, rhs), kayakgen_solve(zero_fid, zero_lw, rhs)
        )
    # Three rows is below the general elimination loop.
    small = (fid[:3].copy(), lw[:0].copy(), rhs[:3].copy())
    assert _same_bits(bs.solve_d3_banded(*small), kayakgen_solve(*small))
    # Not float64.
    single = rhs.astype(np.float32)
    assert _same_bits(bs.solve_d3_banded(fid, lw, single), kayakgen_solve(fid, lw, single))


def test_installed_over_the_kayakgen_function_it_was_checked_against() -> None:
    if os.environ.get(bs.BAND_SOLVE_ENV, "").strip().lower() == "kayakgen":
        pytest.skip(f"{bs.BAND_SOLVE_ENV}=kayakgen")
    # A failure here means kayakgen changed _solve_d3_banded: compare the two functions again,
    # then update KAYAKGEN_SOURCE_SHA256 (or delete rsi/banded_solve.py if kayakgen is now fast).
    assert bs.kayakgen_source_sha256() == bs.KAYAKGEN_SOURCE_SHA256
    assert bs.install_kayakgen_band_solve() == "installed"
    assert geometry._solve_d3_banded is bs.solve_d3_banded


def test_environment_variable_leaves_kayakgen_in_place(
    reinstall: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(bs.BAND_SOLVE_ENV, "kayakgen")
    assert bs.install_kayakgen_band_solve() == "disabled"
    assert geometry._solve_d3_banded is not bs.solve_d3_banded
    assert geometry._solve_d3_banded is bs._kayakgen_solve()
    monkeypatch.delenv(bs.BAND_SOLVE_ENV)
    assert bs.install_kayakgen_band_solve() == "installed"
    assert geometry._solve_d3_banded is bs.solve_d3_banded


def test_a_changed_kayakgen_function_is_left_alone(
    reinstall: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(bs.BAND_SOLVE_ENV, "kayakgen")
    bs.install_kayakgen_band_solve()
    monkeypatch.delenv(bs.BAND_SOLVE_ENV)
    monkeypatch.setattr(bs, "KAYAKGEN_SOURCE_SHA256", "0" * 64)
    assert bs.install_kayakgen_band_solve() == "stale"
    assert geometry._solve_d3_banded is not bs.solve_d3_banded


def test_faired_sections_are_the_same_with_and_without_the_stand_in(
    reinstall: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    hull = Hull.model_validate_json((REPO_ROOT / "hull" / "kayak-10-9.hull.json").read_text())
    stations = [frac * hull.length_m for frac in (-0.47, -0.31, -0.05, 0.12, 0.33, 0.48)]

    def sections() -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        geom = hull.to_geometry()
        return [geom._faired_half_section(x) for x in stations]

    calls = {"n": 0}

    def counted(fid: np.ndarray, lw: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        calls["n"] += 1
        return bs.solve_d3_banded(fid, lw, rhs)

    monkeypatch.setattr(geometry, "_solve_d3_banded", counted)
    fast = sections()
    assert calls["n"] == len(stations)  # every station solved a system, through the module name
    monkeypatch.setattr(geometry, "_solve_d3_banded", bs._kayakgen_solve())
    slow = sections()
    for got, want in zip(fast, slow, strict=True):
        assert all(_same_bits(a, b) for a, b in zip(got, want, strict=True))
