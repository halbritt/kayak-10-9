"""Everything bound to the baseline hull must describe the hull that is in the repository.

A promotion replaces hull/kayak-10-9.hull.json. These tests fail until the files derived from it
are regenerated: the search's starting point in rsi/genome.py and the two hash-bound references.
``kayak109-rsi promote --apply`` prints the commands.
"""

from __future__ import annotations

import json
from pathlib import Path

from kayakgen.model.hull import Hull

from rsi.baseline import (
    DEFAULT_REPO_ROOT,
    FRICTION_REFERENCE_FILE,
    PANEL_WAVE_REFERENCE_FILE,
    load_baseline_reference,
)
from rsi.genome import DesignSpace, hull_to_vector
from rsi.promote import GENOME_BASELINE_TOL, genome_default_mismatches, post_promotion_follow_up


def _baseline_hull() -> Hull:
    # Without the two references, so that a stale reference fails its own test and not this one.
    return load_baseline_reference(with_friction_reference=False, with_panel_wave_reference=False).hull


def test_the_search_starts_from_the_baseline_hull() -> None:
    hull = _baseline_hull()
    space = DesignSpace.default()
    start = space.baseline_vector()
    actual = hull_to_vector(hull, space)
    assert len(start) == len(actual) == len(space.params)
    wrong = [
        f"{spec.name}: rsi.genome default {s!r}, baseline hull {a!r} (differs by {s - a:+.3e})"
        for spec, s, a in zip(space.params, start, actual)
        if abs(s - a) > GENOME_BASELINE_TOL
    ]
    assert not wrong, (
        f"{len(wrong)} of {len(start)} defaults in rsi.genome._DEFAULT_PARAMS are not the baseline hull "
        f"({hull.design_hash()}); a campaign would start its search from another hull than the one it "
        "scores against. Set each default to the baseline hull's value:\n  " + "\n  ".join(wrong)
    )
    assert genome_default_mismatches(hull) == {}


def test_the_hash_bound_references_were_made_for_the_baseline_hull() -> None:
    d_hash = _baseline_hull().design_hash()
    for rel, builder in (
        (Path("data") / FRICTION_REFERENCE_FILE, "scripts/build_rsi_friction_reference.py"),
        (Path("rsi") / PANEL_WAVE_REFERENCE_FILE, "scripts/build_rsi_panel_wave_reference.py"),
    ):
        found = json.loads((DEFAULT_REPO_ROOT / rel).read_text()).get("design_hash")
        assert found == d_hash, f"{rel} was made for hull {found}, the baseline is {d_hash}; run {builder}"
    assert load_baseline_reference().design_hash == d_hash


def test_nothing_checkable_is_reported_stale_for_the_baseline_hull() -> None:
    items = post_promotion_follow_up(DEFAULT_REPO_ROOT, _baseline_hull())
    assert [it["item"] for it in items if it["status"] == "stale"] == []
    assert {it["item"] for it in items if it["status"] == "current"} == {
        "friction reference",
        "panel-wave reference",
        "genome defaults",
    }
