"""Unit tests for rsi.baseline reference loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rsi.baseline import load_baseline_reference


def test_load_baseline_reference_exact_values() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ref = load_baseline_reference(repo_root)

    assert ref.design_hash == (
        "distribution_v2_v2:096b37dcb356d66fd0c1577ed0e0d96f001348e7c97456c54ebf1aa35da0794a"
    )
    assert ref.record_hash == (
        "59dfbbb21a97b8c514c09eb39114122320c5051e8649d987ccd75117cc78b8e3"
    )
    assert (
        ref.outer_stl_sha256
        == "a28ee6a1dc90fb5aa26346b1b93d5d3efc70c980ba8336e1d722da74c0d9c722"
    )
    assert ref.l_oa_m == 5.47
    assert ref.b_oa_cm == 55.64
    assert abs(ref.sr_4in_exact - 10.891170050301094) < 1e-12
    assert ref.sr_4in == 10.89
    assert ref.usca_4in_pct == 9.14

    uncal = load_baseline_reference(repo_root, with_panel_wave_reference=False)
    assert uncal.kn_225 == {40: 4.52, 60: 5.08, 90: 5.66, 120: 6.15}
    assert ref.panel_wave is not None
    assert ref.kn_225 == {40: 4.52, 60: 5.15, 90: 5.81, 120: 6.34}
    assert set(ref.kn_225) == {40, 60, 90, 120}
    assert all(isinstance(k, int) for k in ref.kn_225)
    assert ref.kn_225_exact is not None
    for pw in (40, 60, 90, 120):
        assert round(ref.kn_225_exact[pw], 2) == ref.kn_225[pw]
    assert uncal.kn_265 == {40: 4.38, 60: 4.98, 90: 5.52, 120: 5.96}
    assert ref.kn_265 == {40: 4.39, 60: 5.03, 90: 5.65, 120: 6.15}
    assert set(ref.kn_265) == {40, 60, 90, 120}
    assert ref.kn_265_exact is not None
    for pw in (40, 60, 90, 120):
        assert round(ref.kn_265_exact[pw], 2) == ref.kn_265[pw]
    assert ref.loads[225].lcg_m is not None
    assert abs(ref.shell_area_m2 - 5.774357) < 1e-5

    assert set(ref.loads.keys()) == {225, 265, 300}
    assert ref.loads[225].gm_cm == 4.13
    assert ref.loads[265].gm_cm == 3.18
    assert ref.loads[300].gm_cm == 2.49
    assert abs(ref.loads[225].gz_mm[0] - 6.573482481938113) < 1e-12
    assert abs(ref.loads[265].gz_mm[1] - 7.421601580381062) < 1e-12
    assert abs(ref.loads[300].gz_mm[2] - 1.6845061959941676) < 1e-12

    assert ref.transition_dB_per_20cm == (3.5, 3.1, 2.8, 2.5, 2.1, 1.6, 1.5, 1.0)
    assert len(ref.catch_widths_mm) == 6
    assert abs(ref.catch_widths_mm[0] - 519.8145375510755) < 1e-9

    assert ref.floors is not None
    assert ref.floors.release == "v0.2.3"
    assert abs(ref.floors.gm_225_cm_exact - 4.108999387152579) < 1e-12
    assert abs(ref.floors.catch_widths_mm[0] - 527.5320194709104) < 1e-9

    assert ref.fairness.sha256 == ref.outer_stl_sha256
    assert ref.fairness.cuts["Buttocks 0.075"].peak_turn_change_deg < 3.50
    assert ref.fairness.cuts["Waterlines 0.1016"].max_signed_turn_forward_deg < 0.0

    assert ref.capytaine.outer_stl_sha256 == ref.outer_stl_sha256
    assert ref.capytaine.roll_period_s == 2.06
    assert ref.capytaine.gm_t_cm == 4.11
    assert ref.capytaine.gm_t_cm_265_baja == 3.16
    # Head, bow-quarter, following and stern-quarter seas at 4.5 and 5.7 kn in two seas.
    assert len(ref.capytaine.target_conditions_225) == 16
    assert {r.heading for r in ref.capytaine.target_conditions_225} == {
        "head",
        "bow_quarter",
        "following",
        "stern_quarter",
    }
    # The seakeeping floor is the Epic 18X in the same conditions, and both sets of rows must come
    # from a body with irregular-frequency removal (the released dataset has none).
    assert [(r.speed_kn, r.heading, r.sea) for r in ref.capytaine.epic18x_conditions_225] == [
        (r.speed_kn, r.heading, r.sea) for r in ref.capytaine.target_conditions_225
    ]
    assert ref.capytaine.info_225["lid_panels"] > 0

    assert ref.openfoam.outer_stl_sha256 == ref.outer_stl_sha256
    assert ref.openfoam.speed_5_5kn.drag_total_N == 19.933
    assert ref.openfoam.speed_6_2kn.drag_total_N == 25.35


def test_baseline_reference_default_root_and_json_serializable() -> None:
    ref = load_baseline_reference()
    payload = ref.to_dict()
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["design_hash"] == ref.design_hash
    assert decoded["sr_4in"] == 10.89
    assert decoded["kn_225"] == {str(k): v for k, v in ref.kn_225.items()}
    assert decoded["panel_wave"] is not None


def test_a_seakeeping_reference_without_a_gated_row_is_refused(tmp_path) -> None:
    """Both boats need a row for every gated condition; a missing one must not pass silently."""
    import shutil

    from rsi.baseline import DEFAULT_REPO_ROOT, SEAKEEPING_REFERENCE_FILE

    for rel in (
        "hull/kayak-10-9.hull.json",
        "data/kayak-10-9-specs.json",
        "data/rsi-friction-reference.json",
        "data/rsi-v023-floors.json",
        "data/openfoam-cfd-metrics.json",
        "docs/surface-fairing/controls.json",
        "docs/surface-fairing/fairness.json",
        "rsi/panel_wave_reference.json",
    ):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(DEFAULT_REPO_ROOT / rel, tmp_path / rel)
    raw = json.loads((DEFAULT_REPO_ROOT / "data" / SEAKEEPING_REFERENCE_FILE).read_text())
    raw["epic18x_225"]["rows"] = [
        r for r in raw["epic18x_225"]["rows"] if not (r["heading"] == "stern_quarter" and r["speed_kn"] == 5.7)
    ]
    (tmp_path / "data" / SEAKEEPING_REFERENCE_FILE).write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="epic18x_225.*stern_quarter"):
        load_baseline_reference(tmp_path)
