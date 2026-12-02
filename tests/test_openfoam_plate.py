"""Plate 5 (cad/run_openfoam_cfd.py): labels from the project version, and --replot.

OpenFOAM and the hull build are replaced by stand-ins that write what a finished case holds
(the interFoam log, force.dat, moment.dat); the reading, the summary and the drawing are real.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

from rsi.fidelity import _ensure_cad_on_path

_ensure_cad_on_path()
import run_openfoam_cfd as cfd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_CLOSE = cfd.plt.close
STEPS = 200


def _write_dat(path: Path, x_pressure: float, x_viscous: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [f"{s} (0 0 0) ({x_pressure + 1.0 / s} 0 2.5) ({x_viscous} 0 0)" for s in range(1, STEPS + 1)]
    path.write_text("# step total pressure viscous\n" + "\n".join(rows) + "\n")


def _stand_ins(monkeypatch: pytest.MonkeyPatch, calls: list[str]) -> None:
    class Surface:
        def __init__(self, path: Path) -> None:
            pass

        def build_hull_shell(self) -> trimesh.Trimesh:
            return trimesh.creation.box(extents=(5.0, 0.5, 0.2))

        def build_deck_shell(self, cut_openings: bool = True) -> trimesh.Trimesh:
            return trimesh.creation.box(extents=(5.0, 0.5, 0.1))

    def pose(name, V, F, out_dir):
        calls.append(f"pose:{name}")
        return {"name": name, "gm_l_m": 30.0, "cg_cfd_m": [0.0, 0.0, 0.1]}

    def mesh(hull_name, out_dir, bashrc, np_ranks=6):
        calls.append(f"mesh:{hull_name}")
        return {"hull": hull_name, "ok": True}

    def solve(hull_name, speed_kn, posed, out_dir, bashrc, end_steps=500, np_ranks=6):
        calls.append(f"solve:{hull_name}:{speed_kn}")
        cdir = Path(out_dir) / f"run_{hull_name}_{speed_kn:.1f}kn".replace(".", "p")
        drag = speed_kn + (0.5 if hull_name == "epic_18x" else 0.0)
        _write_dat(cdir / "postProcessing/forces/0/force.dat", 0.2 * drag, 0.3 * drag)
        _write_dat(cdir / "postProcessing/forces/0/moment.dat", 0.0, 0.0)
        (cdir / "logs").mkdir(parents=True, exist_ok=True)
        (cdir / "logs/interFoam.log").write_text(
            f"Using: OpenFOAM-2606 (2606) - visit www.openfoam.com\nBuild: _stand-in\nTime = {end_steps}\n\nEnd\n"
        )
        return cdir, cfd.finished_case(hull_name, speed_kn, Path(out_dir), end_steps=end_steps)[1]

    def waves(cdir, step_dir="500"):
        gx, gy, xs = np.linspace(-3.0, 8.0, 12), np.linspace(0.05, 1.95, 5), np.linspace(-2.7, 2.7, 28)
        return (gx, gy, 0.001 * np.outer(gy, np.cos(gx))), (xs, 0.01 * np.cos(xs))

    monkeypatch.setattr(cfd, "SculptedKayakSurface", Surface)
    monkeypatch.setattr(cfd, "load_epic_18x_arrays", lambda bow_at_pos_x=False: (np.zeros((3, 3)), np.zeros((1, 3), int)))
    monkeypatch.setattr(cfd, "pose_for_cfd", pose)
    monkeypatch.setattr(cfd, "build_mesh", mesh)
    monkeypatch.setattr(cfd, "run_interfoam_case", solve)
    monkeypatch.setattr(cfd, "_free_surface_and_hull_wave", waves)


def _run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *extra: str) -> list[str]:
    """Run the script's main(); return every title and legend text of the figure it drew."""
    texts: list[str] = []
    def close(fig):
        for ax in fig.axes:
            texts.append(ax.get_title())
            texts.extend(t.get_text() for t in (ax.get_legend().get_texts() if ax.get_legend() else []))
        _CLOSE(fig)

    monkeypatch.setattr(cfd.plt, "close", close)
    argv = ["run_openfoam_cfd.py", "--work-dir", str(tmp_path / "work"), "--steps", str(STEPS)]
    argv += ["--metrics-out", str(tmp_path / "metrics.json"), "--plate-out", str(tmp_path / "plate5.png"), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    cfd.main()
    return texts


def test_replot_redraws_the_plate_from_finished_cases_and_the_labels_carry_the_project_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    _stand_ins(monkeypatch, calls)
    monkeypatch.setattr(cfd, "project_version", lambda: "9.8.7")
    metrics, plate = tmp_path / "metrics.json", tmp_path / "plate5.png"

    first = _run(monkeypatch, tmp_path)
    assert len([c for c in calls if c.startswith("solve:")]) == 4 and plate.is_file()
    published = metrics.read_bytes()
    tail_mean = 5.5 + 2.0 * float(np.mean([1.0 / s for s in range(STEPS - 150, STEPS + 1)]))  # last 150 steps
    assert json.loads(published)["kayak_10_9_5.5kn"]["drag_total_N"] == pytest.approx(tail_mean, abs=6e-4)

    # The 10.9 is named with this project's version wherever it is named with one.
    assert "Kayak 10.9 (v9.8.7) @ 5.5 kn" in " | ".join(first)
    assert any(t.endswith("BOTTOM (y<0) = Kayak 10.9 (v9.8.7)") for t in first)
    assert {v for t in first for v in re.findall(r"\(v[\d.]+\)", t)} == {"(v9.8.7)"}

    # --replot: no pose, no mesh, no solve; the same figure; the metrics file is left alone.
    calls.clear()
    plate.unlink()
    monkeypatch.setattr(cfd, "project_version", lambda: "9.9.0")
    again = _run(monkeypatch, tmp_path, "--replot")
    assert calls == [] and plate.is_file() and metrics.read_bytes() == published
    assert again == [t.replace("v9.8.7", "v9.9.0") for t in first]

    # Cases that do not give the published numbers are refused, and no plate is written.
    plate.unlink()
    _write_dat(tmp_path / "work/run_kayak_10_9_6p2kn/postProcessing/forces/0/force.dat", 5.0, 1.0)
    with pytest.raises(SystemExit, match=r"kayak_10_9_6\.2kn"):
        _run(monkeypatch, tmp_path, "--replot")
    assert not plate.exists() and metrics.read_bytes() == published

    # An unfinished case is refused as well.
    (tmp_path / "work/run_epic_18x_5p5kn/logs/interFoam.log").write_text(f"Time = {STEPS - 1}\n")
    with pytest.raises(RuntimeError, match="finished"):
        _run(monkeypatch, tmp_path, "--replot")


def test_no_generator_names_the_10_9_with_a_typed_in_version() -> None:
    """Plates and print titles are rebuilt for every hull; a version typed into a label goes stale.

    (Plate 5, Plate 6 and the 1:12 print titles were published for v0.2.3 to v0.2.6 reading
    "v0.2.2" and "v0.2.1".) A label takes the version from hydro.project_version().
    """
    typed = re.compile(r"10\.9 \(?v\d+\.\d+")
    found = [
        f"{path.relative_to(ROOT)}:{n}"
        for path in sorted((ROOT / "cad").glob("*.py"))
        for n, line in enumerate(path.read_text().splitlines(), 1)
        if typed.search(line)
    ]
    assert found == []
    # What the check must still allow: the version from the project file, and prose about a past hull.
    assert not typed.search('f"Kayak 10.9 (v{project_version()}) @ 5.5 kn"')
    assert not typed.search("# Without the lid, v0.2.3 at 4.5 kn bow-quarter read a heave excitation of")
    assert typed.search('"Kayak 10.9 (v0.2.2) @ 5.5 kn"') and typed.search('"10.9 v0.2.2 head sea"')
