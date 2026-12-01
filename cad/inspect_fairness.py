"""Inspect full-size, metre-unit, closed outer shells in boat coordinates (+X aft)."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np
import trimesh

# Offsets in metres: z, y or y + z. Use the outer starboard / lower branch.
CUTS = {
    "Waterlines": ((0, 1), (0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1016, 0.13, 0.16)),
    "Buttocks": ((1, 0), (0.025, 0.075, 0.125, 0.175, 0.225)),
    "Diagonals": ((1, 1), (0.075, 0.125, 0.175, 0.225, 0.275)),
}


def cut_line(mesh, x, normal, offset):
    n = np.asarray(normal)
    t = np.array([n[1], -n[0]]) / np.linalg.norm(n)
    segments = trimesh.intersections.mesh_plane(mesh, np.r_[0, n], np.r_[0, n * offset / (n @ n)])
    result = np.full(len(x), -np.inf)
    for seg in segments:
        a, b = seg[:, 0]
        i, j = np.searchsorted(x, sorted((a, b)))
        if i < j:
            c, d = seg[:, 1:] @ t
            result[i:j] = np.maximum(result[i:j], c + (x[i:j] - a) * (d - c) / (b - a))
    result[~np.isfinite(result)] = np.nan
    return result


def turns(y, spacing, span=0.05):
    h = round(span / spacing)
    angles = np.arctan2(y[h:] - y[:-h], h * spacing)
    result = np.full_like(y, np.nan)
    result[h:-h] = np.degrees(angles[h:] - angles[:-h])
    return result


def turn_change(angle, spacing, step=0.05):
    """Change of ``turns`` between two places ``step`` apart, signed, at the midpoint between them.

    A knuckle is a spike in the turn: the turn changes by about the knuckle's own angle within one
    span. A smooth hollow changes its turn slowly.
    """
    h = round(step / spacing)
    result = np.full_like(angle, np.nan)
    lo = h // 2
    result[lo : lo + len(angle) - h] = angle[h:] - angle[:-h]
    return result


def string_gap(x, y):
    """Gap in the units of ``y`` between a line and a string pulled taut along its outer side.

    ``y`` is the offset of the line from the centre plane (half-breadth of a waterline) at
    increasing ``x``; all values finite. The string is the least concave curve on or outside the
    line. The gap is zero wherever the line is convex and equals the hollow's depth below its own
    chord elsewhere: what shows under a batten laid along the hull.
    """
    hull = []
    for i in range(len(x)):
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (x[b] - x[a]) * (y[i] - y[a]) - (y[b] - y[a]) * (x[i] - x[a]) >= 0:
                hull.pop()
            else:
                break
        hull.append(i)
    return np.interp(x, x[hull], y[hull]) - y


# Where the forward waterlines are judged (rsi.gates entry_hollow_depth_mm and entry_pinch_deg).
# The pinch is read from 0.40 m aft of the bow, where the entry gate of gates versions up to 15
# started, and not within 0.30 m of the waterline's own forward end. The 50 mm waterline leaves
# the keel 0.18 to 0.20 m aft of the bow on every hull from v0.2.1 on, and on the faired hulls
# its turn still changes by 0.2 to 0.4 deg per 50 mm at 0.30 to 0.50 m: that is the forefoot,
# not a knuckle. Both readings stop at mid-length; the run is read by the 0.075 m buttock.
ENTRY_PINCH_START_AFT_M = 0.40
ENTRY_PINCH_RUN_IN_M = 0.30
# The string starts 0.15 m aft of the bow. Forward of that the stem is concave behind its rounded
# nose on the 90 and 101.6 mm waterlines of v0.2.1 and every later hull measured (0.3 to 1.0 mm,
# 0.05 to 0.06 m aft of the bow), which is the stem's own shape. The hollows the search makes are
# deepest 0.30 to 0.40 m aft of the bow and are not shortened by this start.
ENTRY_STRING_START_AFT_M = 0.15
ENTRY_PINCH_STEP_M = 0.05


def entry_readings(aft, y, spacing):
    """Hollow depth and pinch of one forward waterline.

    ``aft`` is the distance aft of the bow in metres at equal ``spacing``, ending at mid-length;
    ``y`` the half-breadth in metres, which must be finite from the waterline's forward end on.
    Returns ``(hollow_depth_mm, hollow_aft_m, pinch_deg, pinch_aft_m)``:

    - hollow depth: the largest gap under a string pulled taut along the outside of the waterline
      (``string_gap``), with the place of that gap;
    - pinch: the largest change of ``turns`` between places 50 mm apart, either way, with the
      midpoint of the two places.
    """
    finite = np.flatnonzero(np.isfinite(y))
    if len(finite) == 0 or not np.isfinite(y[finite[0] :]).all():
        raise ValueError("waterline is not continuous from its forward end to mid-length")
    start = max(finite[0], int(np.searchsorted(aft, ENTRY_STRING_START_AFT_M - 1e-9)))
    gap = 1000.0 * string_gap(aft[start:], y[start:])
    deepest = int(np.argmax(gap))
    change = np.abs(turn_change(turns(y, spacing), spacing, ENTRY_PINCH_STEP_M))
    zone_start = max(ENTRY_PINCH_START_AFT_M, aft[finite[0]] + ENTRY_PINCH_RUN_IN_M)
    change[aft < zone_start - 1e-9] = np.nan
    if not np.isfinite(change).any():
        raise ValueError("waterline too short to read its turn change")
    sharpest = int(np.nanargmax(change))
    return float(gap[deepest]), float(aft[start + deepest]), float(change[sharpest]), float(aft[sharpest])


# Hollow depth is read where it is deepest (RSI gates version 17). The six waterlines 10 mm apart
# that the pinch is read on miss it: on every hull measured the deepest hollow lies 54 to 56 mm
# above the keel, and reads 0.2 to 0.4 mm more there than on the 50 and 60 mm waterlines. The
# ladder below has a waterline every 2 mm, and the reading adds one 1 mm either side of the
# deepest of them. The shells this is used on have a vertex row about every 4 mm of girth, so a
# hollow cannot hide between waterlines 2 mm apart.
ENTRY_HOLLOW_STEP_M = 0.002
ENTRY_HOLLOW_REFINE_M = 0.001


def entry_hollow_heights(lowest, highest, step=ENTRY_HOLLOW_STEP_M):
    """Heights ``lowest``, ``lowest + step``, ... up to ``highest``, which is always included."""
    count = int(np.floor((highest - lowest) / step + 1e-9))
    heights = [round(lowest + i * step, 9) for i in range(count + 1)]
    if highest - heights[-1] > 1e-9:
        heights.append(float(highest))
    return tuple(heights)


def deepest_entry_hollow(depth_at, heights, refine=ENTRY_HOLLOW_REFINE_M):
    """The deepest hollow over a ladder of waterlines: ``(depth_mm, height_m, aft_m)``.

    ``depth_at(height)`` returns ``(hollow_depth_mm, hollow_aft_m)`` of the waterline at that
    height above the keel (the first two values of ``entry_readings``). It is called for every
    height of ``heights``, then ``refine`` below and above the deepest of them where that stays
    inside the ladder. ``refine=0`` reads the ladder only.
    """
    best = None
    for z in heights:
        depth, aft = depth_at(z)
        if best is None or depth > best[0]:
            best = (float(depth), float(z), float(aft))
    if best is None:
        raise ValueError("no waterline height given")
    if refine > 0.0:
        centre = best[1]
        for z in (centre - refine, centre + refine):
            if min(heights) - 1e-12 <= z <= max(heights) + 1e-12:
                depth, aft = depth_at(z)
                if depth > best[0]:
                    best = (float(depth), float(z), float(aft))
    return best


def entry_band_mesh(mesh, x_max, z_low, z_high):
    """The faces of ``mesh`` that a waterline between ``z_low`` and ``z_high`` can cut forward of ``x_max``.

    ``cut_line`` on this mesh returns the same values as on the whole shell for waterlines in
    the band and stations up to ``x_max``; it has a few percent of the faces to go through.
    """
    tri = mesh.vertices[mesh.faces]
    z = tri[:, :, 2]
    keep = (z.min(axis=1) <= z_high) & (z.max(axis=1) >= z_low) & (tri[:, :, 0].min(axis=1) <= x_max)
    return trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces[keep], process=False)


def section_curve(mesh, x):
    ring = max(mesh.section([1, 0, 0], [x, 0, 0]).discrete, key=len)[:, 1:]
    # Follow the closed section at equal arc intervals, starting at the keel.
    points = []
    for a, b in zip(ring[:-1], ring[1:]):
        points.append(a)
        if a[0] * b[0] < 0:
            points.append(a + (b - a) * (-a[0] / (b[0] - a[0])))
    ring = np.asarray(points)
    centreline = np.flatnonzero(abs(ring[:, 0]) < 1e-12)
    start = centreline[np.argmin(ring[centreline, 1])]
    ring = np.roll(ring, -start, axis=0)
    if ring[np.argmax(abs(ring[:, 0]) > 0.0001), 0] < 0:
        ring = np.r_[ring[:1], ring[:0:-1]]
    ring = np.vstack((ring, ring[0]))
    s = np.r_[0, np.linalg.norm(np.diff(ring, axis=0), axis=1).cumsum()]
    arc = np.linspace(0, s[-1], max(60, round(s[-1] / 0.005)), endpoint=False)
    q = np.column_stack([np.interp(arc, s, c) for c in ring.T])
    # Signed curvature of the circle through three points about 15 mm apart.
    h = max(1, round(0.015 / arc[1]))
    a, b = q - np.roll(q, h, axis=0), np.roll(q, -h, axis=0) - q
    k = (
        2
        * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) * np.linalg.norm(a + b, axis=1))
    )
    return arc, q, k


def reflections(ax, mesh):
    # Orthographic reflection of parallel light bands in triangle normals.
    view = np.array([-0.24, 0.82, -0.52])
    view /= np.linalg.norm(view)
    across = np.cross([0, 0, 1], view)
    across *= -1 / np.linalg.norm(across)
    up = np.cross(across, view)
    visible = (mesh.face_normals @ view) > 0
    triangles = mesh.triangles[visible]
    normals = mesh.face_normals[visible]
    reflection = 2 * (normals @ view)[:, None] * normals - view
    phase = np.arctan2(reflection[:, 2], reflection[:, 1])
    intensity = 0.5 + 0.4 * np.tanh(2 * np.sin(10 * phase))
    order = np.argsort(triangles.mean(axis=1) @ view)
    projected = triangles[order] @ np.stack([across, up], axis=1)
    ax.add_collection(
        PolyCollection(
            projected, facecolors=plt.cm.Greys(intensity[order]), edgecolors="face", linewidths=0.14
        )
    )
    ax.autoscale()
    ax.set_aspect("equal")
    ax.axis("off")


def inspect(path, axes, column, entry_ax, label):
    mesh = trimesh.load_mesh(path)
    if not mesh.is_volume or not 5.4 < mesh.extents[0] < 5.6:
        raise ValueError(f"{path}: expected a closed 5.47 m outer shell in metres")
    bow, stern = mesh.bounds[:, 0]
    x = np.arange(bow + 0.001, stern, 0.002)
    report = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "cuts": {}}
    for row, (name, (normal, offsets)) in enumerate(CUTS.items()):
        for offset in offsets:
            y = cut_line(mesh, x, normal, offset)
            angle = turns(y, 0.002)
            axes[2 * row, column].plot(x - bow, y * 1000, lw=0.8)
            axes[2 * row + 1, column].plot(x - bow, angle, lw=0.8)
            if name == "Waterlines" and offset == 0.07:
                entry_ax.plot(x - bow, angle, label=label)
            window = (x - bow >= 0.70) & (x - bow <= 1.02)
            interior = np.flatnonzero(np.isfinite(angle))
            # Report the highest change of turning angle over a 50 mm step.
            # The tight tips have separate plots; allow 100 mm at cut ends.
            inside = interior[(interior >= interior[0] + 50) & (interior <= interior[-1] - 50)]
            variation = np.abs(angle[inside + 25] - angle[inside])
            peak = np.nanargmax(variation)
            report["cuts"][f"{name} {offset:g}"] = {
                "peak_turn_change_deg": float(variation[peak]),
                "distance_aft_m": float(x[inside[peak]] - bow + 0.025),
                "rms_turn_change_deg": float(np.sqrt(np.nanmean(variation**2))),
                "max_signed_turn_forward_deg": float(np.nanmax(angle[window]))
                if np.isfinite(angle[window]).any()
                else None,
            }
    report["sections"] = []
    for frac in np.unique(
        np.r_[np.linspace(0.06, 0.94, 19), 0.635 / 5.47, 1.085 / 5.47, 1.385 / 5.47, 1.785 / 5.47]
    ):
        arc, q, k = section_curve(mesh, bow + frac * (stern - bow))
        half = arc < arc[-1] / 2
        axes[6, column].plot(q[half, 0] * 1000, q[half, 1] * 1000, lw=0.7)
        submerged = half & (q[:, 1] <= 0.1016)
        axes[7, column].plot(arc[submerged] * 1000, k[submerged], lw=0.7)
        # Sample the comb on both sides of the waterline. Use the same
        # physical gauge length for every mesh, irrespective of facet density.
        lower = half & (q[:, 1] < 0.120)
        dk = (np.roll(k, -2) - np.roll(k, 2)) / (4 * arc[1])
        report["sections"].append(
            {
                "fraction": float(frac),
                "keel_groove_mm": float((q[0, 1] - min(q[:, 1])) * 1000),
                "peak_abs_dk_ds_per_m2": float(np.max(np.abs(dk[lower]))) if lower.any() else None,
            }
        )
    reflections(axes[8, column], mesh)
    return report


def compare_surfaces(first, second, out):
    """Point-to-triangle signed distances in both directions, sampled at mesh vertices."""
    import pyvista as pv

    paths = [Path(arg.split("=", 1)[1]) for arg in (first, second)]
    labels = [arg.split("=", 1)[0] for arg in (first, second)]
    meshes = [pv.read(path) for path in paths]
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), layout="constrained")
    result = []
    for i, ax in enumerate(axes):
        mesh = meshes[i]
        dist = 1000 * mesh.compute_implicit_distance(meshes[1 - i])["implicit_distance"]
        pts = mesh.points
        idx = np.argmax(abs(dist))
        result.append(
            {
                "from": labels[i],
                "to": labels[1 - i],
                "p95_absolute_mm": float(np.percentile(abs(dist), 95)),
                "maximum_absolute_mm": float(abs(dist[idx])),
                "maximum_at_xyz_m": pts[idx].tolist(),
            }
        )
        side = pts[:, 1] >= 0
        plot = ax.scatter(
            pts[side, 0] - pts[:, 0].min(),
            pts[side, 2] * 1000,
            c=dist[side],
            s=2,
            cmap="RdBu_r",
            vmin=-1,
            vmax=1,
        )
        ax.set_ylabel("Height (mm)")
        ax.set_title(f"{labels[i]} relative to {labels[1 - i]}", loc="left")
    fig.colorbar(plot, ax=axes, label="Signed distance (mm)")
    axes[-1].set_xlabel("Distance aft of bow (m)")
    fig.savefig(out / "displacement.png", dpi=160)
    plt.close(fig)
    (out / "deviation.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shell", nargs="+", help="label=outer-shell.stl")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    fig, axes = plt.subplots(
        9,
        len(args.shell),
        squeeze=False,
        figsize=(5 * len(args.shell), 17),
        sharey="row",
        layout="constrained",
    )
    entry, entry_ax = plt.subplots(figsize=(8, 4), layout="constrained")
    report = {}
    for col, arg in enumerate(args.shell):
        label, filename = arg.split("=", 1)
        report[label] = inspect(Path(filename), axes, col, entry_ax, label)
        axes[0, col].set_title(label)
    for row, label in enumerate(
        (
            "Waterline breadth (mm)",
            "Turn (deg)",
            "Buttock depth (mm)",
            "Turn (deg)",
            "Diagonal offset (mm)",
            "Turn (deg)",
            "Section height (mm)",
            "Section curvature (1/m)",
            "Reflection bands",
        )
    ):
        axes[row, 0].set_ylabel(label)
        for ax in axes[row]:
            ax.grid(alpha=0.18)
            if row < 6:
                ax.set_xlabel("Distance aft of bow (m)")
            elif row == 6:
                ax.set_aspect("equal", adjustable="box")
                ax.set_xlabel("Half-breadth (mm)")
            elif row == 7:
                ax.set_xlabel("Girth from keel (mm)")
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "hull-lines.png", dpi=145)
    plt.close(fig)
    entry_ax.set(
        xlim=(0.65, 1.05),
        ylim=(-0.65, 0.65),
        xlabel="Distance aft of bow (m)",
        ylabel="Turn across adjoining 50 mm spans (deg)",
        title="Forward waterline at 70 mm",
    )
    entry_ax.axhline(0, lw=0.8, color="gray")
    entry_ax.legend()
    entry.savefig(args.out / "entry-waterline.png", dpi=160)
    plt.close(entry)
    if len(args.shell) >= 2:
        compare_surfaces(*args.shell[-2:], args.out)
    (args.out / "fairness.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
