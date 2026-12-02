"""Read the final fitted surface through the same sections used for finished CAD."""

import sys
import unittest
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cad"))
from deck_geometry import SculptedKayakSurface
from inspect_fairness import cut_line, entry_readings, section_curve, string_gap, turns
from rsi.baseline import FAIRNESS_ENTRY_HOLLOW_DEPTH_MAX_MM, FAIRNESS_ENTRY_PINCH_MAX_DEG

ENTRY_HEIGHTS_M = (0.050, 0.060, 0.070, 0.080, 0.090, 0.1016)


def synthetic_waterline(knuckle_deg=0.0, dimple_mm=0.0, dimple_length_m=0.6):
    """Half-breadth of a convex forward waterline, bow to mid-length, sampled every 2 mm.

    It turns inward by 0.1 deg across adjoining 50 mm spans, as v0.2.5 does 1 m aft of the bow.
    ``knuckle_deg`` turns it outward by that angle at one place, 0.867 m aft of the bow, where
    v0.2.1 had its knuckle. ``dimple_mm`` presses a smooth cosine hollow of that depth into it,
    centred at the same place.
    """
    aft = np.arange(0.001, 2.735, 0.002)
    curvature = np.radians(0.1) / 0.05
    y = 0.002 + 0.14 * aft - 0.5 * curvature * aft**2
    y += np.tan(np.radians(knuckle_deg)) * np.clip(aft - 0.867, 0.0, None)
    u = np.clip((aft - 0.867) / dimple_length_m, -0.5, 0.5)
    y -= 0.001 * dimple_mm * 0.5 * (1.0 + np.cos(2.0 * np.pi * u))
    return aft, y


class EntryReadingTests(unittest.TestCase):
    """The entry gates pass a smooth hollow and reject a pinch (gates version 16)."""

    def passes(self, aft, y):
        depth, _, pinch, _ = entry_readings(aft, y, 0.002)
        return depth < FAIRNESS_ENTRY_HOLLOW_DEPTH_MAX_MM, pinch < FAIRNESS_ENTRY_PINCH_MAX_DEG

    def test_convex_waterline_has_no_hollow_and_no_pinch(self):
        aft, y = synthetic_waterline()
        depth, _, pinch, _ = entry_readings(aft, y, 0.002)
        self.assertLess(depth, 1e-6)
        self.assertLess(pinch, 1e-3)

    def test_v021_style_knuckle_is_rejected_as_a_pinch(self):
        # 0.6 deg at one place against the 0.1 deg inward turn reads +0.5 deg outward across
        # adjoining 50 mm spans: the v0.2.1 knuckle (0.506 deg).
        aft, y = synthetic_waterline(knuckle_deg=0.6)
        self.assertAlmostEqual(float(np.nanmax(turns(y, 0.002))), 0.5, delta=0.01)
        depth, depth_aft, pinch, pinch_aft = entry_readings(aft, y, 0.002)
        self.assertAlmostEqual(pinch, 0.6, delta=0.01)
        self.assertAlmostEqual(pinch_aft, 0.867, delta=0.03)
        self.assertGreater(pinch, FAIRNESS_ENTRY_PINCH_MAX_DEG)
        # Its hollow is shallow: depth alone would let it through.
        self.assertAlmostEqual(depth_aft, 0.867, delta=0.01)
        self.assertLess(depth, FAIRNESS_ENTRY_HOLLOW_DEPTH_MAX_MM)

    def test_smaller_knuckle_is_rejected_down_to_the_limit(self):
        aft, y = synthetic_waterline(knuckle_deg=0.4)
        self.assertEqual(self.passes(aft, y), (True, False))
        # A knuckle reads as its own angle, so one below the limit passes: the gate cannot see
        # knuckles smaller than FAIRNESS_ENTRY_PINCH_MAX_DEG.
        aft, y = synthetic_waterline(knuckle_deg=0.3)
        self.assertEqual(self.passes(aft, y), (True, True))

    def test_smooth_hollow_passes_although_it_turns_outward(self):
        aft, y = synthetic_waterline(dimple_mm=0.8, dimple_length_m=0.45)
        # Outward turn far beyond the 0.03 deg limit of gates versions up to 15.
        self.assertGreater(float(np.nanmax(turns(y, 0.002))), 0.10)
        depth, _, pinch, _ = entry_readings(aft, y, 0.002)
        self.assertGreater(depth, 0.15)
        self.assertEqual(self.passes(aft, y), (True, True))

    def test_deep_hollow_is_rejected_by_depth(self):
        aft, y = synthetic_waterline(dimple_mm=3.0, dimple_length_m=0.6)
        self.assertEqual(self.passes(aft, y), (False, True))

    def test_string_gap_is_the_depth_below_the_chord(self):
        x = np.linspace(0.0, 1.0, 501)
        gap = string_gap(x, 0.004 * (x - 0.5) ** 2)
        self.assertAlmostEqual(float(gap.max()), 0.001, places=9)
        self.assertAlmostEqual(float(x[np.argmax(gap)]), 0.5, places=9)
        self.assertLess(float(string_gap(x, -0.004 * (x - 0.5) ** 2).max()), 1e-12)

    def test_waterline_with_a_gap_is_unreadable(self):
        aft, y = synthetic_waterline()
        y[400] = np.nan
        with self.assertRaises(ValueError):
            entry_readings(aft, y, 0.002)


class SurfaceFairingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = ROOT / "hull/kayak-10-9.hull.json"
        cls.surface = SculptedKayakSurface(cls.spec)
        cls.shell = trimesh.util.concatenate(
            (cls.surface.build_hull_shell(), cls.surface.build_deck_shell(cut_openings=False))
        )
        cls.shell.merge_vertices()

    def test_forward_waterlines_have_no_pinch_and_no_deep_hollow(self):
        self.assertIsNotNone(self.surface.hull.distribution_v2.surface_fairing)
        bow, stern = self.shell.bounds[:, 0]
        x_full = np.arange(bow + 0.001, stern, 0.002)
        forebody = x_full - bow <= 0.5 * (stern - bow)
        for z in ENTRY_HEIGHTS_M:
            with self.subTest(height=z):
                y = cut_line(self.shell, x_full, [0, 1], z)
                depth, _, pinch, _ = entry_readings((x_full - bow)[forebody], y[forebody], 0.002)
                # The finished shell is held to the gate limits themselves, the limits a hull is
                # promoted under (rsi.gates entry_hollow_depth_mm, entry_pinch_deg). v0.2.6 reads
                # at most 0.10 mm and 0.16 deg (v0.2.5: 0.13 mm and 0.15 deg); a promoted hull may
                # read anything below the limits.
                self.assertLess(depth, FAIRNESS_ENTRY_HOLLOW_DEPTH_MAX_MM)
                self.assertLess(pinch, FAIRNESS_ENTRY_PINCH_MAX_DEG)
        # 75 mm buttock aft.
        ang_b75 = turns(cut_line(self.shell, x_full, [1, 0], 0.075), 0.002)
        it = np.flatnonzero(np.isfinite(ang_b75))
        ins = it[(it >= it[0] + 50) & (it <= it[-1] - 50)]
        self.assertLess(float(np.nanmax(np.abs(ang_b75[ins + 25] - ang_b75[ins]))), 3.50)

    def test_finished_bilge_keeps_transverse_fairing(self):
        for x in (-2.10, -1.65, -1.35, -0.95):
            arc, q, k = section_curve(self.shell, x)
            lower = (arc < arc[-1] / 2) & (q[:, 1] < 0.12)
            change = (np.roll(k, -2) - np.roll(k, 2)) / (4 * arc[1])
            with self.subTest(x=x):
                self.assertLess(q[0, 1] - q[:, 1].min(), 1e-7)
                self.assertGreater(k[lower].min(), 0)
                self.assertLess(abs(change[lower]).max(), 210)

    def test_coarser_tessellation_samples_same_net(self):
        coarse = SculptedKayakSurface(self.spec, n_stations=221, n_hull_half=65)
        np.testing.assert_allclose(coarse.hull_rings, self.surface.hull_rings[::2, ::2], atol=1e-12)
