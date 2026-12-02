# Whole-hull fairing of Kayak 10.9

The `v0.2.2`/`v0.2.3` hull and the promoted `v0.2.4` (`iter063_cand002`), `v0.2.5` (`iter036_cand003`) and `v0.2.6` (`iter036_cand018`) hulls use a single cubic B-spline fit from keel to sheer and bow to stern via `kayak-gen` `DistributionV2Spec.surface_fairing` (RFC 0091). The earlier `v0.2.1` forebody had a small knuckle 0.867 m aft of the bow where a girth-dependent section fairing reached its maximum span. At 70 mm above the keel, the line briefly turned outward by 0.506° across adjoining 50 mm spans. `v0.2.3` to `v0.2.6` keep turning inward through the 0.70–1.02 m span-cap interval across all checked waterlines, and turn outward by less than `0.03°` in the 0.40–0.70 m stem blend.

![Forward waterline tangent change](entry-waterline.png)

## Entry: pinch and hollow depth

Owner, 2026-11-30: "The issue wasn't so much fairness as there was a weird pinch in the boat. My solution was, 'make it fair'." Up to RSI gates version 15 the search kept the entry convex with two turn limits: below `0.03°` outward on waterlines `60..101.6 mm`, `0.40–0.70 m` aft of the bow, and no outward turn on `50..101.6 mm`, `0.645–1.075 m` aft. Those limits also rejected a smooth, slightly hollow entry. Since gates version 16 the search reads two other quantities on the waterlines `50..101.6 mm` above the keel, from the bow to mid-length:

- **Pinch:** the largest change of the waterline's turn between places `50 mm` apart. A knuckle changes the turn by about its own angle within one span; a smooth hollow changes it slowly. Limit `0.35°`. It is read on six waterlines (`50`, `60`, `70`, `80`, `90` and `101.6 mm`), from `0.40 m` aft of the bow and at least `0.30 m` aft of the waterline's own forward end.
- **Hollow depth:** the largest gap under a string pulled taut along the outside of the waterline, which is what shows under a batten laid along the hull. Limit `0.75 mm`. The string starts `0.15 m` aft of the bow; forward of that the stem is concave behind its rounded nose on every hull since `v0.2.1`. Since gates version 17 it is read where it is deepest: on a waterline every `2 mm` from `50` to `101.6 mm`, and `1 mm` either side of the deepest of those.

Gates version 16 read the hollow on the six waterlines of the pinch. That missed the deepest hollow, which lies `54–56 mm` above the keel on every hull measured:

| Hull | Pinch | Hollow depth on the six waterlines (version 16) | Hollow depth at its deepest (version 17) | Largest outward turn, `0.40 m` to mid-length |
| --- | --- | --- | --- | --- |
| `v0.2.0` (knuckle `2.4 m` aft, `101.6 mm`) | `0.70°` | `0.20 mm` | not read | `+0.355°` |
| `v0.2.1` (knuckle `0.87 m` aft, `70 mm`) | `0.88°` | `0.26 mm` | not read | `+0.515°` |
| `v0.2.3` | `0.18°` | `0.16 mm` | `0.40 mm` at `54 mm`, `0.33 m` aft | `+0.031°` |
| `v0.2.4` | `0.18°` | `0.15 mm` | `0.41 mm` at `54 mm`, `0.33 m` aft | `+0.030°` |
| `v0.2.5` | `0.15°` | `0.13 mm` | `0.35 mm` at `55 mm`, `0.34 m` aft | `+0.029°` |
| `v0.2.6` | `0.16°` | `0.10 mm` | `0.31 mm` at `54 mm`, `0.33 m` aft | `+0.025°` |
| `0.20 mm` control of `k109_rsi_v14_cloud` | `0.14°` | `0.20 mm` | `0.54 mm` at `55 mm`, `0.35 m` aft | `+0.031°` |
| Winner of `k109_rsi_v16_deep` | `0.16°` | `0.74 mm` | `1.11 mm` at `56 mm`, `0.36 m` aft | `+0.125°` |
| Second finalist of `k109_rsi_v16_deep` | `0.17°` | `0.74 mm` | `1.10 mm` at `56 mm`, `0.36 m` aft | `+0.129°` |

Hollow depth does not tell a knuckle from a smooth hollow: `v0.2.1` is shallower on the six waterlines than hulls the search found with relaxed turn limits. The pinch reading does. On the faired hulls most of it is the mesh: `0.11–0.14°` on the nearly straight waterlines aft of `1.2 m`. A knuckle below the limit is not seen. The deepest hollow of `v0.2.3`–`v0.2.6` is behind the forefoot, `0.33–0.34 m` aft of the bow. The two turn readings of the former gates are still reported for every hull. Limits and their margins: `rsi/baseline.py` (`FAIRNESS_ENTRY_*`); readings: `python3 cad/inspect_entry.py v0.2.6=hull/kayak-10-9.hull.json --per-line` (column `deepest` is the gate's reading, `depth_mm` the six-waterline reading).

### Why the hollow limit is `0.75 mm`

**What the limit rests on (gates version 17, 2026-11-30).**

- The three releases read `0.40`, `0.41` and `0.35 mm` at their deepest. The limit allows about twice the hollow of the hulls the owner has accepted.
- The hollow has no measured effect on drag. A twin of the `k109_rsi_v16_deep` winner with only its hollow filled changes the computed net drag by `0.0004 N`.
- `0.75 mm` is therefore a fairness bound, chosen by the campaign lead (agent-3454). It is not derived from speed. It is the owner's to change.

**What was believed when the limit was set (gates version 16, the same day), and what was found.** The owner gave up the convex entry on 2026-11-30 and left the limit to be set "where you find the best value for entry". Campaign `k109_rsi_v14_cloud` searched about 9,000 hulls with the former turn limits relaxed four ways. This section then gave the best passing hull by hollow depth (mean speed gain at `40/60/90 W`, `225 lb`, over `v0.2.5`, search model of gates version 16, six-waterline depths):

| Hollow depth | `0.20 mm` | `0.31 mm` | `0.37 mm` | `0.64 mm` | `0.71 mm` | `0.83 mm` | `1.01 mm` | `1.05 mm` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gain | `+0.0032 kn` | `+0.0050` | `+0.0056` | `+0.0088` | `+0.0092` | `+0.0095` | `+0.0095` | `+0.0096` |
| Pinch | `0.14°` | `0.14°` | `0.13°` | `0.14°` | `0.13°` | `0.17°` | `0.19°` | `0.19°` |

and concluded that `0.75 mm` "is where more hollow stops buying speed". The table is a correct record of what the search model returned. The conclusion was wrong in its framing:

- **The gain did not come from the hollow.** It was wetted area. The winner of `k109_rsi_v16_deep` has `115 cm²` less wetted surface than `v0.2.5`; the friction formula credited that, and the credit outweighed a wave penalty. Hollow depth rose with the gain because the shape changes that removed area also hollowed the entry.
- **The friction formula's credit is not confirmed.** Converged double-body RANS confirms the formula for shape changes spread along the body (`v0.2.4` to `v0.2.5`: `94` to `117 %` of its `-0.071 N` at `5.5 kn`), but not for area removed at the forward waterline: for the `k109_rsi_v16_deep` winner it gives `+0.011` to `-0.102 N` against the formula's `-0.172 N`, and the method's uncertainty there is the size of the answer. Since gates version 17 a decrease of formula friction earns nothing (`rsi/evaluator.py`, `charged_friction`), and under that rule these hulls are slower than `v0.2.5`, not faster.
- **The depths in the table are six-waterline readings**, `0.2` to `0.4 mm` below the deepest hollow of the same hulls.

The version-16 text also cited three checks of two hulls near the limit (`0.70` and `0.76 mm` on the six waterlines) as moving against a deeper hollow. What stands of them:

- Bow dips did rise `13–14 %` against `v0.2.5` (`6 %` at `0.32 mm`); seat acceleration `+3` to `+5 %`; roll fell `4–5 %`. The seakeeping gates against the Epic 18X still passed, one of 49 with no margin left. This is a measurement of those two hulls in waves, and it stands.
- "Both clear the drag bar (`0.05 N` at `5.5 kn`, level and running pose), by `0.004 N`." That bar read the hull pressure integral, which is not grid-converged on this hull and reads `0.05` to `0.16 N` low on such differences. It does not support a statement about the hollow.
- "The CFD screen of the `0.76 mm` hull reads `+0.21 N` at `5.5 kn` against its `+0.25 N` limit." The paired screen cannot measure a difference of this size: a pair with zero difference trips its checks in `4` of `8` later averaging windows at `5.5 kn` and `7` of `15` at `6.2 kn`. It does not support a statement about the hollow either.

Kayak-gen's own waterline-hollow rule (`0.02°` from `0.49 m` aft of the bow) is unchanged: two search arms with it freed reached the same computed gain without using it.

## Geometry and controls

`hull/kayak-10-9.hull.json` (`v0.2.6`) sets `distribution_v2.surface_fairing.target_beam_m = 0.5003892244608631` (`0.49971653976222286` in `v0.2.5`, `0.4998827714209161` in `v0.2.4`, `0.500456` in `v0.2.3`). The design net has 441 longitudinal stations and 129 equal-girth samples per half section. The least-squares cubic surface uses 12 longitudinal and 22 transverse spans, excluding singular stem tips within 220 mm of the ends (`0.88 * end_preserve_m`, with `end_preserve_m = 0.25` m, `end_blend_m = 0.35` m, and `boundary_preserve_frac = 0.12`). Output tessellation, `kayakgen build-export` station offsets and molds, the outfitted assembly, finished station DXF, and all H2S/Voron female mold builders sample the same net. Use the finished outer shell (`32f187f6...`; `a28ee6a1...` in `v0.2.5`, `b9874f50...` in `v0.2.4`, `fcbf0bdb...` in `v0.2.3`) for sculpted-end hull measurements.

## What changed in v0.2.6

- Across 0.70–1.02 m aft of the bow on waterlines `0.06..0.1016 m`, signed waterline turn stays between `-0.086°` and `-0.127°` (`-0.013°` to `-0.078°` in `v0.2.5`, `-0.024°` to `-0.088°` in `v0.2.4`): the forward waterlines turn inward more firmly than in any earlier release. At the `75 mm` buttock near the stern, peak change of turn over adjoining `50 mm` spans, read from each hull's own cut ends, is `3.21°` (`3.28°` in `v0.2.5`, `3.38°` in `v0.2.4`). The `v0.2.6` cut at this buttock ends at the stern where the `v0.2.5` cut does, one `2 mm` sample aft of the `v0.2.4` cut. The RSI gate reads every hull over the fixed stretch `0.651–5.075 m` aft of the bow, where `v0.2.6` reads `3.09°` (`3.16°` in `v0.2.5`).
- At the four forebody check stations (`-2.10`, `-1.65`, `-1.35` and `-0.95 m`), peak transverse curvature change on the finished mesh is `69–165 m⁻²` (`93–165 m⁻²` in `v0.2.5`, `90–169 m⁻²` in `v0.2.4`), with `0.0 mm` keel groove.
- In `deviation.json` / `displacement.png` comparing `v0.2.5` (`a28ee6a1...`) and `v0.2.6` (`32f187f6...`), `p95` surface displacement is `1.04` / `1.04 mm`, with maximum `1.56` / `1.56 mm` on the forward bilge at `x = -1.23 m`, `75 mm` above the keel (`v0.2.4` to `v0.2.5`: `2.97` / `2.91 mm`, maximum `5.64` / `5.61 mm`).
- At 4 inches the finished length and beam in `v0.2.6` are `5442.473` and `500.391 mm` (`SR_4in = 10.88`, `USCA_4in = 9.15%`), with `122.071 kg` seawater displacement (`122.113 kg` in `v0.2.5`). The length at 4 inches is `0.47 mm` above the `5.442 m` gate. At equal loads of `225`, `265`, and `300 lb` (`KG = 0.25 m`), `v0.2.6` drafts deepen by `0.02 mm` against `v0.2.5` (`90.66`, `100.60`, `109.02 mm`), `225 lb` initial `GM` is `4.11 cm` (`4.1081 cm`; `4.1318 cm` in `v0.2.5`), and `GZ(10/20/30°)` at `225 lb` is `6.56 / 9.96 / 7.90 mm` (`6.57 / 9.96 / 7.93 mm` in `v0.2.5`, `6.54 / 9.96 / 7.90 mm` in `v0.2.3`). Against the frozen `v0.2.3` floor, `GM` is `0.0009 cm` lower (`4.1081` against `4.1090 cm`) and `GZ(20°)` is `0.00004 mm` lower (`9.95861` against `9.95865 mm`); both are inside the gate tolerances of `0.01 cm` and `0.001 mm`.
- `controls.json` records `v0.2.5` (`reference`) against `v0.2.6` (`candidate`). Its `1 mm / 2 mm` `passed` check was defined for an in-place spline refit (`v0.2.1 -> v0.2.2`). The `v0.2.6` shaping narrows the own-frame catch widths by `1.17` to `2.70 mm` (its `225 lb` LCG is `10.0 mm` forward of `v0.2.5`'s) and deepens the draft by up to `0.02 mm`, and the `2.70 mm` at `+0.8 m` marks `controls.json` `passed: false`. This check is not an RSI gate. For optimization, `data/rsi-v023-floors.json` freezes the `v0.2.3` `225 lb` stability floor and fixed-station catch-width cap (`v0.2.3 + 2.0 mm`; `v0.2.6` uses `+1.93 mm` of it at `+1.2 m`, `v0.2.5` used `+1.85 mm` at `+1.0 m`).

[Full hull lines and reflections](hull-lines.png) · [Surface displacement map](displacement.png) · [Cut-by-cut readings and STL hashes](fairness.json) · [Mesh-distance readings](deviation.json) · [Load cases and comparison tolerances](controls.json)

## Reproduction

Extract each tagged release's outer-shell STL from its 3D assemblies archive and keep the files under separate paths. From the repository root run:

```sh
python3 cad/build_finished.py
python3 cad/inspect_fairness.py v0.1.2=old-012.stl v0.2.1=old-021.stl v0.2.3=old-023.stl v0.2.4=old-024.stl v0.2.5=old-025.stl v0.2.6=build/finished/kayak-10-9-outer-shell.stl --out build/fairness
python3 cad/check_fairing_controls.py old-025.stl build/finished/kayak-10-9-outer-shell.stl > build/fairness/controls.json
python3 cad/inspect_entry.py v0.2.1=old-021.stl v0.2.3=old-023.stl v0.2.4=old-024.stl v0.2.5=old-025.stl v0.2.6=build/finished/kayak-10-9-outer-shell.stl --out build/fairness
python3 -m unittest discover -s tests -v
```

`old-025.stl` is the `v0.2.5` hull (`git show 8af2810:hull/kayak-10-9.hull.json`) built into an outer shell the way `cad/build_finished.py` builds it; it reproduces `a28ee6a1...` exactly. `check_fairing_controls.py` exits with status 1 when its `passed` check is false, as it is for `v0.2.6`; the JSON is written first.

The load check balances displaced volume and longitudinal moment on the inclined mesh with free trim at heel, seawater density `1025 kg/m³`, and zero transverse CG. It clips the upper catch contour at `100 mm` above the loaded waterline and measures widths at the upright LCG and `0.8–1.2 m` forward in `0.1 m` steps. The evidence concerns the digital hull.

This run (2026-12-01) used Python 3.12.3, kayak-gen revision `7273205`, NumPy 2.5.5, SciPy 1.18.1, trimesh 5.2.2, VTK 9.7.2, PyVista 0.49.3, Matplotlib 3.11.2, ezdxf 1.4.5, NetworkX 3.7, and Shapely 2.2.0. The `v0.1.2` to `v0.2.5` entries of `fairness.json` are unchanged by it.
